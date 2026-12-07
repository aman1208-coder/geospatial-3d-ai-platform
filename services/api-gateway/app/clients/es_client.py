"""Elasticsearch async client for geospatial + text search and atomic alias re-indexing."""

import logging
import uuid
from datetime import UTC, datetime
from typing import Any, Protocol

from elastic_transport import TransportError
from elasticsearch import ApiError, AsyncElasticsearch
from shapely.geometry import shape

from app.config import settings
from app.core.circuit_breaker import CircuitBreaker
from app.core.exceptions import UpstreamUnavailableError
from app.repositories.feature_repo import FeatureRecord, FeatureRepositoryProtocol
from app.schemas.common import CoordinatePoint
from app.schemas.search import ReindexSummaryResponse, SearchHitItem, SearchQueryFilter

logger = logging.getLogger(__name__)

ES_TRIP_EXCEPTIONS: tuple[type[BaseException], ...] = (
    OSError,
    TimeoutError,
    TransportError,
)

FEATURES_INDEX_SETTINGS: dict[str, Any] = {
    "number_of_shards": 1,
    "number_of_replicas": 0,
}

FEATURES_INDEX_MAPPINGS: dict[str, Any] = {
    "dynamic": "strict",
    "properties": {
        "id": {"type": "keyword"},
        "owner_id": {"type": "keyword"},
        "name": {
            "type": "text",
            "fields": {"keyword": {"type": "keyword", "ignore_above": 256}},
        },
        "description": {"type": "text"},
        "category": {"type": "keyword"},
        "visibility": {"type": "keyword"},
        "geom_type": {"type": "keyword"},
        "centroid": {"type": "geo_point"},
        "geometry": {"type": "geo_shape"},
        "properties": {"type": "flattened"},
        "created_at": {"type": "date"},
        "updated_at": {"type": "date"},
    },
}


def feature_record_to_es_doc(record: FeatureRecord) -> dict[str, Any]:
    shapely_geom = shape(record.geometry)
    rep_pt = shapely_geom.representative_point()
    return {
        "id": str(record.id),
        "owner_id": str(record.owner_id),
        "name": record.name,
        "description": record.description or "",
        "category": record.category,
        "visibility": record.visibility,
        "geom_type": record.geom_type,
        "centroid": {"lon": float(rep_pt.x), "lat": float(rep_pt.y)},
        "geometry": record.geometry,
        "properties": record.properties or {},
        "created_at": record.created_at.isoformat(),
        "updated_at": record.updated_at.isoformat(),
    }


class SearchBackendProtocol(Protocol):
    async def index_feature(self, record: FeatureRecord) -> bool: ...
    async def remove_feature(self, feature_id: uuid.UUID) -> bool: ...
    async def search(
        self,
        *,
        viewer_user_id: uuid.UUID | None,
        query_filter: SearchQueryFilter,
    ) -> tuple[list[SearchHitItem], int]: ...
    async def reindex_from_repository(
        self, repo: FeatureRepositoryProtocol
    ) -> ReindexSummaryResponse: ...


class ElasticsearchSearchManager:
    def __init__(self, client: AsyncElasticsearch | None = None) -> None:
        basic_auth = (
            (settings.elasticsearch_user, settings.elasticsearch_password)
            if settings.elasticsearch_user and settings.elasticsearch_password
            else None
        )
        self._es = client or AsyncElasticsearch(
            hosts=[settings.elasticsearch_host],
            basic_auth=basic_auth,
            request_timeout=settings.elasticsearch_timeout_seconds,
            max_retries=1,
        )
        self.breaker = CircuitBreaker(
            service_name="elasticsearch",
            failure_threshold=settings.circuit_breaker_failure_threshold,
            recovery_seconds=settings.circuit_breaker_recovery_seconds,
        )
        self._alias_verified = False

    @property
    def alias_name(self) -> str:
        return settings.features_index_alias

    async def close(self) -> None:
        await self._es.close()

    async def ping_strict(self) -> bool:
        async def _ping() -> bool:
            info = await self._es.cluster.health(timeout="3s")
            return info.get("status") in ("green", "yellow")

        return await self.breaker.call(_ping, trip_exceptions=ES_TRIP_EXCEPTIONS)

    async def ensure_index_and_alias(self) -> None:
        if self._alias_verified:
            return
        alias_exists = await self._es.indices.exists_alias(name=self.alias_name)
        if not alias_exists:
            initial_index = f"{self.alias_name}_v1"
            idx_exists = await self._es.indices.exists(index=initial_index)
            if not idx_exists:
                await self._es.indices.create(
                    index=initial_index,
                    settings=FEATURES_INDEX_SETTINGS,
                    mappings=FEATURES_INDEX_MAPPINGS,
                )
            await self._es.indices.put_alias(index=initial_index, name=self.alias_name)
        self._alias_verified = True

    async def index_feature(self, record: FeatureRecord) -> bool:
        """Non-fatally indexes a committed PostGIS feature into Elasticsearch."""
        if self.breaker.state == "open":
            logger.warning(
                "Skipping live ES indexing for feature '%s' (circuit open); reconcile via reindex.",
                record.id,
            )
            return False

        async def _write() -> bool:
            await self.ensure_index_and_alias()
            doc = feature_record_to_es_doc(record)
            await self._es.index(
                index=self.alias_name,
                id=str(record.id),
                document=doc,
                refresh="wait_for",
            )
            return True

        try:
            return await self.breaker.call(_write, trip_exceptions=ES_TRIP_EXCEPTIONS)
        except UpstreamUnavailableError:
            logger.warning(
                "Elasticsearch unavailable during feature '%s' sync; PostGIS stays authoritative.",
                record.id,
            )
            return False

    async def remove_feature(self, feature_id: uuid.UUID) -> bool:
        if self.breaker.state == "open":
            return False

        async def _delete() -> bool:
            try:
                await self._es.delete(
                    index=self.alias_name,
                    id=str(feature_id),
                    refresh="wait_for",
                )
            except ApiError as exc:
                if exc.status_code == 404:
                    return True
                raise
            return True

        try:
            return await self.breaker.call(_delete, trip_exceptions=ES_TRIP_EXCEPTIONS)
        except UpstreamUnavailableError:
            logger.warning(
                "Elasticsearch unavailable while removing feature '%s'; reconcile via reindex.",
                feature_id,
            )
            return False

    async def search(
        self,
        *,
        viewer_user_id: uuid.UUID | None,
        query_filter: SearchQueryFilter,
    ) -> tuple[list[SearchHitItem], int]:
        async def _execute_search() -> tuple[list[SearchHitItem], int]:
            await self.ensure_index_and_alias()

            must_clauses: list[dict[str, Any]] = []
            if query_filter.q and query_filter.q.strip():
                must_clauses.append(
                    {
                        "multi_match": {
                            "query": query_filter.q.strip(),
                            "fields": ["name^3", "description", "category^2", "properties.*"],
                            "fuzziness": "AUTO",
                        }
                    }
                )
            else:
                must_clauses.append({"match_all": {}})

            filters: list[dict[str, Any]] = []
            if viewer_user_id is None:
                filters.append({"term": {"visibility": "public"}})
            else:
                filters.append(
                    {
                        "bool": {
                            "should": [
                                {"term": {"visibility": "public"}},
                                {"term": {"owner_id": str(viewer_user_id)}},
                            ],
                            "minimum_should_match": 1,
                        }
                    }
                )

            if query_filter.category:
                filters.append({"term": {"category": query_filter.category}})
            if query_filter.geom_type:
                filters.append({"term": {"geom_type": query_filter.geom_type}})

            if query_filter.bbox is not None:
                b = query_filter.bbox
                filters.append(
                    {
                        "geo_shape": {
                            "geometry": {
                                "shape": {
                                    "type": "envelope",
                                    "coordinates": [
                                        [b.min_lon, b.max_lat],
                                        [b.max_lon, b.min_lat],
                                    ],
                                },
                                "relation": "intersects",
                            }
                        }
                    }
                )

            if query_filter.near is not None and query_filter.radius_meters is not None:
                filters.append(
                    {
                        "geo_distance": {
                            "distance": f"{query_filter.radius_meters}m",
                            "centroid": {
                                "lat": query_filter.near.lat,
                                "lon": query_filter.near.lon,
                            },
                        }
                    }
                )

            sort_clauses: list[Any] = []
            if query_filter.near is not None:
                sort_clauses.append(
                    {
                        "_geo_distance": {
                            "centroid": {
                                "lat": query_filter.near.lat,
                                "lon": query_filter.near.lon,
                            },
                            "order": "asc",
                            "unit": "m",
                            "mode": "min",
                        }
                    }
                )
            sort_clauses.extend(["_score", {"updated_at": {"order": "desc"}}])

            resp = await self._es.search(
                index=self.alias_name,
                query={"bool": {"must": must_clauses, "filter": filters}},
                sort=sort_clauses,
                from_=query_filter.offset,
                size=query_filter.limit,
                track_total_hits=True,
            )

            raw_hits = resp["hits"]["hits"]
            total_obj = resp["hits"]["total"]
            total = int(total_obj["value"] if isinstance(total_obj, dict) else total_obj)

            items: list[SearchHitItem] = []
            for hit in raw_hits:
                src = hit["_source"]
                dist_m: float | None = None
                if query_filter.near is not None and hit.get("sort"):
                    first_sort = hit["sort"][0]
                    if isinstance(first_sort, int | float):
                        dist_m = round(float(first_sort), 2)

                items.append(
                    SearchHitItem(
                        id=uuid.UUID(src["id"]),
                        owner_id=uuid.UUID(src["owner_id"]),
                        name=src["name"],
                        description=src.get("description") or None,
                        category=src["category"],
                        visibility=src["visibility"],
                        geom_type=src["geom_type"],
                        centroid=CoordinatePoint(
                            lon=float(src["centroid"]["lon"]),
                            lat=float(src["centroid"]["lat"]),
                        ),
                        geometry=src["geometry"],
                        properties=src.get("properties") or {},
                        score=float(hit["_score"]) if hit.get("_score") is not None else None,
                        distance_meters=dist_m,
                    )
                )
            return items, total

        return await self.breaker.call(_execute_search, trip_exceptions=ES_TRIP_EXCEPTIONS)

    async def reindex_from_repository(
        self, repo: FeatureRepositoryProtocol
    ) -> ReindexSummaryResponse:
        """Rebuilds a fresh Elasticsearch index from PostGIS rows via atomic alias swap."""

        async def _rebuild() -> ReindexSummaryResponse:
            ts = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
            suffix = uuid.uuid4().hex[:6]
            new_index = f"{self.alias_name}_{ts}_{suffix}"

            await self._es.indices.create(
                index=new_index,
                settings=FEATURES_INDEX_SETTINGS,
                mappings=FEATURES_INDEX_MAPPINGS,
            )

            indexed_count = 0
            try:
                async for batch in repo.iter_all_batches(batch_size=250):
                    ops: list[dict[str, Any]] = []
                    batch_ids: list[uuid.UUID] = []
                    for rec in batch:
                        ops.append({"index": {"_index": new_index, "_id": str(rec.id)}})
                        ops.append(feature_record_to_es_doc(rec))
                        batch_ids.append(rec.id)

                    if ops:
                        bulk_resp = await self._es.bulk(operations=ops, refresh=False)
                        if bulk_resp.get("errors"):
                            raise RuntimeError(
                                f"Bulk reindex reported document errors into '{new_index}'."
                            )
                        indexed_count += len(batch_ids)
                        await repo.mark_es_indexed(batch_ids, datetime.now(UTC))

                await self._es.indices.refresh(index=new_index)

                old_indices: list[str] = []
                if await self._es.indices.exists_alias(name=self.alias_name):
                    alias_map = await self._es.indices.get_alias(name=self.alias_name)
                    old_indices = [idx for idx in alias_map.keys() if idx != new_index]

                actions: list[dict[str, Any]] = [
                    {"remove": {"index": old_idx, "alias": self.alias_name}}
                    for old_idx in old_indices
                ]
                actions.append({"add": {"index": new_index, "alias": self.alias_name}})
                await self._es.indices.update_aliases(actions=actions)
                self._alias_verified = True

                for old_idx in old_indices:
                    await self._es.indices.delete(index=old_idx, ignore_unavailable=True)

                return ReindexSummaryResponse(
                    status="completed",
                    alias=self.alias_name,
                    new_index=new_index,
                    indexed_count=indexed_count,
                    removed_indices=old_indices,
                )
            except Exception:
                await self._es.indices.delete(index=new_index, ignore_unavailable=True)
                raise

        return await self.breaker.call(_rebuild, trip_exceptions=ES_TRIP_EXCEPTIONS)


es_search_manager = ElasticsearchSearchManager()
