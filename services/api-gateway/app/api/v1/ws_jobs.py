"""Authenticated WebSocket endpoint for real-time 3DGS job progress streaming."""

import asyncio
import json
import uuid

from fastapi import APIRouter, Depends, Query, WebSocket, WebSocketDisconnect

from app.api.v1.auth import get_auth_service, get_cache_manager, get_user_repo
from app.api.v1.jobs import get_job_service
from app.clients.redis_client import CacheManager
from app.core.exceptions import AuthenticationError, NotFoundError
from app.db.models.reconstruction import TERMINAL_JOB_STATUSES
from app.db.models.user import User
from app.repositories.user_repo import UserRepositoryProtocol
from app.schemas.jobs import JobProgressWsEvent
from app.services.auth_service import AuthService
from app.services.job_service import ReconstructionJobService

router = APIRouter(prefix="/ws", tags=["websockets"])


async def _authenticate_ws_user(
    websocket: WebSocket,
    ticket: str | None,
    cache: CacheManager,
    user_repo: UserRepositoryProtocol,
    auth_service: AuthService,
) -> User | None:
    if ticket:
        uid = await cache.consume_ws_ticket(ticket)
        if uid is None:
            return None
        user = await user_repo.get_by_id(uid)
        return user if (user is not None and user.is_active) else None

    auth_header = websocket.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        raw_token = auth_header[7:].strip()
        if raw_token:
            try:
                return await auth_service.resolve_access_user(raw_token)
            except AuthenticationError:
                return None
    return None


@router.websocket("/jobs/{job_id}")
async def stream_job_progress(
    websocket: WebSocket,
    job_id: uuid.UUID,
    ticket: str | None = Query(default=None),
    cache: CacheManager = Depends(get_cache_manager),
    user_repo: UserRepositoryProtocol = Depends(get_user_repo),
    auth_service: AuthService = Depends(get_auth_service),
    job_service: ReconstructionJobService = Depends(get_job_service),
) -> None:
    await websocket.accept()

    user = await _authenticate_ws_user(
        websocket=websocket,
        ticket=ticket,
        cache=cache,
        user_repo=user_repo,
        auth_service=auth_service,
    )
    if user is None:
        await websocket.send_json(
            {
                "error": {
                    "code": "authentication_failed",
                    "message": "Valid WS ticket or Bearer token required.",
                }
            }
        )
        await websocket.close(code=4401)
        return

    try:
        rec = await job_service.get_job_authorized(job_id, user)
    except NotFoundError:
        await websocket.send_json(
            {"error": {"code": "not_found", "message": f"Job '{job_id}' not found."}}
        )
        await websocket.close(code=4404)
        return

    initial_event = JobProgressWsEvent(
        event="terminal" if rec.status in TERMINAL_JOB_STATUSES else "snapshot",
        job_id=rec.id,
        status=rec.status,  # type: ignore[arg-type]
        stage=rec.stage,
        progress_percent=rec.progress_percent,
        attempt_count=rec.attempt_count,
        pipeline_engine=rec.pipeline_engine,
        pipeline_version=rec.pipeline_version,
        is_mock=rec.is_mock,
        error_code=rec.error_code,
        error_message=rec.error_message,
        updated_at=rec.updated_at,
    )
    await websocket.send_text(initial_event.model_dump_json())

    if rec.status in TERMINAL_JOB_STATUSES:
        await websocket.close(code=1000)
        return

    channel = f"geo:jobs:progress:{job_id}"
    pubsub = cache.client.pubsub()
    try:
        await pubsub.subscribe(channel)
        while True:
            msg = await pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
            if msg is not None and msg.get("data"):
                raw_data = msg["data"]
                text_payload = (
                    raw_data.decode("utf-8") if isinstance(raw_data, bytes) else str(raw_data)
                )
                await websocket.send_text(text_payload)
                parsed = json.loads(text_payload)
                if parsed.get("status") in TERMINAL_JOB_STATUSES:
                    await websocket.close(code=1000)
                    return
            else:
                # Yield briefly while allowing client disconnect detection
                await asyncio.sleep(0.05)
    except WebSocketDisconnect:
        return
    finally:
        try:
            await pubsub.unsubscribe(channel)
            await pubsub.aclose()
        except Exception:
            pass
