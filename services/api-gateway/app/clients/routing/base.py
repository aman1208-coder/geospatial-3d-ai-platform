"""Routing provider protocol."""

from typing import Protocol

from app.schemas.routing import RouteComputeRequest, RouteComputeResponse


class RoutingProviderProtocol(Protocol):
    provider_name: str

    async def compute_route(self, req: RouteComputeRequest) -> RouteComputeResponse: ...
