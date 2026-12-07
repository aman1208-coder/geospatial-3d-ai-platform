"""Aggregated API v1 router."""

from fastapi import APIRouter

from app.api.v1 import admin, auth, features, health, routing, search

api_v1_router = APIRouter(prefix="/api/v1")
api_v1_router.include_router(health.router)
api_v1_router.include_router(auth.router)
api_v1_router.include_router(features.router)
api_v1_router.include_router(search.router)
api_v1_router.include_router(routing.router)
api_v1_router.include_router(admin.router)
