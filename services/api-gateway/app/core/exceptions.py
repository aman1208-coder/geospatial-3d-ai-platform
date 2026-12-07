"""Application error hierarchy and uniform FastAPI exception handlers."""

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.core.logging import request_id_ctx

logger = logging.getLogger(__name__)


class AppError(Exception):
    """Base application exception mapped to structured HTTP error responses."""

    status_code: int = 500
    error_code: str = "internal_error"

    def __init__(
        self,
        message: str,
        *,
        error_code: str | None = None,
        status_code: int | None = None,
        details: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if error_code is not None:
            self.error_code = error_code
        if status_code is not None:
            self.status_code = status_code
        self.details = details or {}
        self.headers = headers or {}


class AuthenticationError(AppError):
    status_code = 401
    error_code = "authentication_failed"

    def __init__(self, message: str = "Invalid or expired authentication credentials.") -> None:
        super().__init__(message, headers={"WWW-Authenticate": "Bearer"})


class AuthorizationError(AppError):
    status_code = 403
    error_code = "forbidden"

    def __init__(self, message: str = "Insufficient permissions for this resource.") -> None:
        super().__init__(message)


class NotFoundError(AppError):
    status_code = 404
    error_code = "not_found"


class ConflictError(AppError):
    status_code = 409
    error_code = "conflict"


class ValidationAppError(AppError):
    status_code = 422
    error_code = "validation_error"


class PayloadTooLargeError(AppError):
    status_code = 413
    error_code = "payload_too_large"


class RateLimitExceededError(AppError):
    status_code = 429
    error_code = "rate_limit_exceeded"

    def __init__(self, message: str, retry_after_seconds: int = 60) -> None:
        super().__init__(
            message,
            details={"retry_after_seconds": retry_after_seconds},
            headers={"Retry-After": str(max(1, retry_after_seconds))},
        )


class UpstreamUnavailableError(AppError):
    status_code = 503
    error_code = "service_unavailable"

    def __init__(
        self,
        service_name: str,
        message: str | None = None,
        retry_after_seconds: int = 15,
    ) -> None:
        msg = message or f"Upstream dependency '{service_name}' is temporarily unavailable."
        super().__init__(
            msg,
            details={"service": service_name, "retry_after_seconds": retry_after_seconds},
            headers={"Retry-After": str(max(1, retry_after_seconds))},
        )
        self.service_name = service_name
        self.retry_after_seconds = retry_after_seconds


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        if exc.status_code >= 500:
            logger.warning(
                "Upstream or server error: %s",
                exc.message,
                extra={"status_code": exc.status_code},
            )
        return JSONResponse(
            status_code=exc.status_code,
            headers=exc.headers,
            content={
                "error": {
                    "code": exc.error_code,
                    "message": exc.message,
                    "request_id": request_id_ctx.get(),
                    "details": exc.details,
                }
            },
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        sanitized_errors = [
            {
                "loc": list(err.get("loc", ())),
                "msg": err.get("msg", "Invalid value"),
                "type": err.get("type", "value_error"),
            }
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "validation_error",
                    "message": "Request payload or query parameters failed validation.",
                    "request_id": request_id_ctx.get(),
                    "details": {"errors": sanitized_errors},
                }
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception in API Gateway", exc_info=exc)
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_error",
                    "message": "An unexpected internal error occurred.",
                    "request_id": request_id_ctx.get(),
                    "details": {},
                }
            },
        )
