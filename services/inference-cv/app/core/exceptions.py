"""Structured exception hierarchy for the Computer Vision inference service."""

from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


class CVServiceError(Exception):
    status_code: int = 500
    error_code: str = "cv_internal_error"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_code: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        if error_code is not None:
            self.error_code = error_code
        self.details = details or {}


class ImageTooLargeError(CVServiceError):
    status_code = 413
    error_code = "image_too_large"


class InvalidImageError(CVServiceError):
    status_code = 422
    error_code = "invalid_image_input"


class ModelNotReadyError(CVServiceError):
    status_code = 503
    error_code = "model_not_ready"


def register_cv_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(CVServiceError)
    async def handle_cv_error(request: Request, exc: CVServiceError) -> JSONResponse:
        req_id = request.headers.get("X-Request-ID", "-")
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.error_code,
                    "message": exc.message,
                    "request_id": req_id,
                    "details": exc.details,
                }
            },
        )

    @app.exception_handler(RequestValidationError)
    async def handle_req_validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        req_id = request.headers.get("X-Request-ID", "-")
        errors = [
            {
                "loc": list(e.get("loc", ())),
                "msg": e.get("msg", "Invalid parameter"),
                "type": e.get("type", "value_error"),
            }
            for e in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "validation_error",
                    "message": "Vision inference request parameters failed validation.",
                    "request_id": req_id,
                    "details": {"errors": errors},
                }
            },
        )
