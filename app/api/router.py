from fastapi import APIRouter

from app.api.routes import health, recognition

api_router = APIRouter()

api_router.include_router(health.router, tags=["Health"])

api_router.include_router(
    recognition.router,
    prefix="/recognition",
    tags=["Recognition"],
)