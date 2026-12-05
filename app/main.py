from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.router import api_router

from app.core.config import settings

app = FastAPI(
    title=settings.app_name,
    description="Backend API for ASL alphabet recognition.",
    version=settings.app_version,
    debug=settings.debug,
)

# Frontend origins allowed to communicate with this backend
origins = [
    settings.frontend_url,
    "http://127.0.0.1:3000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {
        "message": "Welcome to SignVision AI API",
        "status": "running",
    }


app.include_router(api_router, prefix="/api/v1")