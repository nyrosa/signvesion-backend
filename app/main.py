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

def parse_allowed_origins(frontend_url: str) -> list[str]:
    """Build deduplicated CORS origins from comma-separated FRONTEND_URL plus local dev origins."""
    configured = [
        origin.strip().rstrip("/")
        for origin in frontend_url.split(",")
        if origin.strip()
    ]
    return list(
        dict.fromkeys(
            [
                *configured,
                "http://localhost:3000",
                "http://127.0.0.1:3000",
            ]
        )
    )


# Frontend origins allowed to communicate with this backend
origins = parse_allowed_origins(settings.frontend_url)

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