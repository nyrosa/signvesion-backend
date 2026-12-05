from fastapi import APIRouter

router = APIRouter()


@router.get("/health")
async def health_check():
    return {
        "success": True,
        "status": "healthy",
        "service": "SignVision AI Backend",
        "version": "1.0.0",
    }