from io import BytesIO

from fastapi import APIRouter, File, HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

from app.schemas.recognition import PredictionResponse
from app.services.recognition import ModelUnavailableError, predict_image

router = APIRouter()

MAX_FILE_SIZE = 5 * 1024 * 1024
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
ASL_LETTERS = [letter for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if letter not in {"J", "Z"}]


async def read_image(file: UploadFile) -> Image.Image:
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=400, detail="Upload a JPG, PNG, or WebP image.")

    image_bytes = await file.read(MAX_FILE_SIZE + 1)
    if len(image_bytes) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="Image size must not exceed 5 MB.")
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        image = Image.open(BytesIO(image_bytes))
        image.verify()
        image = Image.open(BytesIO(image_bytes))
        image = ImageOps.exif_transpose(image)
        image.load()
        return image
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.")


@router.get("/classes")
async def list_classes():
    """Return the 24 ASL alphabet labels used by the Sign MNIST dataset."""
    return {"classes": [{"id": index, "label": letter} for index, letter in enumerate(ASL_LETTERS)]}


@router.post("/upload")
async def upload_image(file: UploadFile = File(...)):
    image = await read_image(file)
    return {
        "success": True,
        "message": "Image uploaded and validated successfully.",
        "filename": file.filename,
        "content_type": file.content_type,
        "width": image.width,
        "height": image.height,
    }


@router.post("/predict", response_model=PredictionResponse)
async def recognize_sign(file: UploadFile = File(...)):
    image = await read_image(file)
    try:
        result = predict_image(image)
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return result
