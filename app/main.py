import io
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from app.inference import (
    crop_224,
    decide,
    image_to_array,
    load_model,
    make_overlay,
    prepare_image,
    run_model,
    to_data_uri,
)

MAX_BYTES = 5 * 1024 * 1024         # 5 MB upload limit
MAX_PIXELS = 25_000_000             # reject absurdly large images
ALLOWED = {"JPEG", "PNG", "WEBP"}

NOTE = ("Experimental detector. Fairly reliable for images from Stable Diffusion 2.1 "
        "and XL; often wrong for Midjourney, DALL-E 3 and SD 3. "
        "Treat the result as a hint, not proof.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # runs once when the server starts
    app.state.session, app.state.settings = load_model()
    yield


app = FastAPI(title="AI Image Checker", lifespan=lifespan)

STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")


def open_checked_image(data):
    try:
        image = Image.open(io.BytesIO(data))
        if image.format not in ALLOWED:
            raise HTTPException(status_code=415, detail="Please upload a JPEG, PNG or WebP image.")
        if image.width * image.height > MAX_PIXELS:
            raise HTTPException(status_code=413, detail="Image dimensions are too large.")
        image.load()                 # fully read it now, so broken files fail here
        return image
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail="This file is not a readable image.")


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model": request.app.state.settings["model"]}


@app.post("/predict")
def predict(request: Request, file: UploadFile):
    data = file.file.read(MAX_BYTES + 1)         # read one byte more than the limit
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="File too large (maximum 5 MB).")

    image = open_checked_image(data)
    prepared = prepare_image(image)

    state = request.app.state
    fake_prob, heat = run_model(state.session, image_to_array(prepared))

    low = state.settings["low"]
    high = state.settings["high"]
    overlay = make_overlay(crop_224(prepared), heat)

    return {
        "verdict": decide(fake_prob, low, high),
        "fake_probability": round(fake_prob, 3),
        "low": low,
        "high": high,
        "heatmap": to_data_uri(overlay),
        "note": NOTE,
    }