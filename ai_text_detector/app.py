from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from detector import analyze_text
from image_detector import analyze_image_bytes


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Lightweight AI Text Detector")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TextPayload(BaseModel):
    text: str


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/analyze")
async def analyze(payload: TextPayload) -> dict:
    return analyze_text(payload.text)


@app.post("/api/analyze-image")
async def analyze_image(file: UploadFile = File(...)) -> dict:
    image_bytes = await file.read()
    return analyze_image_bytes(image_bytes, file.filename)


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
