from pydantic import BaseModel
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from ai_text_detector.detector import analyze_text
from ai_text_detector.image_detector import analyze_image_bytes


app = FastAPI(title="Multimodal AI Fake Detection System")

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
async def root() -> dict:
    return {"status": "ok", "service": "multimodal-ai-fake-detection"}


@app.post("/api/analyze")
async def analyze(payload: TextPayload) -> dict:
    return analyze_text(payload.text)


@app.post("/api/analyze-image")
async def analyze_image(file: UploadFile = File(...)) -> dict:
    image_bytes = await file.read()
    return analyze_image_bytes(image_bytes, file.filename)
