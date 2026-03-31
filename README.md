# Multimodal AI Fake Detector

A lightweight local project for checking whether text or images may be AI-generated.

## What This Project Includes

- A React frontend for submitting text and image inputs
- A FastAPI backend that serves detector APIs
- A text detector that blends heuristics with a lightweight ML model
- An image detector based on explainable visual signal scoring

## Project Structure

```text
fake_detection_system/
├── ai_text_detector/
│   ├── detector.py
│   ├── image_detector.py
│   ├── app.py
│   └── ml_model.joblib
├── backend/
│   ├── main.py
│   └── requirements.txt
├── frontend/
│   ├── src/
│   ├── package.json
│   └── vite.config.js
└── README.md
```

## Main Components

### Text Detector

The text detector lives in [`ai_text_detector/detector.py`](./ai_text_detector/detector.py).

It uses:
- heuristic signals such as lexical diversity, repeated phrases, and sentence burstiness
- a lightweight TF-IDF + logistic regression model
- a blended final score with human-readable explanations

### Image Detector

The image detector lives in [`ai_text_detector/image_detector.py`](./ai_text_detector/image_detector.py).

It uses visual heuristics such as:
- edge density
- blockiness
- saturation variation
- symmetry
- entropy
- palette coherence

### Backend API

The active FastAPI backend is in [`backend/main.py`](./backend/main.py).

Available routes:
- `POST /api/analyze`
- `POST /api/analyze-image`

### Frontend

The React frontend is in [`frontend/`](./frontend/).

It provides:
- text analysis UI
- image upload UI
- verdict display
- confidence and signal breakdown
- local analysis history

## How To Run Locally

### Backend

From the project root:

```bash
ai_text_detector/.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Then open:

```text
http://127.0.0.1:8000/docs
```

### Frontend

From the `frontend` folder:

```bash
npm run dev -- --host 127.0.0.1 --port 5173
```

Then open:

```text
http://127.0.0.1:5173/
```

## Notes

- The frontend proxies `/api` requests to the FastAPI backend.
- The image detector is included in this repository and is already connected to the backend.
- This project is intended as a lightweight warning tool, not a definitive authorship or authenticity judge.
