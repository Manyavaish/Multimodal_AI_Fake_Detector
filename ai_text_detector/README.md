# Lightweight AI Text Detector

This project is a lightweight AI-generated text detector built for low-spec laptops.

It does not use heavy transformer models. Instead, it combines:

- a heuristic stylometry engine
- a lightweight `TF-IDF + Logistic Regression` model
- a lightweight heuristic image analyzer

The heuristic layer analyzes signals such as:

- sentence burstiness
- vocabulary diversity
- repeated phrase patterns
- connector-word frequency
- punctuation consistency

Because it uses heuristics, it is fast and simple to run, but it should be treated as an assistant tool, not proof.

## Project structure

- `app.py` - FastAPI server and API routes
- `detector.py` - lightweight text-analysis engine
- `image_detector.py` - lightweight image-analysis engine
- `train_model.py` - trains the lightweight ML classifier
- `ml_dataset.json` - starter dataset for the classifier
- `static/index.html` - browser UI

## Run it

```bash
cd ai_text_detector
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train_model.py
uvicorn app:app --reload
```

Then open `http://127.0.0.1:8000`.

Or use:

```bash
cd ai_text_detector
./run.sh
```

## API

`POST /api/analyze`

Request body:

```json
{
  "text": "Paste at least 30 words here..."
}
```

`POST /api/analyze-image`

Send a multipart form upload with a `file` field.

## Notes

- Short text is much harder to classify, so the app asks for at least 30 words.
- This approach is intentionally lightweight for weaker machines.
- The bundled ML dataset is intentionally small so the project stays easy to inspect and retrain.
- You can improve accuracy by expanding `ml_dataset.json` with more real human and AI examples.
- The image detector currently uses lightweight visual heuristics rather than a trained vision model.
