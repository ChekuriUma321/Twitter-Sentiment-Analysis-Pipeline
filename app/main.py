from pathlib import Path
from fastapi.responses import FileResponse

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from src.predict import SentimentPredictor



MODEL_STORE: dict[str, SentimentPredictor] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the ML pipeline into memory ONCE when the server starts."""
    MODEL_STORE["predictor"] = SentimentPredictor(
        model_path="artifacts/sentiment_pipeline.joblib",
        confidence_threshold=0.58,
    )
    yield
    MODEL_STORE.clear()


app = FastAPI(
    title="Twitter Sentiment Analysis API",
    description=(
        "Leakage-free NLP sentiment classifier serving Positive, Negative, "
        "and confidence-gated Neutral (needs_review) predictions."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


class TweetRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        examples=["I really love this update, works great!"],
    )

    @field_validator("text")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Tweet text cannot be blank or whitespace only.")
        return value


class BatchTweetRequest(BaseModel):
    texts: list[str] = Field(
        ...,
        min_length=1,
        max_length=50,
        examples=[["Best feature ever!", "Terrible bug, not working", "Released today."]],
    )

    @field_validator("texts")
    @classmethod
    def validate_items(cls, items: list[str]) -> list[str]:
        if any(not t or not t.strip() for t in items):
            raise ValueError("All tweets in the batch must be non-empty.")
        return items
    
@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).resolve().parent / "index.html")


@app.get("/health")
def health():
    predictor = MODEL_STORE.get("predictor")
    return {
        "status": "ok" if predictor else "model_not_loaded",
        "confidence_threshold": predictor.confidence_threshold if predictor else None,
        "output_labels": ["Positive", "Negative", "Neutral"],
    }


@app.post("/predict")
def predict(request: TweetRequest):
    predictor = MODEL_STORE.get("predictor")
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    return predictor.predict_one(request.text)


@app.post("/predict-batch")
def predict_batch(request: BatchTweetRequest):
    predictor = MODEL_STORE.get("predictor")
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    return {"predictions": predictor.predict_batch(request.texts)}