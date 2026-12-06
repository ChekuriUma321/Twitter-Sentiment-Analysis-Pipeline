import time
from pathlib import Path

import joblib
import numpy as np


class SentimentPredictor:
    """
    Loads the saved scikit-learn Pipeline once and serves 3-class outputs
    (Positive, Negative, or Neutral via confidence thresholding).
    """

    def __init__(
        self,
        model_path: str | Path = "artifacts/sentiment_pipeline.joblib",
        confidence_threshold: float = 0.58,
    ) -> None:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Model file not found at '{path}'. Run 'python -m src.train' first."
            )

        self.pipeline = joblib.load(path)
        self.cleaner = self.pipeline.named_steps["cleaner"]
        self.classes = self.pipeline.classes_.tolist()  # ['Negative', 'Positive']
        self.confidence_threshold = confidence_threshold

    def predict_one(self, text: str) -> dict:
        t0 = time.perf_counter()

        # Edge-case guard: tweets containing only URLs/symbols clean to ""
        cleaned = self.cleaner.transform([text])[0]
        if not cleaned:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return {
                "sentiment": "Neutral",
                "status": "needs_review",
                "confidence": 0.5,
                "probabilities": {cls: 0.5 for cls in self.classes},
                "latency_ms": latency_ms,
            }

        probs = self.pipeline.predict_proba([text])[0]
        best_idx = int(np.argmax(probs))
        confidence = float(probs[best_idx])
        raw_label = self.classes[best_idx]

        # Confidence Gate: borderline tweets (< 65%) route to Neutral (needs_review)
        if confidence < self.confidence_threshold:
            sentiment = "Neutral"
            status = "needs_review"
        else:
            sentiment = raw_label
            status = "confident"

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return {
            "sentiment": sentiment,
            "status": status,
            "confidence": round(confidence, 4),
            "probabilities": {
                cls: round(float(p), 4) for cls, p in zip(self.classes, probs)
            },
            "latency_ms": latency_ms,
        }

    def predict_batch(self, texts: list[str]) -> list[dict]:
        return [self.predict_one(text) for text in texts]


# Quick self-test when run directly via `python -m src.predict`
if __name__ == "__main__":
    predictor = SentimentPredictor()
    samples = [
        "I really love this update, everything works smoothly!",
        "Worst crash ever, this app is not working at all.",
        "The update was released at 4pm today.",
        "I don't care about this.",
    ]
    print("--- Testing SentimentPredictor (65% Confidence Gate) ---")
    for tweet in samples:
        result = predictor.predict_one(tweet)
        print(f"\nTweet : {tweet}")
        print(f"Result: {result}")