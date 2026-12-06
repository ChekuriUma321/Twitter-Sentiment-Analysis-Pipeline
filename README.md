# Twitter Sentiment Analysis — End-to-End ML Pipeline & FastAPI Service

A production-structured NLP sentiment classification system built with **Python, Scikit-learn, FastAPI, Pydantic, and Pytest**. It serves **Positive**, **Negative**, and confidence-gated **Neutral (`needs_review`)** predictions through a REST API and interactive web interface with ~1.1 ms single-tweet CPU latency.

## Architecture
```text
Raw Tweet -> TextCleaner (negation-safe) -> TF-IDF (1-2 grams) -> Logistic Regression (2.26 MB)
                                                                           |
                                                           Confidence >= 58%?
                                                          /                  \
                                               Yes: Positive / Negative     No: Neutral (needs_review)
```

## Key Engineering Highlights
- **Data Leakage Audit & Fix:** Audited the raw Kaggle dataset, discovered **1,000 / 1,000** validation tweet IDs overlapping with training (**5,949** leaked rows), purged all overlap, and enforced `StratifiedGroupKFold` grouped by tweet `id` so near-duplicate tweet variants never leak across folds.
- **Negation-Safe Preprocessing:** Expanded contractions (`"don't"` -> `"do not"`) and preserved 1-character tokens (`"i"`) plus negation words so bigrams like `"i like"` and `"do not like"` keep their true polarity.
- **Zero Training–Serving Skew:** Embedded `TextCleaner` inside the saved scikit-learn `Pipeline` (`.joblib`) so training and live API inference execute identical preprocessing.
- **Confidence-Based Routing:** Predictions below **58% confidence** (or URL-only inputs) automatically route to **`Neutral` (`needs_review`)** instead of forcing unreliable guesses—raising confident-slice accuracy from **85.27%** to **88.52%** across **88.21%** of holdout tweets.
- **Interactive UI, REST API & Tests:** FastAPI server with `lifespan` model loading, web UI (`/`), Swagger docs (`/docs`), batch inference (`/predict-batch`), Pydantic input validation, and **8 passing `pytest` tests**.

## Web Interface Preview
| Confident Prediction | Confidence-Gated Routing (< 58%) |
| :---: | :---: |
| ![Confident UI](screenshots/ui_confident.png) | ![Neutral Gate UI](screenshots/ui_neutral_gate.png) |

## Visual Evaluation Dashboard
![Evaluation Dashboard](artifacts/evaluation_dashboard.png)

## Model Benchmark (5-Fold Group-Safe CV — 37,983 Tweets / 6,681 Unique IDs)
| Model | CV Accuracy | CV Weighted F1 | CV Macro F1 | Avg Latency (ms/tweet) |
| :--- | :---: | :---: | :---: | :---: |
| MultinomialNB | 79.16% | 0.7911 | 0.7901 | 0.577 ms |
| LinearSVC | 79.43% | 0.7942 | 0.7936 | 0.393 ms |
| **LogisticRegression (Selected)** | **80.24%** | **0.8023** | **0.8017** | **0.372 ms** |

## Honest Holdout Results (`twitter_validation.csv` — 543 Unseen Tweets, 0% ID Overlap)
| Metric | Score |
| :--- | :---: |
| Holdout Accuracy | **85.27%** |
| Weighted Precision | **0.8535** |
| Weighted Recall | **0.8527** |
| Weighted F1-Score | **0.8525** |
| Macro F1-Score | **0.8524** |
| ROC-AUC | **0.9205** |
| Confident-Slice Accuracy (>= 58% threshold, 88.21% coverage) | **88.52%** |
| Model Size / Single-Tweet API Latency | **2.26 MB / 1.1 ms** |

## Project Structure
```text
├── app/
│   ├── main.py                  # FastAPI endpoints & lifespan model loading
│   └── index.html               # Interactive web UI
├── src/
│   ├── preprocessing.py         # Negation-safe TextCleaner sklearn transformer
│   ├── data.py                  # Leakage-free dataset loader & ID overlap audit
│   ├── train.py                 # 3-model CV benchmark, GridSearchCV, error analysis
│   ├── visualize.py             # Generates 4-panel evaluation dashboard & confusion matrix
│   └── predict.py               # Inference wrapper with 58% confidence routing
├── tests/
│   └── test_pipeline.py         # 8 unit & FastAPI integration tests (pytest)
├── artifacts/
│   ├── evaluation_dashboard.png # 4-panel metrics visual (CM, ROC, Benchmark, Gate)
│   ├── confusion_matrix.png     # Standalone holdout confusion matrix
│   ├── metrics.json             # Complete JSON benchmark & holdout report
│   └── misclassified_samples.csv
├── screenshots/
│   ├── ui_confident.png         # Confident sentiment UI capture
│   └── ui_neutral_gate.png      # Neutral (needs_review) routing UI capture
├── pytest.ini
└── requirements.txt
```

## Quickstart (Run Locally)
```bash
# 1. Create & activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Windows PowerShell

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place twitter_training.csv & twitter_validation.csv inside data/, then train & visualize
python -m src.train
python -m src.visualize

# 4. Run automated test suite (8 tests)
pytest -v

# 5. Launch web UI & API (open [http://127.0.0.1:8000](http://127.0.0.1:8000))
uvicorn app.main:app --reload
```

## Known Limitations & Next Steps
- **Domain Shift:** Trained primarily on gaming-domain tweets, so unfamiliar non-gaming idioms can produce lower confidence and route safely to `needs_review`.
- **Next Upgrade:** Benchmark a lightweight pretrained transformer (e.g., DistilRoBERTa) for sarcasm handling and containerize with Docker for cloud deployment.