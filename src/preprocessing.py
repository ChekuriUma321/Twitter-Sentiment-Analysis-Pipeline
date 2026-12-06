import re
from sklearn.base import BaseEstimator, TransformerMixin

# 1. Rules to expand contractions so "don't" becomes "do not"
# Order matters: check special words ("can't", "won't") BEFORE generic "n't"
CONTRACTION_PATTERNS = [
    (re.compile(r"\bcan't\b", re.IGNORECASE), "cannot"),
    (re.compile(r"\bwon't\b", re.IGNORECASE), "will not"),
    (re.compile(r"\bain't\b", re.IGNORECASE), "is not"),
    (re.compile(r"n't\b", re.IGNORECASE), " not"),
    (re.compile(r"'re\b", re.IGNORECASE), " are"),
    (re.compile(r"'ve\b", re.IGNORECASE), " have"),
    (re.compile(r"'ll\b", re.IGNORECASE), " will"),
    (re.compile(r"'m\b", re.IGNORECASE), " am"),
    (re.compile(r"'d\b", re.IGNORECASE), " would"),
    (re.compile(r"'s\b", re.IGNORECASE), " is"),
]

# 2. Pre-compiled search patterns (makes cleaning 74,000 tweets super fast)
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#([a-z0-9_]+)", re.IGNORECASE)
REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")  # Turns "gooood" -> "good", "soooo" -> "soo"
NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
MULTI_SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Clean raw tweet text while preserving negation and sentiment phrases."""
    # Safety check: if a tweet is missing (None or NaN), return an empty string
    if not isinstance(text, str):
        return ""

    # Lowercase so "LOVE" and "love" are treated as the same word
    text = text.lower()

    # Convert curly phone apostrophes (’) to normal straight apostrophes (')
    text = text.replace("’", "'").replace("`", "'")

    # Remove website links and @usernames FIRST so we don't edit inside them
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)

    # Keep the actual word inside a hashtag (e.g., "#awesome" -> "awesome")
    text = HASHTAG_RE.sub(r"\1", text)

    # Expand contractions (e.g., "don't" -> "do not")
    for pattern, replacement in CONTRACTION_PATTERNS:
        text = pattern.sub(replacement, text)

    # Shorten exaggerated repeated letters (e.g., "baaaad" -> "baad")
    text = REPEAT_CHAR_RE.sub(r"\1\1", text)

    # Remove leftover punctuation/symbols and collapse extra spaces
    text = NON_ALNUM_RE.sub(" ", text)
    text = MULTI_SPACE_RE.sub(" ", text).strip()

    return text


class TextCleaner(BaseEstimator, TransformerMixin):
    """
    Scikit-learn compatible transformer that embeds text cleaning
    directly inside our ML Pipeline.
    """

    def fit(self, X, y=None):
        # Cleaning rules don't need to "learn" anything from training data
        return self

    def transform(self, X):
        return [clean_text(text) for text in X]


# Quick self-test that runs ONLY when we run this file directly
if __name__ == "__main__":
    sample_tweets = [
        "I don't care about this update!",
        "I can’t wait!! Check https://example.com @PlayStation #SooooGood",
        "Worst crash ever, game is NOT working at all...",
        None,
    ]
    print("--- Testing TextCleaner ---")
    for raw in sample_tweets:
        print(f"RAW  : {raw}")
        print(f"CLEAN: {clean_text(raw)}\n")