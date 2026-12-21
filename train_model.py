"""
Training & Evaluation Pipeline for AI Fake News & Deepfake-Text Detector.

Prepares a clean, balanced, leakage-reduced dataset (dataset.csv with columns
`text,label`, where 0 = REAL and 1 = FAKE), trains and compares three ML models
using TF-IDF (unigrams + bigrams), runs 5-fold cross-validation on the best
model, saves artifacts to `models/`, and exports evaluation charts to `assets/charts/`.
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False

try:
    import nltk
    from nltk.corpus import stopwords as nltk_stopwords
    from nltk.stem import WordNetLemmatizer
    HAS_NLTK = True
except ImportError:
    HAS_NLTK = False

warnings.filterwarnings("ignore", category=FutureWarning)

# Relative project paths (compatible with Windows / macOS / Linux)
BASE_DIR = Path(__file__).resolve().parent
RAW_DATASET_PATH = BASE_DIR / "raw_dataset.csv"
DATASET_PATH = BASE_DIR / "dataset.csv"
MODELS_DIR = BASE_DIR / "models"
CHARTS_DIR = BASE_DIR / "assets" / "charts"
MODEL_PATH = MODELS_DIR / "model.pkl"
VECTORIZER_PATH = MODELS_DIR / "vectorizer.pkl"
METRICS_PATH = MODELS_DIR / "metrics.json"

RANDOM_STATE = 42
MAX_DATASET_MB = 24.0

# Built-in English stopword fallback so the app works 100% offline even without NLTK data
FALLBACK_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "could", "did", "do", "does",
    "doing", "down", "during", "each", "few", "for", "from", "further", "had",
    "has", "have", "having", "he", "her", "here", "hers", "herself", "him",
    "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself",
    "just", "me", "more", "most", "my", "myself", "no", "nor", "not", "now", "of",
    "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out",
    "over", "own", "same", "she", "should", "so", "some", "such", "than", "that",
    "the", "their", "theirs", "them", "themselves", "then", "there", "these",
    "they", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "we", "were", "what", "when", "where", "which", "while", "who",
    "whom", "why", "will", "with", "you", "your", "yours", "yourself", "yourselves",
    "also", "would", "said", "one", "two", "like", "even", "may", "many", "much",
    "get", "got", "going", "well", "still", "back", "us", "s", "t", "re", "ve", "m",
    "d", "ll",
}

# Publisher / wire-service leakage patterns stripped before training & saving
LEAKAGE_PATTERNS = [
    r"\b[A-Z][A-Za-z\s\.,]{1,30}\(\s*reuters\s*\)\s*[-–—]*",
    r"\(\s*reuters\s*\)\s*[-–—]*",
    r"\breuters\b",
    r"\bassociated press\b",
    r"\(\s*ap\s*\)\s*[-–—]*",
    r"\bfeatured image via\b[^.\n]*",
    r"\bphoto by\b[^.\n]*",
    r"\bgetty images?\b",
    r"\b21st century wire\b",
    r"\bread more:?\s*$",
    r"\bshare this article\b",
    r"\bfollow us on\b[^.\n]*",
    r"\bsubscribe to our newsletter\b",
    r"\bcopyright\s+\d{4}\b[^.\n]*",
    r"\ball rights reserved\b",
]

# Suspected leakage tokens monitored during evaluation
AUDIT_TOKENS = [
    "reuters", "getty", "featured image", "read more", "21st century",
    "associated press", "shutterstock", "wire says", "breitbart", "infowars",
    "politico", "cnn", "fox news", "huffpost", "nytimes",
]


def _get_stopwords() -> set:
    """Return English stopwords from NLTK if downloaded locally, else a built-in set."""
    if HAS_NLTK:
        try:
            sw = set(nltk_stopwords.words("english"))
            return sw | {"said", "also", "would", "one", "two", "us", "s", "t"}
        except LookupError:
            pass
    return FALLBACK_STOPWORDS


STOPWORDS = _get_stopwords()
_LEMMATIZER = WordNetLemmatizer() if HAS_NLTK else None


def strip_leakage(text: str) -> str:
    """Remove known publisher tags, datelines, and boilerplate signatures from article text."""
    if not isinstance(text, str):
        return ""
    cleaned = text
    for pattern in LEAKAGE_PATTERNS:
        cleaned = re.sub(pattern, " ", cleaned, flags=re.IGNORECASE)
    # Remove leading ALL-CAPS wire datelines like "WASHINGTON — "
    cleaned = re.sub(r"^\s*[A-Z]{3,}(?:\s+[A-Z]{2,})?\s*[-–—]+\s*", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def clean_text(text: str, lemmatize: bool = False) -> str:
    """
    Preprocess news text for TF-IDF vectorization.

    Steps: lowercase, strip URLs/HTML/publisher leakage, keep alphabetic tokens,
    remove stopwords, and optionally apply WordNet lemmatization when data exists.
    """
    if not isinstance(text, str):
        return ""
    text = strip_leakage(text)
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [tok for tok in text.split() if len(tok) > 2 and tok not in STOPWORDS]

    if lemmatize and _LEMMATIZER is not None:
        try:
            tokens = [_LEMMATIZER.lemmatize(tok) for tok in tokens]
        except LookupError:
            pass

    return " ".join(tokens)


def prepare_dataset(
    raw_path: Path = RAW_DATASET_PATH,
    out_path: Path = DATASET_PATH,
    max_size_mb: float = MAX_DATASET_MB,
) -> pd.DataFrame:
    """
    Normalize a raw public news CSV into a clean `dataset.csv` with columns `text,label`.

    Supports `fake_or_real_news.csv` (`title`, `text`, `label` = REAL/FAKE) as well as
    pre-formatted `text,label` (0/1) files. Removes nulls, duplicates, short entries,
    and publisher-name leakage, and keeps the output strictly under 25 MB for GitHub.
    """
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {raw_path}. Place raw_dataset.csv or dataset.csv in {BASE_DIR}."
        )

    df = pd.read_csv(raw_path, low_memory=False)
    raw_rows = len(df)
    cols = {c.lower().strip(): c for c in df.columns}

    if "text" not in cols or "label" not in cols:
        raise ValueError(f"Expected 'text' and 'label' columns, got: {list(df.columns)}")

    text_series = df[cols["text"]].fillna("").astype(str)
    if "title" in cols:
        title_series = df[cols["title"]].fillna("").astype(str)
        combined = (title_series.str.strip() + ". " + text_series.str.strip()).str.strip(". ")
    else:
        combined = text_series

    raw_label = df[cols["label"]]
    if raw_label.dtype == object or str(raw_label.dtype).startswith("str"):
        label_map = {"real": 0, "true": 0, "0": 0, "fake": 1, "false": 1, "1": 1}
        mapped = raw_label.astype(str).str.strip().str.lower().map(label_map)
    else:
        mapped = pd.to_numeric(raw_label, errors="coerce")

    clean_df = pd.DataFrame({"text": combined.apply(strip_leakage), "label": mapped})
    clean_df = clean_df.dropna(subset=["label"])
    clean_df["label"] = clean_df["label"].astype(int)
    clean_df = clean_df[clean_df["label"].isin([0, 1])]
    clean_df["text"] = clean_df["text"].str.replace(r"\s+", " ", regex=True).str.strip()

    # Remove empty, ultra-short, and duplicate articles
    clean_df = clean_df[clean_df["text"].str.len() >= 80]
    clean_df = clean_df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    # Cap extremely long individual articles to keep dataset compact and balanced
    clean_df["text"] = clean_df["text"].str.slice(0, 4500)

    # Sample down proportionally (preserving class balance) if CSV exceeds max_size_mb
    clean_df = clean_df.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)
    clean_df.to_csv(out_path, index=False, encoding="utf-8")

    size_mb = out_path.stat().st_size / (1024 * 1024)
    if size_mb > max_size_mb:
        ratio = (max_size_mb * 0.90) / size_mb
        n_per_class = int(min(clean_df["label"].value_counts().min(), len(clean_df) * ratio / 2))
        real_df = clean_df[clean_df["label"] == 0].sample(n=n_per_class, random_state=RANDOM_STATE)
        fake_df = clean_df[clean_df["label"] == 1].sample(n=n_per_class, random_state=RANDOM_STATE)
        clean_df = pd.concat([real_df, fake_df], ignore_index=True)
        clean_df = clean_df.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)
        clean_df.to_csv(out_path, index=False, encoding="utf-8")
        size_mb = out_path.stat().st_size / (1024 * 1024)

    print(
        f"[prepare_dataset] Raw rows: {raw_rows} -> Clean rows: {len(clean_df)} "
        f"| Size: {size_mb:.2f} MB | Saved to {out_path.name}"
    )
    return clean_df


def load_data(dataset_path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load the cleaned `dataset.csv` and validate columns and label encoding."""
    if not dataset_path.exists():
        if RAW_DATASET_PATH.exists():
            prepare_dataset(RAW_DATASET_PATH, dataset_path)
        else:
            raise FileNotFoundError(
                f"Dataset not found at {dataset_path}. Run with raw_dataset.csv or supply dataset.csv."
            )

    df = pd.read_csv(dataset_path)
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)
    df = df[df["label"].isin([0, 1])].drop_duplicates(subset=["text"]).reset_index(drop=True)
    return df


def audit_leakage(df: pd.DataFrame) -> Dict[str, Dict[str, int]]:
    """Count remaining publisher/wire-service tokens across REAL and FAKE articles."""
    real_texts = df.loc[df["label"] == 0, "text"].str.lower()
    fake_texts = df.loc[df["label"] == 1, "text"].str.lower()
    report: Dict[str, Dict[str, int]] = {}
    for token in AUDIT_TOKENS:
        pattern = r"\b" + re.escape(token) + r"\b"
        r_count = int(real_texts.str.contains(pattern, regex=True).sum())
        f_count = int(fake_texts.str.contains(pattern, regex=True).sum())
        if r_count > 0 or f_count > 0:
            report[token] = {"real": r_count, "fake": f_count}
    return report


def extract_top_indicators(
    model,
    vectorizer: TfidfVectorizer,
    X_train_vec,
    y_train: np.ndarray,
    top_n: int = 20,
) -> Dict[str, List[Dict[str, float]]]:
    """
    Extract top n-grams that push predictions toward FAKE (label 1) or REAL (label 0).
    """
    feature_names = np.array(vectorizer.get_feature_names_out())

    if hasattr(model, "coef_"):
        scores = model.coef_[0]
    elif hasattr(model, "feature_log_prob_"):
        scores = model.feature_log_prob_[1] - model.feature_log_prob_[0]
    elif hasattr(model, "feature_importances_"):
        # Sign Random Forest importances by mean TF-IDF difference (FAKE - REAL)
        fake_mean = np.asarray(X_train_vec[y_train == 1].mean(axis=0)).ravel()
        real_mean = np.asarray(X_train_vec[y_train == 0].mean(axis=0)).ravel()
        direction = np.where(fake_mean >= real_mean, 1.0, -1.0)
        scores = model.feature_importances_ * direction
    else:
        return {"fake": [], "real": []}

    fake_idx = np.argsort(scores)[-top_n:][::-1]
    real_idx = np.argsort(scores)[:top_n]

    top_fake = [
        {"term": str(feature_names[i]), "weight": round(float(scores[i]), 4)}
        for i in fake_idx
    ]
    top_real = [
        {"term": str(feature_names[i]), "weight": round(float(scores[i]), 4)}
        for i in real_idx
    ]
    return {"fake": top_fake, "real": top_real}


def _style_dark_axes(fig, ax):
    """Apply consistent futuristic dark theme styling to Matplotlib figures."""
    fig.patch.set_facecolor("#070d24")
    ax.set_facecolor("#0b1433")
    ax.tick_params(colors="#cbd5e1", labelsize=9.5)
    for spine in ax.spines.values():
        spine.set_color("#253661")
    ax.title.set_color("#eef2ff")
    ax.xaxis.label.set_color("#cbd5e1")
    ax.yaxis.label.set_color("#cbd5e1")


def generate_charts(df: pd.DataFrame, metrics_data: Dict) -> None:
    """Save static high-resolution charts to `assets/charts/` for the PDF report and docs."""
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    models_info = metrics_data["models"]
    best_name = metrics_data["best_model"]

    # 1. Model Comparison Bar Chart
    names = list(models_info.keys())
    metric_keys = ["accuracy", "precision", "recall", "f1"]
    colors = ["#00f0ff", "#8b5cf6", "#ec4899", "#10b981"]

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=180)
    _style_dark_axes(fig, ax)
    x = np.arange(len(names))
    width = 0.19
    for idx, key in enumerate(metric_keys):
        vals = [models_info[n][key] * 100 for n in names]
        bars = ax.bar(x + (idx - 1.5) * width, vals, width, label=key.capitalize(), color=colors[idx])
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.1f}",
                    ha="center", va="bottom", color="#e2e8f0", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names, color="#eef2ff", fontsize=10, fontweight="bold")
    ax.set_ylim(max(50, min(models_info[n]["f1"] * 100 for n in names) - 8), 102)
    ax.set_ylabel("Score (%)")
    ax.set_title("Model Performance Comparison (Test Set, 80/20 Stratified Split)", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="y", color="#1e2d56", linestyle="--", alpha=0.6)
    ax.legend(facecolor="#0b1433", edgecolor="#253661", labelcolor="#eef2ff", loc="lower right", ncol=4)
    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "model_comparison.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    # 2. Confusion Matrix for Best Model
    cm = np.array(models_info[best_name]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=180)
    _style_dark_axes(fig, ax)
    if HAS_SEABORN:
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="cool", cbar=True,
            xticklabels=["REAL (0)", "FAKE (1)"],
            yticklabels=["REAL (0)", "FAKE (1)"],
            annot_kws={"size": 13, "weight": "bold", "color": "#050816"},
            linewidths=1.2, linecolor="#070d24", ax=ax,
        )
    else:
        im = ax.imshow(cm, cmap="cool")
        fig.colorbar(im, ax=ax)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="#050816", fontsize=13, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["REAL (0)", "FAKE (1)"])
        ax.set_yticklabels(["REAL (0)", "FAKE (1)"])
    ax.set_xlabel("Predicted Label", fontsize=10, fontweight="bold")
    ax.set_ylabel("Actual Label", fontsize=10, fontweight="bold")
    ax.set_title(f"Confusion Matrix — {best_name}", fontsize=11.5, fontweight="bold", pad=12)
    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "confusion_matrix.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    # 3. ROC Curves
    fig, ax = plt.subplots(figsize=(6.8, 4.8), dpi=180)
    _style_dark_axes(fig, ax)
    curve_colors = ["#00f0ff", "#ec4899", "#10b981"]
    for idx, (name, info) in enumerate(models_info.items()):
        roc = info["roc_curve"]
        ax.plot(roc["fpr"], roc["tpr"], lw=2.3, color=curve_colors[idx % len(curve_colors)],
                label=f"{name} (AUC = {info['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748b", lw=1.2, label="Random Chance (0.50)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Model Comparison", fontsize=12, fontweight="bold", pad=12)
    ax.grid(color="#1e2d56", linestyle="--", alpha=0.6)
    ax.legend(facecolor="#0b1433", edgecolor="#253661", labelcolor="#eef2ff", loc="lower right")
    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "roc_curves.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    # 4. Class Distribution
    counts = df["label"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5.8, 4.2), dpi=180)
    _style_dark_axes(fig, ax)
    bars = ax.bar(["REAL (0)", "FAKE (1)"], [counts.get(0, 0), counts.get(1, 0)],
                  color=["#10b981", "#ff3b6b"], width=0.52, edgecolor="#eef2ff", linewidth=0.6)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + max(counts) * 0.02, f"{int(h):,}",
                ha="center", va="bottom", color="#eef2ff", fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(counts) * 1.18)
    ax.set_ylabel("Number of Articles")
    ax.set_title("Dataset Class Distribution", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="y", color="#1e2d56", linestyle="--", alpha=0.55)
    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "class_distribution.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    # 5. Top FAKE vs REAL Indicator Words
    top_fake = metrics_data["top_indicators"]["fake"][:12][::-1]
    top_real = metrics_data["top_indicators"]["real"][:12][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), dpi=180)
    _style_dark_axes(fig, axes[0])
    _style_dark_axes(fig, axes[1])
    axes[0].barh([d["term"] for d in top_real], [abs(d["weight"]) for d in top_real], color="#10b981")
    axes[0].set_title("Top REAL Indicators", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Importance Magnitude")
    axes[1].barh([d["term"] for d in top_fake], [abs(d["weight"]) for d in top_fake], color="#ff3b6b")
    axes[1].set_title("Top FAKE Indicators", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Importance Magnitude")
    fig.suptitle(f"Top Predictive Terms ({best_name} + TF-IDF)", color="#eef2ff", fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(CHARTS_DIR / "top_indicators.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def train_and_evaluate(df: pd.DataFrame) -> Dict:
    """
    Preprocess text, split stratified 80/20, fit TF-IDF, evaluate 3 classifiers,
    run 5-fold cross-validation on the best model, and persist artifacts to `models/`.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("[train_and_evaluate] Cleaning text...")
    df = df.copy()
    df["clean_text"] = df["text"].apply(lambda t: clean_text(t, lemmatize=False))
    df = df[df["clean_text"].str.len() > 20].reset_index(drop=True)

    X = np.array(df["clean_text"].tolist(), dtype=object)
    y = df["label"].to_numpy(dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=20000,
        sublinear_tf=True,
        min_df=2,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    candidates = {
        "Logistic Regression": LogisticRegression(
            C=2.0, max_iter=1000, random_state=RANDOM_STATE
        ),
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.2),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=None, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }

    results: Dict[str, Dict] = {}
    fitted_models: Dict[str, object] = {}

    print("\n[train_and_evaluate] Model Evaluation (20% Stratified Test Set):")
    print("-" * 74)
    print(f"{'Model':<26} {'Acc':>8} {'Prec':>8} {'Recall':>8} {'F1':>8} {'AUC':>8}")
    print("-" * 74)

    for name, clf in candidates.items():
        clf.fit(X_train_vec, y_train)
        y_pred = clf.predict(X_test_vec)
        y_proba = clf.predict_proba(X_test_vec)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_proba)
        cm = confusion_matrix(y_test, y_pred).tolist()

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        # Downsample ROC curve points for compact JSON storage
        step = max(1, len(fpr) // 120)
        fpr_ds = [round(float(v), 4) for v in fpr[::step]] + [1.0]
        tpr_ds = [round(float(v), 4) for v in tpr[::step]] + [1.0]

        results[name] = {
            "accuracy": round(float(acc), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "roc_auc": round(float(auc), 4),
            "confusion_matrix": cm,
            "roc_curve": {"fpr": fpr_ds, "tpr": tpr_ds},
        }
        fitted_models[name] = clf
        print(f"{name:<26} {acc*100:>7.2f}% {prec*100:>7.2f}% {rec*100:>7.2f}% {f1*100:>7.2f}% {auc:>8.4f}")

    print("-" * 74)

    best_name = max(
        results.keys(),
        key=lambda n: (results[n]["f1"], results[n]["accuracy"]),
    )
    best_model = fitted_models[best_name]
    print(f"[train_and_evaluate] Best model selected: {best_name} (F1 = {results[best_name]['f1']*100:.2f}%)")

    # 5-fold Stratified Cross-Validation on full clean corpus using a leak-free Pipeline
    cv_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True, min_df=2)),
        ("clf", candidates[best_name].__class__(**candidates[best_name].get_params())),
    ])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_f1 = cross_val_score(cv_pipeline, X, y, cv=skf, scoring="f1", n_jobs=-1)
    cv_acc = cross_val_score(cv_pipeline, X, y, cv=skf, scoring="accuracy", n_jobs=-1)
    print(
        f"[5-Fold CV | {best_name}] "
        f"Accuracy: {cv_acc.mean()*100:.2f}% +/- {cv_acc.std()*100:.2f}% | "
        f"F1: {cv_f1.mean()*100:.2f}% +/- {cv_f1.std()*100:.2f}%"
    )

    # Save vectorizer & best model
    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    # Also save top indicators & leakage audit
    top_indicators = extract_top_indicators(best_model, vectorizer, X_train_vec, y_train, top_n=20)
    leakage_audit = audit_leakage(df)
    dataset_size_mb = DATASET_PATH.stat().st_size / (1024 * 1024) if DATASET_PATH.exists() else 0.0

    word_counts = df["text"].str.split().str.len()
    metrics_payload = {
        "best_model": best_name,
        "dataset": {
            "rows": int(len(df)),
            "real_count": int((df["label"] == 0).sum()),
            "fake_count": int((df["label"] == 1).sum()),
            "size_mb": round(float(dataset_size_mb), 2),
            "avg_words": round(float(word_counts.mean()), 1),
            "median_words": round(float(word_counts.median()), 1),
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "vocab_size": int(len(vectorizer.vocabulary_)),
        },
        "models": results,
        "cross_validation": {
            "model": best_name,
            "folds": 5,
            "accuracy_mean": round(float(cv_acc.mean()), 4),
            "accuracy_std": round(float(cv_acc.std()), 4),
            "accuracy_folds": [round(float(v), 4) for v in cv_acc],
            "f1_mean": round(float(cv_f1.mean()), 4),
            "f1_std": round(float(cv_f1.std()), 4),
            "f1_folds": [round(float(v), 4) for v in cv_f1],
        },
        "top_indicators": top_indicators,
        "leakage_audit": leakage_audit,
        "notes": {
            "label_encoding": {"0": "REAL", "1": "FAKE"},
            "random_state": RANDOM_STATE,
            "split": "80/20 stratified",
            "tfidf": "ngram_range=(1,2), max_features=20000, sublinear_tf=True, min_df=2",
        },
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    generate_charts(df, metrics_payload)
    print(f"[train_and_evaluate] Saved artifacts to {MODELS_DIR} and charts to {CHARTS_DIR}")
    return metrics_payload


def main() -> None:
    """Entry point: prepare dataset if needed, audit leakage, train models, save artifacts."""
    if RAW_DATASET_PATH.exists() and not DATASET_PATH.exists():
        prepare_dataset(RAW_DATASET_PATH, DATASET_PATH)

    df = load_data(DATASET_PATH)
    print(f"\n[Dataset] Shape: {df.shape}")
    print(f"[Dataset] Class balance -> REAL (0): {(df['label'] == 0).sum():,} | FAKE (1): {(df['label'] == 1).sum():,}")

    audit = audit_leakage(df)
    if audit:
        print(f"[Leakage Audit] Residual mentions after stripping wire tags: {audit}")
    else:
        print("[Leakage Audit] No common wire/publisher leakage tokens detected.")

    metrics = train_and_evaluate(df)
    best_acc = metrics["models"][metrics["best_model"]]["accuracy"]
    if best_acc >= 0.99:
        print("[WARNING] Accuracy >= 99%! Inspect leakage_audit in models/metrics.json carefully.")
    else:
        print(f"[OK] Realistic generalization achieved (Best Test Accuracy = {best_acc*100:.2f}%).")


if __name__ == "__main__":
    main()
