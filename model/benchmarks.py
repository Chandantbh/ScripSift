"""Group-aware cross-validation and probability calibration benchmarks."""

import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from utils.data_utils import add_group_ids, load_dataset, normalize_dataset
from utils.text_processing import CUSTOM_STOP_WORDS_LIST, clean_tokens


BASE_DIR = Path(__file__).resolve().parents[1]
BENCHMARKS_PATH = BASE_DIR / "model_benchmarks.json"
RANDOM_SEED = 42
CV_FOLDS = 5
CALIBRATION_BINS = 10


def build_benchmark_models() -> dict[str, Pipeline]:
    """Return the three probabilistic pipeline candidates."""
    return {
        "Multinomial Naive Bayes": Pipeline(
            steps=[
                ("vectorizer", CountVectorizer(analyzer=clean_tokens)),
                ("classifier", MultinomialNB()),
            ]
        ),
        "Logistic Regression": Pipeline(
            steps=[
                (
                    "vectorizer",
                    TfidfVectorizer(
                        lowercase=True,
                        stop_words=CUSTOM_STOP_WORDS_LIST,
                        ngram_range=(1, 2),
                        max_features=30000,
                    ),
                ),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
        "Character + Word N-gram Baseline": Pipeline(
            steps=[
                (
                    "vectorizer",
                    FeatureUnion(
                        [
                            (
                                "word",
                                TfidfVectorizer(
                                    analyzer="word",
                                    lowercase=True,
                                    ngram_range=(1, 2),
                                    min_df=2,
                                    max_features=30000,
                                    sublinear_tf=True,
                                ),
                            ),
                            (
                                "character",
                                TfidfVectorizer(
                                    analyzer="char",
                                    ngram_range=(3, 5),
                                    min_df=2,
                                    max_features=50000,
                                    sublinear_tf=True,
                                ),
                            ),
                        ]
                    ),
                ),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
    }


def _positive_class_probability(model, texts) -> np.ndarray:
    classes = np.asarray(model.classes_)
    if classes.ndim != 1 or 1 not in classes:
        raise ValueError("A benchmark model must expose the Spam class (label 1).")
    probabilities = np.asarray(model.predict_proba(texts), dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] != len(classes):
        raise ValueError("A benchmark model returned an invalid probability matrix.")
    scores = probabilities[:, int(np.flatnonzero(classes == 1)[0])]
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("A benchmark model returned invalid probabilities.")
    return scores


def _fit_calibrated_svm(train_texts, train_labels, train_groups, seed: int):
    """Fit a LinearSVC and sigmoid calibrator on group-disjoint data."""
    inner_splitter = StratifiedGroupKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=seed,
    )
    base_indices, calibration_indices = next(
        inner_splitter.split(train_texts, train_labels, train_groups)
    )
    base_model = Pipeline(
        steps=[
            (
                "vectorizer",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words=CUSTOM_STOP_WORDS_LIST,
                    ngram_range=(1, 2),
                    max_features=30000,
                ),
            ),
            (
                "classifier",
                LinearSVC(
                    class_weight="balanced",
                    random_state=seed,
                    max_iter=5000,
                ),
            ),
        ]
    )
    base_model.fit(train_texts.iloc[base_indices], train_labels.iloc[base_indices])

    calibration_scores = base_model.decision_function(
        train_texts.iloc[calibration_indices]
    )
    calibrator = LogisticRegression(max_iter=1000, random_state=seed)
    calibrator.fit(
        np.asarray(calibration_scores).reshape(-1, 1),
        train_labels.iloc[calibration_indices],
    )

    # Refit the decision model on the full outer training fold. The disjoint
    # calibration fold above is not part of the outer validation fold.
    fitted_model = Pipeline(
        steps=[
            (
                "vectorizer",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words=CUSTOM_STOP_WORDS_LIST,
                    ngram_range=(1, 2),
                    max_features=30000,
                ),
            ),
            (
                "classifier",
                LinearSVC(
                    class_weight="balanced",
                    random_state=seed,
                    max_iter=5000,
                ),
            ),
        ]
    )
    fitted_model.fit(train_texts, train_labels)
    return fitted_model, calibrator


def calibration_bins(
    labels: np.ndarray,
    probabilities: np.ndarray,
    n_bins: int = CALIBRATION_BINS,
) -> list[dict]:
    """Summarize observed spam rates in equal-width probability bins."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.minimum(np.digitize(probabilities, edges[1:-1]), n_bins - 1)
    bins = []
    for bin_index in range(n_bins):
        mask = bin_ids == bin_index
        if not np.any(mask):
            continue
        bins.append(
            {
                "bin": bin_index + 1,
                "count": int(mask.sum()),
                "mean_predicted_probability": float(probabilities[mask].mean()),
                "observed_spam_rate": float(labels[mask].mean()),
            }
        )
    return bins


def _classification_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_spam": float(
            precision_score(labels, predictions, zero_division=0)
        ),
        "recall_spam": float(recall_score(labels, predictions, zero_division=0)),
        "f1_spam": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "average_precision": float(average_precision_score(labels, probabilities)),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
    }


def _cross_validate_model(name: str, model, dataset) -> dict:
    texts = dataset["text"]
    labels = dataset["spam"]
    groups = dataset["group_id"]
    splitter = StratifiedGroupKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_SEED,
    )
    out_of_fold_probabilities = np.full(len(dataset), np.nan, dtype=float)
    out_of_fold_predictions = np.full(len(dataset), -1, dtype=int)
    fold_metrics = []
    fold_details = []

    for fold_number, (train_indices, test_indices) in enumerate(
        splitter.split(texts, labels, groups),
        start=1,
    ):
        train_groups = set(groups.iloc[train_indices])
        validation_groups = set(groups.iloc[test_indices])
        if not train_groups.isdisjoint(validation_groups):
            raise RuntimeError(f"Group leakage detected in fold {fold_number}.")

        if name == "Calibrated Linear SVM":
            fitted_model, calibrator = _fit_calibrated_svm(
                texts.iloc[train_indices],
                labels.iloc[train_indices],
                groups.iloc[train_indices],
                RANDOM_SEED + fold_number,
            )
            decision_scores = fitted_model.decision_function(texts.iloc[test_indices])
            probabilities = calibrator.predict_proba(
                np.asarray(decision_scores).reshape(-1, 1)
            )[:, 1]
        else:
            fitted_model = model
            fitted_model.fit(texts.iloc[train_indices], labels.iloc[train_indices])
            probabilities = _positive_class_probability(
                fitted_model,
                texts.iloc[test_indices],
            )

        predictions = (probabilities >= 0.5).astype(int)
        out_of_fold_probabilities[test_indices] = probabilities
        out_of_fold_predictions[test_indices] = predictions
        fold_metrics.append(
            _classification_metrics(labels.iloc[test_indices].to_numpy(), probabilities)
        )
        fold_details.append(
            {
                "fold": fold_number,
                "train_rows": int(len(train_indices)),
                "validation_rows": int(len(test_indices)),
                "train_groups": int(len(train_groups)),
                "validation_groups": int(len(validation_groups)),
                "metrics": fold_metrics[-1],
            }
        )

    if (
        np.isnan(out_of_fold_probabilities).any()
        or np.any(out_of_fold_predictions < 0)
    ):
        raise RuntimeError("Cross-validation did not generate one held-out score per row.")

    label_values = labels.to_numpy(dtype=int)
    return {
        "evaluation": "pooled out-of-fold predictions; each row scored only when held out",
        "threshold": 0.5,
        "folds": fold_details,
        "fold_mean_and_std": {
            metric: {
                "mean": float(np.mean([fold[metric] for fold in fold_metrics])),
                "std": float(np.std([fold[metric] for fold in fold_metrics])),
            }
            for metric in fold_metrics[0]
        },
        "out_of_fold_metrics": _classification_metrics(
            label_values,
            out_of_fold_probabilities,
        ),
        "confusion_matrix": [
            [
                int(np.sum((label_values == actual) & (out_of_fold_predictions == predicted)))
                for predicted in (0, 1)
            ]
            for actual in (0, 1)
        ],
        "calibration_bins": calibration_bins(
            label_values,
            out_of_fold_probabilities,
        ),
    }


def run_benchmarks(dataset=None) -> dict:
    if dataset is None:
        dataset = load_dataset()
    dataset = add_group_ids(normalize_dataset(dataset))
    per_class_groups = dataset.groupby("spam")["group_id"].nunique()
    if any(per_class_groups.get(label, 0) < CV_FOLDS for label in (0, 1)):
        raise ValueError(
            f"Each class needs at least {CV_FOLDS} unique groups for benchmarking."
        )

    models = build_benchmark_models()
    models["Calibrated Linear SVM"] = None
    results = {
        name: _cross_validate_model(name, model, dataset)
        for name, model in models.items()
    }
    return {
        "metadata": {
            "dataset_rows": int(len(dataset)),
            "unique_groups": int(dataset["group_id"].nunique()),
            "splitter": "StratifiedGroupKFold",
            "folds": CV_FOLDS,
            "random_seed": RANDOM_SEED,
            "grouping_method": (
                "SHA-256 of the negation-aware clean_tokens sequence; identical "
                "cleaned-token groups never cross a fold."
            ),
            "probability_note": (
                "Metrics and calibration bins use pooled out-of-fold predictions. "
                "The LinearSVC sigmoid calibrator is fitted on a group-disjoint "
                "subset of each outer training fold."
            ),
        },
        "models": results,
    }


def main() -> None:
    results = run_benchmarks()
    BENCHMARKS_PATH.write_text(
        json.dumps(results, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"Saved grouped cross-validation benchmarks to {BENCHMARKS_PATH}")
    for name, result in results["models"].items():
        metrics = result["out_of_fold_metrics"]
        print(
            f"- {name}: accuracy={metrics['accuracy']:.4f}, "
            f"spam_f1={metrics['f1_spam']:.4f}, "
            f"brier={metrics['brier_score']:.4f}"
        )


if __name__ == "__main__":
    main()
