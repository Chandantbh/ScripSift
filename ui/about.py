"""Model comparison, validation-error gallery, and model-card content."""

import html
import json
import re
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from model.predict import explain_prediction
from model.train import build_models, create_grouped_splits
from ui.theme import apply_plotly_theme, get_theme_tokens
from utils.data_utils import add_group_ids, normalize_dataset


BASE_DIR = Path(__file__).resolve().parents[1]
BENCHMARKS_PATH = BASE_DIR / "model_benchmarks.json"
MODEL_CARD = {
    "Dataset source": (
        "The project-local emails.xls dataset. Its upstream collection and "
        "licensing provenance are not documented in this repository."
    ),
    "Preprocessing": (
        "Lowercase text, remove punctuation and standard English stop words, "
        "but retain not, no, never, and without. Identical cleaned-token "
        "sequences stay together during grouped splitting."
    ),
    "Intended use": (
        "Educational email-text triage and model-behavior exploration. "
        "Treat output as a review signal, not an automated security decision."
    ),
    "Bias considerations": (
        "The dataset's language, time period, sources, and labeling practices "
        "may be unrepresentative. English stop-word preprocessing and learned "
        "vocabulary can disadvantage non-English, short, or unfamiliar messages."
    ),
    "Limitations": (
        "The classifier uses message text only; it does not verify sender "
        "identity, attachments, delivery authentication, or link destinations. "
        "High scores and feature explanations do not establish intent or safety."
    ),
}


@st.cache_data(show_spinner=False)
def _validation_mistakes(
    dataset: pd.DataFrame,
    selected_model_name: str,
    split_seed: int,
) -> dict:
    normalized = add_group_ids(normalize_dataset(dataset))
    splits = create_grouped_splits(normalized, random_seed=split_seed)
    if selected_model_name not in build_models():
        raise ValueError(
            f"Selected model '{selected_model_name}' is not available for gallery evaluation."
        )
    model = build_models()[selected_model_name]
    train_data = splits["train"]
    validation_data = splits["validation"]
    model.fit(train_data["text"], train_data["spam"])
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("Selected model does not expose the spam class.")
    spam_index = classes.index(1)
    probabilities = model.predict_proba(validation_data["text"])[:, spam_index]
    predictions = model.predict(validation_data["text"])
    mistakes = {"false_positives": [], "false_negatives": []}

    for row_index, (_, row) in enumerate(validation_data.iterrows()):
        actual = int(row["spam"])
        predicted = int(predictions[row_index])
        if actual == predicted:
            continue
        kind = "false_positives" if actual == 0 else "false_negatives"
        explanation = explain_prediction(model, str(row["text"]), top_n=5)
        relevant_features = (
            explanation["spam_features"]
            if actual == 0
            else explanation["not_spam_features"]
        )
        mistakes[kind].append(
            {
                "text": str(row["text"]),
                "actual": "Not Spam" if actual == 0 else "Spam",
                "predicted": "Spam" if predicted == 1 else "Not Spam",
                "spam_probability": float(probabilities[row_index]),
                "features": [
                    str(feature["feature"]) for feature in relevant_features
                ],
            }
        )

    mistakes["validation_rows"] = int(len(validation_data))
    mistakes["selected_model"] = selected_model_name
    return mistakes


def _highlight_mistake_text(text: str, features: list[str]) -> str:
    matches = []
    for feature in features:
        if not feature.strip():
            continue
        pattern = re.compile(r"(?<!\w)" + re.escape(feature) + r"(?!\w)", re.IGNORECASE)
        matches.extend((match.start(), match.end()) for match in pattern.finditer(text))
    matches.sort(key=lambda item: (item[0], -(item[1] - item[0])))

    selected = []
    occupied_until = -1
    for start, end in matches:
        if start >= occupied_until:
            selected.append((start, end))
            occupied_until = end

    pieces = []
    cursor = 0
    for start, end in selected:
        pieces.append(html.escape(text[cursor:start]))
        pieces.append(
            '<mark class="evidence-highlight trigger-spam">'
            + html.escape(text[start:end])
            + "</mark>"
        )
        cursor = end
    pieces.append(html.escape(text[cursor:]))
    return "".join(pieces).replace("\n", "<br>")


def _render_mistake_gallery(
    dataset: pd.DataFrame | None,
    metadata: dict,
    selected_model_name: str | None,
) -> None:
    st.markdown("### Real Example Gallery")
    st.caption(
        "Examples below are actual false positives and false negatives from the "
        "grouped validation split. The model was fitted on training rows only."
    )
    if dataset is None or not selected_model_name:
        st.info("Dataset and selected-model metadata are required to load validation examples.")
        return
    split_seeds = metadata.get("split_seeds", {})
    split_seed = split_seeds.get("test", metadata.get("random_seed", 42))
    if not isinstance(split_seed, int) or isinstance(split_seed, bool):
        st.error("Validation gallery is unavailable because the split seed is invalid.")
        return
    try:
        mistakes = _validation_mistakes(dataset, selected_model_name, split_seed)
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        st.error(f"Could not reconstruct validation mistakes: {error}")
        return

    for key, title, learning in (
        (
            "false_positives",
            "False positives · legitimate email called Spam",
            "Promotional or urgent language can occur in legitimate messages too; "
            "a word cue is not proof of malicious intent.",
        ),
        (
            "false_negatives",
            "False negatives · spam email called Not Spam",
            "Benign-sounding context can outweigh obvious intent cues in a text-only "
            "model; sender and destination evidence would add useful context.",
        ),
    ):
        examples = mistakes[key]
        with st.expander(f"{title} ({len(examples)})", expanded=bool(examples)):
            if not examples:
                st.success("No examples of this error type occurred in this validation split.")
                continue
            for index, example in enumerate(examples[:3], start=1):
                st.markdown(
                    f"**Example {index}** · actual: {example['actual']} · "
                    f"predicted: {example['predicted']} · spam probability: "
                    f"{example['spam_probability']:.1%}"
                )
                if example["features"]:
                    st.caption(
                        "Words pushing the decision in the wrong direction: "
                        + ", ".join(f"`{feature}`" for feature in example["features"])
                    )
                else:
                    st.caption("No token-level contribution was available for this example.")
                st.markdown(
                    '<div class="case-email-body">'
                    + _highlight_mistake_text(example["text"][:1200], example["features"])
                    + "</div>",
                    unsafe_allow_html=True,
                )
                st.info(f"What this failure shows: {learning}")


def _render_model_comparison() -> None:
    st.markdown("### Model Comparison & Probability Calibration")
    if not BENCHMARKS_PATH.exists():
        st.info(
            "Grouped cross-validation results are not present yet. Run "
            "`python -m model.benchmarks` to create model_benchmarks.json."
        )
        return
    try:
        benchmark_data = json.loads(BENCHMARKS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        st.error(f"Could not read model_benchmarks.json: {error}")
        return

    models = benchmark_data.get("models")
    if not isinstance(models, dict) or not models:
        st.warning("The benchmark file does not contain model results.")
        return

    table_rows = []
    for name, result in models.items():
        if not isinstance(result, dict):
            continue
        metrics = result.get("out_of_fold_metrics", {})
        f1_cv = result.get("fold_mean_and_std", {}).get("f1_spam", {})
        if not isinstance(metrics, dict) or not isinstance(f1_cv, dict):
            continue
        table_rows.append(
            {
                "Model": name,
                "OOF Accuracy": metrics.get("accuracy"),
                "OOF Spam Precision": metrics.get("precision_spam"),
                "OOF Spam Recall": metrics.get("recall_spam"),
                "OOF Spam F1": metrics.get("f1_spam"),
                "OOF ROC-AUC": metrics.get("roc_auc"),
                "OOF Brier (lower is better)": metrics.get("brier_score"),
                "CV Spam F1 (mean ± SD)": (
                    f"{f1_cv['mean']:.3f} ± {f1_cv['std']:.3f}"
                    if all(
                        isinstance(value, (int, float))
                        for value in (f1_cv.get("mean"), f1_cv.get("std"))
                    )
                    else "Unavailable"
                ),
            }
        )
    if not table_rows:
        st.warning("No usable benchmark metrics were found.")
        return
    numeric_columns = [
        "OOF Accuracy",
        "OOF Spam Precision",
        "OOF Spam Recall",
        "OOF Spam F1",
        "OOF ROC-AUC",
        "OOF Brier (lower is better)",
    ]
    for row in table_rows:
        for column in numeric_columns:
            value = row[column]
            row[column] = round(float(value), 4) if isinstance(value, (int, float)) else value
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    colors = get_theme_tokens()
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Perfect calibration",
            line=dict(dash="dash", color=colors["muted"]),
        )
    )
    for name, result in models.items():
        bins = result.get("calibration_bins", []) if isinstance(result, dict) else []
        valid_bins = [
            item
            for item in bins
            if isinstance(item, dict)
            and isinstance(item.get("mean_predicted_probability"), (int, float))
            and isinstance(item.get("observed_spam_rate"), (int, float))
        ]
        if valid_bins:
            figure.add_trace(
                go.Scatter(
                    x=[item["mean_predicted_probability"] for item in valid_bins],
                    y=[item["observed_spam_rate"] for item in valid_bins],
                    mode="lines+markers",
                    name=name,
                    customdata=[item["count"] for item in valid_bins],
                    hovertemplate=(
                        "Mean predicted: %{x:.1%}<br>Observed spam: %{y:.1%}"
                        "<br>Messages: %{customdata}<extra>%{fullData.name}</extra>"
                    ),
                )
            )
    figure.update_layout(
        title="Probability Calibration Curve · grouped out-of-fold predictions",
        xaxis_title="Mean predicted spam probability",
        yaxis_title="Observed spam rate",
        height=440,
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1]),
    )
    st.plotly_chart(
        apply_plotly_theme(figure, colors),
        use_container_width=True,
        theme=None,
    )
    st.caption(
        "Each point groups held-out messages with similar predicted spam "
        "probabilities. A trustworthy probability estimate should track the "
        "diagonal: among messages assigned about 70%, roughly 70% should be "
        "spam. Points above the line indicate under-confidence; below it, "
        "over-confidence. Calibration is measured on this dataset and is not a "
        "guarantee for future mail."
    )
    metadata = benchmark_data.get("metadata", {})
    if metadata:
        st.caption(
            f"{metadata.get('folds', '?')}-fold {metadata.get('splitter', 'grouped')} "
            f"evaluation · {metadata.get('dataset_rows', '?')} rows · "
            f"{metadata.get('unique_groups', '?')} unique cleaned-text groups. "
            "The table reports pooled held-out predictions; fold mean ± SD "
            "shows variation across folds."
        )


def render_about(
    dataset: pd.DataFrame | None,
    metadata: dict,
    selected_model_name: str | None,
) -> None:
    st.markdown(
        """
        <section class="hero">
            <p class="case-kicker">SCRIPSIFT / TRANSPARENCY</p>
            <h1>About ScripSift</h1>
            <p>An inspectable email-text classifier, its evaluation evidence, and where it can fail.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    _render_model_comparison()
    _render_mistake_gallery(dataset, metadata, selected_model_name)

    st.markdown("### Dataset & Technology")
    if dataset is not None:
        summary_columns = st.columns(3)
        summary_columns[0].metric("Total records", f"{len(dataset):,}")
        summary_columns[1].metric(
            "Training records",
            f"{metadata.get('train_rows', 'Unavailable'):,}"
            if isinstance(metadata.get("train_rows"), int)
            else "Unavailable",
        )
        summary_columns[2].metric(
            "Independent test records",
            f"{metadata.get('test_rows', 'Unavailable'):,}"
            if isinstance(metadata.get("test_rows"), int)
            else "Unavailable",
        )
    else:
        st.info("Dataset summary is unavailable because the dataset could not be loaded.")
    st.write(
        "Python · Pandas · scikit-learn · Streamlit · Plotly · FastAPI · Joblib"
    )

    st.markdown("### Model Card")
    for label, description in MODEL_CARD.items():
        with st.container(border=True):
            st.markdown(f"**{label}**")
            st.write(description)

    st.markdown("### Why I built this")
    st.write(
        "I wanted a compact project where the full path from email text to a "
        "classification could be inspected, not just a headline accuracy score. "
        "That meant keeping the preprocessing and model pipeline visible, "
        "comparing alternatives, and making individual decisions explainable."
    )
    st.markdown("### What I learned")
    st.write(
        "Near-duplicate messages can make random splits look more convincing "
        "than they are, so the evaluation keeps cleaned-text groups together. "
        "I also learned that accuracy, token weights, and confidence are each "
        "incomplete on their own: grouped validation errors and calibration "
        "show where a text-only model can still mislead."
    )
