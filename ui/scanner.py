"""Email scanning flow and case-file evidence presentation."""

import html
import io
import re
import time
from datetime import datetime
from email.utils import parseaddr
from uuid import uuid4

import pandas as pd
import streamlit as st

from model.predict import predict_email_details, validate_email_text
from ui.components import metric_explainer
from utils.header_analyzer import analyze_email_headers, analyze_urls, parse_eml
from utils.text_processing import NEGATION_WORDS, clean_tokens
from utils.validators import get_input_warnings


URGENCY_TOKENS = frozenset(
    {
        "urgent",
        "immediately",
        "now",
        "today",
        "limited",
        "expire",
        "act",
        "deadline",
        "hurry",
        "asap",
        "instant",
        "final",
    }
)
REVIEW_THRESHOLD = 35.0
CLASSIFIER_THRESHOLD = 50.0


@st.dialog("ScripSift Case-File Guide")
def _show_case_file_guide() -> None:
    st.write(
        "Paste an email or choose a sample, then run the scan. The result shows "
        "the model's spam probability, the words that influenced its decision, "
        "and the preprocessing evidence. Feature weights explain this model's "
        "output; they are not proof that a message is malicious or safe."
    )
    st.markdown(
        "- **SPAM:** classified as spam by the model.\n"
        "- **SUSPICIOUS:** below the spam-class threshold, but at or above "
        "the 35% review threshold.\n"
        "- **CLEAR:** spam probability is below 35%."
    )
    if st.button("Open the case file", type="primary"):
        st.rerun()


@st.dialog("Token Evidence Breakdown")
def _show_token_evidence(details: dict) -> None:
    if not details.get("explanation_available"):
        st.info(details.get("explanation_message", "Token evidence is unavailable."))
        return

    st.write(
        "Positive weights move this message toward Spam; negative weights move "
        "it toward Not Spam. Values are model feature contributions, not "
        "probabilities."
    )
    st.markdown(
        _render_feature_panel(
            "Toward Spam",
            details.get("spam_features", []),
            "spam",
        )
        + _render_feature_panel(
            "Toward Not Spam",
            details.get("not_spam_features", []),
            "not-spam",
        ),
        unsafe_allow_html=True,
    )


def _render_feature_panel(title: str, features: list, direction: str) -> str:
    escaped_title = html.escape(title)
    if not features:
        return (
            f'<section class="xai-panel"><h4>{escaped_title}</h4>'
            '<p class="xai-empty">No non-zero feature contributions.</p>'
            "</section>"
        )

    maximum = max(abs(float(item["contribution"])) for item in features)
    rows = []
    for item in features:
        feature_name = html.escape(str(item["feature"]))
        contribution = float(item["contribution"])
        width = min(100.0, abs(contribution) / maximum * 100)
        rows.append(
            '<div class="xai-feature"><div class="xai-feature-label">'
            f"<span>{feature_name}</span>"
            f'<span class="xai-feature-value">{contribution:+.4f}</span>'
            '</div><div class="xai-track"><div class="xai-bar '
            f'{direction}" style="width:{width:.2f}%;"></div></div></div>'
        )
    return (
        f'<section class="xai-panel"><h4>{escaped_title}</h4>'
        + "".join(rows)
        + "</section>"
    )


def _feedback(case_id: str, value: str) -> None:
    for entry in st.session_state.history:
        if entry.get("_case_id") == case_id:
            entry["Feedback"] = value
            st.toast("Saved to case history")
            return
    st.error("Could not save feedback: this scan is no longer in case history.")


def _classify_verdict(details: dict) -> tuple[str, str]:
    spam_probability = float(details["spam_probability"])
    if details["prediction"] == 1:
        return "SPAM", "is-spam"
    if spam_probability >= REVIEW_THRESHOLD:
        return "SUSPICIOUS", "is-suspicious"
    return "CLEAR", "is-clear"


def _highlighted_email(email_text: str, details: dict) -> str:
    candidates = []
    for feature in details.get("spam_features", []):
        candidates.append((str(feature["feature"]), "trigger-spam"))
    for feature in details.get("not_spam_features", []):
        candidates.append((str(feature["feature"]), "trigger-safe"))

    matches = []
    for feature, kind in candidates:
        if not feature.strip():
            continue
        pattern = re.compile(r"(?<!\w)" + re.escape(feature) + r"(?!\w)", re.I)
        matches.extend(
            (match.start(), match.end(), kind)
            for match in pattern.finditer(email_text)
        )

    matches.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    selected = []
    occupied_until = -1
    for start, end, kind in matches:
        if start >= occupied_until:
            selected.append((start, end, kind))
            occupied_until = end

    pieces = []
    cursor = 0
    for index, (start, end, kind) in enumerate(selected):
        pieces.append(html.escape(email_text[cursor:start]))
        delay = min(index * 70, 490)
        pieces.append(
            f'<mark class="evidence-highlight {kind}" '
            f'style="--highlight-delay:{delay}ms;">'
            f"{html.escape(email_text[start:end])}</mark>"
        )
        cursor = end
    pieces.append(html.escape(email_text[cursor:]))
    return "".join(pieces).replace("\n", "<br>")


def _extract_model_features(model, email_text: str):
    named_steps = getattr(model, "named_steps", None)
    if not named_steps:
        return None
    for step in named_steps.values():
        if callable(getattr(step, "transform", None)) and callable(
            getattr(step, "get_feature_names_out", None)
        ):
            return step.transform([email_text])
    return None


def _render_result(
    email_text: str,
    details: dict,
    highlighted_email: str,
    feature_count: int | None,
) -> None:
    verdict, verdict_class = _classify_verdict(details)
    spam_probability = max(0.0, min(100.0, float(details["spam_probability"])))
    confidence = max(0.0, min(100.0, float(details["confidence"])))
    circumference = 264.0
    gauge_value = spam_probability * circumference / 100

    if verdict == "SPAM":
        icon = (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<path d="M12 3 20 6v5.5c0 4.7-3.1 8-8 9.5-4.9-1.5-8-4.8-8-9.5V6l8-3Z"/>'
            '<path d="m8.5 12 2.2 2.2 4.8-5"/>'
            "</svg>"
        )
    elif verdict == "SUSPICIOUS":
        icon = (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<path d="M12 3 22 20H2L12 3Z"/>'
            '<path d="M12 9v5m0 3h.01"/>'
            "</svg>"
        )
    else:
        icon = (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<circle cx="12" cy="12" r="9"/>'
            '<path d="m8 12 2.5 2.5L16 9"/>'
            "</svg>"
        )

    urgency_count = sum(token in URGENCY_TOKENS for token in clean_tokens(email_text))
    negation_count = sum(token in NEGATION_WORDS for token in clean_tokens(email_text))
    urgency_label = "urgency token" if urgency_count == 1 else "urgency tokens"
    negation_label = "cue" if negation_count == 1 else "cues"
    findings = (
        f"Evidence count: {urgency_count} {urgency_label}; "
        f"negation context preserved ({negation_count} {negation_label})."
    )
    if details.get("explanation_available") and details.get("spam_features"):
        top_feature = html.escape(str(details["spam_features"][0]["feature"]))
        findings += f" Strongest spam-weighted token: “{top_feature}”."

    if feature_count is not None:
        findings += f" Vocabulary features matched: {feature_count}."

    st.html(
        f"""
        <section class="scan-result-reveal">
            <header class="result-heading">
                <div>
                    <p class="case-kicker">CASE FILE / SCAN RESULT</p>
                    <h2>Analysis findings</h2>
                </div>
                <div class="verdict-stamp {verdict_class}">
                    {icon}<span>{verdict}</span>
                </div>
            </header>
            <div class="result-readout">
                <div class="probability-gauge" style="--gauge-value:{gauge_value:.2f} 264;">
                    <svg viewBox="0 0 100 100" role="img"
                        aria-label="Spam probability {spam_probability:.2f} percent">
                        <circle class="gauge-track" cx="50" cy="50" r="42"/>
                        <circle class="gauge-value" cx="50" cy="50" r="42"/>
                    </svg>
                    <div class="gauge-label">
                        <strong>{spam_probability:.2f}%</strong>
                        <span>SPAM PROBABILITY</span>
                    </div>
                </div>
                <div class="confidence-readout">
                    <span class="metric-label">FINAL CONFIDENCE</span>
                    <strong class="confidence-count" data-count-target="{confidence:.2f}">
                        {confidence:.2f}%
                    </strong>
                    <span class="metric-note">Confidence in the predicted class</span>
                </div>
            </div>
            <p class="evidence-finding">{findings}</p>
            <div class="case-email">
                <div class="case-email-heading">
                    <span>SCANNED MESSAGE</span><span>TEXT / EVIDENCE MARKED</span>
                </div>
                <div class="case-email-body">{highlighted_email}</div>
            </div>
        </section>
        <script>
        (() => {{
            const root = document.currentScript.parentElement;
            const score = root && root.querySelector(".confidence-count");
            if (!score) return;
            const target = Number(score.dataset.countTarget);
            if (!Number.isFinite(target)) return;
            if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
            const start = performance.now();
            const duration = 850;
            const tick = (now) => {{
                const progress = Math.min((now - start) / duration, 1);
                const eased = 1 - Math.pow(1 - progress, 3);
                score.textContent = `${{(target * eased).toFixed(2)}}%`;
                if (progress < 1) requestAnimationFrame(tick);
            }};
            score.textContent = "0.00%";
            requestAnimationFrame(tick);
        }})();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def _render_decision_panel(email_text: str, details: dict) -> None:
    tokens = clean_tokens(email_text)
    negations = [token for token in tokens if token in NEGATION_WORDS]
    spam_probability = float(details["spam_probability"])
    verdict, _ = _classify_verdict(details)
    top_features = sorted(
        [
            (item, "toward Spam")
            for item in details.get("spam_features", [])
        ]
        + [
            (item, "toward Not Spam")
            for item in details.get("not_spam_features", [])
        ],
        key=lambda entry: abs(float(entry[0]["contribution"])),
        reverse=True,
    )[:3]
    top_weights = (
        ", ".join(
            f"{item['feature']} ({float(item['contribution']):+.4f}, {direction})"
            for item, direction in top_features
        )
        or "No non-zero token contributions were available."
    )
    decision = (
        "Spam class selected by the classifier."
        if details["prediction"] == 1
        else (
            f"Review band: {spam_probability:.2f}% is below the "
            f"{CLASSIFIER_THRESHOLD:.0f}% spam-class threshold but at or above "
            f"{REVIEW_THRESHOLD:.0f}%."
            if verdict == "SUSPICIOUS"
            else (
                f"Clear band: {spam_probability:.2f}% is below the "
                f"{REVIEW_THRESHOLD:.0f}% review threshold."
            )
        )
    )
    steps = (
        ("01", "Preprocessing", f"{len(tokens)} cleaned tokens passed to the fitted vectorizer."),
        (
            "02",
            "Negation handling",
            (
                "Retained: " + ", ".join(negations)
                if negations
                else "No supported negation terms found; negations remain in the vocabulary."
            ),
        ),
        ("03", "Top token weights", top_weights),
        ("04", "Threshold decision", decision),
    )
    with st.expander("How it decided", expanded=False):
        for number, title, explanation in steps:
            st.markdown(
                f'<div class="decision-step"><span>{number}</span>'
                f"<div><strong>{html.escape(title)}</strong>"
                f"<p>{html.escape(explanation)}</p></div></div>",
                unsafe_allow_html=True,
            )


def _csv_message_text(row: pd.Series) -> str:
    lowered = {str(column).strip().lower(): column for column in row.index}
    for candidate in ("text", "message", "email", "body"):
        column = lowered.get(candidate)
        if column is not None and pd.notna(row[column]):
            text = str(row[column])
            subject_column = lowered.get("subject")
            if candidate == "body" and subject_column is not None:
                subject = str(row[subject_column]) if pd.notna(row[subject_column]) else ""
                return f"Subject: {subject}\n\n{text}" if subject else text
            return text
    raise ValueError(
        "CSV needs a text, message, email, or body column (optionally with subject)."
    )


def _uploaded_records(uploaded_file) -> list[dict]:
    filename = str(uploaded_file.name)
    suffix = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if suffix == "eml":
        body, analysis = parse_eml(uploaded_file.getvalue())
        return [
            {
                "filename": filename,
                "row": 1,
                "text": body,
                "sender_domain": analysis.get("from_domain"),
                "analysis": analysis,
            }
        ]
    if suffix != "csv":
        raise ValueError(f"{filename}: only .csv and .eml files are supported.")

    frame = pd.read_csv(io.BytesIO(uploaded_file.getvalue()))
    if frame.empty:
        raise ValueError(f"{filename}: CSV contains no message rows.")
    lowered = {str(column).strip().lower(): column for column in frame.columns}
    sender_column = lowered.get("from") or lowered.get("sender")
    records = []
    for row_number, (_, row) in enumerate(frame.iterrows(), start=1):
        text = _csv_message_text(row)
        sender = (
            str(row[sender_column])
            if sender_column and pd.notna(row[sender_column])
            else ""
        )
        sender_domain = None
        sender_address = parseaddr(sender)[1]
        if "@" in sender_address:
            sender_domain = sender_address.rsplit("@", 1)[1].strip().lower().rstrip(".")
        analysis = analyze_urls(text, sender_domain)
        records.append(
            {
                "filename": filename,
                "row": row_number,
                "text": text,
                "sender_domain": sender_domain,
                "analysis": analysis,
            }
        )
    return records


def _batch_report(files, model) -> pd.DataFrame:
    report_rows = []
    for uploaded_file in files:
        for record in _uploaded_records(uploaded_file):
            details = {}
            error_message = ""
            try:
                validate_email_text(record["text"])
                details = predict_email_details(record["text"], model=model)
            except ValueError as error:
                error_message = str(error)

            analysis = record["analysis"]
            report_rows.append(
                {
                    "File": record["filename"],
                    "Row": record["row"],
                    "Prediction": details.get("label", ""),
                    "Spam Probability (%)": (
                        round(float(details["spam_probability"]), 2)
                        if details
                        else ""
                    ),
                    "Confidence (%)": (
                        round(float(details["confidence"]), 2) if details else ""
                    ),
                    "Suspicious Links": "; ".join(
                        link["url"] for link in analysis.get("suspicious_links", [])
                    ),
                    "Domain Mismatch": bool(analysis.get("domain_mismatch", False)),
                    "Link Findings": "; ".join(
                        reason
                        for link in analysis.get("links", [])
                        for reason in link.get("reasons", [])
                    ),
                    "Error": error_message,
                }
            )
    return pd.DataFrame(report_rows)


def _render_header_findings(analysis: dict) -> None:
    if analysis.get("from"):
        st.caption(
            f"From domain: {analysis.get('from_domain') or 'unavailable'}"
            + (
                f" · Reply-To domain: {analysis.get('reply_to_domain')}"
                if analysis.get("reply_to_domain")
                else ""
            )
        )
    if analysis.get("reply_to_mismatch"):
        st.warning("Reply-To domain differs from the From domain.")
    if analysis.get("domain_mismatch"):
        st.warning("One or more link domains differ from the sender domain.")
    suspicious = analysis.get("suspicious_links", [])
    for link in suspicious:
        st.warning(f"{link['url']}: {', '.join(link['reasons'])}")
    if not analysis.get("links"):
        st.info("No HTTP(S) or www links were found.")
    elif not suspicious and not analysis.get("domain_mismatch"):
        st.success("No configured URL/header warning indicators were found.")
    for link in analysis.get("links", []):
        if link.get("domain_mismatch"):
            st.caption(
                f"Domain mismatch: {link['host']} does not match "
                f"{link['sender_domain']}."
            )


def _render_batch_scanner(model, model_available: bool) -> None:
    with st.expander("Batch scan & URL/header inspector", expanded=False):
        st.markdown(
            "Upload one or more `.csv` or `.eml` files. CSV files need a "
            "`text`, `message`, `email`, or `body` column; an optional `from` "
            "column enables sender/link domain comparison."
        )
        uploaded_files = st.file_uploader(
            "Email files",
            type=["csv", "eml"],
            accept_multiple_files=True,
            key="batch-email-files",
        )
        if st.button("Scan uploaded files", key="scan-batch-files"):
            st.session_state.pop("batch_scan_report", None)
            if not uploaded_files:
                st.warning("Choose at least one .csv or .eml file.")
            elif not model_available or model is None:
                st.error("The trained model is unavailable for batch scanning.")
            else:
                try:
                    report = _batch_report(uploaded_files, model)
                    st.session_state.batch_scan_report = report.to_csv(
                        index=False
                    ).encode("utf-8")
                except (
                    ValueError,
                    pd.errors.ParserError,
                    UnicodeDecodeError,
                ) as error:
                    st.error(f"Could not scan uploaded files: {error}")

        report_bytes = st.session_state.get("batch_scan_report")
        if report_bytes:
            report = pd.read_csv(io.BytesIO(report_bytes))
            st.dataframe(report, use_container_width=True, hide_index=True)
            st.download_button(
                "Download batch CSV report",
                data=report_bytes,
                file_name="scripsift_batch_report.csv",
                mime="text/csv",
                key="download-batch-report",
            )

        st.markdown("#### Inspect pasted URLs or raw email headers")
        raw_message = st.text_area(
            "Paste a raw email or URL list",
            key="header-inspector-input",
            height=130,
            placeholder="Paste headers and message body, or one or more URLs...",
        )
        if st.button("Inspect links and headers", key="inspect-email-headers"):
            st.session_state.pop("header_inspection", None)
            if not raw_message.strip():
                st.warning("Paste an email or URL before inspecting.")
            else:
                st.session_state.header_inspection = analyze_email_headers(raw_message)
        inspection = st.session_state.get("header_inspection")
        if inspection:
            _render_header_findings(inspection)


def render_scanner(model, model_available: bool) -> None:
    if not st.session_state.get("case_guide_seen", False):
        st.session_state.case_guide_seen = True
        _show_case_file_guide()

    st.markdown(
        """
        <section class="hero">
            <p class="case-kicker">SCRIPSIFT / DIGITAL FORENSICS</p>
            <h1>Email Scanner</h1>
            <p>Inspect a message, review its model evidence, and preserve the findings in your case history.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )
    _render_batch_scanner(model, model_available)

    examples = {
        "Choose a sample": "",
        "Suspicious prize message": (
            "CONGRATULATIONS! You have won a cash prize. "
            "Click this link immediately to claim your reward. "
            "Send your bank details to verify your identity."
        ),
        "Normal business email": (
            "Hello team, please find attached the meeting notes "
            "and action items from today's project discussion."
        ),
    }
    with st.container(border=True):
        st.markdown("#### Intake")
        selected = st.selectbox(
            "Load sample evidence",
            list(examples),
            accept_new_options=False,
        )
        email_text = st.text_area(
            "Email message",
            value=examples[selected],
            height=230,
            placeholder="Paste the complete email message here...",
        )
        scan_requested = st.button(
            "Analyze Email",
            type="primary",
            use_container_width=True,
            key="analyze-email-button",
        )

    if scan_requested:
        st.session_state.pop("scanner_result", None)
        try:
            validate_email_text(email_text)
        except ValueError as error:
            st.warning(str(error))
            return

        for warning in get_input_warnings(email_text):
            st.warning(warning)
        if not model_available:
            st.error("Trained model not found. Run python train_model.py first.")
            return
        if model is None:
            st.error("The trained model is unavailable. Check the model loading error above.")
            return

        try:
            with st.status("Analyzing message...", expanded=True) as status:
                status.update(label="Cleaning text")
                clean_tokens(email_text)
                time.sleep(0.3)

                status.update(label="Extracting negation-aware features")
                feature_matrix = _extract_model_features(model, email_text)
                feature_count = (
                    int(feature_matrix.nnz)
                    if feature_matrix is not None
                    and hasattr(feature_matrix, "nnz")
                    else None
                )
                time.sleep(0.3)

                status.update(label="Running classifier")
                details = predict_email_details(email_text, model=model)
                time.sleep(0.3)

                status.update(label="Mapping token evidence")
                highlighted_email = _highlighted_email(email_text, details)
                time.sleep(0.3)
                status.update(label="Analysis complete", state="complete", expanded=False)

            scan_timestamp = datetime.now().astimezone()
            case_id = uuid4().hex
            st.session_state.scanner_result = {
                "case_id": case_id,
                "email_text": email_text,
                "details": details,
                "highlighted_email": highlighted_email,
                "feature_count": feature_count,
            }
            st.session_state.history.insert(
                0,
                {
                    "_case_id": case_id,
                    "Timestamp": scan_timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                    "Time": scan_timestamp.strftime("%H:%M:%S"),
                    "Prediction": details["label"],
                    "Confidence": f"{details['confidence']:.2f}%",
                    "Spam Probability": f"{details['spam_probability']:.2f}%",
                    "Message Preview": email_text[:75],
                    "Feedback": "Pending",
                },
            )
            st.session_state.history = st.session_state.history[:20]
        except Exception as error:
            st.error(f"Analysis failed: {error}")
            return

    result = st.session_state.get("scanner_result")
    if not result:
        return

    details = result["details"]
    email_text = result["email_text"]
    _render_result(
        email_text,
        details,
        result["highlighted_email"],
        result["feature_count"],
    )

    negation_count = sum(
        token in NEGATION_WORDS for token in clean_tokens(email_text)
    )
    metrics = st.columns(2)
    for column, label, value, explanation in (
        (
            metrics[0],
            "Vocabulary matches",
            str(result["feature_count"])
            if result["feature_count"] is not None
            else "Unavailable",
            "Distinct model vocabulary features present in the scanned email.",
        ),
        (
            metrics[1],
            "Negation cues",
            str(negation_count),
            "Count of retained negation terms (not, no, never, without) in the message.",
        ),
    ):
        with column:
            metric_column, info_column = st.columns(
                [12, 1],
                vertical_alignment="center",
            )
            with metric_column:
                st.metric(label, value)
            with info_column:
                metric_explainer(label, explanation)

    _render_decision_panel(email_text, details)

    action_columns = st.columns([1, 1, 2])
    with action_columns[0]:
        if st.button("Why was this flagged?", key="token-evidence-button"):
            _show_token_evidence(details)
    with action_columns[1]:
        if st.button("ⓘ Verdict guide", key="verdict-guide-button"):
            _show_case_file_guide()

    st.markdown("#### Was this right?")
    feedback_columns = st.columns(2)
    with feedback_columns[0]:
        st.button(
            "👍 Right",
            key=f"feedback-right-{result['case_id']}",
            on_click=_feedback,
            args=(result["case_id"], "Right"),
        )
    with feedback_columns[1]:
        st.button(
            "👎 Wrong",
            key=f"feedback-wrong-{result['case_id']}",
            on_click=_feedback,
            args=(result["case_id"], "Wrong"),
        )
