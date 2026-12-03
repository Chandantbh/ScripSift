# ScripSift

ScripSift is an email-text spam classifier with an evidence-led Streamlit
dashboard and a FastAPI prediction endpoint. It preserves negation during
preprocessing, keeps identical cleaned messages in the same evaluation split,
and shows model-based token contributions alongside each verdict.

[![CI](https://github.com/Chandantbh/ScripSift/actions/workflows/ci_and_keepalive.yml/badge.svg)](https://github.com/Chandantbh/ScripSift/actions/workflows/ci_and_keepalive.yml)
[Open the live app](https://scripsift.streamlit.app/)

## Preview

![ScripSift dashboard preview](assets/scripsift-preview.png)

## Architecture

```mermaid
flowchart LR
    A[Email text] --> B[Input validation and negation-aware tokens]
    B --> C[Shared scikit-learn prediction pipeline]
    C --> D[Spam / Not Spam verdict]
    C --> E[Token contribution evidence]
    D --> F[Streamlit dashboard]
    E --> F
    D --> G[FastAPI /predict]
    H[Grouped training and validation] --> C
    I[Grouped independent test] --> J[Reported test metrics]
```

## Model comparison

These are **validation-split** results for the three candidates saved in
`model_metrics.json`. The selected model is the one with the highest validation
spam F1; the other candidates were not evaluated on the independent test set.

| Candidate | Accuracy | Spam precision | Spam recall | Spam F1 |
| --- | ---: | ---: | ---: | ---: |
| Naive Bayes + CountVectorizer **(selected)** | 99.56% | 99.09% | 99.09% | 99.09% |
| Logistic Regression + TF-IDF | 98.91% | 96.04% | 99.54% | 97.76% |
| ComplementNB + TF-IDF | 98.36% | 99.51% | 93.61% | 96.47% |

On the selected model's separate grouped test set (1,146 messages), accuracy
was **99.56%**, spam precision **98.91%**, recall **99.27%**, and F1 **99.09%**.
There were 3 false positives and 2 false negatives. These are results on this
dataset, not a guarantee of performance on new or real-world mail.

Messages with identical negation-aware cleaned-token sequences are grouped
together before splitting. The saved evaluation uses approximately 64% train,
16% validation, and 20% independent test data; model selection uses validation
spam F1, and only the selected pipeline is evaluated on the held-out test set.

## Run locally in 3 commands

From the repository root, use the commands for your platform.

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**macOS / Linux**

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

## FastAPI

Start the API from the repository root:

```sh
python -m uvicorn api:app --reload
```

Check model availability with `GET http://127.0.0.1:8000/health`, then submit
email text to `POST /predict`:

```sh
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d "{\"text\":\"Please review the meeting notes from today's project.\"}"
```

The response includes `label`, `confidence`, `spam_probability`,
`not_spam_probability`, and available token-contribution fields. Invalid or
empty text returns HTTP 422; an unavailable model returns HTTP 503. Interactive
API docs are available at `http://127.0.0.1:8000/docs`.

## What it includes

- Streamlit scanner with probabilities, token contributions, batch CSV/EML
  scanning, and offline URL/header warning indicators.
- Dataset analytics and independent-test performance in the dashboard.
- FastAPI `/health` and `/predict` endpoints using the same prediction logic.
- Command-line prediction (`python predict.py`) and model training
  (`python train_model.py`).
- Five-fold, group-aware benchmark and calibration diagnostics
  (`python -m model.benchmarks`).

URL and header findings are heuristic triage signals; ScripSift does not fetch
or verify destinations. Model contributions explain learned evidence and are
not proof that an email is malicious or safe. Evaluation is limited to the
included dataset and should not be treated as a security guarantee.

## Project layout

```text
.
├── api.py                   # FastAPI service
├── app.py                   # Streamlit entry point
├── assets/
│   ├── scripsift-preview.png
│   └── styles.css
├── model/                   # Training, prediction, and benchmarks
├── ui/                      # Streamlit pages and components
├── utils/                   # Data, text, validation, and header helpers
├── tests/                   # unittest suite
├── model_metrics.json       # Validation and selected-model test metrics
├── model_metadata.json      # Dataset and split metadata
└── spam_detection_model.joblib
```

Run the test suite with:

```sh
python -m unittest discover -s tests -v
```
