"""Backward-compatible imports for the prediction module."""

from model.predict import (
    MAX_EMAIL_CHARS,
    MODEL_PATH,
    explain_prediction,
    load_model,
    main,
    predict_email,
    predict_email_details,
    validate_email_text,
)


if __name__ == "__main__":
    main()
