import unittest

import numpy as np
from fastapi import HTTPException

from api import MODEL_PATH, PredictionRequest, health, predict
from model.benchmarks import calibration_bins
from model.predict import load_model
from ui.scanner import _batch_report, _uploaded_records
from utils.header_analyzer import analyze_email_headers, parse_eml


class UploadedFile:
    def __init__(self, name, content):
        self.name = name
        self.content = content

    def getvalue(self):
        return self.content


class NewFeatureTests(unittest.TestCase):
    def test_calibration_bins_preserve_counts_and_observed_rates(self):
        bins = calibration_bins(
            labels=np.array([0, 1, 1]),
            probabilities=np.array([0.05, 0.95, 0.85]),
            n_bins=2,
        )

        self.assertEqual([item["count"] for item in bins], [1, 2])
        self.assertEqual(
            [item["observed_spam_rate"] for item in bins],
            [0.0, 1.0],
        )

    def test_header_inspector_flags_domain_mismatch_and_suspicious_link(self):
        raw_email = (
            "From: Security <alerts@example.com>\n"
            "Reply-To: reply@outside.test\n"
            "Subject: Account notice\n\n"
            "Please visit http://192.0.2.1/verify now."
        )
        analysis = analyze_email_headers(raw_email)

        self.assertEqual(analysis["from_domain"], "example.com")
        self.assertTrue(analysis["reply_to_mismatch"])
        self.assertTrue(analysis["domain_mismatch"])
        self.assertTrue(analysis["suspicious_links"])
        self.assertIn("link does not use HTTPS", analysis["suspicious_links"][0]["reasons"])

    def test_eml_batch_record_extracts_body_and_sender(self):
        eml = (
            b"From: alerts@example.com\r\n"
            b"Subject: Prize\r\n"
            b"Content-Type: text/plain; charset=utf-8\r\n\r\n"
            b"Claim your prize at https://example.com/claim"
        )
        body, analysis = parse_eml(eml)
        records = _uploaded_records(UploadedFile("sample.eml", eml))

        self.assertIn("Claim your prize", body)
        self.assertEqual(analysis["from_domain"], "example.com")
        self.assertEqual(records[0]["sender_domain"], "example.com")
        self.assertEqual(records[0]["text"], body)

    def test_csv_batch_record_uses_text_and_optional_sender_columns(self):
        csv_content = (
            b"text,from\n"
            b"Please claim the prize at http://offer.test,offers@example.com\n"
        )
        records = _uploaded_records(UploadedFile("messages.csv", csv_content))

        self.assertEqual(records[0]["row"], 1)
        self.assertEqual(records[0]["sender_domain"], "example.com")
        self.assertTrue(records[0]["analysis"]["domain_mismatch"])

    def test_prediction_endpoint_uses_shared_input_validation(self):
        with self.assertRaises(HTTPException) as raised:
            predict(PredictionRequest(text="   "))

        self.assertEqual(raised.exception.status_code, 422)
        self.assertIn("empty or whitespace-only", raised.exception.detail)

    def test_prediction_endpoint_returns_model_details(self):
        response = predict(
            PredictionRequest(
                text="Please review the meeting notes from today's project."
            )
        )

        self.assertIn(response["label"], {"Spam", "Not Spam"})
        self.assertIn("spam_probability", response)
        self.assertIn("not_spam_probability", response)

    def test_batch_report_includes_predictions_and_url_indicators(self):
        content = (
            b"text,from\n"
            b"Please review the meeting notes from today's project,team@example.com\n"
        )
        report = _batch_report(
            [UploadedFile("messages.csv", content)],
            load_model(),
        )

        self.assertEqual(len(report), 1)
        self.assertIn(report.loc[0, "Prediction"], {"Spam", "Not Spam"})
        self.assertEqual(report.loc[0, "Domain Mismatch"], False)
        self.assertEqual(report.loc[0, "Error"], "")

    def test_health_endpoint_reports_model_file_availability(self):
        response = health()

        expected_available = MODEL_PATH.is_file()
        self.assertEqual(response["model_available"], expected_available)
        self.assertEqual(
            response["status"],
            "ok" if expected_available else "unavailable",
        )


if __name__ == "__main__":
    unittest.main()
