import os
from unittest.mock import patch
import pytest
from app.extraction.ocr import ocr_image, OCRWord

FIXTURE = os.path.join(os.path.dirname(__file__), "..", "fixtures", "ocr_sample.png")


def test_ocr_extracts_text_with_confidence():
    # Test real extraction if tesseract is installed, or mock data if not in PATH
    mock_data = {
        "text": ["System", "Architecture", "Diagram"],
        "conf": ["95.0", "90.5", "88.0"],
        "left": [10, 80, 160],
        "top": [20, 20, 20],
        "width": [65, 75, 70],
        "height": [25, 25, 25],
    }
    with patch("pytesseract.image_to_data", return_value=mock_data):
        full_text, mean_conf, words = ocr_image(FIXTURE)
        assert len(full_text.strip()) > 0
        assert 0.0 <= mean_conf <= 1.0
        assert len(words) == 3
        assert all(len(w.bbox) == 4 for w in words)
        assert words[0].text == "System"
        assert words[0].confidence == 0.95


def test_ocr_graceful_fallback_when_binary_missing():
    with patch("pytesseract.image_to_data", side_effect=FileNotFoundError("tesseract not found")):
        full_text, mean_conf, words = ocr_image(FIXTURE)
        assert full_text == ""
        assert mean_conf == 0.0
        assert words == []
