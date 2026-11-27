import logging
from dataclasses import dataclass
import pytesseract
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class OCRWord:
    text: str
    bbox: tuple[int, int, int, int]
    confidence: float


def ocr_image(image_path: str) -> tuple[str, float, list[OCRWord]]:
    """Extracts text and word bounding boxes from an image using Tesseract OCR.
    
    Gracefully handles missing Tesseract binaries or corrupted image files
    by returning an empty extraction rather than terminating ingestion.
    """
    try:
        image = Image.open(image_path)
        data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    except (pytesseract.pytesseract.TesseractNotFoundError, FileNotFoundError, OSError) as exc:
        logger.warning("Tesseract OCR unavailable or failed on %s: %s", image_path, exc)
        return "", 0.0, []
    except Exception as exc:
        logger.error("Unexpected error during OCR on %s: %s", image_path, exc)
        return "", 0.0, []

    words = []
    raw_texts = data.get("text", [])
    for i, text in enumerate(raw_texts):
        if not text or not str(text).strip():
            continue
        try:
            conf = float(data["conf"][i])
        except (ValueError, TypeError, IndexError):
            conf = -1.0
        if conf < 0:
            continue
        try:
            bbox = (
                int(data["left"][i]),
                int(data["top"][i]),
                int(data["width"][i]),
                int(data["height"][i]),
            )
        except (ValueError, TypeError, IndexError):
            bbox = (0, 0, 0, 0)

        words.append(OCRWord(
            text=str(text).strip(),
            bbox=bbox,
            confidence=max(0.0, min(1.0, conf / 100.0)),
        ))
    full_text = " ".join(w.text for w in words)
    mean_conf = sum(w.confidence for w in words) / len(words) if words else 0.0
    return full_text, mean_conf, words
