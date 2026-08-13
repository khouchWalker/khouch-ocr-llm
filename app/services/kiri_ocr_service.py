"""
Kiri OCR service.

Kiri OCR is responsible only for OCR:
image -> raw Khmer/English text.

Ollama/OpenRouter is responsible for:
raw OCR text -> structured receipt data.
"""

import time

from kiri_ocr import OCR


class KiriOCRError(RuntimeError):
    """Raised when Kiri OCR fails to initialize or process an image."""

    pass


class KiriOCRService:
    """
    Thin wrapper around kiri_ocr.OCR.

    The Kiri model is loaded once and reused for multiple requests.
    """

    def __init__(
        self,
        model_path: str = "mrrtmob/kiri-ocr",
        device: str = "cpu",
        use_beam_search: bool = True,
    ):
        try:
            print(
                f"[KiriOCR] Loading model '{model_path}' "
                f"(beam_search={use_beam_search}, device={device})..."
            )

            t0 = time.perf_counter()

            self.ocr = OCR(
                model_path=model_path,
                device=device,
                use_beam_search=use_beam_search,
            )

            elapsed = time.perf_counter() - t0

            print(
                f"[KiriOCR] Model loaded in {elapsed:.2f}s"
            )

        except Exception as e:
            raise KiriOCRError(
                f"Failed to initialize Kiri OCR model: {e}"
            ) from e

    def extract_text(self, image_path: str) -> dict:
        """
        Run Kiri OCR on a local image.

        Returns:
            {
                "text": "full OCR text",
                "lines": [
                    {
                        "text": "...",
                        "confidence": 0.95
                    }
                ]
            }
        """

        print(f"[KiriOCR] Starting OCR: {image_path}")

        t0 = time.perf_counter()

        try:
            text, results = self.ocr.extract_text(image_path)

        except Exception as e:
            raise KiriOCRError(
                f"Kiri OCR failed to process the image: {e}"
            ) from e

        elapsed = time.perf_counter() - t0

        print(
            f"[KiriOCR] OCR completed in {elapsed:.2f}s, "
            f"text length={len(text or '')}"
        )

        if not text or not text.strip():
            raise KiriOCRError(
                "Kiri OCR returned no text for this image."
            )

        lines = []

        for result in results or []:
            line_text = result.get("text", "")

            if not line_text:
                continue

            lines.append(
                {
                    "text": line_text,
                    "confidence": result.get("confidence", 0.0),
                }
            )

        return {
            "text": text,
            "lines": lines,
        }