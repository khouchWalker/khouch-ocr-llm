import io
import json
import os
import tempfile

from PIL import Image

from app.services.kiri_ocr_service import KiriOCRError, KiriOCRService
from app.services.ollama_client import OllamaClient


class NotAReceiptError(ValueError):
    """Raised when the uploaded image is not a receipt/invoice."""
    pass


class OcrError(RuntimeError):
    """Raised when OCR (Kiri) fails to produce usable text."""
    pass


class OcrService:

    def __init__(self):
        self.client = OllamaClient()
        # Kiri OCR does the actual text recognition (Khmer/English/mixed).
        # Loading its model is expensive, so it happens once here —
        # OcrService itself is only constructed once, at import time, in
        # app/api/receipt.py — and the same instance is reused for every
        # /receipt/scan request.
        self.kiri = KiriOCRService()
        self.max_dimension = 1280

    def _resize_image(self, image_path: str) -> bytes:
        with Image.open(image_path) as img:
            img = img.convert("RGB")
            width, height = img.size
            longest_side = max(width, height)

            if longest_side > self.max_dimension:
                scale = self.max_dimension / longest_side
                new_size = (int(width * scale), int(height * scale))
                img = img.resize(new_size, Image.LANCZOS)

            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=85)
            return buffer.getvalue()

    def _prepare_image_for_kiri(self, image_path: str) -> str:
        """
        Normalize the uploaded image using the project's existing image
        handling (_resize_image: format conversion + downscaling), then
        write it to a temp JPEG file that Kiri OCR can read from disk.
        """
        resized_bytes = self._resize_image(image_path)
        fd, tmp_path = tempfile.mkstemp(suffix=".jpg")
        with os.fdopen(fd, "wb") as f:
            f.write(resized_bytes)
        return tmp_path

    def _validate_receipt_data(self, data: dict) -> None:
        """Raise NotAReceiptError if the parsed data doesn't look like a receipt."""

        # 1. Explicit model classification flag
        if not data.get("is_receipt", False):
            raise NotAReceiptError(
                "The uploaded image does not appear to be a receipt or invoice."
            )

        # 2. Sanity check: a real receipt should have at least a total or items
        total = str(data.get("total", "")).strip()
        items = data.get("items", [])
        has_items = isinstance(items, list) and any(
            str(item.get("name", "")).strip() for item in items
        )

        if not total and not has_items:
            raise NotAReceiptError(
                "Could not detect any receipt data (no total or items found). "
                "Please upload a clearer photo of a receipt or invoice."
            )

    async def extract_receipt(self, image_path: str) -> dict:

        # --------------------------------------------------------------
        # 1. OCR — Kiri reads the raw Khmer/English/mixed text off the
        #    receipt image. Ollama is no longer given the image.
        # --------------------------------------------------------------
        kiri_input_path = self._prepare_image_for_kiri(image_path)

        try:
            print("[OCR] Starting Kiri OCR")
            ocr_result = self.kiri.extract_text(kiri_input_path)
            print(
                f"[OCR] Kiri OCR completed, "
                f"text length={len(ocr_result['text'])}, "
                f"lines={len(ocr_result['lines'])}"
            )
        except KiriOCRError as e:
            raise OcrError(f"OCR failed: {e}") from e
        finally:
            if os.path.exists(kiri_input_path):
                os.remove(kiri_input_path)

        raw_text = ocr_result["text"]
        print(f"[OCR] Raw text:\n{raw_text}\n[/OCR raw text]")

        # --------------------------------------------------------------
        # 2. Structuring — Ollama turns Kiri's raw OCR text into the
        #    existing ReceiptData JSON shape. Text-only, no image.
        # --------------------------------------------------------------
        prompt = f"""
You are an expert receipt and invoice parser.

You will be given RAW OCR TEXT extracted from a photo of a receipt or
invoice by Kiri OCR, an OCR engine specialized in Khmer, English, and mixed
Khmer+English text. The OCR text may contain noise: misread characters,
broken lines, odd spacing, or lines out of order.

First determine whether this text looks like it came from a RECEIPT or
INVOICE (a document showing purchased items and/or a total amount paid). It
does NOT need to be a receipt/invoice — the source photo could have been of
a person, a landscape, a random document, a screenshot, etc.

IMPORTANT RULES

1. If the text is NOT from a receipt or invoice, set "is_receipt" to false
   and leave every other field as an empty string or empty list. Do not
   guess or fabricate data.
2. If the text IS from a receipt or invoice, set "is_receipt" to true and
   extract the data below.
3. Treat the OCR text as source data. You may correct for obvious OCR noise,
   but never invent information that is not present in the text.
4. Never invent information. If a value is not present or not legible,
   return an empty string.
5. Preserve Khmer text exactly as written in the OCR output — do NOT
   translate it into English. Preserve English text exactly as written.
   Never translate in either direction, and never normalize a mixed
   Khmer/English item name into a single language.
6. Detect both USD ($) and Cambodian Riel (KHR / ៛).
7. Extract every purchased item you can read.
8. Ignore store slogans, phone numbers, QR codes, cashier names, and
   unrelated text.
9. Total must be the FINAL amount paid, not subtotal or tax.
10. Quantity should be a number if available; otherwise use "1".
11. Price should be the item's total price.
12. Return ONLY valid JSON. No markdown, no code fences, no explanation.

OCR TEXT (from Kiri OCR):
\"\"\"
{raw_text}
\"\"\"

Return this exact JSON schema:

{{
    "is_receipt": false,
    "merchant": "",
    "date": "",
    "time": "",
    "currency": "",
    "subtotal": "",
    "category": "",
    "tax": "",
    "discount": "",
    "total": "",
    "payment_method": "",
    "items": [
        {{
            "name": "",
            "quantity": "",
            "price": ""
        }}
    ]
}}
"""

        print("[OCR] Sending OCR text to Ollama for structured extraction")
        raw_response = await self.client.generate(
            prompt, model=self.client.text_model
        )
        print("[OCR] Ollama extraction completed")
        cleaned = self.client.clean_json(raw_response)

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Model did not return valid JSON.\nError: {e}\nRaw output:\n{raw_response}"
            )

        self._validate_receipt_data(data)

        # Drop the internal flag before returning to callers, if desired
        data.pop("is_receipt", None)
        return data