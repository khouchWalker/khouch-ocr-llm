"""
Standalone Kiri OCR test.

Runs Kiri OCR directly against a real receipt image — no FastAPI, no
Ollama, just the OCR step in isolation.

Usage:
    python test_kiri.py [path/to/image.jpg]

If no path is given, it looks for `test_receipt.jpg` in the project root,
and falls back to one of the sample images already in `uploads/` if that
isn't present.
"""
import sys
from pathlib import Path

from kiri_ocr import OCR

ROOT = Path(__file__).parent


def find_test_image() -> Path:
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
        if not path.exists():
            print(f"Given image path does not exist: {path}")
            sys.exit(1)
        return path

    default = ROOT / "test_receipt.jpg"
    if default.exists():
        return default

    uploads_dir = ROOT / "uploads"
    if uploads_dir.exists():
        sample_images = sorted(uploads_dir.glob("*.jpg"))
        if sample_images:
            print(
                f"No test_receipt.jpg found, using existing sample image: "
                f"{sample_images[0]}"
            )
            return sample_images[0]

    print(
        "No test image found. Place a receipt photo at "
        "'test_receipt.jpg' in the project root, or pass a path: "
        "python test_kiri.py path/to/image.jpg"
    )
    sys.exit(1)


def main():
    image_path = find_test_image()

    print(f"Loading Kiri OCR model (decode_method='accurate', device='cpu')...")
    ocr = OCR()

    print(f"Running OCR on: {image_path}")
    text, results = ocr.extract_text(str(image_path))

    print("\n===== KIRI OCR TEXT =====")
    print(text if text.strip() else "(no text detected)")

    print("\n===== DETECTED LINES =====")
    if not results:
        print("(no lines detected)")
    for i, r in enumerate(results, 1):
        conf = r.get("confidence", 0.0)
        print(f"{i:2d}. [{conf*100:5.1f}%] {r.get('text', '')}")


if __name__ == "__main__":
    main()