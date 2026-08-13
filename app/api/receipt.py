import os
import uuid
from fastapi import APIRouter, UploadFile, File, HTTPException
from app.schemas import ReceiptResponse
from app.services.ocr_service import NotAReceiptError, OcrError, OcrService

router = APIRouter(
    prefix="/receipt",
    tags=["Receipt OCR"]
)

ocr_service = OcrService()

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@router.post("/scan", response_model=ReceiptResponse)
async def scan_receipt(file: UploadFile = File(...)):

    file_path = None

    try:
        if not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="Only image files are supported.")

        ext = os.path.splitext(file.filename)[1] or ".jpg"
        file_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}{ext}")

        contents = await file.read()
        with open(file_path, "wb") as f:
            f.write(contents)

        data = await ocr_service.extract_receipt(file_path)

        return ReceiptResponse(success=True, data=data)

    except HTTPException:
        raise

    except NotAReceiptError as e:
        # Not a server failure -- the image was read fine, it just isn't a
        # receipt/invoice (or nothing usable was detected on it).
        print("RECEIPT EXTRACTION: not a receipt -", e)
        raise HTTPException(status_code=422, detail=str(e))

    except OcrError as e:
        # Kiri OCR itself failed (bad image, model error, empty result, etc).
        print("RECEIPT EXTRACTION: OCR failed -", e)
        raise HTTPException(status_code=502, detail=f"OCR failed: {e}")

    except Exception as e:
        print("RECEIPT EXTRACTION ERROR:", e)
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if file_path and os.path.exists(file_path):
            os.remove(file_path)