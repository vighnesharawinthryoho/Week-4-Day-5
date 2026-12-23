from pathlib import Path
from fastapi import HTTPException, UploadFile

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}
MAX_FILE_BYTES = 2 * 1024 * 1024  


async def read_upload_text(file: UploadFile) -> str:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{ext}'. Allowed: PDF, TXT, MD.",
        )

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw) > MAX_FILE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds {MAX_FILE_BYTES // (1024 * 1024)} MB limit.",
        )

    if ext == ".pdf":
        try:
            import fitz  
            with fitz.open(stream=raw, filetype="pdf") as doc:
                text = "\n".join(page.get_text("text") for page in doc).strip()
        except Exception as exc:
            raise HTTPException(status_code=422, detail="Unable to parse PDF.") from exc
        if not text:
            raise HTTPException(status_code=422, detail="Scanned or empty PDF has no text.")
        return text

    return raw.decode("utf-8", errors="replace").strip()
