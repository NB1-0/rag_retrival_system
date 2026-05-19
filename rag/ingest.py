from __future__ import annotations

import io
import os


def extract_text_from_upload(file_storage):
    filename = file_storage.filename or ""
    ext = os.path.splitext(filename)[1].lower()
    data = file_storage.read()

    if ext in {".pdf"}:
        try:
            import PyPDF2
        except ImportError as exc:
            raise RuntimeError("PDF support requires PyPDF2. Install dependencies and retry.") from exc
        reader = PyPDF2.PdfReader(io.BytesIO(data))
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
        text = "\n".join(pages)
        note = "Extracted text from PDF"
        return text, filename, note

    if ext in {".html", ".htm", ".xhtml"}:
        text = data.decode("utf-8", errors="ignore")
        note = "Loaded HTML source"
        return text, filename, note

    text = data.decode("utf-8", errors="ignore")
    note = "Loaded plain text"
    return text, filename, note
