from __future__ import annotations

import os
import tempfile
from pathlib import Path

from pypdf import PdfReader
import docx2txt


def read_uploaded_file(uploaded_file) -> str:
    """Read txt, pdf, or docx uploaded from Streamlit."""
    if uploaded_file is None:
        return ""

    suffix = Path(uploaded_file.name).suffix.lower()

    if suffix == ".txt":
        return uploaded_file.getvalue().decode("utf-8", errors="ignore")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name

        if suffix == ".pdf":
            reader = PdfReader(tmp_path)
            return "\n".join(page.extract_text() or "" for page in reader.pages)

        if suffix == ".docx":
            return docx2txt.process(tmp_path)

        raise ValueError("Unsupported file type. Please upload .txt, .pdf, or .docx")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)