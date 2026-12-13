"""Text extraction utilities for PDF, TXT, DOCX, CSV, and XLSX documents."""

import csv
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import shutil
from typing import List, Tuple
import xml.etree.ElementTree as ET
import zipfile

SUPPORTED_DOCUMENT_EXTENSIONS = {".pdf", ".txt", ".docx", ".csv", ".xlsx"}


class DocumentExtractionError(Exception):
    """Raised when a document cannot be parsed or has an unsupported format."""


@dataclass
class ExtractedSection:
    """Single page or sheet extracted from a document."""

    label: str
    text: str


@dataclass
class ExtractedDocument:
    """Extracted document text, sections, hash, and diagnostic warnings."""

    sections: List[ExtractedSection]
    file_hash: str
    extraction_method: str
    warnings: List[str] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n\n".join(s.text for s in self.sections if s.text.strip())


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_document_text(file_path: Path) -> ExtractedDocument:
    """Extract text from PDF, TXT, DOCX, CSV, or XLSX files safely."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise DocumentExtractionError(f"Document not found: {path.name}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_DOCUMENT_EXTENSIONS:
        raise DocumentExtractionError(
            f"Unsupported document format '{ext}'. Supported: {', '.join(sorted(SUPPORTED_DOCUMENT_EXTENSIONS))}"
        )

    file_hash = compute_sha256(path)

    if ext == ".txt":
        return _extract_txt(path, file_hash)
    if ext == ".csv":
        return _extract_csv(path, file_hash)
    if ext == ".xlsx":
        return _extract_xlsx(path, file_hash)
    if ext == ".docx":
        return _extract_docx(path, file_hash)
    return _extract_pdf(path, file_hash)


def _extract_txt(path: Path, file_hash: str) -> ExtractedDocument:
    raw = path.read_bytes()
    if not raw.strip():
        raise DocumentExtractionError(f"Text file '{path.name}' is empty.")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1", errors="replace")
    return ExtractedDocument(
        sections=[ExtractedSection(label="Section 1", text=text.strip())],
        file_hash=file_hash,
        extraction_method="txt",
    )


def _extract_csv(path: Path, file_hash: str) -> ExtractedDocument:
    try:
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
    except UnicodeDecodeError:
        with open(path, "r", encoding="latin-1", newline="") as f:
            rows = list(csv.reader(f))
    except Exception as exc:
        raise DocumentExtractionError(f"Failed to read CSV '{path.name}': {exc}") from exc

    non_empty = [r for r in rows if any(cell.strip() for cell in r)]
    if not non_empty:
        raise DocumentExtractionError(f"CSV file '{path.name}' contains no data.")

    headers = non_empty[0]
    lines: List[str] = []
    if len(non_empty) == 1:
        lines.append(" | ".join(h.strip() for h in headers))
    else:
        for row in non_empty[1:]:
            pairs = [
                f"{headers[i].strip() if i < len(headers) and headers[i].strip() else f'Col{i+1}'}: {val.strip()}"
                for i, val in enumerate(row)
                if val.strip()
            ]
            if pairs:
                lines.append(" | ".join(pairs))

    return ExtractedDocument(
        sections=[ExtractedSection(label="CSV Table", text="\n".join(lines))],
        file_hash=file_hash,
        extraction_method="csv",
    )


def _extract_xlsx(path: Path, file_hash: str) -> ExtractedDocument:
    try:
        import openpyxl
    except ImportError as exc:
        raise DocumentExtractionError(
            "openpyxl is required to extract XLSX files."
        ) from exc

    try:
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    except Exception as exc:
        raise DocumentExtractionError(
            f"Corrupted or unreadable XLSX '{path.name}': {exc}"
        ) from exc

    sections: List[ExtractedSection] = []
    try:
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = [
                [str(cell).strip() if cell is not None else "" for cell in row]
                for row in ws.iter_rows(values_only=True)
            ]
            non_empty = [r for r in rows if any(r)]
            if not non_empty:
                continue
            headers = non_empty[0]
            lines: List[str] = []
            if len(non_empty) == 1:
                lines.append(" | ".join(c for c in headers if c))
            else:
                for row in non_empty[1:]:
                    pairs = [
                        f"{headers[i] if i < len(headers) and headers[i] else f'Col{i+1}'}: {val}"
                        for i, val in enumerate(row)
                        if val
                    ]
                    if pairs:
                        lines.append(" | ".join(pairs))
            if lines:
                sections.append(
                    ExtractedSection(label=f"Sheet: {sheet_name}", text="\n".join(lines))
                )
    finally:
        wb.close()

    if not sections:
        raise DocumentExtractionError(f"XLSX file '{path.name}' contains no readable text.")

    return ExtractedDocument(
        sections=sections,
        file_hash=file_hash,
        extraction_method="openpyxl",
    )


def _extract_docx(path: Path, file_hash: str) -> ExtractedDocument:
    # Prefer python-docx if installed; otherwise parse word/document.xml cleanly via stdlib.
    try:
        import docx  # type: ignore

        document = docx.Document(str(path))
        paragraphs = [p.text.strip() for p in document.paragraphs if p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    paragraphs.append(" | ".join(cells))
        text = "\n".join(paragraphs).strip()
        if not text:
            raise DocumentExtractionError(f"DOCX file '{path.name}' has no text.")
        return ExtractedDocument(
            sections=[ExtractedSection(label="Document", text=text)],
            file_hash=file_hash,
            extraction_method="python-docx",
        )
    except ImportError:
        pass
    except DocumentExtractionError:
        raise
    except Exception as exc:
        raise DocumentExtractionError(
            f"Corrupted or unreadable DOCX '{path.name}': {exc}"
        ) from exc

    try:
        with zipfile.ZipFile(path, "r") as zf:
            xml_bytes = zf.read("word/document.xml")
    except Exception as exc:
        raise DocumentExtractionError(
            f"Corrupted or unreadable DOCX '{path.name}': {exc}"
        ) from exc

    try:
        root = ET.fromstring(xml_bytes)
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        paragraphs: List[str] = []
        for para in root.findall(".//w:p", ns):
            runs = [node.text for node in para.findall(".//w:t", ns) if node.text]
            joined = "".join(runs).strip()
            if joined:
                paragraphs.append(joined)
        text = "\n".join(paragraphs).strip()
    except Exception as exc:
        raise DocumentExtractionError(
            f"Failed parsing DOCX XML in '{path.name}': {exc}"
        ) from exc

    if not text:
        raise DocumentExtractionError(f"DOCX file '{path.name}' contains no text.")

    return ExtractedDocument(
        sections=[ExtractedSection(label="Document", text=text)],
        file_hash=file_hash,
        extraction_method="docx-xml",
    )


def _extract_pdf(path: Path, file_hash: str) -> ExtractedDocument:
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise DocumentExtractionError(
            "PyMuPDF (fitz) is required to extract PDF files."
        ) from exc

    try:
        doc = fitz.open(str(path))
    except Exception as exc:
        raise DocumentExtractionError(
            f"Corrupted or unreadable PDF '{path.name}': {exc}"
        ) from exc

    sections: List[ExtractedSection] = []
    warnings: List[str] = []
    ocr_checked = False
    ocr_available = False

    try:
        for page_idx, page in enumerate(doc, start=1):
            text = (page.get_text("text") or "").strip()
            if not text:
                if not ocr_checked:
                    ocr_checked = True
                    ocr_available = _is_ocr_available()
                if ocr_available:
                    text = _ocr_pdf_page(page)
                elif page_idx == 1:
                    warnings.append(
                        "Scanned PDF page detected with no embedded text and Tesseract OCR binary not installed."
                    )

            if text:
                sections.append(ExtractedSection(label=f"Page {page_idx}", text=text))
    finally:
        doc.close()

    if not sections:
        raise DocumentExtractionError(
            f"No extractable text found in PDF '{path.name}'."
        )

    return ExtractedDocument(
        sections=sections,
        file_hash=file_hash,
        extraction_method="pymupdf+ocr" if ocr_available else "pymupdf",
        warnings=warnings,
    )


def _is_ocr_available() -> bool:
    if shutil.which("tesseract") is None:
        return False
    try:
        import pytesseract  # noqa: F401
        from PIL import Image  # noqa: F401

        return True
    except ImportError:
        return False


def _ocr_pdf_page(page: object) -> str:
    try:
        from PIL import Image
        import pytesseract

        pix = page.get_pixmap(dpi=200)  # type: ignore[attr-defined]
        mode = "RGBA" if pix.alpha else "RGB"
        img = Image.frombytes(mode, [pix.width, pix.height], pix.samples)
        return (pytesseract.image_to_string(img, lang="mal+eng") or "").strip()
    except Exception:
        return ""
