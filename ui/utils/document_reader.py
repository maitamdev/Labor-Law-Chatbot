"""Read bounded local PDF, DOCX and TXT attachments for document review."""

from __future__ import annotations

import io
import logging
import math
import threading
import zipfile
from pathlib import Path
from typing import Any

from app.uploads import UploadError, decode_upload

logger = logging.getLogger(__name__)

MAX_ATTACHMENT_BYTES = 15 * 1024 * 1024
MAX_TEXT_CHARS = 15_000
MAX_PDF_PAGES = 100
MAX_DOCX_EXPANDED_BYTES = 40 * 1024 * 1024
MAX_DOCX_MEMBERS = 2000
MIN_TEXT_LAYER_CHARS = 20
MAX_OCR_PAGES = 10
OCR_RENDER_DPI = 200
MAX_OCR_PIXELS = 4_000_000

_ocr_engine: Any = None
_ocr_lock = threading.Lock()
_ocr_run_lock = threading.Lock()


def _get_ocr_engine() -> Any:
    global _ocr_engine
    with _ocr_lock:
        if _ocr_engine is None:
            try:
                from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]
                _ocr_engine = RapidOCR(use_cls=False)
            except Exception:  # pragma: no cover - depends on local installation
                logger.warning("RapidOCR unavailable; scanned attachments cannot be read.")
                return None
        return _ocr_engine


def _ocr_page(page: Any) -> str:
    import pymupdf

    engine = _get_ocr_engine()
    if engine is None:
        return ""
    area = page.rect.width * page.rect.height
    if not math.isfinite(area) or area <= 0:
        raise UploadError("Kích thước trang PDF không hợp lệ.")
    scale = min(OCR_RENDER_DPI / 72, math.sqrt(MAX_OCR_PIXELS / area))
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
    # RapidOCR is shared across sessions; serialize its mutable inference state.
    with _ocr_run_lock:
        result, _ = engine(pix.tobytes("png"))
    return "\n".join(row[1] for row in result) if result else ""


def format_file_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


def _limited_text(parts) -> str:
    """Stop extracting once enough context is available, not after reading the file."""
    collected = []
    remaining = MAX_TEXT_CHARS
    for part in parts:
        part = part.strip()
        if not part:
            continue
        separator = "\n\n" if collected else ""
        addition = separator + part
        collected.append(addition[:remaining])
        remaining -= len(addition)
        if remaining <= 0:
            collected.append("\n\n[... Nội dung được giới hạn ở 15.000 ký tự; vui lòng tách tệp để xem phần còn lại ...]")
            break
    return "".join(collected).strip()


def _read_docx(content: bytes) -> str:
    import docx
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        members = archive.infolist()
        if (len(members) > MAX_DOCX_MEMBERS
                or sum(member.file_size for member in members) > MAX_DOCX_EXPANDED_BYTES
                or any(member.flag_bits & 1 for member in members)):
            raise UploadError("Tệp DOCX quá lớn sau giải nén hoặc có mã hóa. Vui lòng chia nhỏ hoặc xuất sang PDF.")
    document = docx.Document(io.BytesIO(content))

    def parts():
        # Preserve paragraph/table order instead of moving every table to the end.
        for element in document.element.body.iterchildren():
            if element.tag == qn("w:p"):
                yield Paragraph(element, document).text
            elif element.tag == qn("w:tbl"):
                for row in Table(element, document).rows:
                    yield " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())

    return _limited_text(parts())


def _read_pdf(content: bytes) -> str:
    import pymupdf

    with pymupdf.open(stream=content, filetype="pdf") as document:
        if document.needs_pass:
            raise UploadError("PDF đang được bảo vệ bằng mật khẩu. Vui lòng tải bản không đặt mật khẩu.")
        if not 1 <= document.page_count <= MAX_PDF_PAGES:
            raise UploadError(f"Chỉ nhận PDF có 1–{MAX_PDF_PAGES} trang. Vui lòng chia nhỏ tệp.")
        ocr_pages = 0
        skipped_ocr = 0

        def parts():
            nonlocal ocr_pages, skipped_ocr
            for index, page in enumerate(document.pages()):
                page_text = page.get_text().strip()
                if len(page_text) < MIN_TEXT_LAYER_CHARS:
                    if ocr_pages < MAX_OCR_PAGES:
                        ocr_text = _ocr_page(page).strip()
                        ocr_pages += 1
                        if ocr_text:
                            page_text = ocr_text
                    else:
                        skipped_ocr += 1
                if page_text:
                    yield f"--- Trang {index + 1} ---\n{page_text}"

        text = _limited_text(parts())
        if not text:
            raise UploadError("Không đọc được nội dung PDF. Vui lòng dùng bản có lớp văn bản hoặc ảnh scan rõ hơn.")
        if ocr_pages:
            text = f"[Lưu ý: đã thử OCR {ocr_pages} trang scan; nội dung nhận dạng có thể sai chính tả.]\n\n" + text
        if skipped_ocr:
            text += f"\n\n[... Bỏ qua {skipped_ocr} trang scan vượt giới hạn OCR {MAX_OCR_PAGES} trang ...]"
        return text


def _read_text(content: bytes) -> str:
    encodings = ("utf-16",) if content.startswith((b"\xff\xfe", b"\xfe\xff")) else ("utf-8-sig", "cp1258")
    for encoding in encodings:
        try:
            text = content.decode(encoding)
        except UnicodeError:
            continue
        if any(ord(char) < 32 and char not in "\n\r\t\f" for char in text):
            raise UploadError("Tệp TXT chứa dữ liệu nhị phân. Vui lòng lưu văn bản dưới dạng UTF-8.")
        return _limited_text([text])
    raise UploadError("Không nhận diện được bảng mã tệp TXT. Vui lòng lưu lại dưới dạng UTF-8.")


def extract_attachment_text(attachment: dict) -> tuple[str, str, str]:
    """Return text/name/actual size; invalid files raise a safe UploadError."""
    if attachment is None:
        return "", "", ""
    if not isinstance(attachment, dict):
        raise UploadError("Tệp tải lên không hợp lệ.")
    filename = attachment.get("name")
    if (not isinstance(filename, str) or not filename.strip() or len(filename) > 255
            or any(ord(char) < 32 for char in filename)):
        raise UploadError("Tên tệp không hợp lệ. Vui lòng đổi tên và tải lại.")
    filename = filename.strip()
    ext = Path(filename).suffix.lower()
    if ext == ".doc":
        raise UploadError("Không đọc được định dạng Word cũ (.doc). Vui lòng lưu lại dưới dạng .docx hoặc .pdf.")
    if ext not in {".pdf", ".docx", ".txt"}:
        raise UploadError("Chỉ hỗ trợ tệp .PDF, .DOCX hoặc .TXT.")
    content = decode_upload(attachment.get("data"), max_bytes=MAX_ATTACHMENT_BYTES, allow_data_url=True)
    try:
        reader = {".pdf": _read_pdf, ".docx": _read_docx, ".txt": _read_text}[ext]
        text = reader(content)
    except UploadError:
        raise
    except Exception:
        # Parser exceptions can contain local paths or document content.
        raise UploadError("Không thể đọc tệp này. Vui lòng kiểm tra tệp hoặc xuất lại thành PDF/DOCX/TXT.") from None
    if not text:
        raise UploadError("Tệp không có nội dung văn bản đọc được.")
    return text, filename, format_file_size(len(content))
