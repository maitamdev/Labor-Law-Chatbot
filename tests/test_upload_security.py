"""Untrusted attachment regressions using real document parsers."""

import base64
import io
import zipfile

import docx
import pymupdf
import pytest

from app.uploads import UploadError, decode_upload
from ui.utils import document_reader as reader


def payload(name, content, **metadata):
    return {"name": name, "data": base64.b64encode(content).decode("ascii"), **metadata}


@pytest.mark.parametrize("claimed_size", ["broken", -1, {}, None, 10**30])
def test_size_is_measured_from_actual_bytes(claimed_size):
    text, name, size = reader.extract_attachment_text(payload("text.txt", b"actual text", size=claimed_size))
    assert (text, name, size) == ("actual text", "text.txt", "11 B")


@pytest.mark.parametrize("data", ["not base64!", "data:text/plain,raw text", "data:text/plain;base64,!!!!", {}, "", "😀"])
def test_invalid_encoding_is_never_document_content(data):
    with pytest.raises(UploadError):
        reader.extract_attachment_text({"name": "contract.txt", "data": data})


def test_oversize_is_rejected_before_decoding(monkeypatch):
    monkeypatch.setattr(reader, "MAX_ATTACHMENT_BYTES", 6)
    monkeypatch.setattr(base64, "b64decode", lambda *a, **k: pytest.fail("Must reject before allocating bytes"))
    with pytest.raises(UploadError, match="giới hạn"):
        reader.extract_attachment_text({"name": "big.txt", "size": 1, "data": "A" * 300})


def test_base64_padding_boundary_checks_decoded_size():
    assert decode_upload("YWJjZA==", max_bytes=4) == b"abcd"
    with pytest.raises(UploadError, match="giới hạn"):
        decode_upload("YWJjZGU=", max_bytes=4)  # Same encoded length, one byte too many.


@pytest.mark.parametrize("name", ["script.exe", "a.doc", "bad\nname.txt", "", "a" * 256 + ".txt"])
def test_unsupported_or_invalid_filename(name):
    with pytest.raises(UploadError):
        reader.extract_attachment_text(payload(name, b"data"))


def test_docx_preserves_interleaved_paragraphs_and_tables():
    document = docx.Document()
    document.add_paragraph("Before the table")
    document.add_table(rows=1, cols=1).cell(0, 0).text = "Table content"
    document.add_paragraph("After the table")
    stream = io.BytesIO()
    document.save(stream)
    text, _, _ = reader.extract_attachment_text(payload("contract.docx", stream.getvalue()))
    assert text.index("Before") < text.index("Table content") < text.index("After")


def test_docx_expansion_limit_precedes_parser(monkeypatch):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", "x" * 2000)
    monkeypatch.setattr(reader, "MAX_DOCX_EXPANDED_BYTES", 1000)
    monkeypatch.setattr(docx, "Document", lambda *a: pytest.fail("Do not expand oversized DOCX"))
    with pytest.raises(UploadError, match="giải nén"):
        reader.extract_attachment_text(payload("large.docx", stream.getvalue()))


def test_text_budget_stops_work_before_consuming_remaining_parts():
    def parts():
        yield "x" * (reader.MAX_TEXT_CHARS + 1)
        pytest.fail("Do not process the remainder of a long document")
    text = reader._limited_text(parts())
    assert text.startswith("x" * reader.MAX_TEXT_CHARS)
    assert "tách tệp" in text
    assert "15.000" in text


def test_utf16_bom_is_decoded_before_utf8_and_binary_text_is_rejected():
    text, _, _ = reader.extract_attachment_text(payload("utf16.txt", "Hợp đồng lao động".encode("utf-16")))
    assert text == "Hợp đồng lao động"
    with pytest.raises(UploadError, match="nhị phân"):
        reader.extract_attachment_text(payload("binary.txt", b"hello\x00world"))


def test_pdf_page_limit_and_password_are_validated(monkeypatch):
    with pymupdf.open() as document:
        document.new_page()
        encrypted = document.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="secret")
        with pytest.raises(UploadError, match="mật khẩu"):
            reader.extract_attachment_text(payload("locked.pdf", encrypted))
        monkeypatch.setattr(reader, "MAX_PDF_PAGES", 1)
        document.new_page()
        with pytest.raises(UploadError, match="trang"):
            reader.extract_attachment_text(payload("many.pdf", document.tobytes()))


def test_pdf_resource_is_closed_after_extraction_error(monkeypatch):
    class BrokenDocument:
        needs_pass = False
        page_count = 1
        closed = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.closed = True

        def pages(self):
            raise RuntimeError("private/path/and-document-content")

    document = BrokenDocument()
    monkeypatch.setattr(pymupdf, "open", lambda **kwargs: document)
    with pytest.raises(UploadError) as error:
        reader.extract_attachment_text(payload("broken.pdf", b"%PDF-"))
    assert document.closed
    assert "private/path" not in str(error.value)


def test_large_pdf_page_uses_bounded_ocr_raster(monkeypatch):
    dimensions = []

    def engine(png):
        pix = pymupdf.Pixmap(png)
        dimensions.append(pix.width * pix.height)
        return [[None, "recognized"]], None

    monkeypatch.setattr(reader, "_get_ocr_engine", lambda: engine)
    with pymupdf.open() as document:
        page = document.new_page(width=10000, height=10000)
        assert reader._ocr_page(page) == "recognized"
    assert dimensions[0] <= reader.MAX_OCR_PIXELS


def test_ocr_failure_without_any_content_is_not_evidence(monkeypatch):
    monkeypatch.setattr(reader, "_ocr_page", lambda page: "")
    with pymupdf.open() as document:
        document.new_page()
        with pytest.raises(UploadError, match="Không đọc"):
            reader.extract_attachment_text(payload("scan.pdf", document.tobytes()))
