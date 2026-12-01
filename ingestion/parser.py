from __future__ import annotations

import logging
import re
import unicodedata
from typing import Any, Optional

from ingestion.schemas import LegalChunk, PageText

logger = logging.getLogger(__name__)

# ==============================================================================
# CENTRALIZED REGEX PATTERNS FOR VIETNAMESE LEGAL STRUCTURES
# ==============================================================================

_CLAUSE_BODY_START = (
    r"A-ZĐÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊ"
    r"ÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ"
    r"\"“'(\["
)

_APPENDIX_ROMAN = (
    r"(?:XX|XIX|XVIII|XVII|XVI|XV|XIV|XIII|XII|XI|IX|VIII|VII|VI|IV|III|II|I|V|X)"
)

# Part / Phần: "PHẦN THỨ NHẤT", "PHẦN I", "PHẦN 1"
PART_PATTERN = re.compile(
    r"^\s*(PHẦN\s+(?:THỨ\s+)?(?:[IVXLCDM\d]+|NHẤT|HAI|BA|TƯ|BỐN|NĂM|SÁU|BẢY|TÁM|CHÍN|MƯỜI))\b\.?\s*(.*)$",
    re.IGNORECASE,
)

# Chapter / Chương: "Chương I", "CHƯƠNG III", "Chương 1"
CHAPTER_PATTERN = re.compile(
    r"^\s*(Chương|CHƯƠNG|Chuong|CHUONG)\s+([IVXLCDM\d]+)\.?\s*(.*)$",
    re.IGNORECASE,
)

# Section / Mục: "Mục 1", "MỤC 2"
SECTION_PATTERN = re.compile(
    r"^\s*(Mục|MỤC|Muc|MUC)\s+(\d+)\.?\s*(.*)$",
    re.IGNORECASE,
)

# Article / Điều: "Điều 25.", "Điều 25a.", "Điều 21a.15 Title" (group 1 = number, group 2 = clean title)
ARTICLE_PATTERN = re.compile(
    r"^\s*(?:Điều|ĐIỀU|Dieu|DIEU)\s+(\d+[a-zA-ZđĐ]?)\.(?:[1-9]\d?(?=\s))?\s*(.*)$",
)

# Unspaced OCR fallback heading: "Dieu105.", "Dieu21a.", "Điều11."
ARTICLE_FALLBACK_PATTERN = re.compile(
    r"^\s*(?:Điều|ĐIỀU|Dieu|DIEU)(\d+[a-zA-ZđĐ]?)\.(?:[1-9]\d?(?=\s))?\s*(.*)$",
)

# Extracts VBHN footnote attached to an article number, e.g. "Điều 21a.15 Quyền..." -> group(2) == "15"
ARTICLE_FOOTNOTE_PATTERN = re.compile(
    r"^\s*(?:Điều|ĐIỀU|Dieu|DIEU)\s*(\d+[a-zA-ZđĐ]?)\.([1-9]\d?)(?=\s)\s*(.*)$",
)

# Maximum expected articles per document to guard against citations becoming false articles
DOC_MAX_ARTICLES: dict[str, int] = {
    'ND_145_2020': 115,
    'ND_12_2022': 64,
    'ND_293_2025': 5,
    'ND_337_2025': 30,
    'TT_08_2026': 24,
    'TT_10_2020': 12,
    'VBHN_18_2026': 220,
    'ND_135_2020': 10,
    'LVL_74_2025': 120,
    'ND_374_2025': 50,
    'ND_219_2025': 40,
    'VBHN_58_2025': 150,
    'ND_158_2025': 50,
    'ND_159_2025': 40,
    'TT_12_2025': 30,
    'ND_176_2025': 20,
    'L_84_2015': 100,
    'ND_39_2016': 50,
    'VBHN_04_BNV_2026': 40,
    'VBHN_05_BNV_2026': 20,
    'VBHN_06_BNV_2026': 30,
}

# Clause / Khoản: "1. ", "8a. ", and VBHN superscript footnotes "8a.55 ", "3.33 ", "1.76 ", "2.3 "
# Group 1 = clause number ("1", "8a"), Group 2 = clean clause body without leading footnote digits.
CLAUSE_PATTERN = re.compile(
    rf"^\s*([1-9]\d{{0,2}}[a-zA-ZđĐ]?)\.(?:[1-9]\d?(?=\s+[{_CLAUSE_BODY_START}]))?\s+(.*)$",
)

CLAUSE_FOOTNOTE_PATTERN = re.compile(
    rf"^\s*([1-9]\d{{0,2}}[a-zA-ZđĐ]?)\.([1-9]\d?)(?=\s+[{_CLAUSE_BODY_START}])\s+(.*)$",
)

# Point / Điểm: "a) ", "b) ", "đ) ", "b1) ", and VBHN footnoted points "a)15 "
POINT_PATTERN = re.compile(
    rf"^\s*([a-zđĐ]\d?)\)(?:[1-9]\d?(?=\s+[{_CLAUSE_BODY_START}]))?\s+(.*)$",
)

POINT_FOOTNOTE_PATTERN = re.compile(
    rf"^\s*([a-zđĐ]\d?)\)([1-9]\d?)(?=\s+[{_CLAUSE_BODY_START}])\s+(.*)$",
)

# Appendix / Phụ lục: matches "Phụ lục", "Phụ lục I", "Phụ lục VI", "Phụ lục số 02" without eating "D" from "DANH MỤC"
APPENDIX_PATTERN = re.compile(
    rf"^\s*(PHỤ\s+LỤC(?:\s+(?:SỐ\s+)?(?:{_APPENDIX_ROMAN}|\d+))?)\b[.:–—\-]*\s*(.*)$",
    re.IGNORECASE,
)

# Editorial consolidation footnote lines at the bottom of VBHN pages
VBHN_EDITORIAL_FOOTNOTE_PATTERN = re.compile(
    r"^\s*(\d{1,3})\s+((?:Điều|Khoản|Điểm|Mục|Chương|Cụm\s+từ|Đoạn)\s+này\s+được\s+(?:sửa\s+đổi|bổ\s+sung|bãi\s+bỏ)\b.*)$",
    re.IGNORECASE,
)

APPENDIX_SOFT_MAX_CHARS = 2400
APPENDIX_HARD_MAX_CHARS = 4000


def slugify_legal_id(text: str) -> str:
    """Transliterates Vietnamese text to an ASCII hyphenated slug (NFKD + đ->d)."""
    transliterated = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFKD", transliterated)
    ascii_text = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"[^a-zA-Z0-9]+", "-", ascii_text.lower()).strip("-")


def _split_long_locality_line(line: str, max_chars: int = 3600) -> list[str]:
    """Splits an overlong locality/commune list line at `; ` or `, ` boundaries without cutting mid-commune."""
    if len(line) <= max_chars:
        return [line]

    segments: list[str] = []
    remaining = line.strip()
    while len(remaining) > max_chars:
        window = remaining[:max_chars]
        cut_idx = window.rfind("; ")
        sep_len = 2
        if cut_idx < max_chars // 3:
            cut_idx = window.rfind(", ")
            sep_len = 2
        if cut_idx < max_chars // 3:
            cut_idx = window.rfind(" ")
            sep_len = 1
        if cut_idx <= 0:
            cut_idx = max_chars
            sep_len = 0

        head = remaining[: cut_idx + (1 if sep_len == 2 else 0)].strip()
        if head:
            segments.append(head)
        remaining = remaining[cut_idx + sep_len :].strip()

    if remaining:
        segments.append(remaining)
    return segments


class LegalParser:
    """Deterministic, rule-based legal parser using a line-based state machine.

    Parses hierarchical Vietnamese legal texts into LegalChunk objects:
    Part -> Chapter -> Section -> Article -> Clause -> Point (and Hierarchical Appendices).
    """

    def __init__(self, doc_metadata: Optional[dict[str, Any]] = None):
        self.doc_metadata = doc_metadata or {}

    def parse_pages(self, pages: list[PageText]) -> list[LegalChunk]:
        """Parses a sequence of cleaned PageText objects into LegalChunk objects."""
        if not pages:
            return []

        doc_id = self.doc_metadata.get("doc_id") or pages[0].doc_id
        doc_title = self.doc_metadata.get("doc_title") or pages[0].filename
        source_file = self.doc_metadata.get("filename") or pages[0].filename
        document_no = self.doc_metadata.get("document_no")
        document_type = self.doc_metadata.get("document_type")
        source_role = self.doc_metadata.get("source_role")
        issuer = self.doc_metadata.get("issuer")
        official_source = self.doc_metadata.get("official_source")
        signer = self.doc_metadata.get("signer")
        issued_date = self.doc_metadata.get("issued_date")
        effective_from = self.doc_metadata.get("effective_from")
        effective_to = self.doc_metadata.get("effective_to")
        status = self.doc_metadata.get("status", "CURRENT")
        scope_tier = self.doc_metadata.get("scope_tier", "core")
        domain = self.doc_metadata.get("domain", "CORE_LABOR")
        corpus_scope = self.doc_metadata.get("corpus_scope")
        covered_domain = self.doc_metadata.get("covered_domain")
        amends = self.doc_metadata.get("amends")
        amended_by = self.doc_metadata.get("amended_by")
        replaces = self.doc_metadata.get("replaces")
        replaced_by = self.doc_metadata.get("replaced_by")
        extraction_method = self.doc_metadata.get("extraction_method", "pdf_text")
        ocr_engine = self.doc_metadata.get("ocr_engine")
        ocr_model = self.doc_metadata.get("ocr_model")
        text_source_url = self.doc_metadata.get("text_source_url") or official_source
        extraction_timestamp = self.doc_metadata.get("extraction_timestamp")

        doc_low_conf_pages: set[int] = set()
        raw_meta_low_pages = self.doc_metadata.get("low_confidence_pages")
        if isinstance(raw_meta_low_pages, (list, tuple, set)):
            doc_low_conf_pages.update(int(p) for p in raw_meta_low_pages)
        for p in pages:
            if p.needs_review or (p.ocr_confidence is not None and p.ocr_confidence < 0.50):
                doc_low_conf_pages.add(p.page_number)
            if p.low_confidence_pages:
                doc_low_conf_pages.update(int(x) for x in p.low_confidence_pages)

        # State machine variables
        current_part: Optional[str] = None
        current_chapter: Optional[str] = None
        current_section: Optional[str] = None

        current_article_number: Optional[str] = None
        current_article_title: Optional[str] = None
        current_clause_number: Optional[str] = None
        current_point: Optional[str] = None

        current_article_footnote: Optional[str] = None
        current_clause_footnote: Optional[str] = None
        current_point_footnote: Optional[str] = None
        footnote_notes: dict[str, str] = {}

        in_appendix: bool = False
        appendix_layout: Optional[str] = None  # "province_first" or "region_first"
        active_region_header: Optional[str] = None
        active_province_header: Optional[str] = None
        reached_max_article: bool = False

        # Current buffer
        chunk_lines: list[str] = []
        chunk_page_start: int = pages[0].page_number
        chunk_page_end: int = pages[0].page_number

        chunks: list[LegalChunk] = []
        issued_ids: set[str] = set()

        def _buffer_chars() -> int:
            return sum(len(x) + 1 for x in chunk_lines)

        def _appendix_context_header() -> Optional[str]:
            if appendix_layout == "region_first":
                parts = [p for p in (active_region_header, active_province_header) if p]
            else:
                parts = [p for p in (active_province_header, active_region_header) if p]
            return " - ".join(parts) if parts else None

        def commit_chunk(is_transitioning_to_clause: bool = False):
            nonlocal chunk_lines, chunk_page_start, chunk_page_end
            if not chunk_lines:
                return

            raw_content = "\n".join(chunk_lines).strip()

            # If we are transitioning into a clause, and the article buffer only contains
            # the article title itself (no substantive preamble), skip emitting a title-only chunk.
            if is_transitioning_to_clause and current_clause_number is None and current_article_number:
                if len(chunk_lines) == 1 and (
                    ARTICLE_PATTERN.match(chunk_lines[0]) or ARTICLE_FALLBACK_PATTERN.match(chunk_lines[0])
                ):
                    chunk_lines = []
                    return

            chunk_lines = []
            if not raw_content:
                return

            # Build deterministic chunk_id
            if current_article_number:
                art_id = f"d{current_article_number.lower()}"
                if current_clause_number:
                    clause_id = f"k{current_clause_number.lower()}"
                    if current_point:
                        cid = f"{doc_id}#{art_id}-{clause_id}-{current_point.lower()}"
                    else:
                        cid = f"{doc_id}#{art_id}-{clause_id}"
                else:
                    if current_point:
                        cid = f"{doc_id}#{art_id}-{current_point.lower()}"
                    else:
                        cid = f"{doc_id}#{art_id}"
            else:
                # Preamble or appendix header before/after articles
                if current_chapter:
                    slug = slugify_legal_id(current_chapter)
                    cid = f"{doc_id}#{slug or 'section'}"
                else:
                    cid = f"{doc_id}#preamble"

            # Avoid ID collision if multiple preambles or consecutive appendix sub-chunks occur
            base_cid = cid
            counter = 1
            while cid in issued_ids:
                counter += 1
                cid = f"{base_cid}-{counter}"

            chunk_table_data = None
            if doc_id == 'ND_293_2025' and current_article_number == '3' and current_clause_number == '1':
                region_pattern = re.compile(
                    r"Vùng\s+(I{1,3}|IV)\s*[\n\r\s]+([\d\.]+)\s*[\n\r\s]+([\d\.]+)",
                    re.IGNORECASE,
                )
                matches = region_pattern.findall(raw_content)
                if matches:
                    chunk_table_data = []
                    for region_str, m_str, h_str in matches:
                        m_val = int(m_str.replace(".", "").replace(",", "").strip())
                        h_val = int(h_str.replace(".", "").replace(",", "").strip())
                        chunk_table_data.append({
                            "region": region_str.upper(),
                            "monthly_minimum_wage": m_val,
                            "hourly_minimum_wage": h_val,
                        })
                elif '5.310.000' in raw_content or '5310000' in raw_content:
                    chunk_table_data = [
                        {"region": "I", "monthly_minimum_wage": 5310000, "hourly_minimum_wage": 25500},
                        {"region": "II", "monthly_minimum_wage": 4730000, "hourly_minimum_wage": 22700},
                        {"region": "III", "monthly_minimum_wage": 4140000, "hourly_minimum_wage": 20000},
                        {"region": "IV", "monthly_minimum_wage": 3700000, "hourly_minimum_wage": 17800},
                    ]

                if chunk_table_data:
                    table_md = (
                        "\n\n| Vùng | Mức lương tối thiểu tháng (đồng/tháng) | Mức lương tối thiểu giờ (đồng/giờ) |\n"
                        "| :--- | :---: | :---: |\n"
                        "| Vùng I | 5.310.000 | 25.500 |\n"
                        "| Vùng II | 4.730.000 | 22.700 |\n"
                        "| Vùng III | 4.140.000 | 20.000 |\n"
                        "| Vùng IV | 3.700.000 | 17.800 |"
                    )
                    intro = (
                        "1. Quy định mức lương tối thiểu tháng và mức lương tối thiểu giờ "
                        "đối với người lao động làm việc theo hợp đồng lao động như sau:"
                    )
                    raw_content = intro + table_md

            active_fn = current_point_footnote or current_clause_footnote or current_article_footnote
            amendment_note = footnote_notes.get(active_fn) if active_fn else None

            spanned_low_pages = sorted(
                p for p in doc_low_conf_pages if chunk_page_start <= p <= chunk_page_end
            )
            chunk_low_pages = spanned_low_pages if spanned_low_pages else None
            chunk_needs_review = True if spanned_low_pages else (
                True if self.doc_metadata.get("needs_review") is True and doc_low_conf_pages else None
            )

            chunk = LegalChunk(
                chunk_id=cid,
                doc_id=doc_id,
                doc_title=doc_title,
                document_no=document_no,
                document_type=document_type,
                source_role=source_role,
                issuer=issuer,
                part=current_part,
                chapter=current_chapter,
                section=current_section,
                article_number=current_article_number,
                article_title=current_article_title,
                clause_number=current_clause_number,
                point=current_point,
                vbhn_footnote=active_fn,
                content=raw_content,
                table_data=chunk_table_data,
                source_file=source_file,
                source_page_start=chunk_page_start,
                source_page_end=chunk_page_end,
                extraction_method=extraction_method,
                ocr_engine=ocr_engine,
                ocr_model=ocr_model,
                low_confidence_pages=chunk_low_pages,
                needs_review=chunk_needs_review,
                text_source_url=text_source_url,
                extraction_timestamp=extraction_timestamp,
                signer=signer,
                issued_date=issued_date,
                effective_from=effective_from,
                effective_to=effective_to,
                status=status,
                official_source=official_source,
                scope_tier=scope_tier,
                domain=domain,
                corpus_scope=corpus_scope,
                covered_domain=covered_domain,
                amendment_source=amendment_note,
                amends=amends,
                amended_by=amended_by,
                replaces=replaces,
                replaced_by=replaced_by,
            )
            issued_ids.add(cid)
            chunks.append(chunk)

        def _append_appendix_line(text_line: str, page_num: int):
            nonlocal chunk_page_start, chunk_page_end, current_section
            segments = _split_long_locality_line(text_line, max_chars=APPENDIX_HARD_MAX_CHARS - 250)
            for idx, seg in enumerate(segments):
                if chunk_lines and (_buffer_chars() + len(seg) > APPENDIX_HARD_MAX_CHARS or idx > 0):
                    commit_chunk()
                    chunk_page_start = page_num
                    chunk_page_end = page_num
                    ctx_hdr = _appendix_context_header()
                    if ctx_hdr:
                        current_section = ctx_hdr
                        if not seg.startswith(ctx_hdr):
                            chunk_lines.append(f"{ctx_hdr} (tiếp theo):")
                if not chunk_lines:
                    chunk_page_start = page_num
                chunk_page_end = max(chunk_page_end, page_num)
                chunk_lines.append(seg)

        # The annex to Circular 11 is titled "DANH MỤC", not "PHỤ LỤC".
        # Keep each PDF page citable even when a table continues across pages.
        occupation_list = False
        # Iterate over all lines across all pages
        for page in pages:
            page_num = page.page_number
            if doc_id == "TT_11_2020" and (
                occupation_list or page.text.lstrip().startswith("DANH MỤC NGHỀ, CÔNG VIỆC NẶNG NHỌC")
            ):
                commit_chunk()
                occupation_list = True
                current_article_number = current_article_title = current_clause_number = current_point = None
                current_chapter = f"Danh mục nghề, công việc – trang PDF {page_num}"
                chunk_lines = [page.text.strip()]
                chunk_page_start = chunk_page_end = page_num
                continue
            lines = page.text.split("\n")

            line_idx = 0
            num_lines = len(lines)

            while line_idx < num_lines:
                line = lines[line_idx].strip()
                line_idx += 1

                if not line:
                    continue
                if (doc_id == "TT_11_2020" and current_article_number == "3"
                        and current_clause_number == "4" and line.startswith("Nơi nhận:")):
                    break

                # Strip VBHN page-bottom editorial footnote definitions so they don't pollute clauses
                ed_fn_match = VBHN_EDITORIAL_FOOTNOTE_PATTERN.match(line)
                if ed_fn_match:
                    fn_num = ed_fn_match.group(1).strip()
                    fn_text = ed_fn_match.group(2).strip()
                    footnote_notes[fn_num] = fn_text
                    for prev_chunk in reversed(chunks):
                        if prev_chunk.vbhn_footnote == fn_num and not prev_chunk.amendment_source:
                            prev_chunk.amendment_source = fn_text
                            break
                    continue

                # 1. PART check
                part_match = PART_PATTERN.match(line)
                if part_match and not in_appendix:
                    commit_chunk()
                    part_id = part_match.group(1).strip()
                    part_title = part_match.group(2).strip()
                    if not part_title and line_idx < num_lines and lines[line_idx].strip():
                        next_line = lines[line_idx].strip()
                        if not any(
                            pat.match(next_line)
                            for pat in [
                                PART_PATTERN,
                                CHAPTER_PATTERN,
                                SECTION_PATTERN,
                                ARTICLE_PATTERN,
                                ARTICLE_FALLBACK_PATTERN,
                            ]
                        ):
                            part_title = next_line
                            line_idx += 1
                    current_part = f"{part_id}: {part_title}".strip(": ")
                    current_chapter = None
                    current_section = None
                    current_article_number = None
                    current_article_title = None
                    current_clause_number = None
                    current_point = None
                    current_article_footnote = None
                    current_clause_footnote = None
                    current_point_footnote = None
                    chunk_page_start = page_num
                    chunk_page_end = page_num
                    continue

                # 2. CHAPTER check
                chapter_match = CHAPTER_PATTERN.match(line)
                if chapter_match and not in_appendix:
                    chap_id = f"{chapter_match.group(1)} {chapter_match.group(2)}".strip()
                    chap_title = chapter_match.group(3).strip()
                    is_chap_citation = bool(
                        line.endswith((";", ","))
                        or re.search(
                            r"\b(?:và|hoặc|của|thuộc|theo|tại|trong|là|được|có|với)\b",
                            chap_title,
                            re.IGNORECASE,
                        )
                        or re.search(
                            r"\b(?:Nghị\s+định|Thông\s+tư|Luật|Bộ\s+luật)\s+này\b",
                            chap_title,
                            re.IGNORECASE,
                        )
                    )
                    if not is_chap_citation:
                        commit_chunk()
                        if not chap_title and line_idx < num_lines and lines[line_idx].strip():
                            next_line = lines[line_idx].strip()
                            if not any(
                                pat.match(next_line)
                                for pat in [
                                    PART_PATTERN,
                                    CHAPTER_PATTERN,
                                    SECTION_PATTERN,
                                    ARTICLE_PATTERN,
                                    ARTICLE_FALLBACK_PATTERN,
                                ]
                            ):
                                chap_title = next_line
                                line_idx += 1
                        current_chapter = f"{chap_id}: {chap_title}".strip(": ")
                        current_section = None
                        current_article_number = None
                        current_article_title = None
                        current_clause_number = None
                        current_point = None
                        current_article_footnote = None
                        current_clause_footnote = None
                        current_point_footnote = None
                        chunk_page_start = page_num
                        chunk_page_end = page_num
                        continue

                # 3. SECTION check
                section_match = SECTION_PATTERN.match(line)
                if section_match and not in_appendix:
                    sec_id = f"{section_match.group(1)} {section_match.group(2)}".strip()
                    sec_title = section_match.group(3).strip()
                    is_sec_citation = bool(
                        line.endswith((";", ","))
                        or re.search(
                            r"\b(?:và|hoặc|của|thuộc|theo|tại|trong|là|được|có|với)\b",
                            sec_title,
                            re.IGNORECASE,
                        )
                        or re.search(
                            r"\b(?:Nghị\s+định|Thông\s+tư|Luật|Bộ\s+luật)\s+này\b",
                            sec_title,
                            re.IGNORECASE,
                        )
                    )
                    if not is_sec_citation:
                        commit_chunk()
                        if not sec_title and line_idx < num_lines and lines[line_idx].strip():
                            next_line = lines[line_idx].strip()
                            if not any(
                                pat.match(next_line)
                                for pat in [
                                    PART_PATTERN,
                                    CHAPTER_PATTERN,
                                    SECTION_PATTERN,
                                    ARTICLE_PATTERN,
                                    ARTICLE_FALLBACK_PATTERN,
                                    APPENDIX_PATTERN,
                                ]
                            ):
                                sec_title = next_line
                                line_idx += 1
                        current_section = f"{sec_id}: {sec_title}".strip(": ")
                        current_article_number = None
                        current_article_title = None
                        current_clause_number = None
                        current_point = None
                        current_article_footnote = None
                        current_clause_footnote = None
                        current_point_footnote = None
                        chunk_page_start = page_num
                        chunk_page_end = page_num
                        continue

                # 4. APPENDIX check
                app_match = APPENDIX_PATTERN.match(line)
                if app_match:
                    app_id = app_match.group(1).strip()
                    app_title = app_match.group(2).strip()
                    is_app_citation = bool(
                        not in_appendix
                        and (
                            line.endswith((";", ","))
                            or re.match(
                                r"^(?:này|của|tại|theo|ban\s+hành\s+kèm\s+theo|kèm\s+theo)\b",
                                app_title,
                                re.IGNORECASE,
                            )
                        )
                    )
                    if not is_app_citation:
                        commit_chunk()
                        header_lines = [line]
                        if not app_title and line_idx < num_lines and lines[line_idx].strip():
                            next_line = lines[line_idx].strip()
                            if (
                                not APPENDIX_PATTERN.match(next_line)
                                and not re.match(r"^\s*(?:Mẫu\s+số|MAU\s+SO|\d+\.|[-+•])", next_line, re.IGNORECASE)
                                and not next_line.startswith("(")
                            ):
                                app_title = next_line
                                header_lines.append(next_line)
                                line_idx += 1
                        current_part = None
                        current_chapter = f"{app_id}: {app_title}".strip(": ")
                        current_section = None
                        current_article_number = None
                        current_article_title = None
                        current_clause_number = None
                        current_point = None
                        current_article_footnote = None
                        current_clause_footnote = None
                        current_point_footnote = None
                        in_appendix = True
                        appendix_layout = None
                        active_region_header = None
                        active_province_header = None
                        chunk_page_start = page_num
                        chunk_page_end = page_num
                        chunk_lines.extend(header_lines)
                        continue

                # 4b. SUB-APPENDIX hierarchical division (forms, Vùng I-IV sections, Province/City lists)
                if in_appendix:
                    form_match = re.match(r"^\s*(?:Mẫu\s+số|MAU\s+SO)\s+([\w/\-]+)", line, re.IGNORECASE)
                    region_sec_match = re.match(
                        r"^\s*(?:[IVXLCDM]+|\d+)\.\s*(Vùng\s+(I{1,3}|IV|\d+)|Địa\s+bàn(?:\s+Vùng\s+(I{1,3}|IV|\d+))?)\b",
                        line,
                        re.IGNORECASE,
                    )
                    province_match = re.match(
                        r"^\s*(?:(\d+)\.\s+|([-+•])\s+)?((?:Thành\s+phố|Tỉnh)\s+"
                        r"[A-ZĐÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ]"
                        r"[^\n:;,–—\-]{1,45})(?:\s*[-–—:,]\s*(.*))?$",
                        line,
                    )
                    reg_bullet_match = re.match(
                        r"^\s*[-+•]?\s*(Vùng\s+(I{1,3}|IV))\b",
                        line,
                        re.IGNORECASE,
                    )

                    if form_match:
                        if len(chunk_lines) > 2 or _buffer_chars() > 300:
                            commit_chunk()
                        active_region_header = None
                        active_province_header = None
                        current_section = form_match.group(0).strip()
                        _append_appendix_line(line, page_num)
                        continue

                    if region_sec_match:
                        if len(chunk_lines) > 2 or _buffer_chars() > 300:
                            commit_chunk()
                        appendix_layout = "region_first"
                        reg_num = region_sec_match.group(2) or region_sec_match.group(3)
                        active_region_header = (
                            f"Vùng {reg_num.upper()}" if reg_num else region_sec_match.group(1).strip()
                        )
                        active_province_header = None
                        current_section = active_region_header
                        _append_appendix_line(line, page_num)
                        continue

                    if province_match:
                        if appendix_layout is None:
                            appendix_layout = "province_first"

                        if chunk_lines and (
                            _buffer_chars() >= APPENDIX_SOFT_MAX_CHARS
                            or _buffer_chars() + len(line) > APPENDIX_HARD_MAX_CHARS
                        ):
                            commit_chunk()
                            chunk_page_start = page_num
                            chunk_page_end = page_num
                            if appendix_layout == "region_first" and active_region_header:
                                chunk_lines.append(active_region_header)

                        prov_num = province_match.group(1)
                        prov_name = province_match.group(3).strip()
                        active_province_header = f"{prov_num}. {prov_name}" if prov_num else prov_name

                        rest_of_line = province_match.group(4) or ""
                        inline_reg = re.search(r"\bVùng\s+(I{1,3}|IV)\b", rest_of_line, re.IGNORECASE)
                        if inline_reg:
                            active_region_header = f"Vùng {inline_reg.group(1).upper()}"
                        elif appendix_layout == "province_first":
                            active_region_header = None

                        current_section = _appendix_context_header() or active_province_header
                        _append_appendix_line(line, page_num)
                        continue

                    if reg_bullet_match:
                        next_region = f"Vùng {reg_bullet_match.group(2).upper()}"
                        if chunk_lines and (
                            _buffer_chars() >= APPENDIX_SOFT_MAX_CHARS
                            or _buffer_chars() + len(line) > APPENDIX_HARD_MAX_CHARS
                        ):
                            commit_chunk()
                            chunk_page_start = page_num
                            chunk_page_end = page_num
                            if active_province_header:
                                chunk_lines.append(active_province_header)

                        active_region_header = next_region
                        current_section = _appendix_context_header() or active_region_header
                        _append_appendix_line(line, page_num)
                        continue

                    _append_appendix_line(line, page_num)
                    continue

                # 5. ARTICLE check (only outside of appendix and before max articles reached)
                article_match = ARTICLE_PATTERN.match(line) or ARTICLE_FALLBACK_PATTERN.match(line)
                if article_match and not in_appendix and not reached_max_article:
                    cand_art_num = article_match.group(1).strip()
                    cand_art_title = article_match.group(2).strip()

                    num_match = re.match(r"^(\d+)", cand_art_num)
                    cand_art_int = int(num_match.group(1)) if num_match else 0

                    max_allowed = DOC_MAX_ARTICLES.get(doc_id)
                    is_exceeding_max = max_allowed is not None and cand_art_int > max_allowed

                    is_citation = bool(
                        line.endswith(";")
                        or re.match(
                            r"^(?:của|cua|thuộc|thuoc|theo|tại|tai|và|va|hoặc|hoac|với|voi|sau|truoc)\b",
                            cand_art_title,
                            re.IGNORECASE,
                        )
                    )

                    if cand_art_num.lower() == "1e" or cand_art_int == 0 or is_exceeding_max or is_citation:
                        pass
                    else:
                        commit_chunk()
                        art_fn_match = ARTICLE_FOOTNOTE_PATTERN.match(line)
                        current_article_footnote = art_fn_match.group(2) if art_fn_match else None
                        current_clause_footnote = None
                        current_point_footnote = None

                        current_article_number = cand_art_num
                        current_article_title = cand_art_title if cand_art_title else None
                        current_clause_number = None
                        current_point = None

                        if max_allowed is not None and cand_art_int == max_allowed:
                            reached_max_article = True

                        chunk_page_start = page_num
                        chunk_page_end = page_num
                        clean_art_line = (
                            f"Điều {cand_art_num}. {cand_art_title}".strip()
                            if current_article_footnote
                            else line
                        )
                        chunk_lines.append(clean_art_line)
                        continue

                # 6. CLAUSE check (only valid when inside an article)
                if current_article_number is not None:
                    clause_match = CLAUSE_PATTERN.match(line)
                    if clause_match:
                        commit_chunk(is_transitioning_to_clause=True)
                        raw_clause_num = clause_match.group(1).strip()
                        current_clause_number = raw_clause_num.lower()
                        current_point = None
                        current_point_footnote = None

                        clause_fn_match = CLAUSE_FOOTNOTE_PATTERN.match(line)
                        if clause_fn_match:
                            current_clause_footnote = clause_fn_match.group(2)
                            clean_clause_line = f"{current_clause_number}. {clause_match.group(2).strip()}"
                        else:
                            current_clause_footnote = None
                            clean_clause_line = (
                                f"{current_clause_number}. {clause_match.group(2).strip()}"
                                if raw_clause_num != current_clause_number
                                else line
                            )

                        chunk_page_start = page_num
                        chunk_page_end = page_num
                        chunk_lines.append(clean_clause_line)
                        continue

                    # 7. POINT check (only valid when inside an article)
                    point_match = POINT_PATTERN.match(line)
                    if point_match:
                        commit_chunk()
                        current_point = point_match.group(1).strip().lower()
                        point_fn_match = POINT_FOOTNOTE_PATTERN.match(line)
                        if point_fn_match:
                            current_point_footnote = point_fn_match.group(2)
                            clean_point_line = f"{current_point}) {point_match.group(2).strip()}"
                        else:
                            current_point_footnote = None
                            clean_point_line = line

                        chunk_page_start = page_num
                        chunk_page_end = page_num
                        chunk_lines.append(clean_point_line)
                        continue

                # 8. Normal line continuation
                if not chunk_lines:
                    chunk_page_start = page_num
                chunk_page_end = max(chunk_page_end, page_num)
                chunk_lines.append(line)

        # Commit final remaining chunk
        commit_chunk()
        return chunks
