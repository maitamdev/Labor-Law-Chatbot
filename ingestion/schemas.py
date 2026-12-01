from __future__ import annotations

from typing import Any, Optional

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator


class PageText(BaseModel):
    """Schema representing raw extracted text from a single PDF page."""
    model_config = ConfigDict(frozen=True)

    doc_id: str = Field(..., description="Unique document ID from manifest (e.g. TT_10_2020)")
    filename: str = Field(..., description="PDF file name")
    page_number: int = Field(..., ge=1, description="Page number (1-indexed)")
    text: str = Field(..., description="Raw text extracted from this page")
    ocr_confidence: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Average OCR confidence score (0.0-1.0) if extracted via OCR",
    )
    needs_review: bool = Field(
        default=False,
        description="True when OCR confidence < 0.50 or page quality gate flags manual review",
    )
    low_confidence_pages: Optional[tuple[int, ...]] = Field(
        default=None,
        description="1-indexed low-confidence OCR page numbers recorded for the document",
    )


class LegalChunk(BaseModel):
    """Schema representing a structured legal chunk (Article, Clause, Point, or Appendix)."""
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    chunk_id: str = Field(..., description="Deterministic unique ID: e.g. VBHN_18_2026#d25-k1-a")

    # Document-level metadata
    doc_id: str = Field(..., description="Document identifier matching manifest")
    doc_title: str = Field(..., description="Official title of the legal document")
    document_no: Optional[str] = Field(default=None, description="Document number e.g. 10/2020/TT-BLĐTBXH")
    document_type: Optional[str] = Field(default=None, description="Type of document e.g. Thông tư, Nghị định, Luật")
    source_role: Optional[str] = Field(
        default=None,
        description="Normative source role e.g. FRAMEWORK_LAW, IMPLEMENTING_DECREE, TECHNICAL_GUIDANCE, SANCTION_SOURCE",
    )
    issuer: Optional[str] = Field(default=None, description="Issuing agency or authority")

    # Structural legal hierarchy
    part: Optional[str] = Field(default=None, description="Part / Phần (e.g. PHẦN THỨ NHẤT)")
    chapter: Optional[str] = Field(default=None, description="Chapter / Chương (e.g. Chương II)")
    section: Optional[str] = Field(default=None, description="Section / Mục (e.g. Mục 1)")

    # Legal unit markers
    article_number: Optional[str] = Field(default=None, description="Article number e.g. 25 or 25a")
    article_title: Optional[str] = Field(default=None, description="Title of the article e.g. Thời gian thử việc")
    clause_number: Optional[str] = Field(default=None, description="Clause / Khoản number e.g. 1, 2, 8a")
    point: Optional[str] = Field(default=None, description="Point / Điểm letter e.g. a, b, c")
    vbhn_footnote: Optional[str] = Field(
        default=None,
        description="Consolidated VBHN superscript footnote marker stripped from heading/clause (e.g. '55' from '8a.55')",
    )

    # Body content
    content: str = Field(..., min_length=1, description="Normalized substantive text content of the chunk")
    retrieval_text: Optional[str] = Field(
        default=None,
        description="Enriched retrieval text for BM25 and dense vector indexing",
    )
    table_data: Optional[Any] = Field(default=None, description="Structured table data if chunk contains a table")

    # Provenance & Source Metadata
    source_file: Optional[str] = Field(default=None, description="Source filename (None for official portal text-native records)")
    source_page_start: Optional[int] = Field(
        default=0,
        ge=0,
        description="Starting page in source document (1-indexed for PDFs, 0 or None for text-native portals)",
    )
    source_page_end: Optional[int] = Field(
        default=0,
        ge=0,
        description="Ending page in source document (1-indexed for PDFs, 0 or None for text-native portals)",
    )
    extraction_method: str = Field(
        default="pdf_text",
        description="Method used to extract text: official_text, pdf_text, local_ocr",
    )
    ocr_engine: Optional[str] = Field(default=None, description="OCR engine name e.g. rapidocr-onnxruntime")
    ocr_model: Optional[str] = Field(default=None, description="OCR model name e.g. PP-OCRv4_mobile")
    low_confidence_pages: Optional[list[int]] = Field(
        default=None,
        description="1-indexed page numbers with OCR average confidence < 0.50",
    )
    needs_review: Optional[bool] = Field(
        default=None,
        description="True when OCR confidence < 0.50 requires human review",
    )
    text_source_url: Optional[str] = Field(default=None, description="Direct URL of the source page or text portal")
    extraction_timestamp: Optional[str] = Field(default=None, description="ISO-8601 UTC timestamp of extraction")
    metadata_backfill_at: Optional[str] = Field(
        default=None,
        description="ISO-8601 UTC timestamp when verified metadata registry fields were backfilled",
    )

    # Validity & Source metadata (from verified manifest / metadata only, otherwise None)
    signer: Optional[str] = Field(default=None, description="Signer / Người ký xác thực")
    issued_date: Optional[str] = Field(default=None, description="Promulgation / issuance date (YYYY-MM-DD)")
    effective_from: Optional[str] = Field(default=None, description="Effective date (YYYY-MM-DD) if verified")
    effective_to: Optional[str] = Field(default=None, description="Expiry date (YYYY-MM-DD) if verified")
    status: Optional[str] = Field(
        default="UNKNOWN",
        validation_alias=AliasChoices("status", "legal_status"),
        description="Validity status: CURRENT, PARTIALLY_EFFECTIVE, REPEALED, HISTORICAL",
    )
    official_source: Optional[str] = Field(default=None, description="Official portal URL or verified source")

    # Phase 5G - Extended Scope & Domain Metadata
    scope_tier: Optional[str] = Field(default="core", description="Scope tier: core, extended, or extended_wave2")
    domain: Optional[str] = Field(
        default="CORE_LABOR",
        description="Legal domain: CORE_LABOR, SOCIAL_INSURANCE, RETIREMENT, UNEMPLOYMENT_INSURANCE, FOREIGN_WORKER, etc.",
    )
    corpus_scope: Optional[str] = Field(default=None, description="Corpus scope: FULL_TEXT or SCOPED_EXCERPT")
    covered_domain: Optional[str] = Field(default=None, description="Covered sub-domain for scoped statutes")
    amendment_source: Optional[str] = Field(default=None, description="Specific amending law/decree note for consolidated clauses")
    amends: Optional[str] = Field(default=None, description="Document amended by this doc")
    amended_by: Optional[str] = Field(default=None, description="Document amending this doc")
    provision_effective_from: Optional[str] = None
    provision_effective_to: Optional[str] = None
    provision_status: Optional[str] = None
    temporal_verified: bool = False
    replaces: Optional[str] = Field(default=None, description="Document replaced by this doc")
    replaced_by: Optional[str] = Field(default=None, description="Document replacing this doc")

    @model_validator(mode="before")
    @classmethod
    def _normalize_legacy_status_alias(cls, data: Any) -> Any:
        if isinstance(data, dict) and "legal_status" in data:
            normalized = dict(data)
            legacy_status = normalized.pop("legal_status")
            if normalized.get("status") is None and legacy_status is not None:
                normalized["status"] = legacy_status
            return normalized
        return data

    @field_validator("source_page_start", "source_page_end", mode="before")
    @classmethod
    def _reject_bool_and_non_int_page_numbers(cls, value: Any) -> Any:
        if value is None:
            return value
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("Page number must be an integer")
        return value

    @field_validator("needs_review", mode="before")
    @classmethod
    def _strict_optional_bool(cls, value: Any) -> Any:
        if value is not None and not isinstance(value, bool):
            raise ValueError("needs_review must be a boolean")
        return value

    @property
    def legal_status(self) -> Optional[str]:
        """Backward-compatible accessor for legacy callers reading `chunk.legal_status`."""
        return self.status
