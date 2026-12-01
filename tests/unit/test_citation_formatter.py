# -*- coding: utf-8 -*-
"""Unit test suite verifying citation formatters and URL security."""
from ui.components.citation_card import _safe_official_url
from ui.utils.formatting import format_provision_badge


def test_archived_citations_resolve_the_gazette_edition_and_document_sources():
    from config.citation_sources import citation_links
    from config.metadata_registry import VERIFIED_METADATA
    from ui.components.citation_card import displayed_links

    for doc_id, meta in VERIFIED_METADATA.items():
        source, _ = citation_links(doc_id, meta["document_no"], None)
        assert source and source == (meta.get("public_lookup_url") or meta["official_source"]), doc_id
    circular = VERIFIED_METADATA["TT_10_2020"]
    assert "146696" in circular["official_source"]
    assert citation_links("TT_10_2020", circular["document_no"], 3)[0].endswith("iVanBan=3740")
    current = displayed_links({"chunk_id": "VBHN_18_2026#d112-k1", "article": "112",
                               "source_url": "https://example.test/stale", "deep_link_url": "https://example.test/old"})
    assert "217002" in current[0] and "468971" in current[1] and "#page=" in current[1]
    old = citation_links("L_45_2019", "45/2019/QH14", 139)
    assert old[0] != current[0] and "30232" in old[1]
    assert citation_links("ND_145_2020", "", 115)[1] != citation_links("ND_145_2020", "", 1)[1]
    assert not citation_links("unknown", "", 112, "https://unverified.example")[0]


def test_safe_official_url():
    assert _safe_official_url("https://congbao.chinhphu.vn/document") == "https://congbao.chinhphu.vn/document"
    assert not _safe_official_url("javascript:alert(1)")
    assert not _safe_official_url("https://evil.site/doc")


def test_assembly_sources_and_exact_pdf_links_for_annexes_and_scanned_circular():
    from app.admin_service import official_source
    from config.citation_sources import citation_links
    from ui.components.approved_layout import _render_citation_provision

    assembly = "https://quochoi.vn/tintuc/Pages/tin-hoat-dong-cua-quoc-hoi.aspx?ItemID=103147"
    assert official_source(assembly) == _safe_official_url(assembly) == assembly
    assert not _safe_official_url("https://quochoi.vn.example.org/document")
    assert citation_links("TT_12_2025", "", "15")[1].endswith("#page=13")
    assert citation_links("VBHN_04_BNV_2026", "", "6")[1].endswith("#page=6")
    annex = {"doc_id": "NQ_66_18_2026", "article": "Phụ lục I.4"}
    html = _render_citation_provision(annex, [])
    assert "#page=253" in html and "Phụ lục I.4" in html and "Điều Phụ lục" not in html
    assert not citation_links("NQ_66_18_2026", "", "Phụ lục II.4")[1]


def test_format_provision_badge():
    badge = format_provision_badge("Điều 21", "Bộ luật Lao động 2019")
    assert "Điều 21" in badge
    assert "BLLĐ 2019" in badge or "Bộ luật" in badge
