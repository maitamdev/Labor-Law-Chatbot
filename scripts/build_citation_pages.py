"""Locate provisions in the exact PDF editions supplied by Vietnamese public authorities."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import cast
from urllib.parse import urlsplit

import pymupdf
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.metadata_registry import VERIFIED_METADATA
from config.settings import PRODUCTION_CORPUS_PATH
from scripts.download_labor_laws import create_session

GAZETTE = "https://congbao.chinhphu.vn/van-ban/"
PUBLICATIONS = {
    "VBHN_18_2026": "van-ban-hop-nhat-so-18-vbhn-vpqh-468971",
    "L_45_2019": "luat-so-45-2019-qh14-30232",
    "ND_145_2020": "nghi-dinh-so-145-2020-nd-cp-32732",
    "ND_12_2022": "nghi-dinh-so-12-2022-nd-cp-36716",
    "ND_293_2025": "nghi-dinh-so-293-2025-nd-cp-46568",
    "ND_337_2025": "nghi-dinh-so-337-2025-nd-cp-467931",
    "TT_08_2026": "thong-tu-so-08-2026-tt-bnv-469695",
    "ND_135_2020": "nghi-dinh-so-135-2020-nd-cp-32525",
    "ND_161_2026": "nghi-dinh-so-161-2026-nd-cp-469550",
    "ND_73_2024": "nghi-dinh-so-73-2024-nd-cp-42169",
    "ND_118_2021": "nghi-dinh-so-118-2021-nd-cp-36385",
    "L_41_2024": "luat-so-41-2024-qh15-42576",
    "ND_74_2024": "nghi-dinh-so-74-2024-nd-cp-42170",
    "ND_276_2026": "nghi-dinh-so-276-2026-nd-cp-470044",
    "ND_39_2016": "nghi-dinh-so-39-2016-nd-cp-19831",
    "ND_176_2025": "nghi-dinh-so-176-2025-nd-cp-45409",
    "ND_24_2018": "nghi-dinh-so-24-2018-nd-cp-26043",
    "ND_10_2024": "nghi-dinh-so-10-2024-nd-cp-41263",
    "ND_35_2022": "nghi-dinh-so-35-2022-nd-cp-37238",
    "NQ_66_18_2026": "nghi-quyet-so-6618-2026-nq-cp-469585",
}
# These editions come directly from public authorities. A replaced PDF must be reviewed again.
PUBLISHED_PDFS = {
    "TT_10_2020": (
        "https://tthc.hue.gov.vn/upload/images/vbqp/VanBanGoc_TT%2010%202020%20BL%C4%90TBXH.pdf",
        "b2b7e891bec31090825b93cd4e3d582cb4c779d34aca5e32e5234d9023efc853",
    ),
    "TT_12_2025": (
        "https://dinre.mae.gov.vn/noidung/Lists/VBQPPL/Attachments/1905/Th%C3%B4ng%20t%C6%B0-12-2025-TT-BNV.pdf",
        "4d4370d19d9d2fa447bf04d8566560c8d6058c5d0e18ea9ad87db21afb5b4072",
    ),
    "VBHN_04_BNV_2026": (
        "https://datafiles.chinhphu.vn/cpp/files/vbpq/2026/01/04-vbhn-bnv.pdf",
        "d8fed8a2e500a6a936b818220a17b570cbf2be0e488278f36ffcda82906fdd43",
    ),
    "VBHN_05_BNV_2026": (
        "https://datafiles.chinhphu.vn/cpp/files/vbpq/2026/01/05-vbhn-bnv.pdf",
        "c17fcded73dc0b20f23893391721fd2215bad8026226fd593b22ea45159e1f15",
    ),
    "VBHN_06_BNV_2026": (
        VERIFIED_METADATA["VBHN_06_BNV_2026"]["official_source"],
        "5ea8855a043b10df3a1601a5096d5f0a1d154a1e486b1f2b318cf81e5148ac30",
    ),
    "NQ_28_2026": (
        "https://datafiles.chinhphu.vn/cpp/files/vbpq/2026/4/nq28phattrienvanhoa.pdf",
        "831e6178d646ca551b51b7cd706b2ea56992df18689227ae1ced8b30bde08e4c",
    ),
}
HEADING = re.compile(r"^[ \t]*(?:Điều\s+(\d+[a-zđ]?)\s*[.:]|(Phụ lục [IVX]+)[ \t]*$)\s*", re.M | re.I)
# Two excerpts use descriptive titles. Match the full heading printed in the Gazette.
PRINTED_TITLES = {
    ("ND_24_2018", "7"): "Thời hiệu khiếu nại",
    ("ND_35_2022", "73"): (
        "Sửa đổi, bổ sung Nghị định số 145/2020/NĐ-CP ngày 14 tháng 12 năm 2020 của Chính phủ "
        "quy định chi tiết và hướng dẫn thi hành một số điều của Bộ luật Lao động về điều kiện "
        "lao động và quan hệ lao động như sau"
    ),
}
# Visually checked against the numbered headings of the pinned image-only circular.
TT_12_ARTICLE_PAGES = (1, 2, 2, 3, 4, 4, 6, 7, 7, 10, 11, 11, 12, 12, 13, 14, 17, 17, 19, 19, 20)


def normalized(text: str) -> str:
    text = unicodedata.normalize("NFC", text).casefold().replace("ƣ", "ư")
    return " ".join(re.findall(r"\w+", text))


def gazette_pdfs(client, url, document_no):
    landing = client.get(url, timeout=(5, 20))
    landing.raise_for_status()
    soup = BeautifulSoup(landing.content, "html.parser")
    heading = soup.find("h1")
    if not heading or not re.search(r"(?<![\w/])" + re.escape(document_no) + r"(?![\w/-])",
                                    heading.get_text(" ", strip=True), re.I):
        raise ValueError(f"Không khớp số văn bản {document_no}")
    volumes = list(dict.fromkeys(url for tag in soup.select("a.itemtep[data-href]")
                                 if isinstance(url := tag.get("data-href"), str)))
    if not volumes:
        raise ValueError(f"Thiếu PDF Công báo cho {document_no}")
    for pdf_url in volumes:
        parsed = urlsplit(pdf_url)
        if parsed.scheme != "https" or parsed.netloc != "congbaocdn.chinhphu.vn":
            raise ValueError(f"Nguồn PDF chưa xác minh cho {document_no}")
    return volumes


def index_article_pages(client, doc_id: str, titles: dict[str, str]):
    meta = VERIFIED_METADATA[doc_id]
    pinned = PUBLISHED_PDFS.get(doc_id)
    if pinned:
        volumes = [pinned[0]]
    else:
        landing = GAZETTE + PUBLICATIONS[doc_id] + ".htm" if doc_id in PUBLICATIONS else meta["official_source"]
        volumes = gazette_pdfs(client, landing, meta["document_no"])
    candidates = defaultdict(set)
    for volume, pdf_url in enumerate(volumes):
        response = client.get(pdf_url, timeout=(5, 30))
        response.raise_for_status()
        if pinned and hashlib.sha256(response.content).hexdigest() != pinned[1]:
            raise ValueError(f"Bản PDF của {doc_id} đã thay đổi, cần đối chiếu lại số trang")
        if doc_id == "TT_12_2025":
            articles = {str(n): page for n, page in enumerate(TT_12_ARTICLE_PAGES, 1) if str(n) in titles}
            return [{"pdf": pdf_url, "articles": articles}]
        with pymupdf.open(stream=response.content, filetype="pdf") as pdf:
            texts = [unicodedata.normalize("NFC", cast(str, page.get_text("text"))) for page in pdf]
            for page_index, text in enumerate(texts):
                for match in HEADING.finditer(text):
                    number = match[1] or "Phụ lục " + match[2].split()[-1].upper()
                    title = titles.get(number)
                    if not title:
                        continue
                    title = normalized(PRINTED_TITLES.get((doc_id, number)) or title)
                    tail = text[match.end():match.end() + 700]
                    if len(tail) < 700 and page_index + 1 < len(texts):
                        tail += " " + re.sub(r"^\s*\d+\s*\n", "", texts[page_index + 1][:700])
                    # Gazette footnote numbers can be attached to the last word in the text layer.
                    if re.match(re.escape(title) + r"(?:\b|\d+\b)", normalized(tail)):
                        candidates[number].add((volume, page_index + 1))
                if doc_id == "NQ_66_18_2026" and "Phụ lục I.4" in titles and re.search(
                    r"(?m)^\s*D\. LĨNH VỰC VIỆC LÀM\s+I\. Không thực hiện quy định tại khoản 5 Điều 28", text
                ):
                    candidates["Phụ lục I.4"].add((volume, page_index + 1))
    pages = defaultdict(dict)
    for number, locations in candidates.items():
        if len(locations) == 1:
            volume, page = next(iter(locations))
            pages[volume][number] = page
    if not pages:
        raise ValueError(f"Không đối chiếu được tiêu đề điều nào cho {doc_id}")
    return [{"pdf": volumes[idx], "articles": articles} for idx, articles in sorted(pages.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    supported = sorted(doc for doc, meta in VERIFIED_METADATA.items()
                       if doc in PUBLISHED_PDFS or doc in PUBLICATIONS or str(meta.get("official_source") or "").startswith(GAZETTE))
    parser.add_argument("--documents", nargs="+", default=supported, choices=supported,
                        help="Documents to include in the output. The default rebuilds all supported Gazette editions.")
    args = parser.parse_args()
    titles = defaultdict(lambda: defaultdict(set))
    with PRODUCTION_CORPUS_PATH.open(encoding="utf-8") as corpus:
        for line in corpus:
            row = json.loads(line)
            if row.get("article_number") and row.get("article_title"):
                title = normalized(row["article_title"])
                if title:
                    titles[row["doc_id"]][str(row["article_number"])].add(title)
    result = {}
    with create_session() as client:
        for doc_id in args.documents:
            unique_titles = {number: next(iter(names)) for number, names in titles[doc_id].items() if len(names) == 1}
            result[doc_id] = index_article_pages(client, doc_id, unique_titles)
            print(doc_id, sum(len(v["articles"]) for v in result[doc_id]), flush=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output.parent, delete=False) as pending:
        temporary = Path(pending.name)
    try:
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
