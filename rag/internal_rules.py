"""Exact statutory dependencies for registration and commencement of workplace rules."""
from __future__ import annotations

import re
from collections.abc import Callable, Collection
from datetime import date

from rag.conversational import fold_vietnamese
from rag.legal_time import assess_source, query_event_time


def registration_request(query: str) -> bool:
    q = fold_vietnamese(query)
    return "noi quy" in q and any(k in q for k in (
        "hieu luc", "co quan", "cap tinh", "cap xa", "cap huyen", "o dau", "noi nao", "uy quyen",
    ))


def evidence_ids(query: str) -> tuple[str, ...]:
    """An interval straddling a change cannot use the new rule for its old part."""
    q = fold_vietnamese(query)
    if not any(k in q for k in ("dang ky", "co quan", "cap tinh", "cap xa", "cap huyen", "uy quyen", "o dau", "noi nao")):
        return ("VBHN_18_2026#d121",)
    event = query_event_time(query)
    delegated = "VBHN_18_2026#d119-k5" if event.end < date(2025, 7, 1) else "ND_129_2025#d67"
    ids = ("VBHN_18_2026#d119-k1", delegated, "VBHN_18_2026#d121")
    if "bang van ban" in q or re.search(r"(?:thoi han|may ngay|bao nhieu ngay).{0,28}(?:ban hanh|dang ky)|ke tu ngay ban hanh", q):
        ids += ("VBHN_18_2026#d118-k1", "VBHN_18_2026#d119-k2")
    return ids


def source_gap(query: str, lookup: Callable[[str], dict | None]) -> str | None:
    if not registration_request(query):
        return None
    event = query_event_time(query)
    if event.error:
        return event.error
    required = evidence_ids(query)
    if len(required) > 1 and event.start < date(2025, 7, 1) <= event.end:
        return "Cần ngày đăng ký nội quy cụ thể: khoảng thời gian bạn nêu đi qua mốc thay đổi thẩm quyền 01/07/2025."
    for cid in required:
        source = lookup(cid)
        if not source or not assess_source(source, event)[0]:
            return (
                "Chưa đủ nguồn đã kiểm chứng có hiệu lực tại thời điểm bạn hỏi để xác định thẩm quyền hoặc hiệu lực nội quy. "
                "Cần bổ sung văn bản áp dụng tại thời điểm này, kể cả văn bản gia hạn hoặc thay thế nếu có; "
                "chưa thể kết luận cấp xã được hoặc không được đăng ký."
            )
    return None


def workplace_rules_topic(query: str, lookup: Callable[[str], dict | None]):
    from rag.statutory_lookup import LookupTopic

    q = fold_vietnamese(query)
    if "noi quy" not in q or re.search(r"sa thai|xu ly ky luat|xu phat|muc phat|boi thuong|tranh chap|khieu nai|"
                                      r"khoi kien|ho so (?:can|gom)|giay to|noi dung (?:nao|gi|chu yeu)|to chuc dai dien", q):
        return None
    if registration_request(query):
        if source_gap(query, lookup):
            return None
        ids = evidence_ids(query)
        answer = grounded_answer(query, ids)
        if answer:
            return LookupTopic("internal_rule_registration", "", (), answer, applicability_query=query, exact_chunk_ids=ids)
    elif "bang van ban" in q and re.search(r"bat buoc|co (?:can|phai)|phai (?:lap|ban hanh)|bao nhieu (?:nguoi|lao dong)", q):
        return LookupTopic("written_workplace_rules", "", (),
                           "Khi sử dụng **từ 10 người lao động trở lên**, công ty phải ban hành nội quy lao động bằng văn bản "
                           "theo khoản 1 Điều 118 Bộ luật Lao động. Nếu sử dụng dưới 10 người, công ty vẫn phải thỏa thuận "
                           "với người lao động về kỷ luật lao động và trách nhiệm vật chất trong hợp đồng. Việc ban hành "
                           "nội quy bằng văn bản ở trường hợp này là tùy chọn theo khoản 1 Điều 69 Nghị định 145/2020/NĐ-CP.",
                           applicability_query=query, exact_chunk_ids=("VBHN_18_2026#d118-k1", "ND_145_2020#d69-k1"))
    return None


def grounded_answer(query: str, owned: Collection[str]) -> str | None:
    if not registration_request(query) or not set(evidence_ids(query)).issubset(owned):
        return None
    event = query_event_time(query)
    if event.error or event.start < date(2021, 1, 1):
        return None
    commencement = (
        "Theo Điều 121 Bộ luật Lao động, với người sử dụng dưới 10 lao động ban hành nội quy bằng văn bản, "
        "thời điểm có hiệu lực do người sử dụng lao động quyết định trong nội quy. "
        "Đối với nội quy thuộc diện phải đăng ký, nội quy có hiệu lực sau 15 ngày kể từ ngày cơ quan có thẩm quyền "
        "nhận được đầy đủ hồ sơ đăng ký; chỉ vừa nộp hồ sơ chưa làm nội quy có hiệu lực ngay."
    )
    if len(evidence_ids(query)) == 1:
        return commencement
    historical = event.end < date(2025, 7, 1)
    if not historical and (event.start < date(2025, 7, 1) or event.end > date(2027, 2, 28)):
        return None
    delegation = (
        "Đối với thời điểm bạn hỏi trước ngày 01/07/2025, khoản 5 Điều 119 cho phép cơ quan chuyên môn "
        "về lao động thuộc UBND cấp tỉnh ủy quyền cho cơ quan chuyên môn về lao động thuộc UBND cấp huyện "
        "thực hiện đăng ký, căn cứ điều kiện cụ thể."
        if historical else
        "Theo Điều 67 Nghị định 129/2025/NĐ-CP, cơ quan chuyên môn thực hiện nhiệm vụ về lĩnh vực nội vụ "
        "thuộc UBND cấp xã thực hiện đăng ký trong trường hợp được cơ quan chuyên môn thực hiện nhiệm vụ "
        "về lĩnh vực nội vụ thuộc UBND cấp tỉnh ủy quyền. Không phải mọi cấp xã đều tự động có thẩm quyền; "
        "cần kiểm tra việc ủy quyền tại địa phương nơi đăng ký."
    )
    return (
        "Theo khoản 1 Điều 119 Bộ luật Lao động, người sử dụng từ 10 người lao động trở lên phải đăng ký "
        "nội quy lao động tại cơ quan chuyên môn về lao động thuộc UBND cấp tỉnh nơi đăng ký kinh doanh. "
        + ("Theo khoản 1 Điều 118, nội quy phải bằng văn bản khi sử dụng từ 10 người lao động trở lên. "
           "Khoản 2 Điều 119 yêu cầu nộp hồ sơ trong **10 ngày kể từ ngày ban hành** nội quy. "
           if "VBHN_18_2026#d119-k2" in owned else "")
        + delegation + "\n\n"
        "Đối với nội quy thuộc diện phải đăng ký, nội quy không có hiệu lực ngay khi vừa nộp hồ sơ. Điều 121 quy định nội quy có hiệu lực sau "
        "15 ngày kể từ ngày cơ quan có thẩm quyền nhận được đầy đủ hồ sơ đăng ký. Với người sử dụng "
        "dưới 10 lao động ban hành nội quy bằng văn bản, thời điểm có hiệu lực do người sử dụng lao động "
        "quyết định trong nội quy."
    )
