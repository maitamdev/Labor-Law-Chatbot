"""Select and apply the relevant condition for a claim of unemployment allowance."""
from __future__ import annotations

import re
from dataclasses import replace

from rag.benefit_evidence import benefit_request
from rag.context_builder import ContextBuilder
from rag.conversational import fold_vietnamese
from rag.statutory_lookup import LookupTopic, _has_separate_requests, complete_topic_context
from rag.unemployment_insurance import DECREE, LAW


def job_search_notice(query: str, builder: ContextBuilder) -> LookupTopic | None:
    q = fold_vietnamese(query)
    if (not re.search(r"tro cap that nghiep|huong bhtn", q) or not re.search(r"thong bao|bao cao|khai bao", q)
            or not re.search(r"tim (?:kiem )?viec(?: lam)?", q)
            or re.search(r"uy quyen|om dau|thai san|mien|ngoai le|thien tai|ngay nao|mau so|"
                         r"ho so|viec lam moi|doi lich|chuyen noi|gioi thieu|tu choi viec|nop muon", q)):
        return None
    parts = [s for s in query.split("?") if s.strip()]
    if len(parts) > 2 or len(parts) == 2 and not re.match(
            r"(?:neu|khi|truong hop|con neu) .{0,45}(?:khong|chua|quen|bo lo|tre)", fold_vietnamese(parts[1])):
        return None
    ids = (LAW + "#d40-k1", LAW + "#d41-k2", LAW + "#d41-k3", LAW + "#d41-k4-đ", DECREE + "#d21-k1")
    topic = LookupTopic("unemployment_job_search", "", (), "", applicability_query=query, exact_chunk_ids=ids)
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    rules = {b.chunk_id: " ".join(b.content.split()) for b in context.evidence_blocks}
    consecutive = re.search(r"trong (\d+) tháng liên tục", rules[ids[3]])
    if (not consecutive or "hằng tháng" not in rules[ids[0]] or "không được bảo lưu" not in rules[ids[1]]
            or "vẫn còn thời gian hưởng" not in rules[ids[2]] or "Cổng Dịch vụ công Quốc gia" not in rules[ids[4]]):
        return None
    guide = ("### 1. Thông báo tìm việc hằng tháng\n\n"
             "Khi đang hưởng trợ cấp thất nghiệp, mỗi tháng bạn phải thông báo việc tìm kiếm việc làm cho tổ chức "
             "dịch vụ việc làm công nơi bạn đang hưởng trợ cấp. Bạn có thể thông báo trực tiếp hoặc qua Cổng Dịch vụ "
             "công Quốc gia (khoản 1 Điều 40 Luật Việc làm và khoản 1 Điều 21 Nghị định 374/2025/NĐ-CP).\n\n"
             "### 2. Nếu bạn bỏ một kỳ thông báo\n\n"
             "Bạn bị **tạm dừng hưởng trợ cấp**. Bạn không được nhận tiền cho thời gian tạm dừng và thời gian này "
             "không được bảo lưu. Nếu vẫn còn thời gian hưởng, bạn được tiếp tục nhận trợ cấp khi thực hiện lại việc "
             "thông báo (khoản 2 và khoản 3 Điều 41 Luật Việc làm).\n\n"
             f"Nếu bạn bỏ thông báo **{int(consecutive[1])} tháng liên tục**, bạn bị chấm dứt hưởng trợ cấp "
             "(điểm đ khoản 4 Điều 41).")
    return replace(topic, guide=guide)


def benefit_payment(query: str, builder: ContextBuilder) -> LookupTopic | None:
    """Read the operative payment clause and apply a stated contribution period once."""
    request = benefit_request(query)
    if not request or request.benefit != "unemployment" or request.purpose not in {"amount", "duration"}:
        return None
    q = request.question
    if (_has_separate_requests(query) or re.search(r"bao luu|da (?:tung )?huong|dang huong|dong lai|"
            r"tung (?:nhan|linh)|con lai|tai nan|ho tro hoc|lai suat|muc dong|dieu kien|chuyen noi|"
            r"(?:chua|khong) (?:dong|tham gia)|tu nguyen|truoc nam|duoc (?:bao nhieu|may) ngay", q)):
        return None
    pool = (builder._corpus_cache or {}).get("benefit_headings", {}).get(request.benefit, ())
    hits = request.heading_candidates(pool, 1)
    clause = 1 if request.purpose == "amount" else 2
    cid = LAW + f"#d39-k{clause}"
    if not hits or hits[0]["chunk_id"] != cid:
        return None
    implementing_id = DECREE + "#d15-k1"
    ids = (cid, implementing_id) if clause == 1 else (cid,)
    topic = LookupTopic("unemployment_benefit_payment", "", (), "", applicability_query=query, exact_chunk_ids=ids)
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    rules = {b.chunk_id: " ".join(b.content.split()) for b in context.evidence_blocks}
    if clause == 1:
        from rag.output_validator import extract_monetary_amounts_vnd
        if extract_monetary_amounts_vnd(query):
            return None  # The user supplied a wage and may need an individual calculation.
        rate = re.search(r"bằng (\d+)% mức bình quân .+? của (\d+) tháng", rules[cid])
        cap = re.search(r"tối đa không quá (\d+) lần mức lương tối thiểu tháng theo vùng", rules[cid])
        if not rate or not cap or "gián đoạn đóng bảo hiểm thất nghiệp" not in rules[implementing_id]:
            return None
        formula = (f"Mỗi tháng, người đủ điều kiện hưởng trợ cấp thất nghiệp được nhận **{int(rate[1])}% mức "
                   f"bình quân tiền lương của {int(rate[2])} tháng đóng BHTN gần nhất** trước khi nghỉ việc.")
        ceiling = (f"Mức thực nhận tối đa bằng **{int(cap[1])} lần mức lương tối thiểu tháng theo vùng** "
                   "áp dụng tại tháng cuối cùng đóng BHTN (khoản 1 Điều 39 Luật Việc làm).")
        interrupted = (f"Nếu quá trình đóng bị gián đoạn, bạn lấy {int(rate[2])} tháng gần nhất thực sự "
                       "có đóng BHTN để tính bình quân (khoản 1 Điều 15 Nghị định 374/2025/NĐ-CP).")
        parts = (ceiling, formula, interrupted) if re.search(r"muc tran|vuot tran|gioi han", q) else (formula, interrupted, ceiling)
        return replace(topic, guide="\n\n".join(parts))

    scale = re.search(r"cứ đóng đủ (\d+) tháng đến đủ (\d+) tháng thì được hưởng (\d+) tháng.+?"
                      r"đủ thêm (\d+) tháng thì được hưởng thêm (\d+) tháng.+?tối đa (\d+) tháng", rules[cid])
    if not scale:
        return None
    minimum, base_end, base, interval, increment, maximum = map(int, scale.groups())
    periods = re.findall(r"(?:dong (?:bhtn |bao hiem that nghiep )?(?:(?:du|duoc|tong cong) )?(\d+) (thang|nam)"
                         r"|(\d+) (thang|nam) (?:da )?dong (?:bhtn|bao hiem that nghiep))\b", q)
    if len(periods) > 1 or re.search(r"\b\d+ nam (?:va )?\d+ thang|\b(?:hon|tren|khoang|gan|chua du) \d+", q):
        return None
    explanation = (f"Theo khoản 2 Điều 39 Luật Việc làm, nếu đủ các điều kiện hưởng, người đã đóng BHTN "
                   f"từ {minimum} đến {base_end} tháng được hưởng {base} tháng trợ cấp. Sau đó, cứ đóng thêm đủ "
                   f"{interval} tháng thì được hưởng thêm {increment} tháng. Tổng thời gian hưởng tối đa là {maximum} tháng.")
    if periods:
        a, b, c, d = periods[0]
        months = int(a or c) * (12 if (b or d) == "nam" else 1)
        if months < minimum:
            lead = f"Với {months} tháng đóng BHTN, bạn chưa đạt mức tối thiểu {minimum} tháng để hưởng trợ cấp."
        else:
            payable = min(maximum, base + max(0, months - base_end) // interval * increment)
            lead = f"Nếu {months} tháng đóng BHTN này chưa dùng để hưởng và bạn đủ điều kiện, bạn được hưởng **{payable} tháng trợ cấp thất nghiệp**."
        explanation = lead + "\n\n" + explanation
    return replace(topic, guide=explanation)


def claim_paperwork(query: str, builder: ContextBuilder) -> LookupTopic | None:
    q = fold_vietnamese(query)
    if "tro cap that nghiep" not in q or _has_separate_requests(query):
        return None
    if not re.search(r"ho so|giay to|quyet dinh|chi tra", q) or re.search(
            r"nuoc ngoai|cong an|bo quoc phong|bao luu|rut ho so|chuyen noi huong|mat so|giai the|pha san", q):
        return None
    if (re.search(r"nop (?:thay|ho)|uy quyen|nho nguoi|gui (?:qua )?buu", q)
            and re.search(r"om dau|bi om|thai san|tai nan|hoa hoan|thien tai|dich benh", q)):
        topic = LookupTopic("unemployment_filing_proxy", "", (), "", applicability_query=query,
                            exact_chunk_ids=(DECREE + "#d14-k2-b",))
        context = complete_topic_context(builder, topic, query)
        if not context:
            return None
        rule = " ".join(context.evidence_blocks[0].content.split())
        cases = re.search(r"nếu thuộc một trong các trường hợp sau: (.+?)\. Ngày nộp", rule)
        if not cases:
            return None
        items = [s.strip() for s in cases[1].split(";")]
        return replace(topic, guide="Bạn có thể **ủy quyền cho người khác nộp thay hoặc gửi hồ sơ qua bưu chính** "
                       "nếu thuộc một trong các trường hợp tại điểm b khoản 2 Điều 14 Nghị định 374/2025/NĐ-CP.\n\n"
                       + "\n\n".join(f"{i}. {item[0].upper() + item[1:]}." for i, item in enumerate(items, 1)))
    if (re.search(r"bao (?:nhieu|lau)|may ngay|thoi han", q)
            and re.search(r"chi tra|xem xet|trinh quyet dinh", q)):
        pay = "chi tra" in q
        cid = DECREE + ("#d16-k2" if pay else "#d16-k1")
        topic = LookupTopic("unemployment_processing_time", "", (), "", applicability_query=query, exact_chunk_ids=(cid,))
        context = complete_topic_context(builder, topic, query)
        if not context:
            return None
        rule = " ".join(context.evidence_blocks[0].content.split())
        end = re.search(r"trong thời hạn (\d+) ngày làm việc kể từ ngày ([^,.]+)", rule)
        if not end:
            return None
        action = ("Cơ quan BHXH chi trả trợ cấp thất nghiệp" if pay else
                  "Tổ chức dịch vụ việc làm công xem xét và trình Giám đốc Sở Nội vụ quyết định")
        return replace(topic, guide=f"{action} **trong {int(end[1])} ngày làm việc** kể từ ngày {end[2].rstrip('.')}. "
                       f"Khoản {2 if pay else 1} Điều 16 Nghị định 374/2025/NĐ-CP quy định thời hạn này.")
    request = benefit_request(query)
    if not request or request.purpose != "dossier" or not re.search(r"giay to|bao gom|gom nhung|can chuan bi", q):
        return None
    pool = (builder._corpus_cache or {}).get("benefit_headings", {}).get(request.benefit, ())
    candidates = request.heading_candidates(pool, 1)
    if not candidates or candidates[0]["chunk_id"] != DECREE + "#d14-k1":
        return None
    ids = tuple(DECREE + suffix for suffix in ("#d14-k1-a", "#d14-k1-b", "#d14-k1-c", "#d14-k2-a"))
    topic = LookupTopic("unemployment_claim_documents", "", (), "", applicability_query=query, exact_chunk_ids=ids)
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    rules = {b.chunk_id: b.content for b in context.evidence_blocks}
    form = re.search(r"Mẫu số (\d+)", rules[ids[0]])
    if (not form or "quyết định thôi việc" not in rules[ids[1]] or "Sổ bảo hiểm xã hội" not in rules[ids[2]]
            or "bản chụp" not in rules[ids[3]]):
        return None
    return replace(topic, guide="Theo khoản 1 Điều 14 Nghị định 374/2025/NĐ-CP, hồ sơ nộp trực tiếp gồm ba phần.\n\n"
                   f"1. **Đơn đề nghị hưởng trợ cấp thất nghiệp** theo Mẫu số {form[1]}.\n\n"
                   "2. **Một giấy tờ xác nhận chấm dứt việc làm**, chẳng hạn hợp đồng đã hết hạn, quyết định thôi việc, "
                   "quyết định sa thải hoặc thỏa thuận chấm dứt hợp đồng. Bạn có thể dùng bản chính, bản sao có chứng thực, "
                   "bản sao kèm bản chính để đối chiếu hoặc bản điện tử theo quy định.\n\n"
                   "3. **Sổ BHXH**, trong đó cơ quan BHXH xác nhận quá trình đóng bảo hiểm thất nghiệp.\n\n"
                   "Nếu nộp qua Cổng Dịch vụ công Quốc gia, bạn gửi bản chụp bản chính, bản chụp bản sao có chứng thực "
                   "hoặc bản điện tử của giấy tờ xác nhận việc chấm dứt, theo điểm a khoản 2 Điều 14.")


def termination_premise(query: str) -> str:
    q = fold_vietnamese(query)
    if not re.search(r"tro cap that nghiep|huong bhtn", q) or re.search(
            r"bao truoc|boi thuong|xu phat|co trai (?:phap )?luat|co dung (?:phap )?luat|"
            r"bi cho nghi|bi sa thai|cong ty.{0,20}(?:don phuong|cham dut)|thu tuc|bao luu|"
            r"(?:khong|chua) (?:he |phai |bi )?(?:tu y |don phuong )?(?:nghi viec|cham dut)|"
            r"chua (?:du tuoi|dap ung)|khong dap ung", q):
        return ""
    if re.search(r"(?:tu y )?nghi viec trai (?:phap )?luat|(?:nguoi lao dong|toi|em) don phuong cham dut.{0,28}trai (?:phap )?luat", q):
        return "unlawful"
    if re.search(r"(?<!chua )(?<!khong )du dieu kien (?:de )?huong luong huu", q) and "nghi viec" in q:
        return "pension"
    return ""


def benefit_eligibility(query: str, builder: ContextBuilder) -> LookupTopic | None:
    q = fold_vietnamese(query)
    if (not re.search(r"tro cap that nghiep|huong bhtn", q) or _has_separate_requests(query)
            or re.search(r"bao luu|muc huong|bao nhieu tien|bao nhieu lan|giam dinh|nuoc ngoai", q)):
        return None
    ground = termination_premise(query)
    if ground:
        ids = (LAW + "#d38-k1-a",)
    elif re.search(r"(?:viec lam moi|hop dong lao dong moi|ky hop dong moi)", q) and "ho so" in q and re.search(r"bhxh bat buoc|bao hiem xa hoi bat buoc", q):
        ground, ids = "new_job", (LAW + "#d38-k1-d",)
    elif re.search(r"qua (?:\d+|ba) thang|han nop|nop (?:muon|tre)", q) and "ho so" in q:
        ground, ids = "filing", (LAW + "#d38-k1-c", DECREE + "#d14-k2-a")
    elif re.search(r"thang dong|thoi gian dong|thang truoc khi|\d+ thang dong", q) and re.search(
            r"bao nhieu|toi thieu|it nhat|dieu kien|khac khong", q) and not re.search(r"luong|thoi gian huong|bao lau duoc nhan", q):
        ground, ids = "months", (LAW + "#d38-k1-b",)
    else:
        return None
    topic = LookupTopic("unemployment_eligibility", "", (), "", applicability_query=query, exact_chunk_ids=ids)
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    rule = " ".join(context.evidence_blocks[0].content.split())
    if ground in {"unlawful", "pension"}:
        condition = ("đơn phương chấm dứt hợp đồng lao động trái pháp luật" if ground == "unlawful"
                     else "nghỉ việc khi đủ điều kiện hưởng lương hưu")
        if condition not in rule:
            return None
        guide = (f"**Không.** Nếu bạn {condition}, bạn không đủ điều kiện nhận trợ cấp thất nghiệp cho lần "
                 "nghỉ việc này. Điểm a khoản 1 Điều 38 Luật Việc làm loại trừ trường hợp này.")
    elif ground == "months":
        ordinary = re.search(r"từ đủ (\d+) tháng trở lên trong thời gian (\d+) tháng", rule)
        short = re.search(r"từ đủ (\d+) tháng đến dưới (\d+) tháng thì phải đóng đủ (\d+) tháng trở lên trong thời gian (\d+) tháng", rule)
        if not ordinary or not short:
            return None
        guide = (f"1. **Trường hợp thông thường**, bạn cần đóng BHTN ít nhất **{int(ordinary[1])} tháng trong "
                 f"{ordinary[2]} tháng** trước khi chấm dứt hợp đồng hoặc chấm dứt làm việc.\n\n"
                 f"2. **Nếu hợp đồng lao động có thời hạn từ đủ {int(short[1])} tháng đến dưới {short[2]} tháng**, "
                 f"bạn cần đóng ít nhất **{short[3]} tháng trong {short[4]} tháng** trước khi chấm dứt hợp đồng.\n\n"
                 "Đây là điều kiện về thời gian đóng tại điểm b khoản 1 Điều 38 Luật Việc làm.")
    elif ground == "filing":
        period = re.search(r"trong thời hạn (\d+) tháng kể từ ngày chấm dứt", rule)
        extra = context.evidence_blocks[1].content
        if not period or "kể từ ngày có xác nhận của cơ quan có thẩm quyền" not in extra:
            return None
        guide = (f"Bạn phải nộp đủ hồ sơ **trong {int(period[1])} tháng kể từ ngày chấm dứt hợp đồng hoặc chấm dứt làm việc**. "
                 "Nếu đã quá thời hạn áp dụng, bạn không đủ điều kiện hưởng trợ cấp thất nghiệp cho lần nghỉ việc này "
                 "(điểm c khoản 1 Điều 38 Luật Việc làm). Với doanh nghiệp không có khả năng đóng BHTN thuộc diện "
                 "được cơ quan có thẩm quyền xác nhận, thời hạn được tính từ ngày có xác nhận "
                 "(điểm a khoản 2 Điều 14 Nghị định 374/2025/NĐ-CP).")
    else:
        period = re.search(r"Trong thời hạn (\d+) ngày làm việc kể từ ngày nộp đủ hồ sơ", rule)
        if not period or "có việc làm và thuộc đối tượng tham gia bảo hiểm xã hội bắt buộc" not in rule:
            return None
        guide = (f"Nếu bạn có việc làm mới và thuộc diện tham gia BHXH bắt buộc **trong {period[1]} ngày làm việc "
                 "kể từ ngày nộp đủ hồ sơ**, bạn không đủ điều kiện hưởng trợ cấp thất nghiệp theo hồ sơ này "
                 "(điểm d khoản 1 Điều 38 Luật Việc làm).")
    return replace(topic, guide=guide)
