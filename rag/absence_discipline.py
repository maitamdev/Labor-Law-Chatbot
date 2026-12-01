"""Apply the dismissal-for-absence rules to a documented mixed-reason absence."""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import replace

from rag.conversational import fold_vietnamese
from rag.legal_time import query_event_time
from rag.penalty_common import BOUNDARY
from rag.statutory_lookup import DECREE, LABOR, LookupTopic

_WORDS = {"mot": 1, "hai": 2, "ba": 3, "bon": 4, "nam": 5, "sau": 6, "bay": 7}
_COUNT = r"(\d{1,2}|mot|hai|ba|bon|nam|sau|bay)"
_SICK_DAYS = _COUNT + r" ngay (?:dau(?: tien)?|trong so do|(?=(?:phai )?(?:nhap vien|nam vien|dieu tri|bi om)))\b"
_OTHER_DAYS = _COUNT + r" ngay (?:con lai|khac|(?=(?:tu y |tu )?nghi (?:viec rieng|khong phep)))\b"


def _count(pattern: str, text: str) -> int | None:
    match = re.search(pattern, text)
    if not match:
        return None
    value = match[1]
    return int(value) if value.isdigit() else _WORDS[value]


def _mixed_absence_days(text: str, total: int | None) -> str:
    sick = _count(r"\b" + _SICK_DAYS, text)
    personal = _count(r"\b" + _OTHER_DAYS, text)
    if not total or not sick or not personal or sick + personal != total:
        return ""

    # Restrict facts to the two corresponding episodes, so that a certificate
    # or a denial for another absence cannot decide the count.
    episodes = re.split(r"\b" + _OTHER_DAYS, text, maxsplit=1)
    first = re.split(r"\b" + _SICK_DAYS, episodes[0], maxsplit=1)[-1]
    rest = episodes[-1]
    if not re.search(r"nhap vien|nam vien|dieu tri|cap cuu|bi om|bi benh", first):
        return ""
    if not re.search(r"viec (?:rieng|ca nhan)|khong co ly do chinh dang", rest[:170]):
        return ""
    documented = bool(re.search(r"(?:giay|xac nhan).{0,40}(?:benh vien|co so kham|co so y te)|"
                                r"benh vien.{0,30}(?:cap giay|xac nhan)", first))
    disputed = re.search(r"(?:khong|chua|thieu|tu choi).{0,26}(?:giay|xac nhan)|giay gia|"
                         r"khong hop le|khong dung|chi (?:xac nhan|ghi)|khac ngay|giay hen|"
                         r"chi (?:co|cho|mot|1) ngay|chua duoc xac minh", first)
    admitted = bool(re.search(r"khong (?:co )?ly do chinh dang", rest[:170]))
    if documented and not disputed and admitted and not re.search(r"gia su|gia mao|neu |\b(?:vo|chong|con|me|cha) (?:bi om|nhap vien|nam vien)", first):
        days = (f"**Chỉ {personal} ngày** trong {total} ngày vắng mặt được tính là tự ý bỏ việc không có lý do chính đáng. "
                f"Người lao động đã có xác nhận y tế cho {sick} ngày nghỉ do ốm. ")
        if personal < 5:
            days += (f"Vì vậy, công ty không đủ căn cứ sa thải chỉ dựa vào {personal} ngày này. ")
        else:
            days += "Cần đối chiếu ngày làm việc và khoảng thời gian cộng dồn trước khi quyết định có đạt ngưỡng hay không. "
    else:
        days = (f"Nếu đủ xác nhận cho {sick} ngày nghỉ do bản thân hoặc thân nhân bị ốm và {personal} ngày còn lại "
                f"đều là ngày tự ý nghỉ không có lý do chính đáng, công ty chỉ được tính {personal} ngày. "
                f"Bạn cần đối chiếu ngày điều trị ghi trên giấy của cơ sở khám, chữa bệnh có thẩm quyền với lịch làm việc. "
                "Nếu giấy chỉ xác nhận một phần thời gian, hãy xét riêng lý do của từng ngày còn lại. ")
    return days


def absence_discipline_topics(query: str, *, applicability_query: str = "") -> list[LookupTopic]:
    """Resolve each absence issue from the applicable provisions, even without an exact count."""
    text = fold_vietnamese(query)
    employer_termination = re.search(
        r"(?:cong ty|nguoi su dung lao dong|doanh nghiep|sep) (?:co |duoc |co quyen |muon |da |dinh )*"
        r"(?:don phuong cham dut|cho (?:toi |em |nhan vien )?thoi viec|duoi viec)|bi duoi viec", text)
    if "sa thai" not in text and not employer_termination:
        return []
    if "don phuong cham dut" in text and not re.search(r"sa thai|ky luat|duoi viec|rai rac|cong don|phat|cat luong|tru luong", text):
        return []
    unexcused = re.search(r"\b(?:vang mat|bo viec|tu y nghi|tu nghi|nghi khong phep|"
                          r"nghi viec rieng (?:ma )?khong (?:xin phep|duoc (?:duyet|dong y)|co ly do))\b", text)
    protected_leave = re.search(r"nghi (?:viec rieng|phep|hang nam)|(?:duoc |da )(?:dong y|duyet|chap thuan)", text)
    if not unexcused and (protected_leave or not re.search(r"\bnghi \d+ ngay\b", text)):
        return []
    employer_remedy = re.search(r"(?:cong ty|doanh nghiep|nguoi su dung lao dong) (?:co |se )?(?:phai )?boi thuong|"
                                r"(?:tien|khoan) boi thuong (?:do|vi) (?:bi )?sa thai|nhan (?:toi|em|lai) (?:tro lai |lai )?lam viec", text)
    court_deadline = re.search(r"(?:thoi hieu|thoi han) (?:yeu cau toa an|khoi kien)", text)
    if (("boi thuong" in text and not employer_remedy) or ("thoi hieu" in text and not court_deadline)
            or ("don phuong" in text and not employer_termination)):
        return []
    if re.search(r"mang thai|co thai|co bau|dang bau|thai san|nuoi con|tam giam|tam giu|chua thanh nien|"
                 r"thoi hieu (?:ky luat|xu ly)|boi thuong (?:tai san|thiet hai vat chat)|tro cap|"
                 r"tai nan lao dong|bao hiem|truy cuu|tai pham|trom cap|thiet hai bao nhieu|"
                 r"toa an nao|ho so|an phi|thu tuc khoi kien|ngay phep|thuong tet|"
                 r"quay lai lam viec|tham quyen|xu phat|phat hanh chinh|tang ca|luong lam them|"
                 r"tham o|co y gay thuong tich|bi mat kinh doanh|quay roi|nguoi khac|luat nuoc ngoai|"
                 r"dinh cong|thu viec|ngung viec|tam dinh chi|nghi om dau huong|nghi duong thai|"
                 r"\b(?:19\d{2}|20[01]\d|2020)\b", text):
        return []
    questions = [fold_vietnamese(s) for s in re.findall(r"[^.!?\n]+\?", query)]
    if any(not re.search(r"sa thai|ky luat|tru |cat luong|khoan phat|hoa giai|khoi kien|kien |may ngay|bao nhieu ngay|"
                         r"duoc tinh|lam vay|dung luat|hop phap|boi thuong|nhan lai lam viec|duoi viec|don phuong cham dut|thoi viec|bao truoc", q) for q in questions):
        return []
    total = _count(r"\b(?:vang mat|bo viec|nghi viec|tu y nghi|vang|nghi) (?:khong phep |tong cong )?"
                   + _COUNT + r" ngay\b", text)
    days = _mixed_absence_days(text, total)
    if not days:
        if total and total < 5:
            days = (f"Nếu chỉ xét {total} ngày nghỉ đã nêu thì công ty chưa thể sa thải vì tự ý bỏ việc, "
                    "ngay cả khi toàn bộ những ngày đó đều không có lý do chính đáng. ")
        elif total:
            days = (f"Công ty chỉ có thể xét sa thải nếu trong {total} ngày nghỉ đã nêu, số ngày tự ý bỏ việc "
                    "không có lý do chính đáng đạt ngưỡng luật định trong cùng khoảng thời gian. ")
        else:
            days = "Công ty phải xác định những ngày người lao động có lịch làm việc nhưng tự ý nghỉ không có lý do chính đáng. "
        days += ("Ngày nghỉ do bản thân hoặc thân nhân bị ốm có xác nhận của cơ sở khám, chữa bệnh có thẩm quyền "
                 "được coi là có lý do chính đáng. Hãy đối chiếu các ngày vắng mặt trên bảng chấm công với lý do và giấy tờ của từng ngày. ")
    days += ("Theo khoản 4 Điều 125 Bộ luật Lao động, căn cứ sa thải này đòi hỏi người lao động tự ý bỏ việc "
             "không có lý do chính đáng đủ 5 ngày cộng dồn trong 30 ngày hoặc 20 ngày cộng dồn trong 365 ngày, "
             "tính từ ngày đầu tiên tự ý bỏ việc.")
    if "noi quy" in text and re.search(r"phe duyet|duoc duyet|xin duyet", text):
        days += " Quy định duyệt nghỉ nội bộ không làm mất lý do chính đáng đã được luật công nhận."
    parts = [LookupTopic("Số ngày được tính và căn cứ sa thải", "", (), days,
                         exact_chunk_ids=(f"{LABOR}#d125-k4",))]
    if re.search(r"(?:dang|trong thoi gian) (?:nghi om|nghi dieu duong)", text):
        parts.append(LookupTopic("Thời điểm được xử lý kỷ luật", "", (),
            "Nếu tại thời điểm công ty định xử lý kỷ luật, người lao động vẫn đang nghỉ ốm đau hoặc điều dưỡng, "
            "điểm a khoản 4 Điều 122 Bộ luật Lao động cấm công ty xử lý kỷ luật trong thời gian đó. "
            "Khi người lao động trở lại, công ty vẫn phải xét riêng lý do của từng ngày nghỉ, thời hiệu và thủ tục "
            "trước khi quyết định kỷ luật.", exact_chunk_ids=(f"{LABOR}#d122-k4", f"{LABOR}#d123-k1", f"{LABOR}#d123-k2")))
    if employer_termination:
        parts.append(LookupTopic("Công ty đơn phương chấm dứt hợp đồng", "", (),
            "Nếu công ty chọn đơn phương chấm dứt hợp đồng vì người lao động tự ý bỏ việc, điểm e khoản 1 Điều 36 "
            "đòi hỏi ít nhất **5 ngày làm việc liên tục** không có lý do chính đáng. Khi đáp ứng điều kiện đó, "
            "khoản 3 Điều 36 cho phép công ty chấm dứt mà không cần báo trước. Nếu người lao động nghỉ rải rác "
            "và chưa đủ 5 ngày làm việc liên tục thì công ty không thể dùng lý do này để đơn phương chấm dứt hợp đồng. "
            "Hãy xem công ty ghi hình thức nào trong quyết định và đối chiếu lịch làm việc giữa các ngày vắng mặt.",
            exact_chunk_ids=(f"{LABOR}#d36-k1-e", f"{LABOR}#d36-k3")))
    procedure = re.search(r"(?:thong bao|moi|to chuc|khong|cuoc|tien hanh|bien ban) hop|hop (?:xu ly|ky luat)|thu tuc (?:sa thai|ky luat)|trinh tu", text)
    if not procedure and re.search(r"chung minh (?:duoc )?loi|nghia vu chung minh|ai phai chung minh", text):
        parts.append(LookupTopic("Ai phải chứng minh lỗi?", "", (),
            "Công ty phải chứng minh người lao động có lỗi trước khi xử lý kỷ luật. Trong trường hợp tự ý bỏ việc, "
            "công ty phải xác minh cả số ngày vắng mặt và lý do nghỉ (điểm a khoản 1 Điều 122 Bộ luật Lao động).",
            exact_chunk_ids=(f"{LABOR}#d122-k1-a", f"{LABOR}#d125-k4")))
    if procedure:
        no_meeting = re.search(r"khong (?:he |to chuc |tien hanh |mo )?hop(?: ky luat)?\b", text)
        hearing = ("**Quyết định sa thải sai thủ tục** nếu công ty ra quyết định mà bỏ qua cuộc họp xử lý kỷ luật. "
                   if no_meeting else "Công ty phải tổ chức họp xử lý kỷ luật trước khi quyết định sa thải. ")
        if (no_meeting and re.search(r"(?:da |ky |ban hanh )quyet dinh sa thai", text)
                and not re.search(r"gia su|neu (?:cong ty|giam doc)|du kien", text)):
            hearing = "**Quyết định sa thải sai thủ tục.** Công ty đã ra quyết định mà bỏ qua cuộc họp xử lý kỷ luật. "
        hearing += ("Công ty phải chứng minh lỗi và thông báo cuộc họp trước ít nhất 5 ngày làm việc cho người lao động "
                    "và tổ chức đại diện người lao động tại cơ sở mà người đó là thành viên. Người lao động có quyền "
                    "tự bào chữa hoặc nhờ người bào chữa. Cuộc họp phải được lập biên bản "
                    "(khoản 1 Điều 122 Bộ luật Lao động và khoản 2, 3 Điều 70 Nghị định 145/2020/NĐ-CP).")
        parts.append(LookupTopic("Thủ tục xử lý kỷ luật", "", (), hearing, exact_chunk_ids=(
            f"{LABOR}#d122-k1", f"{DECREE}#d70-k2", f"{DECREE}#d70-k3")))
    salary = re.search(r"\b(?:tru|cat|khau tru)\b.{0,70}\b(?:luong|trieu)\b", text)
    if salary:
        # Keep the amount as stated, without folding decimal separators.
        amount = re.search(r"\b(?:trừ|cắt|khấu trừ) (?:thêm )?(\d+(?:[.,]\d+)?\s*(?:triệu|nghìn|ngàn)(?: đồng)?)", query, re.I)
        fine = amount[1] if amount else "khoản tiền này"
        pay = (f"Nếu công ty trừ {fine} từ lương đã kiếm được để phạt việc tự ý nghỉ, việc trừ lương là trái luật. "
               "Khoản 2 Điều 127 Bộ luật Lao động cấm dùng phạt tiền hoặc cắt lương thay việc xử lý kỷ luật. "
               "Người lao động có thể yêu cầu công ty hoàn trả số tiền đã trừ để phạt. "
               "Khoản phạt này khác với tiền lương tính theo số ngày thực tế đã làm việc.")
        if re.search(r"(?:noi dung|ghi|ly do) (?:la )?phat (?:tu y|nghi|bo viec)", text):
            pay = (f"**Công ty phải hoàn trả {fine} đã trừ để phạt người lao động.** Bảng lương ghi rõ lý do trừ tiền là phạt nghỉ việc. "
                   "Khoản 2 Điều 127 Bộ luật Lao động cấm dùng phạt tiền hoặc cắt lương thay việc xử lý kỷ luật. "
                   "Đây là khoản trừ thêm vào lương của những ngày đã làm việc.")
        ids = [f"{LABOR}#d127-k2"]
        event = query_event_time(applicability_query or query)
        if event.explicit and not event.error and event.start >= BOUNDARY:
            pay += (" Điểm d khoản 4 Điều 25 Nghị định 283/2026/NĐ-CP quy định biện pháp buộc công ty "
                    "trả lại khoản đã thu hoặc trả đủ tiền lương khi dùng tiền phạt thay kỷ luật.")
            ids.extend(("ND_283_2026#d25-k3-c", "ND_283_2026#d25-k4-d"))
        parts.append(LookupTopic("Khoản tiền bị trừ", "", (), pay, exact_chunk_ids=tuple(ids)))
    if "hoa giai" in text or re.search(r"khoi kien|kien (?:cong ty|ra toa)|ra toa", text):
        parts.append(LookupTopic("Hòa giải trước khi khởi kiện", "", (),
            "**Người lao động có thể khởi kiện trực tiếp tranh chấp sa thải tại Tòa án** và yêu cầu hủy quyết định. "
            "Điểm a khoản 1 Điều 188 Bộ luật Lao động miễn thủ tục hòa giải bắt buộc đối với tranh chấp về xử lý "
            "kỷ luật bằng hình thức sa thải. Người lao động nên giữ quyết định sa thải, bảng chấm công, giấy xác nhận "
            "của bệnh viện và bảng lương để chứng minh các yêu cầu của mình.",
            exact_chunk_ids=(f"{LABOR}#d188-k1",)))
    if employer_remedy:
        parts.append(LookupTopic("Quyền lợi khi bị sa thải trái pháp luật", "", (),
            "Nếu công ty sa thải trái pháp luật, Điều 73 Nghị định 145/2020/NĐ-CP dẫn chiếu nghĩa vụ tại Điều 41 Bộ luật Lao động. "
            "Công ty phải nhận người lao động trở lại, trả lương và đóng BHXH, BHYT, BHTN cho thời gian người lao động không được làm việc, "
            "đồng thời trả thêm ít nhất **2 tháng tiền lương theo hợp đồng**. Nếu người lao động không muốn trở lại, "
            "cần xét thêm trợ cấp thôi việc theo Điều 46. Nếu công ty không muốn nhận lại và người lao động đồng ý, "
            "hai bên còn thỏa thuận khoản bồi thường thêm ít nhất bằng 2 tháng tiền lương theo hợp đồng. "
            "Muốn tính số tiền cụ thể, cần biết lương theo hợp đồng, thời gian không được làm việc và hai bên có tiếp tục hợp đồng hay không.",
            exact_chunk_ids=(f"{DECREE}#d73", f"{LABOR}#d41-k1", f"{LABOR}#d41-k2", f"{LABOR}#d41-k3", f"{LABOR}#d46-k1")))
    if court_deadline:
        parts.append(LookupTopic("Thời hiệu yêu cầu Tòa án giải quyết", "", (),
            "Người lao động có **1 năm kể từ ngày phát hiện hành vi mà mình cho rằng xâm phạm quyền, lợi ích hợp pháp** "
            "để yêu cầu Tòa án giải quyết. Theo khoản 3 và khoản 4 Điều 190 Bộ luật Lao động, nếu người yêu cầu chứng minh "
            "được sự kiện bất khả kháng, trở ngại khách quan hoặc lý do khác theo luật khiến họ không thể yêu cầu đúng hạn, "
            "thời gian có trở ngại đó được loại khi tính thời hiệu.",
            exact_chunk_ids=(f"{LABOR}#d190-k3", f"{LABOR}#d190-k4")))
    return parts


def _followup_request(query: str) -> tuple[str, str] | None:
    forms = (
        (r"(?:co (?:bat buoc |can |phai )*|bat buoc (?:phai )?)hoa giai(?: truoc(?: khi khoi kien)?)? khong",
         "Hòa giải trước khi khởi kiện", "Có bắt buộc hòa giải trước khi khởi kiện không?"),
        (r"(?:thoi hieu|thoi han) khoi kien (?:la )?bao lau",
         "Thời hiệu yêu cầu Tòa án giải quyết", "Thời hiệu khởi kiện là bao lâu?"),
        (r"(?:cong ty (?:co |phai )*boi thuong (?:bao nhieu|gi|khong)|(?:khoan |tien )?boi thuong thi sao)",
         "Quyền lợi khi bị sa thải trái pháp luật", "Công ty phải bồi thường bao nhiêu?"),
    )
    text = re.sub(r"^(?:(?:vay|the|con|truong hop nay|trong truong hop nay|toi|em) )+", "", fold_vietnamese(query))
    for pattern, title, request in forms:
        if re.fullmatch(pattern, text):
            return title, request
    return None


def absence_followup(query: str, previous_queries: Iterable[str]) -> LookupTopic | None:
    """Follow consecutive related questions back to the most recent factual case."""
    followup = _followup_request(query)
    if not followup:
        return None
    title, request = followup
    previous_query = next((q for q in previous_queries if not _followup_request(q)), "")
    if not previous_query:
        return None
    source_query = previous_query
    event = query_event_time(previous_query)
    if event.error:
        if event.start >= event.end or (event.start.year, event.start.month) != (event.end.year, event.end.month):
            return None
        source_query = f"tháng {event.start.month}/{event.start.year}"
    for part in absence_discipline_topics(previous_query + "\n" + request, applicability_query=source_query):
        if part.key == title:
            return replace(part, applicability_query=source_query)
    return None
