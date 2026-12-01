"""Complete source-backed answers for unambiguous statutory lookups.

The catalogue maps topics to provisions, never to generated legal answers. All
numbers, conditions and quotations come from the active corpus. Personal cases,
mixed topics and incomplete sources continue through the reasoning pipeline.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from decimal import Decimal

from rag.answer_presentation import issue_heading
from rag.context_builder import ContextBuilder, FormattedContext
from rag.conversational import fold_vietnamese
from rag.evidence_mapper import EvidenceBlock, statutory_sort_key
from rag.query_processor import (
    QUESTION_END,
    asks_family_leave,
    asks_if_conditions_change,
    contrasting_job_assignments,
    employee_initiates_exit,
    employer_ends_employment,
    numbered_questions,
)
from rag.statutory_constraints import EMPLOYER_NO_NOTICE_GUIDE, EMPLOYER_NO_NOTICE_IDS, P_RESTORE_CONTRACTED_JOB
from rag.statutory_reference import (
    INSURANCE,
    LABOR,
    parse_requested_provision,
    requested_list_title,
    unique_title_scope,
)

DECREE = "ND_145_2020"


@dataclass(frozen=True)
class LookupTopic:
    key: str
    pattern: str
    # Empty clause tuple means the complete article, including every point.
    provisions: tuple[tuple[str, int | str, tuple[int | str, ...]], ...]
    guide: str
    applicability_query: str = ""
    exact_chunk_ids: tuple[str, ...] = ()
    inline_provisions: bool = False
    requested_reference: str = ""
    clarification: str = ""
    required_clause_points: tuple[tuple[str, str], ...] = ()
    source_note: str = ""


_CONTRACT = r"(?:hop dong lao dong|hdld)"
_OVERTIME_CONSENT_AND_LIMITS = tuple(f"{LABOR}#d107-k2-{point}" for point in "abc")
_DAILY_SCHEDULE = ("Nếu công ty bố trí thời giờ làm việc bình thường **theo ngày**, bạn làm tối đa **8 giờ "
                   "mỗi ngày và 48 giờ mỗi tuần** (khoản 1 Điều 105 Bộ luật Lao động).")
_WEEKLY_SCHEDULE = ("Nếu công ty bố trí **theo tuần**, bạn có thể làm tối đa **10 giờ trong một ngày**, "
                    "nhưng tổng số giờ làm việc bình thường vẫn không quá **48 giờ trong một tuần**. Công ty "
                    "phải thông báo cho bạn biết cách bố trí này theo khoản 2 Điều 105 Bộ luật Lao động.")
_TYPES = r"(?:nhung loai nao|cac loai nao|loai nao|may loai|bao nhieu loai)"
_CONTRACT_TYPES_QUESTION = (
    rf"(?:{_CONTRACT} (?:(?:co|gom|chia thanh|duoc chia thanh) )?{_TYPES}"
    rf"|(?:(?:blld|bo luat lao dong)(?: hien hanh)? )?phan loai {_CONTRACT} thanh {_TYPES}"
    rf"|(?:co )?(?:may|bao nhieu|cac|nhung) loai {_CONTRACT}(?: nao)?)"
)
_PROBATION_LIMIT_QUESTION = (
    r"(?:(?:thoi han|thoi gian) )?thu viec (?:(?:duoc|la) )?(?:toi da|lau nhat|bao lau|may ngay|bao nhieu ngay)"
    r"(?: (?:la )?(?:bao lau|may ngay|bao nhieu(?: ngay)?))?"
)
_CONTRACT_TYPES_SUMMARY = LookupTopic(
    "contract_types", _CONTRACT_TYPES_QUESTION, ((LABOR, 20, (1,)),),
    "**Có hai loại hợp đồng lao động** theo khoản 1 Điều 20 Bộ luật Lao động.\n\n"
    "1. Với **hợp đồng không xác định thời hạn**, hai bên không ấn định thời điểm hợp đồng chấm dứt hiệu lực.\n"
    "2. Với **hợp đồng xác định thời hạn**, hai bên ấn định thời điểm hợp đồng chấm dứt hiệu lực. Thời hạn hợp đồng "
    "tối đa 36 tháng kể từ ngày hợp đồng có hiệu lực.",
    inline_provisions=False,
)
_PROBATION_LIMIT_SUMMARY = LookupTopic(
    "probation", _PROBATION_LIMIT_QUESTION, ((LABOR, 25, ()), (LABOR, 24, (3,))),
    "**Thời gian thử việc tối đa** phụ thuộc vào công việc theo Điều 25.\n\n"
    "1. Nếu bạn thử việc ở vị trí người quản lý doanh nghiệp theo luật, thời gian thử việc không được quá **180 ngày**.\n"
    "2. Nếu công việc yêu cầu trình độ chuyên môn, kỹ thuật từ cao đẳng trở lên, hai bên có thể thỏa thuận thử việc tối đa **60 ngày**.\n"
    "3. Nếu công việc yêu cầu trình độ chuyên môn, kỹ thuật trung cấp hoặc thuộc nhóm công nhân kỹ thuật, nhân viên nghiệp vụ, thời gian thử việc tối đa là **30 ngày**.\n"
    "4. Với các công việc khác, thời gian thử việc không được vượt quá **6 ngày làm việc**.\n\n"
    "Mỗi công việc chỉ được thử việc một lần. Hợp đồng lao động có thời hạn dưới 1 tháng "
    "không áp dụng thử việc (khoản 3 Điều 24).",
    inline_provisions=False,
)


def _employment_overview(text: str) -> LookupTopic | None:
    """Compose only fully understood questions, retaining their order and sources."""
    request = re.sub(r"^(?:cho (?:toi|em|minh) (?:hoi|biet)|xin hoi) ", "", text)
    term = re.search(r"(?:hop dong(?: lao dong)?(?: co| xac dinh)? (?:thoi han|ky han)|"
                     r"ngay het han sau|hop dong(?: lao dong)?) (\d{1,3}) thang\b", request)
    if (term and re.search(r"duoc ky|co (?:duoc|the) ky|ky .{0,25}(?:duoc khong|dai toi)|"
                           r"ky dai toi|dung luat|hop phap|vuot (?:qua )?gioi han", request)
            and not re.search(r"gia han|ky lai|ky tiep|bao truoc|cham dut|thu viec|phu luc|lan thu|"
                              r"giay phep|hieu truong|nuoc ngoai|tap nghe|huu|thue|dao tao", request)):
        months = int(term[1])
        if months > 0 and len(re.findall(r"\d+ thang", request)) == 1:
            conclusion = (f"**Không.** Thời hạn {months} tháng vượt giới hạn pháp luật cho phép."
                          if months > 36 else f"Xét riêng thời hạn, **{months} tháng nằm trong giới hạn được phép**.")
            return LookupTopic("fixed_term_duration", "", (),
                               conclusion + " Theo điểm b khoản 1 Điều 20 Bộ luật Lao động, hợp đồng lao động "
                               "xác định thời hạn kéo dài tối đa 36 tháng kể từ ngày hợp đồng có hiệu lực.",
                               exact_chunk_ids=(f"{LABOR}#d20-k1-b",))
    fixed_term_limit = rf"(?:{_CONTRACT}|hop dong) (?:co |loai )?xac dinh thoi han (?:duoc ky )?(?:toi da|lau nhat)(?: la)? (?:bao lau|may thang|bao nhieu thang)"
    if re.fullmatch(rf"(?:{_CONTRACT_TYPES_QUESTION} va {fixed_term_limit}|{fixed_term_limit} va {_CONTRACT_TYPES_QUESTION})", request):
        return _CONTRACT_TYPES_SUMMARY
    topics = (_CONTRACT_TYPES_SUMMARY, _PROBATION_LIMIT_SUMMARY)
    for first, second in (topics, topics[::-1]):
        if re.fullmatch(first.pattern, request):
            return first
        if re.fullmatch(rf"{first.pattern} (?:(?:va|con|dong thoi) )?{second.pattern}", request):
            titles = {"contract_types": "Các loại hợp đồng lao động", "probation": "Thời gian thử việc tối đa"}
            sections = []
            for index, topic in enumerate((first, second), 1):
                # Use bullets for the alternatives within a numbered topic.
                body = re.sub(r"(?m)^\d+\. ", "- ", topic.guide)
                sections.append(f"{issue_heading(index, titles[topic.key])}\n\n{body}")
            return LookupTopic("contract_types_and_probation", "", first.provisions + second.provisions,
                               "\n\n".join(sections), inline_provisions=False)
    return None


# After accent folding, “tiền” in a pay question can also be “tiên” (first)
# or “tiến” (progress). Require a pay-related phrase before selecting wage rates.
_OVERTIME_PAY_SIGNAL = (r"\b(?:luong|tra them|phan tram|he so|bao nhieu tien|so tien|"
                        r"tien (?:luong|cong|gio|tang ca|lam them)|(?:tinh|tra|nhan) (?:them )?tien)\b")

TOPICS = (
    LookupTopic("personal_leave", r"nghi viec rieng|nghi cuoi|nghi tang|ket hon|tang le",
                ((LABOR, 115, ()),),
                "Bạn được nghỉ hưởng nguyên lương và phải thông báo cho công ty trong các trường hợp sau.\n\n"
                "1. Khi bạn kết hôn, bạn được nghỉ **03 ngày**.\n"
                "2. Khi con đẻ hoặc con nuôi của bạn kết hôn, bạn được nghỉ **01 ngày**.\n"
                "3. Bạn được nghỉ **03 ngày** khi cha mẹ đẻ hoặc nuôi của bạn hay của vợ/chồng, vợ/chồng, con đẻ hoặc con nuôi qua đời.\n\n"
                "Nếu ông bà nội, ngoại hoặc anh chị em ruột qua đời, hay cha, mẹ hoặc anh chị em ruột kết hôn, "
                "bạn được nghỉ 01 ngày không hưởng lương và phải thông báo cho công ty. Hai bên có thể thỏa thuận nghỉ thêm không hưởng lương."),
    LookupTopic("severance", r"tro cap thoi viec|tien thoi viec",
                ((LABOR, 46, ()), (DECREE, 8, (1, 3, 4, 5)), (LABOR, 34, (1, 2, 3, 4, 6, 7, 9, 10))),
                "Nếu bạn đủ điều kiện hưởng trợ cấp thôi việc, công ty phải trả **1/2 tháng tiền lương cho mỗi năm được tính trợ cấp**.\n\n"
                "1. **Ai được hưởng?** Bạn phải làm việc thường xuyên cho công ty từ đủ 12 tháng và chấm dứt hợp đồng theo "
                "một trong các khoản 1, 2, 3, 4, 6, 7, 9, 10 Điều 34, chẳng hạn khi hai bên thỏa thuận chấm dứt hợp đồng. "
                "Người đã đủ điều kiện hưởng lương hưu hoặc bị công ty cho nghỉ vì tự ý bỏ việc theo điểm e khoản 1 Điều 36 không thuộc diện hưởng.\n"
                "2. **Thời gian nào được tính?** Công ty lấy tổng thời gian bạn thực tế làm việc, trừ thời gian đã tham gia bảo hiểm thất nghiệp "
                "và thời gian đã được trả trợ cấp thôi việc hoặc mất việc. Phần lẻ đến 06 tháng tính bằng nửa năm, trên 06 tháng tính bằng một năm.\n"
                "3. **Dùng mức lương nào?** Công ty lấy bình quân tiền lương theo hợp đồng của 06 tháng liền kề trước khi bạn nghỉ."),
    LookupTopic("maternity_eligibility", r"^(?=.*(?:thai san|sinh con))(?=.*(?:dieu kien|duoc huong|doi tuong)).*",
                ((INSURANCE, 50, (1, 2, 3, 4, 5)), (INSURANCE, 53, (2,)), (INSURANCE, 58, (1,))),
                "1. **Lao động nữ sinh con** thông thường phải đóng BHXH bắt buộc từ đủ 6 tháng trong 12 tháng "
                "liền kề trước sinh. Nếu phải nghỉ dưỡng thai theo chỉ định, cần đã đóng tổng cộng từ đủ 12 tháng "
                "và đóng từ đủ 3 tháng trong 12 tháng trước sinh. Trường hợp nghỉ để điều trị vô sinh có điều kiện "
                "6 tháng trong 24 tháng trước sinh. Các trường hợp này được quy định riêng tại khoản 2, 3, 5 Điều 50.\n\n"
                "2. **Lao động nam có vợ sinh con:** quyền nghỉ hưởng thai sản căn cứ việc người chồng đang tham gia "
                "BHXH bắt buộc khi vợ sinh con. Không lấy điều kiện đóng BHXH của người mẹ làm điều kiện cho quyền "
                "nghỉ này. Số ngày nghỉ phụ thuộc vào số con và trường hợp sinh theo khoản 2 Điều 53.\n\n"
                "3. **Trợ cấp một lần khi sinh con:** đây là quyền lợi cần xét riêng. Khi người mẹ không đủ điều kiện, "
                "người cha muốn nhận khoản này phải đáp ứng điều kiện đóng từ đủ 6 tháng trong 12 tháng trước sinh "
                "theo khoản 1 Điều 58 và khoản 2 Điều 50.\n\n"
                "4. **Đã thôi việc trước sinh:** người đáp ứng điều kiện tại khoản 2, 3 hoặc 5 Điều 50 vẫn được hưởng "
                "theo khoản 4; không thể chỉ dựa vào việc đã thôi việc để kết luận mất quyền hưởng."),
    LookupTopic("annual_leave", r"phep nam|nghi phep|nghi hang nam|ngay phep",
                ((LABOR, 113, ()), (LABOR, 114, ()), (DECREE, 66, ())),
                "Khi bạn đã làm đủ 12 tháng cho cùng một người sử dụng lao động, bạn được nghỉ phép năm hưởng nguyên lương "
                "theo một trong ba mức tại khoản 1 Điều 113 Bộ luật Lao động.\n\n"
                "1. Nếu làm việc trong điều kiện bình thường, bạn được nghỉ **12 ngày làm việc mỗi năm**.\n"
                "2. Nếu bạn chưa thành niên, là người khuyết tật hoặc làm nghề, công việc nặng nhọc, độc hại, nguy hiểm, "
                "bạn được nghỉ **14 ngày làm việc**.\n"
                "3. Nếu làm nghề, công việc đặc biệt nặng nhọc, độc hại, nguy hiểm, bạn được nghỉ **16 ngày làm việc**.\n\n"
                "Cứ đủ 5 năm làm việc cho cùng một người sử dụng lao động, bạn được thêm **1 ngày phép mỗi năm** theo Điều 114. "
                "Nếu bạn làm việc chưa đủ 12 tháng trong năm, số ngày phép của bạn được tính theo tỷ lệ số tháng làm việc thực tế. "
                "Ví dụ, nếu bạn mới vào công ty, làm công việc trong điều kiện bình thường và đã làm đủ 6 tháng trong năm, "
                "bạn được nghỉ **6 ngày phép hưởng nguyên lương** (12 × 6 / 12 = 6)."),
    LookupTopic("probation", r"thu viec",
                tuple((LABOR, n, ()) for n in (24, 25, 26, 27)),
                _PROBATION_LIMIT_SUMMARY.guide + "\n\nHai bên có thể ghi nội dung thử việc vào hợp đồng lao động hoặc ký hợp đồng "
                "thử việc riêng. Lương thử việc ít nhất bằng 85% lương của công việc đó. Trong thời gian thử việc, "
                "mỗi bên có thể hủy hợp đồng mà không phải báo trước hoặc bồi thường. Khi hết thử việc, công ty phải thông báo kết quả."),
    LookupTopic("dismissal", r"sa thai",
                tuple((LABOR, n, ()) for n in (125, 122, 123, 127)) + ((DECREE, 70, ()),),
                "Công ty chỉ được sa thải khi chứng minh được lỗi của người lao động, có căn cứ tại Điều 125 và xử lý đúng thủ tục. "
                "Các căn cứ gồm:\n\n"
                "1. Người lao động trộm cắp, tham ô, đánh bạc, cố ý gây thương tích hoặc sử dụng ma túy tại nơi làm việc.\n"
                "2. Người lao động tiết lộ bí mật kinh doanh, công nghệ, xâm phạm quyền sở hữu trí tuệ của công ty, gây thiệt hại nghiêm trọng "
                "hoặc đe dọa gây thiệt hại đặc biệt nghiêm trọng về tài sản, lợi ích của công ty, hoặc quấy rối tình dục tại nơi làm việc theo nội quy.\n"
                "3. Người lao động tái phạm khi chưa được xóa kỷ luật kéo dài thời hạn nâng lương hoặc cách chức.\n"
                "4. Người lao động tự ý bỏ việc không có lý do chính đáng đủ 05 ngày cộng dồn trong 30 ngày hoặc 20 ngày cộng dồn trong 365 ngày, tính từ ngày đầu bỏ việc.\n\n"
                "Người lao động có quyền tự bào chữa hoặc nhờ luật sư, tổ chức đại diện người lao động bào chữa. Việc xử lý phải được lập biên bản và tuân thủ "
                "thời hiệu. Công ty không được xử lý kỷ luật trong thời gian người lao động đang mang thai, nghỉ thai sản hoặc nuôi con dưới 12 tháng tuổi."),
    LookupTopic("overtime_pay", rf"^(?=.*(?:lam them|tang ca|ban dem))(?=.*{_OVERTIME_PAY_SIGNAL}).*",
                ((LABOR, 98, ()),) + tuple((DECREE, n, ()) for n in (55, 56, 57)),
                "Tiền lương làm thêm của bạn phụ thuộc vào ngày bạn làm. Công ty tính các mức tối thiểu sau trên đơn giá "
                "tiền lương hoặc tiền lương thực trả của công việc bạn đang làm.\n\n"
                "1. Nếu bạn làm thêm vào **ngày làm việc bình thường**, công ty phải trả ít nhất **150%**.\n"
                "2. Nếu bạn làm thêm vào **ngày nghỉ hằng tuần**, công ty phải trả ít nhất **200%**.\n"
                "3. Nếu bạn làm thêm vào **ngày lễ, Tết hoặc ngày nghỉ có hưởng lương**, công ty phải trả ít nhất **300%**. "
                "Nếu bạn hưởng lương ngày, khoản này chưa bao gồm tiền lương của chính ngày nghỉ đó.\n\n"
                "Nếu làm việc ban đêm, bạn còn được trả thêm ít nhất **30%** tính theo lương của ngày làm việc bình thường. "
                "Nếu đó cũng là giờ làm thêm, ngoài hai khoản trên, bạn được trả thêm **20%** tính theo lương của công việc "
                "làm vào ban ngày của loại ngày tương ứng."),
    LookupTopic("overtime_hours", rf"^(?=.*(?:lam them|tang ca))(?=.*(?:gioi han|toi da|so gio|bao nhieu gio|may gio|dieu kien))(?!.*{_OVERTIME_PAY_SIGNAL}).*",
                ((LABOR, 107, (1, 3, 4, 5)), (LABOR, 108, ())),
                "Điểm a khoản 2 Điều 107 yêu cầu người lao động đồng ý làm thêm giờ trong trường hợp thông thường. "
                "Theo điểm b, số giờ làm thêm không quá 50% số giờ làm việc bình thường trong ngày. Nếu áp dụng lịch "
                "theo tuần, tổng giờ bình thường và làm thêm không quá 12 giờ trong ngày. Giới hạn làm thêm là "
                "40 giờ trong tháng. Điểm c quy định giới hạn 200 giờ trong năm, trừ trường hợp đủ điều kiện "
                "áp dụng mức tối đa 300 giờ trong năm theo khoản 3. Điều 108 quy định các trường hợp đặc biệt.",
                exact_chunk_ids=_OVERTIME_CONSENT_AND_LIMITS),
    LookupTopic("working_hours", r"thoi gio lam viec|thoi gian lam viec.*(?:toi da|binh thuong)|"
                r"lam viec (?:binh thuong |toi da |toi thieu |duoc |khoang )*(?:may|bao nhieu) gio",
                ((LABOR, 105, (1, 2)),),
                _DAILY_SCHEDULE + "\n\n" + _WEEKLY_SCHEDULE),
    LookupTopic("holidays", r"nghi le|nghi tet|ngay le|ngay tet",
                ((LABOR, 112, ()), (LABOR, 111, (3,))),
                "Khoản 1 Điều 112 Bộ luật Lao động 2019 quy định **11 ngày nghỉ hưởng nguyên lương**, gồm Tết Dương lịch 1 ngày, "
                "Tết Âm lịch 5 ngày, ngày 30/4 và ngày 1/5 mỗi dịp 1 ngày, Quốc khánh 2 ngày và Giỗ Tổ Hùng Vương 1 ngày. "
                "Người nước ngoài làm việc tại Việt Nam còn được nghỉ thêm 1 ngày Tết cổ truyền và 1 ngày Quốc khánh của nước họ. "
                "Nếu ngày nghỉ hằng tuần trùng ngày lễ, Tết theo khoản 1 Điều 112, bạn được nghỉ bù ngày nghỉ hằng tuần vào ngày làm việc kế tiếp."),
    LookupTopic("weekly_rest", r"nghi hang tuan",
                ((LABOR, 111, ()),), "Bạn được nghỉ **ít nhất 24 giờ liên tục mỗi tuần**. Nếu chu kỳ lao động đặc biệt khiến công ty "
                "không thể bố trí nghỉ hằng tuần thì phải bảo đảm bình quân ít nhất 4 ngày nghỉ mỗi tháng. Công ty có thể chọn "
                "Chủ nhật hoặc một ngày khác trong tuần và phải ghi ngày nghỉ vào nội quy lao động."),
    LookupTopic("notice", r"bao truoc.*(?:nghi viec|cham dut)|nghi viec.*bao truoc",
                ((LABOR, 35, ()), (DECREE, 7, ())),
                "Khi bạn chủ động nghỉ việc, thời hạn bạn phải báo trước cho công ty thường phụ thuộc vào loại hợp đồng.\n\n"
                "1. Nếu hợp đồng không xác định thời hạn, bạn phải báo trước ít nhất **45 ngày**.\n"
                "2. Nếu hợp đồng có thời hạn từ đủ 12 tháng đến 36 tháng, bạn phải báo trước ít nhất **30 ngày**.\n"
                "3. Nếu hợp đồng có thời hạn dưới 12 tháng, bạn phải báo trước ít nhất **3 ngày làm việc**.\n\n"
                "Bạn có thể nghỉ ngay nếu thuộc một trong các trường hợp tại khoản 2 Điều 35, chẳng hạn khi bị quấy rối tình dục tại nơi làm việc. "
                "Một số công việc đặc thù, như thành viên tổ lái tàu bay, có thời hạn báo trước riêng theo Điều 7 Nghị định 145/2020/NĐ-CP."),
    LookupTopic("contract_types", rf"loai hop dong|loai hdld|{_CONTRACT}.*?{_TYPES}",
                ((LABOR, 20, ()),), _CONTRACT_TYPES_SUMMARY.guide),
    LookupTopic("contract_contents", r"noi dung.*hop dong lao dong|hop dong lao dong.*noi dung",
                ((LABOR, 21, ()),), "Hợp đồng lao động phải ghi thông tin của hai bên, công việc và nơi làm việc, thời hạn hợp đồng, "
                "mức lương, cách và kỳ trả lương, phụ cấp và khoản bổ sung, chế độ nâng bậc, nâng lương. Hợp đồng còn phải có nội dung "
                "về giờ làm và nghỉ, trang bị bảo hộ, BHXH, BHYT, bảo hiểm thất nghiệp và đào tạo, nâng cao kỹ năng nghề."),
    LookupTopic("contract_form", r"\bhinh thuc\b.*\bhop dong lao dong\b",
                ((LABOR, 14, ()),), "Thông thường, bạn và công ty phải giao kết hợp đồng lao động bằng văn bản.\n\n"
                "1. Nếu ký trên giấy, hai bên lập hai bản và mỗi bên giữ một bản.\n"
                "2. Nếu ký điện tử, hợp đồng dưới dạng thông điệp dữ liệu theo pháp luật về giao dịch điện tử có giá trị như hợp đồng bằng văn bản.\n"
                "3. Nếu thời hạn hợp đồng dưới 1 tháng, hai bên có thể thỏa thuận bằng lời nói. Hai bên vẫn phải lập văn bản khi thuê người "
                "giúp việc gia đình, thuê người chưa đủ 15 tuổi, hoặc khi một nhóm người lao động từ đủ 18 tuổi ủy quyền cho một người trong "
                "nhóm ký hợp đồng làm công việc theo mùa vụ hoặc công việc nhất định có thời hạn dưới 12 tháng.",
                exact_chunk_ids=(f"{LABOR}#d18-k2", f"{LABOR}#d145-k1-a", f"{LABOR}#d162-k1")),
    LookupTopic("salary_payment", r"ky han tra luong|thoi han tra luong|nguyen tac tra luong",
                ((LABOR, 94, ()), (LABOR, 97, ())),
                "Công ty phải trả lương đầy đủ và đúng hạn cho bạn. Lịch trả lương phụ thuộc vào cách hai bên thỏa thuận tính lương.\n\n"
                "1. Nếu bạn hưởng **lương tháng**, công ty trả mỗi tháng một lần hoặc nửa tháng một lần. Hai bên thỏa thuận ngày trả cố định theo chu kỳ.\n"
                "2. Nếu bạn hưởng **lương giờ, ngày hoặc tuần**, công ty trả sau giờ, ngày hoặc tuần làm việc. Hai bên có thể thỏa thuận trả gộp, "
                "nhưng khoảng cách giữa hai lần trả không được quá 15 ngày.\n"
                "3. Nếu bạn hưởng **lương theo sản phẩm hoặc lương khoán**, hai bên thỏa thuận kỳ trả lương. Khi công việc kéo dài nhiều tháng, "
                "công ty phải tạm ứng cho bạn hằng tháng theo khối lượng công việc bạn đã làm."),
    LookupTopic("wage_delay_interest", r"^(?=.*(?:cham (?:tra )?luong|tra luong (?:cham|tre|muon)|no luong))(?=.*(?:lai|den bu|boi thuong|bao lau|bao nhieu ngay)).*",
                ((LABOR, 97, (4,)), (LABOR, 94, (1,))),
                "Nếu công ty chậm trả lương cho bạn **từ 15 ngày trở lên**, khoản 4 Điều 97 quy định công ty phải đền bù cho bạn ít nhất bằng tiền lãi trên số lương trả chậm.\n\n"
                "1. **Bạn được đền bù bao nhiêu?** Công ty tính mức đền bù tối thiểu theo lãi suất huy động tiền gửi kỳ hạn 1 tháng "
                "do ngân hàng nơi công ty mở tài khoản trả lương công bố tại thời điểm trả.\n"
                "2. **Khi nào công ty được trả chậm?** Công ty phải trả lương đúng hạn. Chỉ khi có lý do bất khả kháng và đã tìm mọi biện pháp "
                "khắc phục mà vẫn không thể trả đúng hạn, công ty mới được trả chậm, tối đa 30 ngày."),
    LookupTopic("bonus", r"tien thuong|quy dinh ve thuong|thuong tet",
                ((LABOR, 104, ()),), "Công ty quyết định việc thưởng dựa trên kết quả "
                "sản xuất, kinh doanh và mức độ hoàn thành công việc. Thưởng có thể bằng tiền, tài sản hoặc hình thức khác. "
                "Luật không ấn định một mức thưởng Tết chung. "
                "Công ty phải công bố công khai quy chế thưởng tại nơi làm việc sau khi tham khảo ý kiến tổ chức đại diện người lao động ở cơ sở nếu có."),
)

# Reference lookup must not preempt a fact-specific decision, sanction, other
# statutory regime, historical version, or a compound legal question.
_CASE = re.compile(
    r"\b(?:toi(?! (?:da|thieu)\b)|em|minh|chung toi|da (?:lam|dong|ky|nghi)|bi|vi pham|xu phat|muc phat|boi thuong|khieu nai|"
    r"khoi kien|tranh chap|dung khong|phai khong|dung hay sai|trai phap luat|"
    r"cong chuc|vien chuc|tu nguyen|mang thai ho|nhan nuoi|truoc nam)\b|\d|[;\n]"
)


def pension_contribution_period(query: str, builder: ContextBuilder) -> LookupTopic | None:
    """Read the ordinary eligibility threshold from its governing sentence, in the requested scheme."""
    from rag.benefit_evidence import benefit_request
    request = benefit_request(query)
    if not request or (request.benefit, request.purpose) != ("pension", "eligibility") or not request.scheme:
        return None
    q = request.question
    if (not re.search(r"(?:bao nhieu|may) nam|so nam (?:dong|toi thieu)|toi thieu.*nam", q)
            or re.search(r"suy giam|khai thac|nang nhoc|doc hai|nguy hiem|hiv|vu trang|quan (?:doi|nhan)|"
                         r"cong an|co yeu|truoc tuoi|nghi som|nghi huu som|tro cap|mot lan|nghe nao|"
                         r"bao nhieu tuoi|muon hon|nghi muon|ty le|phan tram|tinh tien|ho so|thu tuc|"
                         r"nuoc ngoai|dieu uoc|(?<!toi )thieu bao nhieu|con thieu|con phai dong them|da dong.{0,10}\d+", q)
            or _has_separate_requests(query)):
        return None
    voluntary = request.scheme == "tu nguyen"
    cid = f"{INSURANCE}#d98" if voluntary else f"{INSURANCE}#d64-k1-a"
    topic = LookupTopic("pension_contribution_period", "", (), "", applicability_query=query, exact_chunk_ids=(cid,))
    context = complete_topic_context(builder, topic, query)
    if not context or len(context.evidence_blocks) != 1:
        return None
    wording = " ".join(context.evidence_blocks[0].content.split())
    years = re.search(r"thời gian đóng bảo hiểm xã hội(?: bắt buộc)? từ đủ (\d+) năm trở lên", wording, re.I)
    if not years or "đủ tuổi nghỉ hưu" not in wording.lower():
        return None
    if voluntary:
        guide = (f"Đối với BHXH tự nguyện, bạn cần có **ít nhất {int(years[1])} năm đóng BHXH** và đủ tuổi "
                 "nghỉ hưu theo quy định. Hai điều kiện này được nêu tại Điều 98 Luật Bảo hiểm xã hội.")
    else:
        guide = ("Đối với BHXH bắt buộc, người lao động thuộc khoản 1 Điều 64 Luật Bảo hiểm xã hội cần có "
                 f"**ít nhất {int(years[1])} năm đóng BHXH bắt buộc**. Trong trường hợp nghỉ hưu theo tuổi thông "
                 "thường, người lao động được hưởng lương hưu khi nghỉ việc và đã đủ tuổi nghỉ hưu theo điểm a khoản này.")
    return replace(topic, guide=guide)


def stated_statutory_duration(query: str, builder: ContextBuilder) -> LookupTopic | None:
    """An exact statutory subject followed by a duration, including its starting event."""
    from rag.statutory_reference import definition_head

    q = fold_vietnamese(query)
    match = re.fullmatch(r"((?:thoi hieu|thoi han|thoi gian|nhiem ky) .+?) (?:duoc quy dinh )?"
                         r"(?:la )?(bao lau|(?:may|bao nhieu) (?:ngay lam viec|ngay|thang|nam))", q)
    if not match:
        return None
    subject, asked_unit = match.groups()
    subject = subject.replace("khoi kien yeu cau toa an", "yeu cau toa an")
    subject = subject.replace("yeu cau hoa giai vien lao dong giai quyet tranh chap",
                              "yeu cau hoa giai vien lao dong thuc hien hoa giai tranh chap")
    candidates = (builder._corpus_cache or {}).get("definitions", {}).get(subject, ())
    if len(candidates) != 1:
        return None
    row = builder._get_chunk_by_id(candidates[0])
    if not row or row.get("point"):
        return None
    wording = definition_head(row["content"])
    if not wording or wording[0] != subject:
        return None
    limit = re.match(r"(?:khong qua |khong duoi |tu du )?\d+ (ngay lam viec|ngay|thang|nam)\b",
                     fold_vietnamese(wording[1]))
    if not limit or (asked_unit != "bao lau" and not asked_unit.endswith(" " + limit[1])):
        return None
    topic = LookupTopic("statutory_duration", "", (), "", applicability_query=query, exact_chunk_ids=(candidates[0],))
    context = complete_topic_context(builder, topic, query)
    if not context or context.available_chunk_ids != {candidates[0]}:
        return None
    body = re.sub(r"^(?:Điều \d+[a-zđ]*\.[^\n]*\n|\d+[.)]\s*)", "", context.evidence_blocks[0].content.strip())
    if len(body.split()) > 110 or "\n" in body or re.search(r"(?:điểm|khoản|Điều)\s+(?:\d+|này)\b", body):
        return None
    return replace(topic, guide=body)


def defined_statutory_expression(query: str, builder: ContextBuilder) -> LookupTopic | None:
    """Resolve a literal term against provisions that define it and keep its exceptions."""
    from rag.evidence_mapper import matches_document_reference
    from rag.legal_time import query_event_time, resolve_source_version
    from rag.query_router import QueryRouter
    from rag.statutory_reference import definition_head
    q = fold_vietnamese(query)
    if (not re.search(r"duoc tinh (?:tu|lien tuc|ra sao|the nao)|duoc xac dinh|duoc hieu|la gi|"
                      r"hieu the nao|tinh tu thoi diem nao", q) or _has_separate_requests(query)):
        return None
    def expand_terms(text):
        return re.sub(r"\b(?:bhxh|hdld|nld|nsdld)\b", lambda m: {
            "bhxh": "bao hiem xa hoi", "hdld": "hop dong lao dong", "nld": "nguoi lao dong",
            "nsdld": "nguoi su dung lao dong"}[m[0]], fold_vietnamese(text))
    quoted = re.findall('[“"]([^”"\n]{4,160})[”"]', query)
    if len(quoted) > 1:
        return None
    definitions = (builder._corpus_cache or {}).get("definitions", {})
    text = expand_terms(q)
    # “Được xác định theo … hay theo …” asks which rule applies to a case.
    # Only a request for the meaning of a term can be answered with its definition.
    if ("duoc xac dinh" in text and not re.search(r"duoc hieu|la gi|hieu the nao|duoc tinh|tinh tu", text)
            and not re.search(r"duoc xac dinh (?:nhu the nao|the nao|ra sao)(?: theo (?:dieu|luat|nghi dinh) .+)?$", text)):
        return None
    interval = bool(re.search(r"duoc tinh|tinh tu|lien tuc", text))
    if quoted:
        keys = [expand_terms(quoted[0])]
    else:
        plain = re.sub(r"^theo (?:quy dinh (?:cua )?)?(?:(?:phap luat|bo luat|luat)(?: lao dong)?|blld)"
                       r"(?: hien hanh)? ", "", text)
        literal = re.fullmatch(r"(.+?) (?:la gi|duoc hieu la gi|co nghia la gi)", plain)
        if literal and literal[1] in definitions:
            keys = [literal[1]]
        else:
            # A short term embedded in a longer case cannot establish the requested legal subject.
            keys = [key for key in definitions if len(key.split()) >= 5 and f" {key} " in f" {text} "]
        if interval:
            keys = [key for key in keys if re.search(r"\b(?:ngay|thang|nam|gio|thoi gian|thoi han)\b", key)]
    if len(keys) != 1:
        return None
    event = query_event_time(query)
    # Different codes can define the same term. An explicitly named statute
    # constrains both an ambiguous definition and a seemingly unique one.
    named = QueryRouter.DOC_NO_PATTERN.search(query)
    document = named[1] if named else ""
    if not document:
        for alias, number in sorted(QueryRouter.DOC_ALIAS_PATTERNS.items(), key=lambda item: -len(item[0])):
            if not alias.startswith(("bộ luật ", "luật ")):
                continue
            match = re.search(r"\b" + re.escape(alias) + r"\b(?:\s+(?:năm )?((?:19|20)\d{2}))?", query, re.I)
            if match:
                if match[1] and match[1] not in number.split("/"):
                    return None
                document = number
                break
    matches = {}
    for cid in definitions.get(keys[0], ()):
        stored = builder._get_chunk_by_id(cid)
        if not stored:
            continue
        row = resolve_source_version(stored, event, builder._get_chunk_by_id)
        if row and (not document or matches_document_reference(row, document)):
            matches[row["chunk_id"]] = row
    if len(matches) != 1:
        return None
    row = next(iter(matches.values()))
    definition = definition_head(row["content"])
    if not definition or definition[0] != keys[0] or len(row["content"]) > 1650:
        return None
    if interval:
        if not re.search(r"\b(?:được tính|tính từ|tính theo)\b", definition[1], re.I):
            return None
        body = "Khoảng thời gian này là " + definition[1]
    else:
        subject = re.sub(r"^(?:Điều\s+\d+[\wđ]*\.[^\n]*\n|(?:\d+|[a-zđ]\d*)[.)]\s*)", "", row["content"].strip(), flags=re.I)
        body = " ".join(subject.split())
    sentences = re.split(r"(?<=\.)\s+(?=[A-ZĐ])", body.rstrip("; .") + ".")
    if len(sentences) > 1:
        body = "\n\n".join(f"{n}. {sentence}" for n, sentence in enumerate(sentences, 1))
    return LookupTopic("statutory_definition", "", (), body, applicability_query=query, exact_chunk_ids=(row["chunk_id"],))


def statutory_choice(query: str, builder: ContextBuilder) -> LookupTopic | None:
    """Answer a choice between two named entitlements using the actual referenced groups."""
    from rag.benefit_evidence import insurance_schemes
    from rag.legal_time import query_event_time
    q = fold_vietnamese(query).replace("bhxh", "bao hiem xa hoi")
    if (not re.search(r"lua chon|duoc (?:quyen )?chon|phai chon|bat buoc (?:phai )?(?:nhan|huong)", q)
            or not re.search(r"\bvua .{3,90} vua\b|\bdong thoi\b|\bca hai\b", q)
            or _has_separate_requests(query) or query_event_time(query).explicit):
        return None
    schemes = insurance_schemes(q)
    lines, ids = [], []
    benefits = None
    for row in (builder._corpus_cache or {}).get("choice_clauses", ()):
        wording = " ".join(row["content"].strip().rstrip(".").split())
        rule = re.search(r"quy định tại (.+?) (?:Điều này )?vừa đủ điều kiện hưởng (.+?) vừa đủ điều kiện hưởng (.+?) "
                         r"thì người lao động được lựa chọn (.+? hoặc .+)$", wording, re.I)
        if not rule or any(fold_vietnamese(option) not in q for option in rule.group(2, 3)):
            continue
        regime = insurance_schemes(fold_vietnamese(row.get("chapter") or ""))
        abroad_worker = re.search(r"\b(?:nguoi lao dong|cong dan|nguoi) nuoc ngoai\b", q)
        if (schemes and regime and not schemes & regime) or (abroad_worker and "tu nguyen" in regime):
            continue
        refs = re.findall(r"(?:các )?điểm ((?:[a-zđ],? (?:và )?)*[a-zđ]) khoản (\d+)", rule[1])
        if not refs:
            return None
        if benefits and benefits != rule.group(2, 3):
            return None
        benefits = rule.group(2, 3)
        labels = {"bat buoc": "BHXH bắt buộc", "tu nguyen": "BHXH tự nguyện"}
        name = labels[next(iter(regime))] if len(regime) == 1 else row["doc_title"]
        parts = []
        for letters, clause in refs:
            group = f"các trường hợp tại các điểm {letters} khoản {clause}"
            parent = builder._get_chunk_by_id(f"{row['doc_id']}#d{row['article_number']}-k{clause}") or {}
            actor = re.search(r"Đối tượng quy định tại khoản (\d+) Điều (\d+)", parent.get("content", ""))
            if actor and len(refs) > 1:
                target = builder._get_chunk_by_id(f"{row['doc_id']}#d{actor[2]}-k{actor[1]}") or {}
                nationality = re.search(r"là công dân (Việt Nam|nước ngoài)", target.get("content", ""), re.I)
                if nationality:
                    group = f"người lao động là công dân {nationality[1]} thuộc {group}"
            parts.append(group)
        lines.append(f"Với **{name}**, khoản {row['clause_number']} Điều {row['article_number']} cho phép lựa chọn đối với "
                     + " hoặc ".join(parts) + " của điều này.")
        ids.append(row["chunk_id"])
    if not lines or not benefits:
        return None
    guide = (f"Bạn **được lựa chọn** hưởng {benefits[0]} hoặc hưởng {benefits[1]} nếu đồng thời đủ điều kiện của cả hai chế độ "
             "và thuộc nhóm mà luật cho phép lựa chọn.\n\n"
             + "\n\n".join(f"{n}. {line}" for n, line in enumerate(lines, 1)))
    return LookupTopic("choice_between_entitlements", "", (), guide, applicability_query=query, exact_chunk_ids=tuple(ids))


def retirement_schedule_topic(query: str, builder: ContextBuilder) -> LookupTopic | None:
    """Read the ordinary retirement age from the official male/female schedule."""
    from rag.retirement_age import retirement_direction, schedule_ages
    text = fold_vietnamese(query)
    if "tuoi nghi huu" not in text or "binh thuong" not in text or retirement_direction(query) != "ordinary":
        return None
    if re.search(r"nghi som|truoc tuoi|nang nhoc|doc hai|suy giam|khuyet tat|khai thac|quan doi|"
                 r"cong an|vu trang|tu nguyen|bao luu|tro cap|cham dut|hop dong|nghi muon|"
                 r"nam sinh|sinh nam|thu tuc|ho so|mot lan|khong binh thuong", text):
        return None
    birth = re.search(r"\bsinh (?:vao )?(?:thang )?(\d{1,2}) (?:nam )?(19\d{2}|20\d{2})\b", text)
    if birth:
        if re.search(r"phan tram|ty le|so tien|nam dong|bao hiem|bhxh|phu luc ii\b", text):
            return None
        female = "lao dong nu" in text
        if female == ("lao dong nam" in text):
            return None
        return _retirement_by_birth_month(builder, int(birth[1]), int(birth[2]), female)
    # The year in a decree number is not a requested calendar year.
    text = re.sub(r"\b(?:nghi dinh (?:so )?)?\d+ (?:19|20)\d{2} nd cp\b", " ", text)
    years = set(re.findall(r"\b20\d{2}\b", text))
    asks_progression = re.search(r"tang (?:nhu the nao|dan|den|toi)|den khi (?:dat|du)|muc cuoi cung|ap dung on dinh", text)
    if ((not years or asks_progression and re.search(r"tu nam 2021\b", text))
            and (asks_progression or re.search(r"lo trinh|se (?:tiep tuc )?tang", text))
            and not re.search(r"bang|tung nam|hien nay|nam nay|bhxh|bao hiem|luong huu|phan tram", text)
            and not _has_separate_requests(query)):
        ids = (f"{LABOR}#d169-k2", "ND_135_2020#d4-k1")
        topic = LookupTopic("ordinary_retirement_limits", "", (), "", applicability_query=query, exact_chunk_ids=ids)
        context = complete_topic_context(builder, topic, query)
        if not context:
            return None
        rule = next(b.content for b in context.evidence_blocks if b.chunk_id == ids[1])
        caps = re.findall(r"đến khi đủ (\d+) tuổi vào năm (\d+)", rule)
        steps = re.findall(r"tăng thêm (\d+) tháng đối với lao động (nam|nữ)", rule)
        initial = re.findall(r"đủ (\d+) tuổi (\d+) tháng đối với lao động (nam|nữ)", rule)
        first_year = re.search(r"Kể từ ngày \d+ tháng \d+ năm (\d+)", rule)
        if len(caps) == 2 and first_year and [s for *_, s in initial] == [s for _, s in steps] == ["nam", "nữ"]:
            sexes = set(re.findall(r"\b(?:lao dong|nguoi) (nam|nu)\b", text))
            if re.search(r"\b(?:nam va nu|nam nu|nu va nam)\b", text):
                sexes = {"nam", "nu"}
            lines = []
            for (age, month, sex), (cap, end), (step, _) in zip(initial, caps, steps, strict=True):
                if sexes and fold_vietnamese(sex) not in sexes:
                    continue
                lines.append(f"Trong điều kiện lao động bình thường, **lao động {sex}** nghỉ hưu ở tuổi "
                             f"**{age} tuổi {int(month)} tháng** vào năm {first_year[1]}. Sau đó, mỗi năm tuổi nghỉ hưu "
                             f"tăng {int(step)} tháng, đến **{cap} tuổi từ năm {end}**.")
            guide = "\n\n".join(f"{i}. {line}" for i, line in enumerate(lines, 1)) if len(lines) > 1 else lines[0]
            return replace(topic, guide=guide + "\n\nCăn cứ khoản 2 Điều 169 Bộ luật Lao động và khoản 1 Điều 4 Nghị định 135/2020/NĐ-CP.")
    if len(years) != 1:
        return None
    year = int(years.pop())
    asks_pension = "luong huu" in text or "bhxh" in text or "bao hiem" in text
    asks_rate = bool(re.search(r"ty le|phan tram", text))
    if re.search(r"bao nhieu tien|bao nhieu dong|tien luong binh quan|trieu|muc luong binh quan", text):
        return None
    if asks_pension and (year < 2026 or not (asks_rate or re.search(r"toi thieu|it nhat|bao nhieu nam", text))):
        return None
    if asks_rate and (not asks_pension or not re.search(r"\b15 nam\b", text)):
        return None
    if set(re.findall(r"\b\d+\b", text)) - ({str(year), "15"} if asks_rate else {str(year)}):
        return None
    row = builder._get_chunk_by_id("ND_135_2020#d4-k2")
    if not row:
        return None
    ages = schedule_ages(row["content"], year)
    if ages.keys() != {"nam", "nữ"}:
        return None
    guide = (f"Năm {year}, trong điều kiện lao động bình thường, tuổi nghỉ hưu của lao động nam là "
             f"**{ages['nam']}**, của lao động nữ là **{ages['nữ']}** (bảng tại khoản 2 Điều 4 Nghị định 135/2020/NĐ-CP).")
    provisions = [(LABOR, 169, (2,)), ("ND_135_2020", 4, (1, 2))]
    if asks_pension:
        provisions.append((INSURANCE, 64, (1,)))
        guide += (" Với người lao động thuộc khoản 1 Điều 64 Luật BHXH, khi nghỉ việc, "
                  "đủ tuổi theo điểm a và có từ đủ **15 năm đóng BHXH bắt buộc** thì được hưởng lương hưu.")
    if asks_rate:
        provisions.append((INSURANCE, 66, (1,)))
        guide += (" Khi đủ điều kiện và đóng đúng 15 năm, tỷ lệ hưởng hằng tháng là **45% đối với nữ** "
                  "và **40% đối với nam**, tính trên mức bình quân tiền lương làm căn cứ đóng BHXH.")
    return LookupTopic("ordinary_retirement_schedule", "", tuple(provisions), guide)


def _retirement_by_birth_month(builder: ContextBuilder, month: int, year: int, female: bool) -> LookupTopic | None:
    if not 1 <= month <= 12:
        return None
    cid = "ND_135_2020#pl-i-2" if female else "ND_135_2020#pl-i-1"
    entry = builder._get_chunk_by_id(cid)
    if entry is None:
        return None
    for line in entry["content"].splitlines():
        cells = [s.strip() for s in line.strip().strip("|").split("|")]
        if len(cells) != 3:
            continue
        birth, age, payout = cells
        threshold = re.fullmatch(r"Từ tháng (\d+)/(\d+) trở đi", birth, re.IGNORECASE)
        if birth != f"{month}/{year}" and not (threshold and (year, month) >= (int(threshold[2]), int(threshold[1]))):
            continue
        duration = re.fullmatch(r"(\d+) tuổi(?: (\d+) tháng)?", age)
        if duration is None:
            return None
        attained_year, attained_month = divmod((year + int(duration[1])) * 12 + month - 1 + int(duration[2] or 0), 12)
        sex = "nữ" if female else "nam"
        guide = (f"Lao động {sex} sinh tháng {month}/{year}, làm việc trong điều kiện bình thường, "
                 f"đủ **{age}** vào **tháng {attained_month + 1}/{attained_year}**. "
                 f"Theo Phụ lục I, thời điểm hưởng lương hưu theo bảng là {payout.lower()}. "
                 "Để hưởng lương hưu còn phải đáp ứng các điều kiện BHXH tương ứng.")
        return LookupTopic("ordinary_retirement_by_birth", "", (("ND_135_2020", 4, (2,)),), guide,
                           exact_chunk_ids=(cid,))
    return None


def _requested_provision(query: str) -> LookupTopic | None:
    ref = parse_requested_provision(query)
    if not ref:
        return None
    provisions = () if ref.point else ((ref.doc_id, ref.article, (ref.clause,) if ref.clause else ()),)
    return LookupTopic("exact_reference", "", provisions, "", requested_reference=ref.label,
                       inline_provisions=True, exact_chunk_ids=(ref.chunk_id,) if ref.point else ())


def probation_wage_floor(query: str, builder: ContextBuilder) -> LookupTopic | None:
    """Answer questions specifically about the statutory floor, including a suggested rate."""
    from rag.calculation_inputs import parse_salary

    rate = re.search(r"\b(\d+(?:[.,]\d+)?)\s*(?:%|phần trăm\b|phan tram\b)", query, re.I)
    wording = query if not rate else query[:rate.start()] + " bao nhieu phan tram " + query[rate.end():]
    # Only the stated wage for the same job and pay period is a calculation base.
    monthly_amount = (r"(\d[\d.,]*\s*(?:triệu|tr\b|nghìn|ngàn|đồng|vnđ|vnd|đ\b))"
                      r"(?:\s*đồng)?\s*(?:/|mỗi |một |hàng |hằng )\s*tháng\b")
    wage = re.search(r"\b(?:(?:(?:mức|tiền) )?lương (?:chính thức(?: (?:của |cho )?(?:vị trí|công việc)(?: này| đó)?)?|(?:của |cho )?(?:vị trí|công việc)"
                     r"(?: chính thức| đó| này)?)|(?:công việc|vị trí)(?: này| đó)? có (?:mức )?lương)"
                     r"\s*(?:(?:là|bằng|:|=)\s*)?"
                     + monthly_amount, wording, re.I)
    amount = None
    if wage:
        amount = parse_salary(wage[1])
        if amount is None or not 0 < amount < 10**15:
            return None
        wording = wording[:wage.start()] + " " + wording[wage.end():]
    proposed = None
    request = fold_vietnamese(wording)
    if amount is not None and "thu viec" in request:
        offer = re.search(r"(?:lương (?:khi )?thử việc(?: (?:là|bằng|chỉ có))?|thử việc (?:ăn|được|hưởng|nhận|trả)(?: trả)?|"
                          r"chốt|đề xuất|thỏa thuận|đề nghị trả|trả)\s+" + monthly_amount, wording, re.I)
        # A monthly comparison needs a single offer for the same job.
        if (offer and len(re.findall(monthly_amount, wording, re.I)) == 1
                and not re.search(r"thue|phu cap|gio lam|bao hiem|dao tao|tien thuong|phat|no luong|luong toi thieu vung|"
                                  r"ngoai te|bao truoc|gross|net|khau tru|dong nghiep|ban toi|cong viec khac|"
                                  r"vi tri khac|thu viec bao lau|may ngay|thoi gian thu viec|ket thuc thu viec|"
                                  r"khong (?:phai |duoc )?(?:tra|nhan|chot|de xuat|thoa thuan)|chua (?:chot|thoa thuan)", fold_vietnamese(query))
                and not re.search(r"\d[\d.,]*\s*(?:triệu|nghìn|ngàn|tr)?\s*(?:hay|hoặc|đến|[-–])\s*\d", query, re.I)):
            proposed = parse_salary(offer[1])
    if amount is not None:
        # Normalize the request after binding the job's monthly salary. A
        # proposed trial salary or another employee's pay is not a wage base.
        request = re.sub(r"^(?:neu |khi )?(?:hai ben (?:thoa thuan )?|toi |em )?thu viec (?:thi )?"
                         r"(?:tien )?luong (toi thieu|it nhat|thap nhat)(?: moi thang)? "
                         r"(?:(?:toi|em|minh) (?:phai )?duoc (?:tra|nhan) )?(?:la )?bao nhieu$",
                         r"luong thu viec \1 la bao nhieu", request)
    if proposed is None and not re.fullmatch(
        r"(?:(?:vay|thi|theo luat|cho (?:toi|em|minh) hoi) )?(?:muc )?(?:tien )?luong (?:khi |trong thoi gian )?thu viec "
        r"(?:toi thieu|it nhat|thap nhat)(?: theo luat)?(?: (?:phai )?(?:la|bang))? "
        r"(?:bao nhieu(?: phan tram)?|may phan tram)"
        r"(?: (?:so voi )?(?:muc )?luong (?:cua cong viec do|chinh thuc))?(?: (?:co )?(?:dung|phai) khong)?",
        request,
    ):
        return None
    provision = LookupTopic("probation_wage_floor", "", ((LABOR, 26, ()),), "",
                            requested_reference="Điều 26 Bộ luật Lao động", inline_provisions=True)
    source = complete_topic_context(builder, provision, query)
    if not source:
        return provision
    content = " ".join(block.content for block in source.evidence_blocks)
    minimum = re.search(r"do hai bên thỏa thuận nhưng ít nhất phải bằng (\d+(?:[.,]\d+)?)%\s+mức lương của công việc đó", content, re.I)
    if not minimum:
        return provision
    opening = ""
    if rate:
        agrees = Decimal(rate[1].replace(",", ".")) == Decimal(minimum[1].replace(",", "."))
        opening = "Đúng. " if agrees else "Không. "
    guide = (f"{opening}Hai bên có thể thỏa thuận lương thử việc, nhưng công ty phải trả cho bạn "
             f"**ít nhất {minimum[1]}% mức lương của công việc đó** theo Điều 26 Bộ luật Lao động.")
    if amount is not None:
        base = Decimal(str(amount))
        floor = base * Decimal(minimum[1].replace(",", ".")) / 100
        vi = str.maketrans({",": ".", ".": ","})
        amounts = [format(value.normalize(), ",f").translate(vi) for value in (base, floor)]
        guide = (f"{opening}Với mức lương của vị trí là {amounts[0]} đồng/tháng, công ty phải trả lương thử việc "
                 f"**ít nhất {amounts[1]} đồng/tháng** ({amounts[0]} × {minimum[1]}%). "
                 "Hai bên có thể thỏa thuận mức cao hơn theo Điều 26 Bộ luật Lao động.")
        if proposed is not None:
            offer_amount = Decimal(str(proposed))
            stated = format(offer_amount.normalize(), ",f").translate(vi)
            if offer_amount < floor:
                deficit = format((floor - offer_amount).normalize(), ",f").translate(vi)
                guide = f"**Mức {stated} đồng/tháng thấp hơn sàn lương thử việc, còn thiếu {deficit} đồng/tháng.** " + guide
            else:
                guide = f"**Mức đề xuất đạt sàn lương thử việc.** Với {stated} đồng/tháng, bạn đã đạt mức tối thiểu. " + guide
    return replace(provision, guide=guide, inline_provisions=False)


_OVERVIEW_TITLES = {
    "annual_leave": "Số ngày nghỉ phép năm",
    "personal_annual_leave": "Số ngày nghỉ phép năm",
    "annual_leave_seniority": "Số ngày phép tăng theo thâm niên",
    "insurance_benefits": "Các chế độ bảo hiểm xã hội",
    "compulsory_insurance_benefits": "Các chế độ bảo hiểm xã hội bắt buộc",
    "voluntary_insurance_benefits": "Các chế độ bảo hiểm xã hội tự nguyện",
    "contract_types": "Các loại hợp đồng lao động",
    "fixed_term_duration": "Thời hạn hợp đồng lao động",
    "short_contract_probation": "Thử việc với hợp đồng dưới một tháng",
    "probation": "Thời gian thử việc tối đa",
    "probation_wage_floor": "Mức lương thử việc",
    "notice": "Thời hạn báo trước khi nghỉ việc",
    "notice_case": "Thời hạn báo trước khi chấm dứt hợp đồng",
    "employee_resignation_notice": "Thời hạn báo trước khi nghỉ việc",
    "probation_resignation": "Nghỉ việc trong thời gian thử việc",
    "family_leave": "Nghỉ việc riêng",
    "overtime_consent": "Quyền từ chối làm thêm",
    "daytime_overtime_rate": "Tiền lương làm thêm",
    "overtime_pay": "Tiền lương làm thêm",
    "voluntary_sickness_coverage": "Chế độ ốm đau khi tham gia BHXH tự nguyện",
    "paid_annual_leave": "Tiền lương trong ngày nghỉ phép năm",
    "employment_security_prohibition": "Giữ giấy tờ hoặc yêu cầu đặt cọc khi giao kết hợp đồng",
}
_WORKER = r"(?:toi|em|minh|nguoi lao dong|nhan vien|cong nhan)"
_ANNUAL_PERIOD = r"(?:(?:trong )?(?:moi|mot|1) nam|hang nam|trong nam)"
_LEAVE_NAME = r"(?:(?:ngay )?nghi (?:phep(?: nam| hang nam)?|hang nam)|phep(?: nam)?)"
_HOW_MANY_DAYS = r"(?:bao nhieu|may) ngay"
UNSPECIFIED_DAYS_OFF = LookupTopic(
    "unspecified_days_off", "", ((LABOR, 111, (1,)), (LABOR, 113, (1, 2))),
    "Số ngày nghỉ phụ thuộc vào loại nghỉ bạn muốn hỏi.\n\n"
    "1. **Nếu hỏi phép năm**, khi làm đủ 12 tháng cho cùng một người sử dụng lao động, bạn được nghỉ "
    "hưởng nguyên lương 12 ngày làm việc nếu làm công việc bình thường. Mức 14 hoặc 16 ngày áp dụng "
    "tùy đối tượng và điều kiện làm việc. Nếu làm chưa đủ 12 tháng, số ngày phép tính theo tỷ lệ số tháng làm việc.\n\n"
    "2. **Nếu hỏi ngày nghỉ hằng tuần**, mỗi tuần bạn được nghỉ ít nhất 24 giờ liên tục. Nếu chu kỳ lao động "
    "đặc biệt khiến bạn không thể nghỉ hằng tuần, công ty phải bảo đảm bình quân mỗi tháng bạn được nghỉ ít nhất 4 ngày.",
    required_clause_points=((f"{LABOR}#d113-k1", "abc"),),
    clarification="Bạn đang hỏi về phép năm, nghỉ hằng tuần, nghỉ lễ hay nghỉ vì một việc cụ thể?",
)
_LEAVE_ENTITLEMENT = re.compile(
    rf"(?:{_ANNUAL_PERIOD} )?(?:(?:cong ty|doanh nghiep) cho )?(?:{_WORKER} )?(?:(?:duoc|co) )?"
    rf"(?:(?:(?:so ngay(?: duoc)?|thoi gian|thoi han) )?{_LEAVE_NAME}|"
    rf"{_LEAVE_NAME} (?:{_ANNUAL_PERIOD} )?(?:(?:duoc|la|co) )?{_HOW_MANY_DAYS}|(?:nghi )?{_HOW_MANY_DAYS} {_LEAVE_NAME})"
    rf"(?: {_ANNUAL_PERIOD})?"
)
_INDEPENDENT_QUESTIONS = {
    "notice": (r"thoi han bao truoc khi nghi viec(?: la bao lau)?|"
               r"(?:khi )?nghi viec (?:thi )?(?:can |phai )?bao truoc (?:bao lau|may ngay|bao nhieu ngay)"),
    "overtime_pay": (r"(?:(?:neu|khi) (?:(?:toi|em|minh) )?(?:dong y )?(?:lam them(?: gio)?|tang ca) (?:thi )?)?"
                     r"(?:(?:cong ty|doanh nghiep) (?:phai )?tra )?(?:tien |tien luong |luong )(?:lam them(?: gio)?|tang ca) "
                     r"(?:(?:cua toi |cho toi )?(?:duoc |phai )?(?:tinh |tra )?)?(?:nhu the nao|the nao|ra sao)"),
}
_INSURANCE_NAME = r"(?:bao hiem (?:xa hoi|xh)|bhxh)"
_INSURANCE_TYPES = r"(?:bat buoc va tu nguyen|tu nguyen va bat buoc|bat buoc|tu nguyen)"
_BENEFIT_NOUN = r"(?:che do|quyen loi)"
_BENEFIT_LIST = rf"(?:(?:nhung|cac) )?(?:gi|{_BENEFIT_NOUN}(?: gi| nao)?)"
_INSURANCE_FORM = rf"{_INSURANCE_NAME}(?: {_INSURANCE_TYPES})?"
_INSURANCE_BENEFITS_QUERY = re.compile(
    rf"(?:(?:cac|nhung) )?{_BENEFIT_NOUN} (?:(?:cua|ve|khi (?:tham gia|dong)) )?{_INSURANCE_FORM}"
    rf"(?: (?:gom|bao gom|co|la) {_BENEFIT_LIST}| (?:nhu )?the nao| ra sao| nao)?|"
    rf"(?:{_WORKER} )?(?:duoc )?huong (?:(?:nhung|cac) )?{_BENEFIT_NOUN} "
    rf"{_INSURANCE_FORM} (?:nao|gi)|"
    rf"(?:(?:neu|khi) )?(?:{_WORKER} )?(?:(?:tham gia|dong) )?{_INSURANCE_FORM} "
    rf"(?:(?:thi )?(?:co|gom|bao gom|duoc huong|huong|chi tra)(?: duoc)? )?{_BENEFIT_LIST}|"
    rf"(?:{_WORKER} )?(?:duoc )?huong {_BENEFIT_LIST} (?:khi (?:tham gia|dong)|tu) {_INSURANCE_FORM}"
)


def _overview_wording(fragment: str) -> str:
    # Only a stand-alone statement of employment can be background here. Keep
    # dates, contract terms, disputed status and every actual question intact.
    parts = re.split(r"[.,]", fragment, maxsplit=1)
    if len(parts) == 2 and re.fullmatch(rf"{_WORKER} (?:co|(?:da )?ky) {_CONTRACT}", fold_vietnamese(parts[0])):
        fragment = parts[1]
    text = re.sub(r"^(?:hien nay|hien|bay gio) ", "", fold_vietnamese(fragment))
    text = re.sub(r"^(?:(?:toi|em|minh) (?:co (?:hai|2|vai|mot so) cau hoi|muon (?:hoi|biet))|"
                  r"cho (?:toi|em|minh) (?:hoi|biet)|cho hoi|xin hoi) ", "", text)
    text = re.sub(r"(?:\s+(?:vay|nhi|nhe|nha|a|ha|ak))+$", "", text)
    text = re.sub(r"\bcty\b", "cong ty", text)
    text = re.sub(r"\bbn (?=ngay|che do|loai)", "bao nhieu ", text)
    text = re.sub(r"^(?:theo luat|theo quy dinh)(?: thi)? ", "", text)
    return re.sub(r"^(?:(?:theo )?quy dinh(?: chung)? ve|tong quan ve|tom tat ve|ve) ", "", text)


def _benefit_question_wording(wording: str) -> str:
    # A contract's stated length is not time already worked. Only ignore a
    # neutral statement of the term when the remaining request is an overview.
    wording = re.sub(rf"^(?:{_WORKER} )?lam (?:viec )?(?:(?:tai|o|cho) )?(?:cong ty|xuong may) (?:thi )?", "", wording)
    return re.sub(rf"^(?:(?:theo|voi) |(?:{_WORKER} )?(?:da |vua )?(?:ky|co|lam (?:viec )?theo) )"
                  rf"(?:hop dong(?: lao dong)?|hdld)(?: (?:khong xac dinh thoi han|"
                  rf"(?:xac dinh thoi han |co thoi han )?\d{{1,2}} (?:thang|nam)))? ", "", wording)


def _annual_leave_entitlement(wording: str) -> LookupTopic | None:
    wording = _benefit_question_wording(wording)
    wording = re.sub(r"\bphep thuong nien\b", "phep nam", wording)
    wording = re.sub(r"\s+(?:co luong|huong (?:nguyen )?luong)$", "", wording)
    wording = re.sub(r"\btheo (?:quy dinh (?:cua )?)?(?:bo )?luat lao dong(?: 2019)?\b", " ", wording)
    wording = " ".join(wording.split())
    if not re.search(rf"\b(?:phep nam|{_ANNUAL_PERIOD})\b", wording):
        return None
    if not _LEAVE_ENTITLEMENT.fullmatch(wording):
        # Word order varies in conversation. Every remaining word must describe the same
        # general entitlement. Dates, balances, job groups and disputes retain their meaning.
        direct = rf"{_HOW_MANY_DAYS}|co (?:duoc )?(?:nghi )?phep(?: nam)? khong"
        if not re.search(r"\b(?:phep|nghi hang nam)\b", wording) or not re.search(rf"\b(?:{direct})\b", wording):
            return None
        remaining = re.sub(rf"\b(?:{direct}|{_ANNUAL_PERIOD}(?: lam viec)?|{_LEAVE_NAME}|{_WORKER}|"
                           r"nguoi di lam|cong ty|doanh nghiep|ben|(?:phai )?cho|duoc|co|la|thi|nghi|ngay)\b", " ", wording)
        if remaining.strip():
            return None
    topic = next(topic for topic in TOPICS if topic.key == "annual_leave")
    return replace(topic, provisions=((LABOR, 113, (1, 2)), (LABOR, 114, ()), (DECREE, 66, (1,))),
                   required_clause_points=((f"{LABOR}#d113-k1", "abc"),))


def _insurance_benefits(wording: str, *, allow_label: bool = False) -> LookupTopic | None:
    wording = _benefit_question_wording(wording)
    wording = re.sub(rf"^ben (?={_INSURANCE_NAME}\b)", "", wording)
    wording = re.sub(rf"^(?:di lam (?=dong )|nguoi (?=tham gia {_INSURANCE_NAME}))", "", wording)
    wording = re.sub(r"(?:may|bao nhieu) (?:loai |nhom )?che do", "nhung che do nao", wording)
    wording = re.sub(rf"({_INSURANCE_FORM}) (?:thi )?(?:{_WORKER} )?(?:se )?duoc huong", r"\1 duoc huong", wording)
    wording = re.sub(r"(?:(?:cho|trong) )?(?:cac|nhung) truong hop (?:nao|gi)$", "nhung che do nao", wording)
    if not _INSURANCE_BENEFITS_QUERY.fullmatch(wording) and not (allow_label and re.fullmatch(_INSURANCE_FORM, wording)):
        return None
    compulsory = "bat buoc" in wording
    voluntary = "tu nguyen" in wording
    compulsory_guide = ("**BHXH bắt buộc** có 5 chế độ gồm ốm đau, thai sản, hưu trí, tử tuất và bảo hiểm tai nạn "
                        "lao động, bệnh nghề nghiệp. Bạn được hưởng từng chế độ khi đáp ứng các điều kiện tương ứng "
                        "(khoản 2 Điều 4 Luật Bảo hiểm xã hội).")
    voluntary_guide = ("**BHXH tự nguyện** có 4 chế độ gồm trợ cấp thai sản, hưu trí, tử tuất và bảo hiểm tai nạn "
                       "lao động. Chế độ bảo hiểm tai nạn lao động thực hiện theo Luật An toàn, vệ sinh lao động "
                       "(khoản 3 Điều 4 Luật Bảo hiểm xã hội).")
    if compulsory and not voluntary:
        key, clauses, guide = "compulsory_insurance_benefits", (2,), compulsory_guide
    elif voluntary and not compulsory:
        key, clauses, guide = "voluntary_insurance_benefits", (3,), voluntary_guide
    else:
        key, clauses, guide = "insurance_benefits", (2, 3), f"- {compulsory_guide}\n- {voluntary_guide}"
    points = {2: "abcdđ", 3: "abcd"}
    return LookupTopic(key, "", ((INSURANCE, 4, clauses),), guide, requested_reference="Điều 4 Luật Bảo hiểm xã hội",
                       required_clause_points=tuple((f"{INSURANCE}#d4-k{c}", points[c]) for c in clauses))


def _benefit_coverage(query: str) -> LookupTopic | None:
    """Check whether a benefit belongs to the stated insurance scheme."""
    if re.search(r"[?;&]\s*\S", query):
        return None
    text = fold_vietnamese(query)
    if re.search(r"\b(?:bao nhieu|may ngay|tinh tien|muc huong|thoi han|khi nao|ho so|thu tuc|"
                 r"khieu nai|cham tra|no luong|cham dut|thoi viec|mat viec|chua nghi|con du|"
                 r"bat buoc|truoc day|truoc nam|tung dong|dong ca|truoc do|truoc khi|sau khi|"
                 r"thai san|tai nan|nghe nghiep|khong luong|nghi bu|doi phep|bao luu|dong bu|truy thu|"
                 r"duoc gi|lam sao|lam gi|xu ly|xu phat|chuyen sang|chuyen tu|va|\d+)\b", text):
        return None
    if (re.search(rf"\b{_INSURANCE_NAME} tu nguyen\b", text)
            and re.search(r"\b(?:om dau|nghi om)\b", text) and re.search(r"huong|che do|chi tra", text)):
        return LookupTopic("voluntary_sickness_coverage", "", ((INSURANCE, 4, (3,)),),
                           "Người chỉ tham gia **BHXH tự nguyện không được hưởng chế độ ốm đau** khi nghỉ vì "
                           "bệnh. Khoản 3 Điều 4 Luật Bảo hiểm xã hội liệt kê các chế độ của BHXH tự nguyện "
                           "gồm trợ cấp thai sản, hưu trí, tử tuất và bảo hiểm tai nạn lao động.",
                           required_clause_points=((f"{INSURANCE}#d4-k3", "abcd"),))
    return None


def _question_fragments(query: str) -> list[str]:
    numbered = numbered_questions(query)
    if numbered:
        return numbered
    # Colloquial “với” can introduce another subject. Keep relations such as
    # “so với”, “đối với” inside the original request.
    parts = re.split(r"[?;&]+|[,+]\s*(?=(?:bhxh|bảo hiểm (?:xã hội|xh)|bao hiem (?:xa hoi|xh)|phép năm|phep nam|số ngày nghỉ|so ngay nghi)\b)|"
                     r"\b(?:và|va|đồng thời|dong thoi)\b|"
                     r"(?<!tôi )(?<!em )(?<!mình )(?<!vẫn )\bcòn\b(?!\s+(?:lại|dư|thiếu)\b)|"
                     r"(?<!so )(?<!đối )(?<!doi )\b(?:với|voi)\s+(?=(?:bhxh|bảo hiểm xã hội|bao hiem xa hoi|"
                     r"chế độ|che do|phép năm|phep nam|số ngày nghỉ|so ngay nghi)\b)", query, flags=re.I)
    fragments = []
    for part in parts:
        part = part.strip(" ,.\n\t!")
        if not part:
            continue
        if (fragments and re.search(rf"\b{_INSURANCE_NAME} (?:bat buoc|tu nguyen)$", fold_vietnamese(fragments[-1]))
                and re.match(r"(?:tu nguyen|bat buoc)\b", fold_vietnamese(part))):
            fragments[-1] += " và " + part
        else:
            fragments.append(part)
    return fragments


def _has_separate_requests(query: str) -> bool:
    from rag.benefit_evidence import asks_remaining_benefit_cases, continues_payment_question
    sentences = [part.strip() for part in query.split("?") if part.strip()]
    if len(sentences) == 2 and (asks_remaining_benefit_cases(*sentences) or continues_payment_question(*sentences)):
        return False
    fragments = _question_fragments(query)
    if len(fragments) < 2:
        return False
    return sum(bool(QUESTION_END.search(fold_vietnamese(part))) and not asks_if_conditions_change(part) for part in fragments) >= 2


def benefit_overview_provisions(query: str) -> set[str]:
    """Identify the provisions for a general benefits question, including the insurance type."""
    provisions = set()
    fragments = _question_fragments(query)
    for fragment in fragments:
        wording = _overview_wording(fragment)
        topic = _annual_leave_entitlement(wording) or _insurance_benefits(wording, allow_label=len(fragments) > 1)
        if not topic:
            return set()
        for doc, article, clauses in topic.provisions:
            parent = f"{doc}#d{article}"
            if clauses:
                provisions.update(f"{parent}-k{clause}" for clause in clauses)
            else:
                provisions.add(parent)
    return provisions


def benefit_overview_articles(query: str) -> set[str]:
    return {p.split("-k")[0] for p in benefit_overview_provisions(query)}


def matches_benefit_provision(chunk_id: str, provisions: set[str]) -> bool:
    return any(chunk_id == p or chunk_id.startswith(p + "-") or chunk_id == p.split("-k")[0] for p in provisions)


def current_benefit_request(query: str) -> str | None:
    """Keep a personal date separate from the date of the legal entitlement."""
    from rag.legal_time import worker_age_range

    # A dot inside a date such as 01.04.1993 does not start the request.
    fragments = re.split(r"(?:[,;!?]|\.(?!\d))\s*", query.strip(), maxsplit=1)
    if len(fragments) != 2:
        return None
    background, request = fragments
    background = fold_vietnamese(background)
    if re.match(r"(?:toi|em|minh) sinh\b", background):
        ages = worker_age_range(query)
        if not ages or ages[0] < 18:
            return None
    elif (not re.fullmatch(r"(?:toi|em|minh) (?:co (?:giai doan|thoi gian) |tung |da (?:tung )?)"
                           r"(?:cong tac|lam viec) (?:truoc|vao) (?:nam )?(?:19|20)\d{2}", background)
          or not re.match(r"(?:hien nay|hien|bay gio)\b", fold_vietnamese(request))
          or re.search(r"bao hiem|bhxh", fold_vietnamese(request))):
        return None
    return request if benefit_overview_articles(request) else None


def leave_without_employment_status_question(query: str) -> bool:
    """An entitlement alone supplies no reason to cite the definition of an employment contract."""
    text = fold_vietnamese(query)
    if not re.search(r"\b(?:ngay nghi|ngay phep|phep nam|phep thuong nien|nghi (?:phep|hang nam|hang tuan|le|tet))\b", text):
        return False
    # A dispute about who employs the worker can matter even without the words “hợp đồng”.
    contract = r"(?:hop dong(?: lao dong)?|hdld)"
    classification = (rf"dieu 13|(?:the nao la|co (?:phai|duoc (?:coi|xem)) la|duoc coi la) {contract}|"
                      rf"{contract} (?:la gi|duoc hieu|co nghia la)|(?:khong|chua) (?:duoc )?(?:ky |co |giao ket ){contract}|"
                      r"hop dong (?:khoan|dich vu|cong tac)|thoa thuan (?:mang ten|bang ten|cong viec)|"
                      r"giam sat|chiu (?:su )?(?:quan ly|dieu hanh)|lao dong tu do|thoi vu|cong tac vien|ctv|"
                      r"khoan viec|thu viec|quan he lao dong|tu cach|chu su dung|"
                      r"khong (?:phai la |phai |duoc coi la )?(?:nhan vien|nguoi lao dong)|"
                      r"bang mieng|tra cong|ai (?:la|duoc coi la) nguoi su dung lao dong")
    return not re.search(rf"\b(?:{classification})\b", text)


def independent_overviews(query: str, builder: ContextBuilder) -> list[LookupTopic]:
    """Answer independent requests only when every part has a supported interpretation."""
    from rag.employee_questions import employee_question
    from rag.overtime_rates import overtime_lookup
    from rag.personal_entitlements import personal_entitlement
    from rag.workplace_provisions import workplace_provision

    fragments = _question_fragments(query)
    if len(fragments) == 1:
        fragments = [s.strip() for s in query.split(",")]  # Accept only if both parts match below.
    if len(fragments) < 2:
        return []
    independent = _has_separate_requests(query)
    if independent:
        from rag.issue_decomposer import IssueDecomposer
        issues = IssueDecomposer().decompose(query)
        # Use exactly the same subject and backward references for lookup and vector search.
        # A narrative clause or two operands of one calculation are not independent questions.
        if len(issues) == len(fragments) and all(
            fold_vietnamese(issue.semantic_query).startswith(fold_vietnamese(fragment))
            for issue, fragment in zip(issues, fragments, strict=True)
        ):
            fragments = [issue.semantic_query for issue in issues]
    parts = []
    keys = set()
    for fragment in fragments:
        wording = _overview_wording(fragment)
        part = (_annual_leave_entitlement(wording) or _insurance_benefits(wording, allow_label=True)
                or _employment_overview(wording) or _benefit_coverage(fragment))
        if not part and re.search(r"phep nam|nghi (?:phep|hang nam)|ngay phep", wording):
            personal = personal_entitlement(fragment, builder)
            if personal and personal.key in {"personal_annual_leave", "annual_leave_seniority"}:
                part = personal
        if not part:
            key = next((key for key, pattern in _INDEPENDENT_QUESTIONS.items() if re.fullmatch(pattern, wording)), None)
            part = next((topic for topic in TOPICS if topic.key == key), None) if key else None
        if not part:
            part = (probation_wage_floor(fragment, builder) or employee_question(fragment)
                    or overtime_lookup(fragment, builder))
        if part and part.key == "notice_case" and part.clarification and parts:
            # Only carry an explicitly stated current contract for the same speaker.
            # A former job, conditional offer or a second person's contract is not this employee's term.
            prior = fold_vietnamese(fragments[0])
            current = fold_vietnamese(fragment)
            contract = re.search(r"\b(?:toi|em|minh) (?:dang lam theo|dang co|dang thuc hien) "
                                 r"((?:hop dong(?: lao dong)?|hdld) (?:khong xac dinh thoi han|"
                                 r"(?:(?:xac dinh thoi han|co thoi han) )?\d{1,2} (?:thang|nam)))\b", prior)
            if (contract and re.search(r"\b(?:toi|em|minh)\b", current)
                    and not re.search(r"hop dong|hdld", current)
                    and len(re.findall(r"\bhop dong\b|\bhdld\b", prior)) == 1
                    and not re.search(r"\b(?:neu|gia su|truoc day|cong ty cu|da het han|dac thu)\b", prior)):
                from rag.employee_questions import notice_for_case
                part = notice_for_case(current + " " + contract[1]) or part
        if not part and re.search(r"ban (?:goc|chinh)|dat coc", wording):
            part = lookup_topic(fragment)
        title = _OVERVIEW_TITLES.get(part.key) if part else None
        if independent and not title:
            part = part or workplace_provision(fragment, builder)
            title = _OVERVIEW_TITLES.get(part.key) if part else None
            if not title and part and part.exact_chunk_ids and not part.clarification:
                first = builder._get_chunk_by_id(part.exact_chunk_ids[0]) or {}
                title = first.get("article_title")
        if (not part or not title or part.key in keys or not part.guide
                or (part.clarification and part.key not in {"personal_annual_leave", "notice_case"})):
            return []
        keys.add(part.key)
        body = re.sub(r"(?m)^\d+\. ", "- ", part.guide)
        parts.append(replace(part, key=title, guide=body))
    return parts


_SETTLEMENT_LIMITS = re.compile(
    r"trong thời hạn (\d+ ngày(?: làm việc)?) kể từ ngày chấm dứt hợp đồng lao động, "
    r"hai bên có trách nhiệm thanh toán[^:;.]+?trừ trường hợp sau đây có thể kéo dài "
    r"nhưng không được quá (\d+ ngày(?: làm việc)?)\b", re.I,
)


def settlement_limits(source: str) -> tuple[str, str] | None:
    rule = _SETTLEMENT_LIMITS.search(" ".join(source.split()))
    return (rule[1].lower(), rule[2].lower()) if rule else None


def settlement_deadline(query: str, builder: ContextBuilder) -> LookupTopic | None:
    text = fold_vietnamese(query)
    contract = r"(?:hop dong(?: lao dong)?|hdld)"
    termination = rf"cham dut {contract}|{contract} (?:da )?cham dut|(?:sau )?khi nghi viec|da nghi viec"
    payment = r"thanh toan(?: (?:day du|het))?(?: (?:cac khoan(?: tien)?|tien luong|luong con lai))?|tra (?:het )?(?:tien )?luong (?:cuoi cung|con lai|thang cuoi)"
    if not re.search(termination, text) or not re.search(payment, text):
        return None
    requested = r"(?:\d+|bao nhieu|may) ngay(?: lam viec)?|bao lau|thoi han(?: la)?"
    if not re.search(requested, text):
        return None
    other = re.sub(rf"\b(?:{termination}|{payment}|{requested})\b", " ", text)
    deadline_only = (re.search(r"tra (?:het )?(?:tien )?luong (?:cuoi cung|thang cuoi|con lai)", text)
                     and not _has_separate_requests(query)
                     and not re.search(r"bao nhieu tien|lai suat|tien lai|boi thuong|xu phat|"
                                       r"tro cap|bhxh|nghi phep|bao truoc|khieu nai|khoi kien", text))
    if not deadline_only and re.sub(r"\b(?:cong ty|doanh nghiep|hai ben|nguoi su dung lao dong|nguoi lao dong|thong thuong|"
              r"(?:co )?lien quan den quyen loi(?: cua (?:hai|moi) ben)?|quyen loi cua (?:hai|moi) ben|"
              r"trong vong|trong|bao lau|sau khi|ke tu ngay|ke tu|khi|sau|truong hop nao|duoc keo dai|"
              r"cho toi|cho em|cho hoi|xin hoi|co|phai|la|de|thi|dung|khong|vay|theo luat)\b", "", other).strip():
        return None
    topic = LookupTopic("termination_settlement_deadline", "", ((LABOR, 48, (1,)),), "",
                        requested_reference="khoản 1 Điều 48 Bộ luật Lao động", inline_provisions=True)
    context = complete_topic_context(builder, topic, query)
    if not context:
        return topic
    source = context.evidence_blocks[0].content
    limits = settlement_limits(source)
    if not limits:
        return topic
    days, cap = limits
    guide = (f"Hai bên phải thanh toán trong **{days} kể từ ngày hợp đồng chấm dứt**. Thời hạn này áp dụng cho "
             f"các khoản tiền liên quan đến quyền lợi của mỗi bên. Theo khoản 1 Điều 48 Bộ luật Lao động, thời hạn chỉ được "
             f"kéo dài đến tối đa **{cap}** trong các trường hợp sau.")
    cases = re.findall(r"^[a-zđ]\)\s*(.+)", source, flags=re.M)
    if not cases:
        return topic
    guide += "\n\n" + "\n\n".join(f"{i}. {case.rstrip(';.')}." for i, case in enumerate(cases, 1))
    return replace(topic, guide=guide, inline_provisions=False)


def material_liability_clause(query: str) -> str | None:
    """Distinguish damaged property from lost property or excess material consumption."""
    text = fold_vietnamese(query)
    if not re.search(r"boi thuong|trach nhiem vat chat|thiet hai|khau tru", text):
        return None
    loss = bool(re.search(r"\b(?:lam |danh |de )?mat (?:dung cu|thiet bi|tai san|vat tu|may moc|"
                          r"may tinh)|tieu hao vat tu (?:qua|vuot) (?:qua )?dinh muc", text))
    damage = bool(re.search(r"\b(?:lam (?:hu )?hong|hu hong|roi hong|lam vo|lam gay)\b", text))
    if loss == damage or re.search(r"phan biet|so sanh|cac truong hop|khong (?:lam |danh |de )?mat|"
                                   r"khong (?:lam )?(?:hu )?hong", text):
        return None
    return f"{LABOR}#d129-k{2 if loss else 1}"


def _calendar_entitlement(query: str, text: str) -> LookupTopic | None:
    from rag.legal_time import query_event_time
    if not re.search(r"24 (?:thang )?11|27 (?:thang )?0?7|van hoa viet nam|thuong binh liet si|to quoc tri an|ngay (?:nghi )?le", text):
        return None
    event = query_event_time(query)
    if event.error or event.start.year != event.end.year or event.start.year < 2021:
        return None
    year = event.end.year
    year_words = r"(?:nam (?:nay|ngoai|sau|toi|20\d{2})|20\d{2})"
    day_name = r"(?:24 (?:thang )?11|van hoa viet nam|27 (?:thang )?0?7|thuong binh liet si|to quoc tri an)"
    simple = re.fullmatch(rf"(?:{year_words} )?(?:nguoi lao dong |toi )?(?:vao )?(?:ngay )?(?P<day>{day_name})"
                          rf"(?: {year_words})? (?:nguoi lao dong |toi )?(?:co )?(?:phai la ngay (?:nghi )?le|"
                          r"(?:duoc )?nghi(?: lam viec| lam| le)?)"
                          rf"(?: (?:co |duoc )?huong (?:nguyen )?luong)?(?: hay khong| khong)?(?: {year_words})?", text)
    annual = re.fullmatch(rf"(?:(?:trong )?{year_words} )?(?:(?:nguoi lao dong|lao dong viet nam) )?"
                          r"(?:(?:co|duoc nghi|duoc) )?(?:tong cong |tat ca )?(?:may|bao nhieu) ngay "
                          r"(?:nghi )?le(?: tet)?(?: (?:duoc )?huong (?:nguyen )?luong)?"
                          rf"(?: (?:trong |moi )?(?:{year_words}|nam))?", text)
    if not simple and not annual:
        return None
    base = next(t for t in TOPICS if t.key == "holidays")
    if simple and simple["day"].startswith(("27 ", "thuong binh", "to quoc")):
        if year < 2027:
            return replace(base, guide=f"Ngày 27/7/{year} không thuộc các ngày nghỉ lễ hưởng nguyên lương "
                           "theo khoản 1 Điều 112 Bộ luật Lao động áp dụng vào thời điểm này.",
                           applicability_query=f"27/7/{year}")
        return replace(base, guide=f"Ngày 27/7/{year} là ngày nghỉ lễ hưởng nguyên lương. " + _HOLIDAY_AMENDMENT,
                       applicability_query=f"27/7/{year}", source_note=_HOLIDAY_SOURCE_NOTE)
    return _holiday_year(base, year, bool(simple), annual=True)


_HOLIDAY_AMENDMENT = (
    "Theo thông tin Chính phủ công bố về luật Quốc hội thông qua ngày 21/11/2026, từ 01/03/2027 "
    "lịch nghỉ lễ theo Bộ luật Lao động có thêm ngày 27/7 và ghi nhận ngày 24/11. "
    "[Thông tin của Chính phủ](https://xaydungchinhsach.chinhphu.vn/bo-sung-2-ngay-nghi-le-duoc-huong-nguyen-luong-119261121140345748.htm)."
)
_HOLIDAY_SOURCE_NOTE = "Phần sửa đổi năm 2027 được đối chiếu với thông báo của Chính phủ. Kho hiện chưa có toàn văn luật sửa đổi để trích số điều, khoản mới."


def _holiday_year(base: LookupTopic, year: int, culture_day: bool = False, *, annual: bool = False) -> LookupTopic:
    # For an annual calendar, check the new entitlement on the actual holiday.
    when = f"24/11/{year}" if annual else ""
    if year < 2026:
        guide = (f"Ngày 24/11/{year} chưa phải ngày nghỉ lễ hưởng nguyên lương theo khoản 1 Điều 112."
                 if culture_day else base.guide)
        return replace(base, guide=guide, applicability_query=when)
    ids = ("NQ_28_2026#d2-k1",)
    if culture_day:
        return replace(base, provisions=(), exact_chunk_ids=ids, applicability_query=when,
                       guide=f"Ngày 24/11/{year} là Ngày Văn hóa Việt Nam. Người lao động được nghỉ làm việc "
                             "và hưởng nguyên lương theo khoản 1 Điều 2 Nghị quyết 28/2026/QH16.")
    if year == 2026:
        extra = ("Trong năm 2026, người lao động Việt Nam có **12 ngày nghỉ lễ, Tết hưởng nguyên lương**. "
                 "Khoản 1 Điều 2 Nghị quyết 28/2026/QH16 bổ sung ngày 24/11 (Ngày Văn hóa Việt Nam). ")
    else:
        extra = (f"Theo lịch áp dụng từ năm 2027, người lao động Việt Nam có **13 ngày nghỉ lễ, Tết "
                 f"hưởng nguyên lương** trong năm {year}. Ngày 24/11 đã được quy định tại khoản 1 Điều 2 "
                 "Nghị quyết 28/2026/QH16 và chỉ tính một lần. " + _HOLIDAY_AMENDMENT + " ")
    return replace(base, exact_chunk_ids=ids, applicability_query=when,
                   source_note=_HOLIDAY_SOURCE_NOTE if year >= 2027 else "",
                   guide=extra + "\n\n" + base.guide.replace("Khoản 1 Điều 112 Bộ luật Lao động 2019 quy định",
                                                              "Trong tổng số trên, khoản 1 Điều 112 bản năm 2019 quy định"))


def lookup_topic(query: str) -> LookupTopic | None:
    from rag.minimum_wage_rules import minimum_wage_rule
    from rag.penalty_lookup import penalty_decree_transition
    from rag.worker_representation import representation_rule
    text = fold_vietnamese(query.replace("&", " và ")).strip()
    if re.fullmatch(r"(?:(?:muc |tien )?tro cap huu tri xa hoi)(?: hang thang)?"
                    r"(?: hien nay| hien tai)?(?: la| duoc)? bao nhieu(?: tien| dong)?"
                    r"(?: moi thang| mot thang)?(?: (?:vao |tu )?(?:ngay |thang |nam )?[\d ]+)?", text):
        from datetime import date

        from rag.legal_time import query_event_time
        event = query_event_time(query)
        if not event.error and event.start >= date(2026, 10, 5):
            return LookupTopic("social_retirement_amount", "", (),
                               "Mức trợ cấp hưu trí xã hội là **540.000 đồng/tháng**. Người đồng thời thuộc diện "
                               "hưởng trợ cấp xã hội hằng tháng được hưởng chế độ cao hơn. Nghị định 335/2026/NĐ-CP "
                               "có hiệu lực ngày 05/10/2026. Người đang hưởng theo Nghị định 176/2025/NĐ-CP "
                               "được chuyển sang mức tương ứng từ ngày 01/07/2026.",
                               exact_chunk_ids=("ND_335_2026#d31-k1", "ND_335_2026#d32-k1", "ND_335_2026#d32-k3"))
        if not event.error and date(2025, 7, 1) <= event.start <= event.end < date(2026, 7, 1):
            return LookupTopic("social_retirement_amount", "", (),
                               "Mức trợ cấp hưu trí xã hội trong thời gian bạn hỏi là **500.000 đồng/tháng**. "
                               "Nếu đồng thời thuộc diện hưởng trợ cấp xã hội hằng tháng, người hưởng nhận chế độ cao hơn.",
                               exact_chunk_ids=("ND_176_2025#d3-k1",))
    calendar = _calendar_entitlement(query, text)
    if calendar:
        return calendar
    liability = material_liability_clause(query)
    if (liability is not None and liability == f"{LABOR}#d129-k2" and re.search(r"boi thuong|trach nhiem vat chat", text)
            and not re.search(r"\d|bao nhieu (?:tien|dong)|phat|tru luong|khau tru|ky luat|sa thai|"
                              r"thu tuc|thoi hieu|thoi han|khieu nai|khoi kien|chua thanh nien|\bva con\b", text)
            and not _has_separate_requests(query)):
        return LookupTopic("entrusted_property_loss", "", (),
                           "Nếu người lao động làm mất tài sản được giao hoặc tiêu hao vật tư quá định mức, "
                           "họ phải **bồi thường một phần hoặc toàn bộ** theo thời giá thị trường hoặc nội quy lao động. "
                           "Nếu hai bên có hợp đồng trách nhiệm, mức bồi thường thực hiện theo hợp đồng đó.\n\n"
                           "Người lao động được miễn bồi thường nếu nguyên nhân thuộc trường hợp khách quan quy định "
                           "tại khoản 2 Điều 129 Bộ luật Lao động, như thiên tai hoặc hỏa hoạn, mà họ không thể lường trước "
                           "và không thể khắc phục dù đã áp dụng mọi biện pháp cần thiết trong khả năng của mình.",
                           exact_chunk_ids=(liability,))
    representation = representation_rule(text, query)
    if representation:
        return representation
    if (re.search(r"nghi om|bi om|om dau", text) and re.search(r"tham gia tro lai|dong (?:bhxh )?tro lai", text)
            and re.search(r"thang dau|ngay trong thang", text)
            and re.search(r"luong (?:dung |lam |nao|thang)|(?:can cu|co so) (?:dong|tinh)", text)
            and not re.search(r"cham con|dong tu nguyen|duong suc|tai nan|bao nhieu tien|ho so|"
                              r"thu tuc|tinh giup|nghi phep|truoc nam|\b20\d{2}\b", text)):
        return LookupTopic("sickness_wage_after_resuming", "", (),
                           "Nếu bạn nghỉ hưởng chế độ ốm đau ngay trong tháng đầu tham gia BHXH bắt buộc trở lại, "
                           "cơ quan BHXH dùng **tiền lương làm căn cứ đóng BHXH của chính tháng tham gia trở lại** "
                           "để tính trợ cấp. Điểm b khoản 1 Điều 45 Luật Bảo hiểm xã hội quy định trường hợp này.",
                           exact_chunk_ids=(f"{INSURANCE}#d45-k1-b",))
    wage = minimum_wage_rule(text, query)
    if wage:
        return wage
    if (re.search(r"(?:cham (?:tra )?luong|tra luong (?:cham|tre)) (?:tu )?15 ngay tro len", text)
            and re.search(r"boi thuong|den bu|tien lai", text)
            and not _has_separate_requests(query)
            and not re.search(r"\b(?:muc phat|xu phat|bao nhieu tien|tinh tien|trieu|dong mot|lai suat \d|"
                              r"thiet hai|khoi kien|nghi viec|cham dut|tranh chap|sa thai)\b", text)):
        topic = next(topic for topic in TOPICS if topic.key == "wage_delay_interest")
        return replace(topic, provisions=((LABOR, 97, (4,)),))
    if "2022" in text or "2026" in text:
        transition = penalty_decree_transition(query)
        if transition:
            return transition
    wording = _overview_wording(query)
    overview = _employment_overview(text) or _annual_leave_entitlement(wording) or _insurance_benefits(wording) or _benefit_coverage(query)
    if overview:
        return overview
    # Only a request for the provision itself. A dispute that cites the
    # same article still needs the ordinary case-analysis pipeline.
    reference = _requested_provision(query)
    if reference:
        return reference
    oral = re.search(r"thoa thuan mieng|bang mieng|bang loi noi|hop dong mieng", text)
    duration = re.search(r"(?:hop dong(?: lao dong)?|hdld)(?: co)?(?: thoi han)? (\d+) (thang|nam)\b", text)
    if (oral and duration and int(duration[1]) > 0 and re.search(r"hop le|van ban|hop phap", text)
            and not re.search(r"phat|boi thuong|dong bao hiem|cham dut|thu viec|tranh chap|vo hieu|truy thu", text)):
        return LookupTopic("oral_contract_form", "", ((LABOR, 14, (1, 2)),),
                           f"Với hợp đồng lao động có thời hạn {duration[1]} {('tháng' if duration[2] == 'thang' else 'năm')}, "
                           "hai bên **phải giao kết bằng văn bản**. Hợp đồng điện tử dưới hình thức thông điệp dữ liệu hợp lệ "
                           "có giá trị như văn bản. Khoản 2 Điều 14 chỉ cho phép giao kết bằng lời nói khi thời hạn "
                           "**dưới 1 tháng**, với một số ngoại lệ vẫn phải lập văn bản. Việc giao kết sai hình thức "
                           "không tự nó giải quyết câu hỏi về quyền lợi đã phát sinh khi bạn thực tế làm việc.")
    if (re.search(r"lam them|tang ca", text) and re.search(r"\d+ (?:tieng|gio) (?:trong )?(?:mot |1 |moi )?thang", text)
            and re.search(r"dong y|gioi han|toi da|cho phep", text)
            and not re.search(r"tien|luong|phat|thien tai|thien dich|hoa hoan|tham hoa|quoc phong|202[012]|"
                              r"mang thai|chua thanh nien|giam|khieu nai|dieu 108|bao nhieu nam", text)):
        return LookupTopic("monthly_overtime_limit", "", ((LABOR, 107, (3,)),),
                           "Trong trường hợp làm thêm thông thường, dù bạn đồng ý, công ty vẫn phải giữ tổng số giờ làm thêm "
                           "**không quá 40 giờ trong 1 tháng** theo điểm b khoản 2 Điều 107. Công ty còn phải tuân thủ giới hạn "
                           "trong ngày. Điểm c quy định mức thông thường trong năm là 200 giờ. Một số ngành nghề và trường hợp "
                           "tại khoản 3 được đến 300 giờ trong năm. Giới hạn theo năm không thay thế giới hạn theo tháng.",
                           exact_chunk_ids=_OVERTIME_CONSENT_AND_LIMITS)
    if (re.search(r"hop dong(?: lao dong)? (?:xac dinh|co) thoi han|hdld xac dinh thoi han", text)
            and "het han" in text and re.search(r"ky (?:tiep|them|lai)|hop dong moi|chuyen thanh", text)
            and not re.search(r"nuoc ngoai|cong doan|cao tuoi|giam doc|luong|tro cap|boi thuong|thu viec|"
                              r"thai san|mang thai|bi sa thai|phu luc|bao truoc|bao hiem|xu phat", text)):
        return LookupTopic("fixed_term_renewal", "", ((LABOR, 20, (1, 2)),),
                           "1. **Thời hạn ban đầu.** Một hợp đồng lao động xác định thời hạn có thể kéo dài tối đa "
                           "**36 tháng**, tính từ ngày hợp đồng có hiệu lực (điểm b khoản 1 Điều 20).\n\n"
                           "2. **Khi hết hạn mà bạn vẫn làm việc.** Hai bên có 30 ngày để ký hợp đồng mới. Trong khoảng này, "
                           "quyền và nghĩa vụ vẫn theo hợp đồng cũ. Nếu hết 30 ngày mà hai bên chưa ký mới, hợp đồng cũ "
                           "trở thành **hợp đồng không xác định thời hạn** (điểm a, b khoản 2 Điều 20).\n\n"
                           "3. **Số lần ký tiếp.** Nếu hai bên ký tiếp hợp đồng xác định thời hạn thì thông thường chỉ được "
                           "ký thêm **1 lần**. Sau đó, nếu bạn tiếp tục làm việc, hai bên phải ký hợp đồng không xác định thời hạn. "
                           "Điểm c khoản 2 Điều 20 có ngoại lệ cho người được thuê làm giám đốc doanh nghiệp có vốn nhà nước "
                           "và các trường hợp được dẫn chiếu tại khoản 1 Điều 149, khoản 2 Điều 151, khoản 4 Điều 177.")
    if (re.search(r"lam (?:hong|hu hong)|gay thiet hai", text) and re.search(r"dung cu|thiet bi|tai san", text)
            and re.search(r"so suat|vo y|khong nghiem trong", text) and re.search(r"khau tru|tru luong", text)
            and re.search(r"toi da|gioi han|nhieu nhat", text) and not re.search(
                r"thien tai|hoa hoan|lam mat|mat dung cu|ho so|thu tuc|cham dut|xu phat|thu viec|khoi kien|bao nhieu tien", text)):
        return LookupTopic("damage_and_deduction_limits", "", ((LABOR, 129, (1,)), (LABOR, 102, (1, 2, 3))),
                           "1. **Mức bồi thường.** Nếu bạn gây thiệt hại không nghiêm trọng do sơ suất và giá trị thiệt hại "
                           "**không quá 10 tháng lương tối thiểu vùng** áp dụng tại nơi làm việc, bạn phải bồi thường nhiều nhất "
                           "**3 tháng tiền lương**. Chỉ biết dụng cụ bị hỏng do vô ý chưa đủ để áp dụng mức này nếu chưa biết giá trị "
                           "thiệt hại (khoản 1 Điều 129 Bộ luật Lao động).\n\n"
                           "2. **Mức trừ vào lương mỗi tháng.** Bạn có quyền biết lý do khấu trừ. Công ty chỉ được khấu trừ tối đa "
                           "**30% tiền lương thực trả hằng tháng** sau khi đã trích nộp BHXH bắt buộc, BHYT, bảo hiểm thất nghiệp "
                           "và thuế thu nhập cá nhân (Điều 102). Đây là giới hạn mỗi tháng, khác với tổng số tiền phải bồi thường.")
    agreed_pay = re.search(r"deal luong|thoa thuan (?:muc |tien )?luong|(?:muc )?luong (?:da thoa thuan|theo hop dong)", text)
    pay_shortfall = re.search(r"chi (?:duoc )?(?:tra|nhan)|tra (?:thieu|thap hon)|(?:giu lai|tru|khau tru).{0,32}luong", text)
    if (agreed_pay and pay_shortfall and re.search(r"\b(?:phi|le phi)\b", text)
            and not re.search(r"thu viec|hoc phi|dao tao|sa thai|cham dut|tien phat|xu phat|khoi kien|thoi hieu|tang ca|luong toi thieu", text)):
        return LookupTopic("unexplained_wage_deduction", "", (),
            "1. **Tiền lương công ty phải trả.** Nếu bạn đã làm đủ công việc và thời gian ứng với mức lương "
            "hai bên thỏa thuận, công ty phải trả đủ tiền lương đó. Bạn hãy đối chiếu thỏa thuận lương với "
            "bảng kê của cùng kỳ để biết chính xác khoản nào tạo ra chênh lệch (khoản 1 Điều 94 và Điều 95 Bộ luật Lao động).\n\n"
            "2. **Khoản phí bị giữ lại.** Công ty phải ghi rõ trên bảng kê nội dung và số tiền khấu trừ. "
            "Bạn có quyền biết lý do. Điều 102 cho phép khấu trừ lương để bồi thường thiệt hại khi người lao động "
            "làm hư hỏng dụng cụ, thiết bị hoặc tài sản của công ty theo Điều 129. Chỉ gọi khoản giữ lại là “phí” "
            "chưa đủ căn cứ để công ty trừ lương.\n\n"
            "3. **Cách yêu cầu trả phần thiếu.** Bạn nên giữ thỏa thuận lương, tin nhắn và chứng từ nhận tiền. "
            "Bạn có thể yêu cầu công ty cung cấp bảng kê, giải thích căn cứ của khoản phí và thanh toán phần lương "
            "còn thiếu sau khi đối chiếu.",
            exact_chunk_ids=(f"{LABOR}#d94-k1", f"{LABOR}#d95-k1", f"{LABOR}#d95-k3",
                             f"{LABOR}#d102-k1", f"{LABOR}#d102-k2", f"{LABOR}#d129-k1"))
    who = r"(?:nguoi su dung lao dong|doanh nghiep|cong ty)"
    termination = (who + r" (?:(?:duoc|co quyen|co the) )?don phuong cham dut (?:hop dong(?: lao dong)?|hdld) "
                   r"(?:ma )?(?:khong (?:can|phai)|mien) bao truoc(?: cho nguoi lao dong)?")
    when = r"(?:khi nao|(?:trong )?(?:nhung |cac )?truong hop nao)"
    if re.fullmatch(rf"(?:{when} (?:thi )?{termination}|{termination} {when})", text):
        return LookupTopic("employer_no_notice", "", (), EMPLOYER_NO_NOTICE_GUIDE, exact_chunk_ids=EMPLOYER_NO_NOTICE_IDS)
    if re.fullmatch(r"(?:(?:co )?(?:nhung|cac|may|bao nhieu) hinh thuc (?:xu ly )?ky luat(?: lao dong)?(?: nao)?|"
                    r"(?:cac )?hinh thuc (?:xu ly )?ky luat(?: lao dong)? (?:la gi|gom nhung gi|"
                    r"gom nhung hinh thuc nao|gom may loai))", text):
        return LookupTopic("discipline_forms", "", ((LABOR, 124, (1, 2, 3, 4)),),
                           "Điều 124 Bộ luật Lao động quy định **bốn hình thức xử lý kỷ luật lao động**.\n\n"
                           "1. Khiển trách.\n2. Kéo dài thời hạn nâng lương không quá 06 tháng.\n3. Cách chức.\n4. Sa thải.")
    # Only settle an explicitly punitive deduction. Lost working time, damage,
    # performance bonuses and requests for remedies require different evidence.
    if (re.search(r"\b(?:phat tien|(?:cat|tru|cat giam) (?:tien )?luong)\b", text)
            and re.search(r"\b(?:thay(?: the)? (?:cho )?(?:viec |hinh thuc )?(?:xu ly )?ky luat|"
                          r"(?:de|nham) (?:xu ly )?ky luat)\b", text)
            and not re.search(r"xu phat|muc phat|hanh chinh|boi thuong|thiet hai|khieu nai|khoi kien|"
                              r"tien thuong|thue|hoan tra|doi lai|sa thai|thu tuc|trinh tu|"
                              r"hinh thuc (?:ky luat|xu ly) nao|nhung hinh thuc|ky luat nao", text)
            and not _has_separate_requests(query)):
        return LookupTopic("disciplinary_wage_fine", "", ((LABOR, 127, (2,)),),
                           "**Công ty không được phạt tiền hoặc cắt lương để xử lý kỷ luật người lao động.** "
                           "Khoản 2 Điều 127 Bộ luật Lao động cấm cả hai cách này. "
                           "Ví dụ, nếu bạn vi phạm nội quy, công ty cũng không được trừ một khoản trên bảng lương "
                           "để làm tiền phạt cho vi phạm đó.")
    if (re.search(r"\b(?:di|den|vao (?:lam|ca)) (?:tre|muon)\b|\bve som\b", text)
            and re.search(r"\b(?:tien phat|phat tien|phat \d[\d ]* (?:ngan|nghin|trieu|dong)|"
                          r"(?:cat|tru) luong (?:de|thay) (?:phat|ky luat))\b", text)
            and (re.search(r"(?:dung (?:luat|quy dinh)|dung|hop (?:phap|ly)|duoc phep|co duoc|vi pham|trai luat)(?: hay)? khong$", text)
                 or (text.endswith(" khong") and re.search(r"\b(?:co duoc|duoc phep|co quyen)\b.{0,55}\b(?:phat|tru|cat)\b", text)))
            and not re.search(r"(?:(?:khong|chua) (?:bi |he )?(?:phat|tru|cat)|boi thuong|thiet hai|thiet bi|tai san|"
                              r"khoi kien|khieu nai|doi lai|xu phat|muc phat|tra lai|sa thai|noi quy|tien thuong|chuyen can|"
                              r"thoi gian khong lam|phut khong lam|lam them|thu viec|hinh thuc|khau tru thue|bao hiem|"
                              r"hanh chinh|\bva\b|dong thoi)", text)
            and len(text.split()) <= 45 and not _has_separate_requests(query)):
        return LookupTopic("fine_for_lateness", "", ((LABOR, 127, (2,)),),
                           "Công ty **không được phạt tiền hoặc cắt lương** để xử lý việc bạn vi phạm giờ làm. "
                           "Nếu khoản bị trừ trên bảng lương là tiền phạt đi muộn hoặc về sớm, "
                           "khoản phạt đó vi phạm khoản 2 Điều 127 Bộ luật Lao động.")
    if (text.startswith(("nhung truong hop nao", "truong hop nao", "nhung ly do nao"))
            and "ly do chinh dang" in text and "bo viec" in text and "sa thai" in text
            and not re.search(r"toi|\bem\b|cong ty toi|thu tuc|khieu nai|khoi kien|boi thuong|thoi hieu", text)):
        return LookupTopic("justified_absence", "", ((LABOR, 125, (4,)),),
                           "Khoản 4 Điều 125 liệt kê các lý do chính đáng gồm thiên tai, hỏa hoạn, "
                           "bản thân hoặc thân nhân bị ốm có xác nhận của cơ sở khám bệnh, chữa bệnh có thẩm quyền, "
                           "và các trường hợp khác được quy định trong nội quy lao động. "
                           "Chỉ tính những ngày tự ý bỏ việc mà không có lý do chính đáng khi xét căn cứ sa thải này.")
    if (re.search(r"(?:tuyen|nhan) .{0,45}(?:hoc nghe|tap nghe)", text) and "de lam viec cho" in text
            and ("hoc phi" in text or re.search(r"thoi (?:gian|han) (?:hoc|tap) nghe|(?:hoc|tap) nghe toi da", text))
            and not re.search(r"hoan (?:tra|lai)|boi thuong|xu phat|khieu nai|thu tuc|truong nghe|"
                              r"tra luong|tien luong|bao hiem|do tuoi|bao nhieu tuoi|co phai ky hop dong lao dong|"
                              r"ho tro|thu viec|quyen loi khac|phi khac|co phai dang ky", text)):
        parts = []
        clauses = []
        if re.search(r"thoi (?:gian|han) hoc nghe|hoc nghe toi da|hoc nghe (?:bao lau|may thang)", text):
            clauses.append(1)
            parts.append("Thời gian học nghề phụ thuộc vào chương trình đào tạo của từng trình độ theo khoản 1 Điều 61.")
        if re.search(r"thoi (?:gian|han) (?:hoc nghe )?tap nghe|tap nghe (?:toi da|bao lau|may thang)", text):
            clauses.append(2)
            parts.append("Người sử dụng lao động được tuyển người vào tập nghề trong thời hạn **tối đa 3 tháng**, theo khoản 2 Điều 61 Bộ luật Lao động.")
        if "hoc phi" in text and re.search(r"(?:co duoc |duoc phep )?thu(?: tien)? hoc phi|(?:dong|nop) hoc phi", text):
            clauses.append(3)
            parts.append("Khi tuyển người vào học nghề, tập nghề để làm việc cho mình, người sử dụng lao động "
                         "**không được thu học phí**, theo khoản 3 Điều 61 Bộ luật Lao động.")
        if not parts:
            return None
        provisions = [(LABOR, 61, tuple(clauses))]
        if "hop dong dao tao" in text:
            if not ("kinh phi" in text and re.search(r"may ban|bao nhieu ban", text)):
                return None
            provisions.append((LABOR, 62, (1,)))
            parts.append("Khi người sử dụng lao động tài trợ việc đào tạo nâng cao trình độ, kỹ năng nghề, "
                         "hai bên phải ký hợp đồng đào tạo nghề thành **02 bản**, mỗi bên giữ 01 bản, theo khoản 1 Điều 62.")
        guide = parts[0] if len(parts) == 1 else "\n\n".join(f"{i}. {part}" for i, part in enumerate(parts, 1))
        return LookupTopic("training_fees", "", tuple(provisions), guide, applicability_query=query)
    article_19_scope = bool(re.search(r"dieu 19 (?:cua )?(?:bo luat lao dong|blld)", text)
                            and not re.search(r"hop dong nao|muc dong|dong (?:tai|o|cho) (?:dau|cong ty|noi)|"
                                              r"dong hai lan|luong cao|dau tien|muc phat|thu tuc|lai suat", text))
    permission_from_first = bool(re.search(r"(?:dong y|chap thuan|cho phep).{0,30}(?:cong ty|noi lam viec) (?:thu nhat|dau tien|hien tai|cu)", text))
    if (re.search(r"hop dong lao dong|hdld", text)
            and re.search(r"(?:hai|2|nhieu) (?:noi|cong ty|doanh nghiep|nguoi su dung lao dong)|(?:cong ty|doanh nghiep) thu (?:hai|2)", text)
            and (article_19_scope or permission_from_first or re.search(r"(?:duoc|cam|hop phap|vi pham|pham luat|trai luat|cho phep).*khong$", text))
            and (article_19_scope or not re.search(r"bao hiem|bhxh|bhyt|bhtn", text))
            and not re.search(r"thue|bao mat|canh tranh|cam ket|cong chuc|vien chuc|"
                              r"nuoc ngoai|giay phep|thu viec|chua thanh nien|ngoai gio.*luong|"
                              r"sa thai|ky luat|tai nan|boi thuong|xu phat|lam them gio|cham dut|\d+ tuoi", text)):
        first_permission = ("**Bạn không phải xin giấy đồng ý của công ty thứ nhất chỉ vì muốn ký hợp đồng ở nơi thứ hai.** "
                            "Điều 19 không đặt điều kiện này.\n\n") if permission_from_first else ""
        return LookupTopic("multiple_employers", "", ((LABOR, 19, (1, 2)),), first_permission +
                           "1. **Ký hợp đồng với hai công ty.** Bạn được giao kết hợp đồng lao động với nhiều "
                           "người sử dụng lao động. Khi ký nhiều hợp đồng cùng lúc, bạn phải thực hiện đầy đủ những gì đã cam kết trong từng "
                           "hợp đồng (khoản 1 Điều 19 Bộ luật Lao động).\n\n"
                           "2. **Tham gia bảo hiểm.** Khoản 2 Điều 19 quy định việc tham gia bảo hiểm xã hội, bảo hiểm "
                           "y tế và bảo hiểm thất nghiệp thực hiện theo pháp luật về từng loại bảo hiểm và về an toàn, "
                           "vệ sinh lao động. Riêng Điều 19 không ấn định hợp đồng nào làm căn cứ đóng.")
    # A question about permission can be settled from the prohibition itself.
    # Requests for a remedy, penalty or a different type of security need their own sources.
    permission = re.search(r"(?:dung(?: (?:phap luat|luat|quy dinh))?|phai|duoc|pham luat|trai (?:phap )?luat|"
                           r"hop phap|bi cam|phu hop (?:voi )?(?:quy dinh )?phap luat) khong$|co duoc phep.*khong$|"
                           r"co (?:duoc(?: quyen)?|quyen) giu .+ khong$|"
                           r"(?:co )?duoc (?:phep )?yeu cau (?:ca )?(?:hai viec|nhu vay|nhu the)(?: do)? khong$|"
                           r"(?:toi|em|minh|nguoi lao dong) (?:co )?(?:can|phai) (?:giao|nop|dua) "
                           r"(?:lai )?(?:ban (?:goc|chinh) )?(?:bang(?: dai hoc)?|giay to|chung chi|can cuoc|cccd)"
                           r"(?: (?:cho )?(?:cong ty|ho))? khong$|"
                           r"(?:toi|em|minh) (?:co |bat buoc )?phai (?:nop|giao|dua) (?:ca hai|ca hai thu|nhu vay) (?:a|ha|khong)$", text)
    employer = re.search(r"cong ty|\bcty\b|doanh nghiep|nguoi su dung lao dong|sep|phong nhan su|chu nha|xuong", text)
    if (employer and re.search(r"\b(?:buoc|ep|ep buoc)\b", text) and re.search(r"tra (?:khoan )?no|tru no", text)
            and re.search(r"lam viec|thuc hien (?:hop dong|hdld)", text)
            and not re.search(r"tien luong|tru luong|khau tru|xu phat|boi thuong|khoi kien|thoi hieu|cham dut|"
                              r"ngan hang|no nguoi khac|no ben thu ba|muc phat", text) and not _has_separate_requests(query)):
        return LookupTopic("work_to_repay_employer", "", ((LABOR, 17, (3,)),),
                           "Người sử dụng lao động **không được buộc người lao động tiếp tục làm việc để trả nợ cho mình**. "
                           "Khoản 3 Điều 17 Bộ luật Lao động cấm dùng việc thực hiện hợp đồng lao động để ép người lao động trả nợ.")
    copy_offer = bool(re.search(r"(?:chi (?:co the )?)?(?:nop|giao|gui) ban sao (?:thay (?:the )?)?(?:duoc )?khong$", text)
                      and re.search(r"(?:de |doi |muon )?giu\b", text))
    other_issues = re.search(r"muc phat|bi phat|xu phat|thu tuc|khieu nai|khoi kien|doi lai|boi thuong|"
                             r"vay (?:tien|no|von)|khoan vay|thue nha|dao tao|hoc phi|tai san duoc giao|phi dich vu|nuoc ngoai|"
                             r"tranh chap|sa thai|ky luat|doi chieu|bao hiem|bhxh", text)
    if ((permission or copy_offer) and employer and not other_issues and ("ban sao" not in text or copy_offer)
            and not _has_separate_requests(query)):
        if (re.search(r"giup viec (?:gia dinh|nha)|nguoi giup viec", text)
                and re.search(r"\bgiu\b.{0,55}\b(?:giay to tuy than|can cuoc|cccd|ho chieu)\b", text)
                and not re.search(r"dat coc|nop coc|van bang|chung chi|giu ho|nho giu", text)):
            return LookupTopic("household_worker_identity_papers", "", (),
                               "**Chủ nhà không được giữ giấy tờ tùy thân của người giúp việc gia đình**, kể cả để làm tin. "
                               "Khoản 3 Điều 165 Bộ luật Lao động cấm trực tiếp hành vi này.",
                               applicability_query=query, exact_chunk_ids=(f"{LABOR}#d165-k3",))
        hiring = re.search(r"(?:de (?:duoc )?|moi (?:cho |duoc )?)ky (?:hop dong(?: lao dong)?|hdld)|"
                           r"(?:de|moi) (?:duoc )?nhan (?:(?:toi|em|minh) )?vao lam", text)
        originals = ((re.search(r"\bgiu\b", text) or (hiring and re.search(r"(?:nop|giao) ban (?:chinh|goc)", text)))
                     and re.search(r"ban chinh|ban goc|bang goc", text)
                     and re.search(r"bang|chung chi|can cuoc|cccd|giay to tuy than", text))
        deposit = (re.search(r"dat coc|tien coc|tien bao dam", text)
                   and (hiring or re.search(r"nghi viec|thuc hien (?:hop dong lao dong|hdld)", text)))
        if originals or deposit:
            clauses = tuple(n for n, applies in ((1, originals), (2, deposit)) if applies)
            guidance = []
            if originals:
                guidance.append("Bạn có quyền từ chối giao bản chính để công ty giữ. Khoản 1 Điều 17 Bộ luật Lao động "
                                "cấm công ty giữ bản chính giấy tờ tùy thân, văn bằng hoặc chứng chỉ của bạn.")
                if copy_offer:
                    guidance[-1] += " Bạn có thể đề nghị nộp bản sao. Điều khoản này quy định việc giữ bản chính, không ấn định hình thức bản sao cho từng hồ sơ."
                if re.search(r"cam ket|dong y", text):
                    guidance[-1] += " Kể cả khi bạn ký cam kết đồng ý, công ty vẫn phải tuân thủ quy định này."
            if deposit:
                guidance.append("Bạn có quyền từ chối đặt cọc. Khoản 2 Điều 17 Bộ luật Lao động cấm công ty yêu cầu "
                                "bạn giao tiền hoặc tài sản khác để bảo đảm việc thực hiện hợp đồng lao động.")
                if re.search(r"(?:trich|giu|tru|khau tru).{0,32}\bluong\b", text):
                    guidance[-1] += " Công ty cũng không được trích tiền từ lương của bạn để lập khoản đặt cọc này."
            body = guidance[0] if len(guidance) == 1 else "\n\n".join(f"{i}. {item}" for i, item in enumerate(guidance, 1))
            return LookupTopic("employment_security_prohibition", "", ((LABOR, 17, clauses),), body)
    if ("khong xac dinh thoi han" in text and re.search(r"(?:nguoi lao dong|toi|em).*(?:nghi viec|xin nghi)", text)
            and "bao truoc" in text and re.search(r"xac nhan thoi gian dong|chot so", text)
            and re.search(r"bhxh|bao hiem xa hoi", text) and re.search(r"tra (?:lai )?(?:giay to|so)", text)
            and not re.search(r"sa thai|thu viec|boi thuong|tro cap|khieu nai|xu phat|muc phat|"
                              r"khoi kien|nghi huu|cong chuc|vien chuc|nuoc ngoai|nghi om|thai san", text)):
        return LookupTopic("notice_and_return_of_records", "",
                           ((LABOR, 35, (1, 2)), (DECREE, 7, ()), (LABOR, 48, (1, 3))),
                           "Người lao động có hợp đồng không xác định thời hạn thông thường phải báo trước ít nhất "
                           "**45 ngày**. Khoản 2 Điều 35 quy định các trường hợp được nghỉ không cần báo trước. "
                           "Với nghề, công việc đặc thù, đối chiếu Điều 7 Nghị định 145/2020/NĐ-CP.\n\n"
                           "Khi hợp đồng chấm dứt, khoản 3 Điều 48 buộc doanh nghiệp hoàn tất xác nhận thời gian đóng "
                           "BHXH, BHTN và trả bản chính giấy tờ đã giữ. Mốc **14 ngày làm việc** ở khoản 1 áp dụng "
                           "cho việc thanh toán các khoản tiền liên quan, có thể kéo dài tối đa 30 ngày trong các "
                           "trường hợp liệt kê. Khoản 3 không ấn định riêng số ngày trả giấy tờ.")
    # A fall and an employment relationship alone do not establish entitlement.
    # Give the applicable conditions while the circumstances are still unknown.
    if (len(text.split()) <= 40
            and re.search(r"\b(?:cong ty|cty|noi lam viec|trong gio lam|dang lam viec|nha xuong)\b", text)
            and re.search(r"\b(?:bi|truot|vap) (?:te|nga)\b", text)
            and re.search(r"\b(?:co (?:duoc|quyen)|duoc) (?:cong ty )?boi thuong(?: hay gi)? khong$", text)
            and not re.search(r"\d|di duong|giao thong|tren duong|ve nha|ngoai gio|di lam ve|chet|tu vong|"
                              r"danh nhau|mau thuan|ma tuy|tu huy|da giam dinh|that nghiep|sa thai|thu viec|"
                              r"khieu nai|thu tuc|khoi kien|khong (?:co hop dong|dong bao hiem)|ben thu ba", text)):
        law = "L_84_2015"
        return LookupTopic("fall_at_work", "", ((law, 38, (2, 3, 4, 5)), (law, 45, (1, 2, 3))),
                           "Bạn có thể được bồi thường nếu cú ngã là tai nạn lao động và đáp ứng các điều kiện luật định. "
                           "Cần biết tai nạn xảy ra ở đâu, khi nào, bạn đang làm nhiệm vụ gì và có bị thương hay không.\n\n"
                           "Nếu là tai nạn lao động, Điều 38 Luật An toàn, vệ sinh lao động quy định trách nhiệm "
                           "của công ty về chi phí y tế và tiền lương trong thời gian điều trị. Việc bồi thường hoặc trợ cấp "
                           "còn phụ thuộc vào nguyên nhân, lỗi và mức suy giảm khả năng lao động. Quyền hưởng từ quỹ "
                           "bảo hiểm được xét riêng theo Điều 45, gồm cả các nguyên nhân loại trừ mà khoản 3 dẫn chiếu.",
                           inline_provisions=False)
    if (re.search(r"tai nan lao dong|tnld", text) and "boi thuong" in text and "quy" in text
            and "tro cap mot lan" in text and re.search(r"(?:dieu khoan|dieu luat|can cu) nao$", text)
            and not re.search(r"thu tuc|ho so|khieu nai|khoi kien|muc phat|sa thai|cham dut|tu vong|chet|"
                              r"bao nhieu tien|tinh tien|khong dong bao hiem|khong tham gia", text)):
        law = "L_84_2015"
        return LookupTopic("accident_employer_and_fund", "",
                           ((law, 38, (4, 5)), (law, 45, (1, 2, 3)), (law, 48, (1, 2))),
                           "**Khoản do người sử dụng lao động trả.** Đối chiếu khoản 4 và khoản 5 Điều 38 "
                           "theo mức suy giảm khả năng lao động và lỗi của người lao động. "
                           "\n\n"
                           "**Khoản do Quỹ bảo hiểm tai nạn lao động chi trả.** Kiểm tra điều kiện tại Điều 45 "
                           "(khoản 3 dẫn chiếu các nguyên nhân loại trừ tại khoản 1 Điều 40), "
                           "rồi đối chiếu trợ cấp một lần tại Điều 48. Số tiền còn phụ thuộc vào tỷ lệ suy giảm, "
                           "thời gian đóng và tiền lương đóng vào quỹ.")
    if (len(text.split()) > 45 or _CASE.search(text) or _has_separate_requests(query)
            or re.search(r'^(?:con |vay |the |neu vay)|truong hop (?:do|nay|tren)', text)):
        return None
    matches = [topic for topic in TOPICS if re.search(topic.pattern, text)]
    # "lương làm thêm ngày lễ" is a pay query, not a holiday-calendar query.
    if any(t.key == 'overtime_pay' for t in matches):
        matches = [t for t in matches if t.key not in {'holidays', 'working_hours'}]
    if len(matches) != 1:
        return None
    topic = matches[0]
    if topic.key == "annual_leave":
        # Entitlement questions have already been recognized above. Leave balances,
        # booking, payment and other disputes need their own provisions. Merely
        # mentioning annual leave does not make its 12/14/16-day overview an answer.
        if not re.fullmatch(r"(?:(?:che do|quyen loi|quy dinh (?:chung )?ve) )?"
                            r"(?:nghi phep(?: nam)?|nghi hang nam|phep nam|ngay phep)"
                            r"(?: (?:duoc quy dinh |la )?(?:nhu the nao|the nao|ra sao|la gi))?", wording):
            return None
    if topic.key == "bonus" and re.search(r"luong toi thieu|can cu dong|bao hiem|\bthue\b|"
                                         r"tai nan|khau tru|boi thuong|luong lam them", text):
        return None
    # A focused request was recognised inside a longer question, but the
    # overview parser could not account for all of it. Leave it to reasoning.
    if _is_conflicting_case_for_topic(topic, text):
        return None
    if re.search(r'bao hiem|bhxh|bhtn|thue|huu tri|tai nan|benh nghe nghiep', text) and topic.key not in {'severance', 'maternity_eligibility'}:
        return None
    if re.search(r'ho so|thu tuc|quy trinh', text) and topic.key != 'dismissal':
        return None
    if re.search(r'tro cap mat viec|tien mat viec', text) and topic.key == 'severance':
        return None
    if topic.key == 'notice' and re.search(r"cong ty|nguoi su dung|sa thai|cho nghi", text):
        return None
    if topic.key == "working_hours" and re.search(r"toi da|gioi han|may gio|bao nhieu", text):
        day, week = ("theo ngay" in text), ("theo tuan" in text)
        if day != week:
            clause, guide = (1, _DAILY_SCHEDULE) if day else (2, _WEEKLY_SCHEDULE)
            return replace(topic, provisions=((LABOR, 105, (clause,)),), guide=guide)
    if topic.key == 'wage_delay_interest' and re.search(r"nghi viec|thoi viec|cham dut|don phuong|bao truoc|sa thai", text):
        return None
    if topic.key == 'maternity_eligibility' and re.search(
        r"muc huong|tien|ho so|thu tuc|bao nhieu ngay|di lam (?:tro )?lai|di lam som|tro lai lam viec|truoc khi het|duong suc|"
        r"(?:ai (?:duoc )?(?:nhan|huong).{0,50}tro cap mot lan|tro cap mot lan.{0,45}(?:thuoc ve ai|tra cho ai))",
        text,
    ):
        return None
    if topic.key == 'contract_form' and re.search(r"co gia tri nhu|thong diep du lieu.*khong", text):
        return None
    if topic.key == "holidays":
        from datetime import date

        from rag.legal_time import query_event_time
        event = query_event_time(query)
        if event.error or event.start.year != event.end.year or event.start.year < 2021:
            return None
        if event.explicit and event.end < date(2026, 7, 1):
            return replace(topic, applicability_query=query)
        return _holiday_year(topic, event.end.year, annual=True)
    return topic


def _partial_employment_request(topic: LookupTopic, text: str) -> bool:
    if topic.key == "contract_contents":
        return bool(re.search(r"sua doi|thay doi (?:noi dung|dieu khoan)|bo sung (?:noi dung|dieu khoan)|"
                              r"phu luc|tam hoan|het han|cham dut|bao .{0,25}truoc", text))
    if topic.key == "working_hours":
        from rag.paid_working_time import asks_paid_working_time
        from rag.shift_rest import mentions_shift_rest
        return mentions_shift_rest(text) or asks_paid_working_time(text) or bool(re.search(
            r"\b(?:thoi gian|gio) (?:duoc )?nghi\b|ban dem|ca dem|yeu to (?:co hai|nguy hiem)|doc hai|chua thanh nien|khuyen khich|"
            r"xu phat|lam them|tang ca|mang thai|nuoi con", text))
    if topic.key == "probation":
        # A job, wage, form or outcome in the question changes which clause answers it.
        # Only an actual overview should receive the four limits and all other rules.
        wording = _overview_wording(text)
        general = r"(?:thu viec(?: duoc quy dinh (?:nhu )?the nao)?|(?:cac )?quy dinh(?: chung)? (?:ve )?thu viec)"
        return not (re.fullmatch(general, wording) or re.fullmatch(_PROBATION_LIMIT_QUESTION, wording))
    if topic.key != "contract_types" or not re.search(r"\b(?:va|con|dong thoi)\b", text):
        return False
    return any(re.search(summary.pattern, text) for summary in (_CONTRACT_TYPES_SUMMARY, _PROBATION_LIMIT_SUMMARY))


def _partial_overtime_request(topic: LookupTopic, text: str) -> bool:
    if not (re.search(r"\b(?:lam them|tang ca)\b", text)
            and re.search(rf"{_OVERTIME_PAY_SIGNAL}|\b(?:duoc tra|muc tra)\b", text)):
        return False
    if topic.key in {"weekly_rest", "holidays", "overtime_hours"}:
        return True
    return topic.key == "overtime_pay" and bool(re.search(
        r"tu choi|bat buoc|ep buoc|dong y|xu phat|gioi han|bao nhieu gio|thu tuc|khieu nai", text))


def _is_conflicting_case_for_topic(topic: LookupTopic, text: str) -> bool:
    """Guard against applying generic topic coverage/guides to conflicting personal scenarios.

    Allows explicit eligibility/formula queries (e.g. 'Tôi cần biết điều kiện hưởng thai sản',
    'Công ty chậm trả lương 20 ngày thì phải trả thêm tiền lãi không?') while blocking
    fact-specific narrative scenarios whose decisive provision differs from the generic topic
    (e.g. S056 early return to work after 4 months of maternity leave, S002 electronic
    contract validity yes/no question, termination/discipline disputes).
    """
    if _partial_employment_request(topic, text) or _partial_overtime_request(topic, text):
        return True
    if topic.key == 'maternity_eligibility' and re.search(
        r"di lam (?:tro )?lai|di lam som|tro lai lam viec|truoc khi het|nghi (?:thai san )?duoc \d+\s*thang|"
        r"duong suc|phuc hoi suc khoe|say thai|kham thai|mang thai ho|nhan nuoi|tien luong",
        text,
    ):
        return True
    if topic.key == 'wage_delay_interest' and re.search(
        r"nghi viec|thoi viec|cham dut|don phuong|bao truoc|sa thai",
        text,
    ):
        return True
    if topic.key == 'contract_form' and re.search(
        r"co gia tri nhu|thong diep du lieu.*khong|dung khong|phai khong",
        text,
    ):
        return True
    if topic.key == 'personal_leave' and not asks_family_leave(text):
        return True
    if topic.key == 'notice' and re.search(
        r"(?:cong ty|doanh nghiep|nguoi su dung lao dong|sep)\s+don phuong|"
        r"cho (?:toi |em |minh |nguoi lao dong )?nghi|duoi viec|om|benh|dieu tri|tai nan",
        text,
    ):
        return True
    if topic.key in {'overtime_pay', 'overtime_hours'} and re.search(
        r"1[0-4] tuoi|(?:duoi|chua du|chua den) 15 tuoi|<\s*15\s*tuoi|truong hop dac biet|khan cap|thien tai|hoa hoan|xin di lam them",
        text,
    ):
        return True
    if _CASE.search(text):
        # Block third-person named scenarios ("Chị Hoa...", "Anh Nam...") and dispute/violation narratives
        # unless the user explicitly asks about this topic's core conditions/interest rule.
        if re.search(
            r"\b(?:anh|chi|ong|ba)\s+[a-z]{2,}\b|bi (?:sa thai|ky luat|duoi|cho nghi)|"
            r"xu phat|muc phat|boi thuong|khoi kien|tranh chap|trai phap luat",
            text,
        ):
            return True
        if topic.key not in {'maternity_eligibility', 'wage_delay_interest', 'severance', 'probation', 'annual_leave', 'personal_leave', 'overtime_pay', 'overtime_hours', 'working_hours', 'holidays', 'weekly_rest', 'notice', 'salary_payment', 'bonus', 'dismissal', 'contract_types', 'contract_contents', 'contract_form'}:
            return True
        # When _CASE matches personal pronouns/numbers, require explicit statutory rule intent
        if not re.search(
            r"dieu kien|cach tinh|quy dinh|bao nhieu|toi da|tra them tien lai|lai suat|ky han",
            text,
        ):
            return True
    return False


def reassignment_resignation_topic(query: str) -> LookupTopic | None:
    """Apply the reassignment exception and, when requested, employee liability."""
    text = fold_vietnamese(query)
    if employer_ends_employment(query):
        return None
    excluded_transfer = re.search(
        r"\bkhong thuoc (?:truong hop )?(?:(?:tam thoi )?(?:dieu chuyen|chuyen)(?: cong viec)?"
        r"(?: tam thoi)?(?: hop (?:phap|le))? )?(?:theo |quy dinh tai |tai )?dieu 29\b", text)
    different_assignment = re.search(
        r"(?:hop dong(?: lao dong)?|hdld|tuyen dung).{0,65}(?:vi tri|chuc danh|lam cong viec) .{1,60}?"
        r"(?:nhung|tuy nhien|thuc te).{0,48}?(?:cong ty|xuong|quan ly) (?:lai )?"
        r"(?:bat|buoc|ep|phan cong|xep|giao cho) (?:chi|anh|toi|em|minh|nguoi lao dong)\b|"
        r"\btuyen(?: dung)? (?:vao|lam) .{1,55}? theo (?:hop dong|hdld).{0,10}?(?:nhung|ma) "
        r".{0,42}?\b(?:bi|duoc) (?:phan cong|giao|chuyen sang)\b", text)
    if not ((employee_initiates_exit(query) or re.search(r"nghi viec|nghi ngay|nghi (?:ma )?khong (?:can )?bao truoc|don phuong cham dut", text))
            and re.search(r"khong (?:can |he )?bao truoc|nghi ngay", text)
            and (different_assignment or contrasting_job_assignments(query) or re.search(r"\b(?:hop dong(?: lao dong)?|hdld) (?:lam|ghi) .{1,65}? "
                                                  r"(?:nhung|ma) (?:toi |lai |thuc te )*(?:bi|duoc) "
                                                  r"(?:phan|xep|chuyen|dieu) (?:sang|di)\b", text)
                 or re.search(P_RESTORE_CONTRACTED_JOB, query, re.I)
                 or re.search(r"khong (?:duoc )?bo tri.{0,35}dung|phai lam cong viec (?:khac|cua)|"
                              r"giao (?:lam )?(?:cong viec|viec) khac|lam (?:cong viec|viec) (?:khac|trai|sai) (?:voi |so voi )?(?:hop dong|hdld)", text))
            and (re.search(r"\b(?:hop dong|hdld|hd)\b", text) or (excluded_transfer and "thoa thuan" in text))):
        return None
    employee_damages = re.search(r"(?:toi|em|minh|nguoi lao dong|(?:anh|chi|ong|ba) \w+) (?:co |se |co the )?(?:phai )?(?:den bu|boi thuong)|"
                                 r"(?:nghi ngay|nghi viec|khong bao truoc) (?:thi )?(?:co )?phai (?:den bu|boi thuong)|"
                                 r"boi thuong cho (?:cong ty|nguoi su dung lao dong)", text)
    if re.search(r"boi thuong|den bu", text) and not employee_damages:
        return None
    if re.search(r"cong ty (?:co |se )?phai boi thuong|doi (?:cong ty )?boi thuong|tro cap|tien luong|no luong|muc phat|xu phat|thu tuc|khoi kien|khieu nai|"
                 r"sa thai|thu viec|thai san|bhxh|dao tao|hoan tra|bo nhiem|phi cong|thuyen vien|"
                 r"dong y bang van ban|da bao truoc|da thong bao|phu luc hop dong", text):
        return None
    if (excluded_transfer and not employee_damages
            and not re.search(r"chua (?:ro|biet)|co phai|lieu co thuoc|hay khong thuoc", text)):
        return LookupTopic("reassignment_resignation", "", (),
                           "**Có. Người lao động có quyền nghỉ việc ngay, không cần báo trước.** "
                           "Theo dữ kiện bạn nêu, công ty đã bố trí công việc hoặc địa điểm làm việc khác với "
                           "thỏa thuận và việc điều chuyển nằm ngoài trường hợp được phép tại Điều 29. "
                           "Đây là căn cứ để người lao động đơn phương chấm dứt hợp đồng theo điểm a khoản 2 "
                           "Điều 35 Bộ luật Lao động.", exact_chunk_ids=(f"{LABOR}#d35-k2-a", f"{LABOR}#d29-k1"))
    # Use a name only when the narrative identifies who was hired. Keep the
    # rule conditional even if the employer did not explain its reasons.
    hired = re.search(r"\b([Cc]hị|[Aa]nh|[Ôô]ng|[Bb]à)\s+([^\W\d_]+)\s+(?:được tuyển|ký hợp đồng)", query)
    person = f"{hired[1].lower()} {hired[2]}" if hired and hired[2][0].isupper() else "người lao động"
    job = re.search(r"(?:tuyển dụng vào|tuyển vào|tuyển làm) vị trí ([\w ()-]{2,80}?)(?= theo (?:hợp đồng|HĐLĐ)|[.,;])", query, re.I)
    actual = re.search(r"phải làm công việc (?:của )?(?:công nhân )?([\w ()-]{2,80}?)(?= suốt | trong \d+ tháng|[.,;])", query, re.I)
    facts = f" Hợp đồng ghi vị trí {job[1].strip()}, nhưng công ty lại giao việc {actual[1].strip()}." if job and actual else ""
    guide = (f"**{person[0].upper() + person[1:]} có cơ sở nghỉ việc không cần báo trước** nếu công ty giao "
             "công việc khác hợp đồng mà không đáp ứng điều kiện tạm thời điều chuyển tại Điều 29."
             f"{facts} Khi đó, việc nghỉ không bị coi là đơn phương chấm dứt hợp đồng lao động trái pháp luật "
             "theo điểm a khoản 2 Điều 35 và Điều 39.\n\n"
             "1. **Vì sao công ty chuyển việc?** Công ty phải có lý do luật cho phép, chẳng hạn gặp khó khăn đột xuất do hỏa hoạn. "
             "Nếu lý do là nhu cầu sản xuất, kinh doanh, trường hợp đó phải được quy định cụ thể trong nội quy lao động.\n"
             "2. **Thông báo và thời gian chuyển việc.** Công ty phải báo cho người lao động trước ít nhất "
             "03 ngày làm việc, nói rõ thời hạn và bố trí công việc phù hợp với sức khỏe, giới tính. Nếu tổng thời gian "
             "làm việc khác vượt 60 ngày làm việc cộng dồn trong một năm, công ty phải có sự đồng ý bằng văn bản của người lao động.")
    if re.search(r"\bsau (?:ba|0?3) thang\b|\b(?:da )?0?3 thang ke tu khi vao (?:cong ty|lam viec)|"
                 r"(?:lam|giao) cong viec (?:khac|cua).{0,60}trong 0?3 thang\b|"
                 r"\b(?:phai|bat|bi giao|bi phan sang|bi chuyen sang)\b.{1,65}\b(?:suot|da|trong) (?:ba|0?3) thang\b", text):
        guide += " Riêng dữ kiện làm việc khác trong ba tháng chưa xác định được số ngày làm việc thực tế."
    ids = [f"{LABOR}#d35-k2-a", f"{LABOR}#d29-k1", f"{LABOR}#d29-k2", f"{LABOR}#d39"]
    if re.search(r"(?:hop dong lao dong|hdld|hop dong) (?:co |xac dinh )?(?:thoi han )?36 thang", text):
        guide += (f"\n3. **Thời hạn báo trước khi nghỉ.** Nếu công ty đã điều chuyển hợp lệ và {person} không có căn cứ nghỉ ngay nào khác, "
                  "thì với hợp đồng 36 tháng làm công việc thông thường, thời hạn báo trước là ít nhất "
                  "30 ngày theo điểm b khoản 1 Điều 35. Khi đó, nghỉ ngay sẽ là chấm dứt hợp đồng trái pháp luật.")
        ids.append(f"{LABOR}#d35-k1-b")
    if employee_damages:
        rights = ("Nếu việc nghỉ ngay hợp pháp theo điểm a khoản 2 Điều 35, người lao động **không phải bồi thường** "
                  "cho công ty do thiếu báo trước. Nếu người lao động đơn phương chấm dứt hợp đồng trái pháp luật, "
                  "Điều 40 quy định người lao động không được trợ cấp thôi việc, phải bồi thường nửa tháng tiền lương "
                  "theo hợp đồng và tiền lương theo hợp đồng tương ứng với những ngày thiếu báo trước. Người lao động "
                  "còn phải hoàn trả chi phí đào tạo theo Điều 62 nếu có chi phí đào tạo thuộc diện phải hoàn trả. "
                  "Để tính thành tiền, cần biết lương theo hợp đồng, số ngày thiếu báo trước và chi phí đào tạo thực tế nếu có.")
        guide = ("**Chỉ riêng việc nghỉ mà không báo trước chưa đủ để kết luận người lao động phải bồi thường.** "
                 "Cần xác định công ty có được phép tạm thời giao công việc khác trong tình huống này hay không.\n\n"
                 f"### 1. Quyền nghỉ việc khi bị giao sai công việc\n\n{guide}\n\n### 2. Nghĩa vụ bồi thường của người lao động\n\n{rights}")
        ids.extend(f"{LABOR}#d40-k{clause}" for clause in (1, 2, 3))
        ids.append(f"{LABOR}#d62-k3")
    return LookupTopic("reassignment_resignation", "", (), guide, exact_chunk_ids=tuple(ids), inline_provisions=False)


def reassignment_notice_followup(query: str, previous_query: str) -> LookupTopic | None:
    text = fold_vietnamese(query)
    if not ("bao truoc" in text and re.search(r"dieu chuyen|chuyen (?:viec|cong viec)", text)
            and re.search(r"bao lau|may ngay|bao nhieu ngay", text)):
        return None
    if re.search(r"\d|thay doi|hop dong moi|boi thuong|thu viec|sa thai|xu phat|khieu nai", text):
        return None
    prior = reassignment_resignation_topic(previous_query)
    if prior is None:
        return None
    subject_clause = text.rsplit(" thi ", 1)[-1]
    if re.search(r"(?:cong ty|doanh nghiep|nguoi su dung lao dong) (?:can |phai )?bao truoc", subject_clause):
        return LookupTopic("notice_of_transfer", "", ((LABOR, 29, (2,)),),
                           "Công ty phải thông báo cho người lao động ít nhất **03 ngày làm việc** trước khi "
                           "tạm thời chuyển sang công việc khác, đồng thời cho biết thời hạn làm công việc đó.",
                           inline_provisions=False)
    notice_id = f"{LABOR}#d35-k1-b"
    if notice_id in prior.exact_chunk_ids and re.search(r"hop le|dung (?:luat|quy dinh)", text):
        return LookupTopic("notice_after_valid_transfer", "", (),
                           "Với hợp đồng 36 tháng và công việc thông thường trong tình huống vừa nêu, "
                           "nếu công ty đã điều chuyển hợp lệ và người lao động không có căn cứ nghỉ ngay nào khác, "
                           "người lao động phải báo trước **ít nhất 30 ngày** khi đơn phương chấm dứt hợp đồng "
                           "(điểm b khoản 1 Điều 35 Bộ luật Lao động).",
                           exact_chunk_ids=(notice_id, f"{LABOR}#d35-k2-a"), inline_provisions=False)
    return None


def protected_discipline_topic(query: str) -> LookupTopic | None:
    """A current, explicitly stated pregnancy bars discipline regardless of fault.

    Do not infer pregnancy, resolve historical dates, or decide separate claims.
    The caller must still verify every provision in the active corpus.
    """
    text = fold_vietnamese(query).strip()
    if not re.search(r"\bdang (?:mang thai|co thai|co bau)\b", text):
        return None
    if not re.search(r"sa thai|ky luat", text):
        return None
    if len(text.split()) > 100 or re.search(
        r"khong (?:phai |con |he )?(?:dang )?(?:mang thai|co thai|co bau)|"
        r"khong[^.!?]{0,35}dang (?:mang thai|co thai|co bau)|\b(?:vo|chong|nam)\b|"
        r"chua|gia su|khong ro|nghi ngo|truoc khi|sau khi|da (?:bi |ra quyet dinh )?(?:sa thai|ky luat)|\b(?:19|20)\d{2}\b|"
        r"boi thuong|tro cap|bhxh|bao hiem|het han|don phuong|thoa thuan|dong cua|"
        r"giai the|pha san|khoi kien|khieu nai|xu phat|muc phat|khau tru|no luong|tien luong|"
        r"lam them|tang ca|ban dem|dieu 108|dieu 137|dieu chuyen|thu viec",
        text,
    ):
        return None
    return LookupTopic(
        "protected_pregnancy_discipline", "",
        ((LABOR, 122, (1, 4)), (LABOR, 123, ()), (LABOR, 125, ()), (DECREE, 70, ())),
        "**Công ty không được xử lý kỷ luật, kể cả sa thải, trong thời gian người lao động nữ đang mang thai** "
        "theo điểm d khoản 4 Điều 122. Kết luận này dựa trên dữ kiện đang mang thai tại thời điểm xử lý mà bạn đã nêu.\n\n"
        "**Căn cứ vi phạm và thời điểm xử lý là hai việc khác nhau.** Nếu liên quan đến tự ý bỏ việc, "
        "khoản 4 Điều 125 yêu cầu 5 ngày cộng dồn trong 30 ngày hoặc 20 ngày cộng dồn trong 365 ngày, "
        "tính từ ngày đầu tiên tự ý bỏ việc, và không có lý do chính đáng. Không thể chỉ dựa vào số ngày "
        "trong một tháng lịch để bỏ qua cách đếm và lý do nghỉ. Việc vắng mặt cũng không tự chứng minh "
        "người lao động đã chủ động chấm dứt hợp đồng.\n\n"
        "**Thủ tục và thời hiệu:** khi được phép xử lý, công ty phải chứng minh lỗi và tuân thủ họp xử lý, "
        "thông báo, quyền bào chữa, biên bản theo khoản 1 Điều 122 và Điều 70 Nghị định 145/2020/NĐ-CP. "
        "Không tổ chức họp theo trình tự này là không bảo đảm thủ tục. Việc không được xử lý trong thời gian "
        "mang thai không đồng nghĩa miễn mọi trách nhiệm vĩnh viễn; cần kiểm tra thời hiệu và việc kéo dài "
        "thời hiệu sau khi kết thúc thời gian được bảo vệ theo Điều 123.\n\n"
        "Nên giữ giấy tờ xác nhận thai kỳ, thông báo hoặc quyết định kỷ luật, bảng chấm công và giấy tờ "
        "giải thích lý do nghỉ để đối chiếu các điều kiện trên.",
    )


def complete_topic_context(builder: ContextBuilder, topic: LookupTopic, query: str = "") -> FormattedContext | None:
    """Load entire requested provisions; fail closed rather than cut a clause."""
    from rag.legal_time import query_event_time, resolve_source_version
    event = query_event_time(query)
    cache = builder._corpus_cache or {}
    selected = []
    for doc, article, clauses in topic.provisions:
        rows = cache.get('by_article', {}).get((doc, str(article)), [])
        clause_strs = {str(n).strip().lower() for n in clauses}
        parents = [
            r for r in rows
            if not r.get('point')
            and (not clauses or str(r.get('clause_number') or '').strip().lower() in clause_strs)
        ]
        article_heads = [r for r in parents if not r.get('clause_number')]
        if not clauses and article_heads and all(r.get("content", "").rstrip().endswith(":") for r in article_heads):
            parents = article_heads
        if not parents or (clauses and {str(r['clause_number']).strip().lower() for r in parents} != clause_strs):
            return None
        parents.sort(key=lambda r: statutory_sort_key(r.get('clause_number')))
        selected.extend(parents)
    for cid in topic.exact_chunk_ids:
        row = builder._get_chunk_by_id(cid)
        if row is None:
            return None
        if all(existing["chunk_id"] != cid for existing in selected):
            selected.append(row)
    versions = [resolve_source_version(row, event, builder._get_chunk_by_id) for row in selected]
    if any(row is None for row in versions):
        return None
    selected = [row for row in versions if row is not None]
    # Separate builder: source display has no model-token budget. Never change
    # the shared builder's limits or silently drop later clauses/exceptions.
    full = ContextBuilder(max_context_chars=120_000, max_chunks=len(selected), corpus_path=builder.corpus_path)
    context = full.build_context(selected, expand_siblings=False, enforce_statutory_bridge=False, query=query)
    if {r['chunk_id'] for r in selected} != {b.chunk_id for b in context.evidence_blocks}:
        return None
    if any(b.content.rstrip().endswith(':') for b in context.evidence_blocks):
        return None
    if topic.required_clause_points:
        points = {b.chunk_id: set(re.findall(r"(?m)^\s*([a-zđ])\)\s", b.content)) for b in context.evidence_blocks}
        if any(not set(required) <= points.get(cid, set()) for cid, required in topic.required_clause_points):
            return None
    return context


def list_from_retrieved_title(builder: ContextBuilder, query: str, chunks: list[dict]) -> LookupTopic | None:
    matches = [c.get("metadata") or c for c in chunks if c.get("retrieval_source") == "article_title"]
    scopes = {(str(m["doc_id"]), str(m["article_number"])) for m in matches if m.get("doc_id") and m.get("article_number")}
    if len(scopes) != 1:
        return None
    return _article_title_answer(builder, query, *scopes.pop())


def named_article_overview(query: str, builder: ContextBuilder) -> LookupTopic | None:
    title = requested_list_title(query)
    if not title:
        return None
    scope = unique_title_scope((builder._corpus_cache or {}).get("article_titles", {}), *title)
    if scope:
        doc, article = scope.split("#d", 1)
        return _article_title_answer(builder, query, doc, article)
    return None


def _article_title_answer(builder: ContextBuilder, query: str, doc: str, article: str) -> LookupTopic | None:
    from rag.evidence_mapper import enumerated_clause_points
    from rag.statutory_reference import clean_article_title
    topic = LookupTopic("article_title_list", "", ((doc, article, ()),), "", applicability_query=query)
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    blocks = context.evidence_blocks
    if len(blocks) == 1:
        first = blocks[0]
        body = re.sub(r"^Điều\s+\d+[a-zđ]*\.[^\n]*\n", "", first.content.strip(), flags=re.I)
        numbered = re.split(r"(?m)^\s*\d+[a-zđ]*\.\s+", body)
        if (len(numbered) > 2 and numbered[0].rstrip().endswith(":")
                and not first.clause_number and not re.search(r"(?m)^\s*[a-zđ]\)\s+", body)):
            intro = " ".join(numbered[0].split()).rstrip(":")
            items = [" ".join(item.split()).rstrip(";. ") for item in numbered[1:]]
            if all(items):
                return replace(topic, guide=intro + ":\n\n" + "\n\n".join(
                    f"{i}. {item}." for i, item in enumerate(items, 1)))
        items = enumerated_clause_points(first.content)
        if not items:
            # Some statutes state a whole list of principles in one short sentence.
            # Only use the entire paragraph of the uniquely matched article itself.
            if (not first.clause_number and not first.point and 6 <= len(body.split()) <= 80
                    and not re.search(r"[:;\n]|\b(?:điểm|khoản|điều)\s+\d", body, re.I)
                    and body.count(".") == 1 and body.endswith(".")):
                return replace(topic, guide=body)
    elif all(b.clause_number and not b.point for b in blocks):
        items = []
        for block in blocks:
            body = re.sub(r"^\d+[a-zđ]*\.\s*", "", block.content.strip())
            if re.search(r"(?m)^\s*[a-zđ]\d*\)\s+", body):
                points = enumerated_clause_points(body)
                if not points or any(not point for point in points):
                    return None
                lead = " ".join(body.partition(":")[0].split())
                items.append(lead + ":\n" + "\n".join("   - " + point + "." for point in points))
            elif body.rstrip().endswith(":"):
                return None
            else:
                items.append(" ".join(body.split()).rstrip("; ."))
    else:
        return None
    if len(items) < 2 or any(not item for item in items):
        return None
    first = blocks[0]
    law = "Bộ luật Lao động" if doc == LABOR else "Luật Bảo hiểm xã hội" if doc == INSURANCE else first.document_no
    if not first.article_title:
        return None
    heading = clean_article_title(first.article_title, doc)
    guide = f"Điều {article} {law} quy định về {heading[:1].lower() + heading[1:]} như sau."
    return replace(topic, guide=guide + "\n\n" + "\n\n".join(f"{i}. {item.rstrip('.')}." for i, item in enumerate(items, 1)))


def _listed_recipients(builder: ContextBuilder, query: str, rows: list[dict]) -> LookupTopic | None:
    from rag.evidence_mapper import enumerated_clause_points
    ids = {r["chunk_id"] for r in rows}
    if len(ids) != 1:
        return None
    cid = ids.pop()
    parent = builder._get_chunk_by_id(cid)
    if not parent or not parent.get("clause_number"):
        return None
    article, clause = str(parent["article_number"]), str(parent["clause_number"])
    # A statutory exclusion may sit in a sibling clause and refer back to
    # particular points of the list. Include only exclusions naming this list.
    siblings = (builder._corpus_cache or {}).get("by_article", {}).get((parent["doc_id"], article), ())
    exclusions = [r for r in siblings if not r.get("point") and re.search(
        rf"^(?:\d+ )?khong ap dung .+?doi voi .+?khoan {re.escape(clause)} dieu nay\b", fold_vietnamese(r["content"]))]
    topic = LookupTopic("listed_beneficiaries", "", (), "", applicability_query=query,
                        exact_chunk_ids=(cid, *(r["chunk_id"] for r in exclusions)))
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    blocks = {b.chunk_id: b.content for b in context.evidence_blocks}
    items = enumerated_clause_points(blocks[cid])
    if not items:
        return None
    lead = re.sub(r"^\d+\.\s*", "", " ".join(blocks[cid].partition(":")[0].split()))
    lead = re.sub(r",?\s*bao gồm$", "", lead, flags=re.I).replace("Điều này", f"Điều {article}")
    guide = (f"{lead}. Khoản {clause} Điều {article} quy định các nhóm sau.\n\n"
             + "\n\n".join(f"{i}. {item}." for i, item in enumerate(items, 1)))
    for r in exclusions:
        wording = re.sub(r"^\d+\.\s*", "", " ".join(blocks[r["chunk_id"]].split()))
        guide += f"\n\n**Điều kiện loại trừ theo khoản {r['clause_number']} Điều {article}.** {wording.replace('Điều này', f'Điều {article}')}"
    return replace(topic, guide=guide)


def _exclusion_timing(builder, query: str, row: dict, guide: str) -> LookupTopic:
    topic = LookupTopic("benefit_exclusion", "", (), guide, applicability_query=query, exact_chunk_ids=(row["chunk_id"],))
    if not re.search(r"tiep tuc|sau (?:do|khi)|thay doi|da (?:duoc )?giai quyet", fold_vietnamese(query)):
        return topic
    law = (row.get("doc_title") or "").split(" - ")[-1]
    if not law:
        return topic
    reference = f"khoản {row['clause_number']} Điều {row['article_number']} của {law}"
    for provision in (builder._corpus_cache or {}).get("by_id", {}).values():
        content = provision.get("content", "")
        if (provision.get("source_role") not in {"IMPLEMENTING_CIRCULAR", "TECHNICAL_GUIDANCE"} or reference.lower() not in content.lower()
                or "không căn cứ vào đó để xem xét lại" not in content):
            continue
        rule = re.search(r"được xác định (tại .+?)\. Trường hợp sau đó tình trạng (.+?) có sự thay đổi thì không căn cứ vào đó để xem xét lại việc giải quyết (.+?)[;.]", " ".join(content.split()))
        if not rule:
            continue
        timing = (f"Cơ quan BHXH xét tình trạng của thân nhân **{rule[1]}**. Nếu tình trạng đó thay đổi "
                  f"sau tháng này, cơ quan BHXH không xét lại {rule[3]} đã giải quyết chỉ vì thay đổi đó.")
        return replace(topic, guide=timing + "\n\n" + guide, exact_chunk_ids=(row["chunk_id"], provision["chunk_id"]))
    return topic


def _listed_eligibility_cases(builder, query, rows, request) -> LookupTopic | None:
    from rag.benefit_evidence import insurance_schemes
    from rag.evidence_mapper import enumerated_clause_points
    cases = []
    for hit in rows:
        row = builder._get_chunk_by_id(hit["chunk_id"])
        if row and not row.get("point") and re.search(
                r"(?:một )?trong các trường hợp(?: sau đây)?\b", row["content"].partition(":")[0], re.I):
            cases.append(row)
    if not cases:
        return None
    # A list from the compulsory chapter cannot stand in for a distinct voluntary entitlement.
    if not request.scheme and len({s for hit in rows for s in insurance_schemes(
            fold_vietnamese((hit.get("metadata") or hit).get("chapter") or ""))}) > 1:
        return None
    row = cases[0]
    cid = row["chunk_id"]
    article = str(row["article_number"])
    intro = re.sub(r"^\d+\.\s*", "", " ".join(row["content"].partition(":")[0].split()))
    dependent = re.fullmatch(r"Đối tượng quy định tại khoản (\d+) Điều này khi chết thì thân nhân được hưởng "
                             r"(.+?) trong các trường hợp sau đây", intro, re.I)
    ids = [cid]
    if dependent:
        ids.append(f"{row['doc_id']}#d{article}-k{dependent[1]}")
    topic = LookupTopic("benefit_eligibility_list", "", (), "", applicability_query=query, exact_chunk_ids=tuple(ids))
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    blocks = {b.chunk_id: b.content for b in context.evidence_blocks}
    items = enumerated_clause_points(blocks[cid])
    if not items:
        return None
    lead = intro.rstrip(":.") + "."
    if dependent:
        subjects = enumerated_clause_points(blocks[ids[1]])
        if not subjects:
            return None
        scope = f"người thuộc khoản {dependent[1]} Điều {article}"
        if ("dang tham gia" in request.question
                and any(item.startswith("Người đang tham gia bảo hiểm xã hội") for item in subjects)):
            scheme = {"bat buoc": " bắt buộc", "tu nguyen": " tự nguyện"}.get(request.scheme, "")
            scope = "người đang tham gia BHXH" + scheme
        lead = (f"Khi {scope} qua đời, thân nhân **có thể được xét hưởng {dependent[2]}**. "
                f"Khoản {row['clause_number']} Điều {article} quy định các trường hợp sau.")
        # The first two points can elide the deceased as their subject. Do not attribute
        # their contribution record or lack of eligible relatives to the claimant.
        items = ["Người đã mất " + item[:1].lower() + item[1:] if re.match(r"(?:Không đủ điều kiện|Thuộc một trong)\b", item) else item
                 for item in items]
        for i, item in enumerate(items):
            ref = re.search(r"không đủ điều kiện quy định tại điểm ([a-zđ]) khoản (\d+) Điều (\d+) của Luật này", item)
            if not ref:
                continue
            ref_id = f"{row['doc_id']}#d{ref[3]}-k{ref[2]}-{ref[1]}"
            ref_row = builder._get_chunk_by_id(ref_id)
            if ref_row:
                condition = re.sub(r"^[a-zđ]\)\s*", "", " ".join(ref_row["content"].split())).rstrip(";. ")
                items[i] += ". Điều kiện tại điểm này là " + condition[:1].lower() + condition[1:]
                ids.append(ref_id)
    guide = lead + "\n\n" + "\n\n".join(f"{i}. {item}." for i, item in enumerate(items, 1))
    return replace(topic, guide=guide, exact_chunk_ids=tuple(ids))


def rule_from_benefit_heading(builder: ContextBuilder, query: str, chunks: list[dict], *, request=None) -> LookupTopic | None:
    """Read the matched statute for general questions about a benefit already earned or in payment."""
    from rag.benefit_evidence import benefit_request
    from rag.legal_time import query_event_time
    request = request or benefit_request(query)
    if (not request or request.purpose not in {"eligibility", "recipients", "adjustment", "commencement", "preservation", "earnings_base", "amount"}
            or _has_separate_requests(query) or query_event_time(query).explicit):
        return None
    if re.search(r"bao nhieu (?:phan tram|tien|dong)|muc tang cu the|muc dieu chinh cu the|"
                 r"ho so|khieu nai|truy linh|tro cap mat viec|that nghiep va", request.question):
        return None
    if request.purpose != "amount" and "cach tinh" in request.question:
        return None
    rows = [r for r in chunks if r.get("benefit_heading_rank") and request.compatibility(r) == 1]
    if not rows:
        return None
    rows.sort(key=lambda row: row["benefit_heading_rank"])
    if request.purpose == "amount":
        if request.benefit == "lump_survivor":
            from rag.survivors_benefits import survivor_payment
            return survivor_payment(query, builder, rows, request)
        return None
    if request.purpose == "recipients":
        return _listed_recipients(builder, query, rows)
    first = rows[0].get("metadata") or rows[0]
    if first.get("doc_id") != INSURANCE and request.purpose != "eligibility":
        return None
    if request.purpose == "commencement":
        # A shared heading can cover the rate, a recipient cap and the start date.
        # Quote only the operative timing clause, including its own exceptions.
        from rag.benefit_evidence import insurance_schemes, names_commencement
        specific = []
        for hit in rows:
            row = builder._get_chunk_by_id(hit["chunk_id"])
            if not row or names_commencement(fold_vietnamese(row.get("article_title") or "")):
                continue
            body = re.sub(r"^\d+\.\s*", "", " ".join(row["content"].split()))
            if names_commencement(fold_vietnamese(body)):
                specific.append((row["chunk_id"], body, row.get("chapter") or ""))
        if len(specific) == len(rows) == 1:
            cid, body, chapter = specific[0]
            if request.scheme and insurance_schemes(fold_vietnamese(chapter)) != {request.scheme}:
                return None
            sentences = re.split(r"(?<=\.)\s+(?=Trường hợp|Riêng|Đối với)", body)
            guide = "\n\n".join(f"{i}. {s}" for i, s in enumerate(sentences, 1)) if len(sentences) > 1 else body
            return LookupTopic("benefit_commencement_clause", "", (), guide, applicability_query=query, exact_chunk_ids=(cid,))
    if request.purpose == "eligibility":
        from rag.answer_quality import scoped_exclusion
        for hit in rows:
            row = builder._get_chunk_by_id(hit["chunk_id"])
            if not row or not row.get("clause_number"):
                continue
            exclusion = scoped_exclusion(query, row["content"], str(row["article_number"]), str(row["clause_number"]))
            if exclusion:
                return _exclusion_timing(builder, query, row, exclusion)
        if request.benefit == "funeral":
            from rag.survivors_benefits import funeral_eligibility
            return funeral_eligibility(query, builder, rows, request)
        if request.benefit == "monthly_survivor":
            from rag.survivors_benefits import survivor_grounds
            return survivor_grounds(query, builder, rows, request)
        asks_cases = re.search(r"truong hop nao cung|(?:nhung |cac )?truong hop nao (?:khac |con )?(?:duoc|co the)|"
                               r"nhung truong hop nao|tat ca (?:cac )?truong hop|"
                               r"bat ky truong hop nao|mot trong cac truong hop luat quy dinh", request.question)
        if not asks_cases:
            if request.benefit == "cashout":
                from rag.retirement_context import cashout_eligibility_point
                return cashout_eligibility_point(query, builder, rows)
            return None
        return _listed_eligibility_cases(builder, query, rows, request)
    if request.purpose not in {"adjustment", "preservation"} and not request.scheme:
        # Mandatory and voluntary schemes may have different commencement rules.
        return None
    article = str(first["article_number"])
    if request.purpose == "earnings_base":
        from rag.retirement_context import pension_earnings_period
        return pension_earnings_period(query, builder, article)
    if request.purpose == "preservation" and not request.scheme:
        matched = sorted({str((row.get("metadata") or row)["article_number"]) for row in rows})
        if len(matched) != 2:
            return None
        clauses = tuple((INSURANCE, n, ()) for n in matched)
    else:
        clauses = ((first["doc_id"], article, ()),)
    topic = LookupTopic("benefit_" + request.purpose, "", clauses, "", applicability_query=query)
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    groups = [(b, " ".join(re.sub(r"^(?:Điều [^.\n]+\.[^\n]*\n|\d+\.\s*)", "", b.content).split())) for b in context.evidence_blocks]
    if request.purpose == "adjustment":
        if request.benefit != "pension" or not any("chỉ số giá tiêu dùng" in body for _, body in groups):
            return None
        if "1995" not in request.question and not re.search(r"luong huu thap|cac doi tuong|nhung ai", request.question):
            groups = [(b, body) for b, body in groups if "1995" not in body]
    if request.purpose == "commencement" and len(groups) > 1:
        active = re.search(r"dang (?:tham gia|dong)|tai doanh nghiep|dang lam viec", request.question)
        retained = re.search(r"bao luu|da dung dong", request.question)
        if bool(active) != bool(retained):
            groups = [(b, body) for b, body in groups if ("đang tham gia" if active else "bảo lưu") in body]
    if not groups or len(groups) > 3:
        return None
    ids = tuple(b.chunk_id for b, _ in groups)
    sentences = [body for _, body in groups]
    guide = " ".join(sentences) if len(sentences) <= 2 else "\n\n".join(f"{i}. {s}" for i, s in enumerate(sentences, 1))
    return replace(topic, guide=guide, provisions=(), exact_chunk_ids=ids)


def primary_coverage_ids(builder: ContextBuilder, query: str, selected_chunks: list[dict]) -> list[str]:
    """Complete the primary rule even when a personal case needs the LLM.

    Retrieval must already agree with the topic. A condition/formula cannot be
    inferred from an isolated eligibility point while its qualifying clauses
    are missing. Protective constraints keep their earlier priority.
    """
    text = fold_vietnamese(query)
    if 'tu nguyen' in text or not re.search(r'dieu kien|cach tinh|quy dinh|bao nhieu|duoc huong', text):
        return []
    articles = {
        (str((c.get('metadata') or c).get('doc_id')), str((c.get('metadata') or c).get('article_number')))
        for c in selected_chunks
    }
    ids = []
    cache = builder._corpus_cache or {}
    for topic in TOPICS:
        doc, article, clauses = topic.provisions[0]
        if (doc, str(article)) not in articles or not re.search(topic.pattern, text):
            continue
        if _is_conflicting_case_for_topic(topic, text):
            continue
        for doc, article, clauses in topic.provisions:
            rows = cache.get('by_article', {}).get((doc, str(article)), [])
            clause_strs = {str(n).strip().lower() for n in clauses}
            # Article lead-ins with a full list are already assembled by the
            # context builder; prioritize clauses without duplicating that list.
            parents = [
                r for r in rows
                if r.get('clause_number') and not r.get('point')
                and (not clauses or str(r['clause_number']).strip().lower() in clause_strs)
            ]
            parents.sort(key=lambda r: statutory_sort_key(r.get('clause_number')))
            ids.extend(r['chunk_id'] for r in parents)
    return list(dict.fromkeys(ids))


def verbatim_provisions(blocks: list[EvidenceBlock]) -> str:
    """Preserve source wording, including cross-references, without LLM rewriting."""
    sections = []
    last_article = None
    for block in blocks:
        article = (block.document_no, block.article_number)
        if article != last_article:
            sections.append(f"### {block.article_title or 'Quy định áp dụng'} — Điều {block.article_number}\n\n"
                            f"*{block.document_title or block.document_no}*")
            last_article = article
        label = f"**Khoản {block.clause_number}**" if block.clause_number else "**Nguyên văn**"
        if block.point:
            label += f" · Điểm {block.point}"
        quote = '\n'.join('> ' + line for line in block.content.strip().splitlines())
        sections.append(label + '\n\n' + quote)
    return '\n\n'.join(sections)


def complete_source_guide(builder: ContextBuilder, query: str, blocks: list[EvidenceBlock]) -> str | None:
    """Use a vetted reading guide only when every supporting clause is present.

    A thin model answer can conflate actors even with valid citation IDs. This
    fallback replaces that prose rather than displaying an unsupported gloss
    above correct quotations. Personal entitlement is not inferred here.
    """
    text = fold_vietnamese(query.replace("&", " và "))
    available = {b.chunk_id for b in blocks}
    if 'tu nguyen' in text or _has_separate_requests(query):
        return None
    matches = []
    for topic in TOPICS:
        if not re.search(topic.pattern, text):
            continue
        if _is_conflicting_case_for_topic(topic, text):
            continue
        complete = complete_topic_context(builder, topic, query=query)
        if complete and set(complete.available_chunk_ids).issubset(available):
            matches.append(topic)
    if len(matches) != 1:
        return None
    return matches[0].guide


def full_cited_provisions(builder: ContextBuilder, context: FormattedContext, cited_ids: list[str], query: str = "") -> list[EvidenceBlock]:
    """Promote cited points to their complete parent clause for source display.

    Display is independent of the small model's context budget. This does not
    authorize additional generated claims or change citation ownership.
    """
    result: list[EvidenceBlock] = []
    from rag.legal_time import assess_source, query_event_time
    event = query_event_time(query)
    seen: set[str] = set()
    for cid in cited_ids:
        if cid not in context.chunk_metadata_registry:
            continue
        chunk = builder._get_chunk_by_id(cid)
        if chunk is None:
            continue
        if chunk.get('point'):
            parent = builder._get_clause_parent(chunk.get('doc_id', ''), str(chunk.get('article_number')), str(chunk.get('clause_number')))
            if parent is not None and assess_source(parent, event)[0]:
                chunk = parent
        if not assess_source(chunk, event)[0]:
            continue
        key = chunk['chunk_id']
        if key not in seen:
            seen.add(key)
            result.append(builder._create_compact_evidence_block(chunk, len(result) + 1, event_time=event))
    document_order = {doc: i for i, doc in enumerate(dict.fromkeys(b.document_no for b in result))}
    result.sort(
        key=lambda b: (
            document_order[b.document_no],
            statutory_sort_key(b.article_number),
            statutory_sort_key(b.clause_number),
            b.point or '',
        )
    )
    return result
