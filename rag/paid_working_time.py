"""Match the activity whose time the worker wants counted as paid time (Decree 145, Article 58)."""
from __future__ import annotations

import re

from rag.conversational import fold_vietnamese
from rag.statutory_lookup import DECREE, LABOR, LookupTopic, _has_separate_requests, _question_fragments


def asks_paid_working_time(text: str) -> bool:
    return bool(re.search(r"(?:tinh|coi) (?:la|vao|thanh) (?:thoi (?:gian|gio)|gio|ngay) (?:lam|cong)|"
                          r"(?:thoi (?:gio|gian)|gio) (?:lam viec )?(?:(?:co|duoc) )?huong luong|"
                          r"cham cong|(?:duoc |co )?huong luong|co (?:duoc )?tra luong|tru luong", text))


_ACTIVITIES = (
    (2, r"giai lao (?:theo|do|vi) (?:tinh chat|dac thu|yeu cau)(?: cua)? (?:cong viec|nghe)",
     "Nghỉ giải lao theo tính chất công việc",
     "Công ty phải tính khoảng nghỉ này vào thời giờ làm việc có hưởng lương."),
    (3, r"nhu cau sinh ly|di ve sinh|di uong nuoc|nghi uong nuoc",
     "Nghỉ do nhu cầu sinh lý tự nhiên",
     "Thời gian nghỉ cần thiết trong quá trình làm việc được tính vào giờ hưởng lương khi đã được tính trong định mức lao động."),
    (5, r"(?:phai )?ngung viec khong (?:phai )?do loi (?:cua )?(?:nguoi lao dong|toi|em|minh)",
     "Ngừng việc",
     "Nếu bạn phải ngừng việc mà nguyên nhân không do lỗi của bạn, thời gian phải ngừng việc được tính vào thời giờ làm việc có hưởng lương."),
    (6, r"hoi hop|(?:buoi|cuoc|tham gia|di|gio|thoi gian) hop\b(?! dong)|hoc tap|tap huan",
     "Họp, học tập hoặc tập huấn",
     "Công ty phải tính thời gian bạn dự họp, học tập hoặc tập huấn vào giờ làm việc có hưởng lương khi công ty yêu cầu bạn tham gia hoặc đã đồng ý cho bạn tham gia."),
    (7, r"hoc nghe|tap nghe",
     "Học nghề, tập nghề",
     "Nếu đang học nghề hoặc tập nghề để làm việc cho doanh nghiệp, thời gian bạn trực tiếp hoặc tham gia lao động theo khoản 5 Điều 61 Bộ luật Lao động được tính vào thời giờ làm việc có hưởng lương."),
    (8, r"ban lanh dao (?:cua )?to chuc dai dien nguoi lao dong",
     "Thực hiện nhiệm vụ đại diện người lao động",
     "Nếu bạn là thành viên ban lãnh đạo tổ chức đại diện người lao động tại cơ sở, thời gian được sử dụng để thực hiện nhiệm vụ theo khoản 2 và khoản 3 Điều 176 Bộ luật Lao động được tính vào giờ làm việc hưởng lương."),
    (9, r"kham suc khoe|kham phat hien benh nghe nghiep|giam dinh y khoa",
     "Khám sức khỏe hoặc giám định y khoa",
     "Thời gian khám sức khỏe, khám phát hiện bệnh nghề nghiệp hoặc giám định mức suy giảm khả năng lao động do tai nạn lao động, bệnh nghề nghiệp được tính vào giờ làm việc hưởng lương nếu công ty bố trí hoặc yêu cầu."),
    (10, r"(?:dang ky|kham|kiem tra).{0,32}nghia vu quan su",
     "Đăng ký hoặc khám nghĩa vụ quân sự",
     "Thời gian đăng ký, khám hoặc kiểm tra sức khỏe nghĩa vụ quân sự được tính vào giờ làm việc hưởng lương nếu thời gian đó thuộc trường hợp hưởng nguyên lương theo pháp luật về nghĩa vụ quân sự."),
)


def paid_activity(query: str) -> LookupTopic | None:
    text = fold_vietnamese(query)
    if not asks_paid_working_time(text) or re.search(
        r"nghi giua (?:ca|gio)|chuyen ca|nghi phep|nghi om|bao hiem|lam them|tang ca|"
        r"bao nhieu (?:phut|gio|tien)|bao lau|may phut|muc luong|thu tuc|khieu nai|khoi kien|xu phat|"
        r"boi thuong|chi phi|truoc nam|truoc ngay|nghi viec|cham dut|ky luat|phu cap|thu viec|"
        r"tien an|tien di lai|an giua ca", text
    ):
        return None
    items = [item for item in _ACTIVITIES if re.search(item[1], text)]
    if _has_separate_requests(query) and not all(
            any(re.search(item[1], fold_vietnamese(fragment)) for item in items) for fragment in _question_fragments(query)):
        return None
    if any(item[0] == 10 for item in items):
        items = [item for item in items if item[0] != 9]
    if not items:
        return None
    lines, ids = [], []
    for i, (clause, _, title, answer) in enumerate(items, 1):
        heading = f"{i}. **{title}.** " if len(items) > 1 else ""
        lines.append(f"{heading}{answer} Căn cứ là khoản {clause} Điều 58 Nghị định 145/2020/NĐ-CP.")
        ids.append(f"{DECREE}#d58-k{clause}")
        if clause == 7:
            ids.append(f"{LABOR}#d61-k5")
        elif clause == 8:
            ids.extend((f"{LABOR}#d176-k2", f"{LABOR}#d176-k3"))
    return LookupTopic("paid_working_time", "", (), "\n\n".join(lines), applicability_query=query, exact_chunk_ids=tuple(ids))
