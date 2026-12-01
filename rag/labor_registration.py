"""Apply the labour-registration procedure and its rollout date to the same worker."""
from __future__ import annotations

import re
from dataclasses import replace
from datetime import date

from rag.conversational import fold_vietnamese
from rag.evidence_mapper import enumerated_clause_points
from rag.legal_time import query_event_time
from rag.retrieval_hints import compulsory_coverage
from rag.statutory_lookup import LookupTopic, complete_topic_context

DECREE = "ND_318_2025"
LAW = "LVL_74_2025"


def employment_service_license(query: str, builder) -> LookupTopic | None:
    q = fold_vietnamese(query)
    if ("dich vu viec lam" not in q or "giay phep" not in q
            or not re.search(r"cap|gia han|thu hoi|su dung|con han", q)
            or re.search(r"nguoi nuoc ngoai|giay phep lao dong|muc phat|xu phat|ky quy|dia diem|"
                         r"doi ten|tra cuu|bao lau|mat bao|bao nhieu|hieu luc som|co quan nao|"
                         r"ai cap|dieu kien|nhung giay to|ho so (?:gom|can)|o dau|nguoi dai dien", q)):
        return None
    cid = "NQ_66_18_2026#pl-i4-vieclam"
    topic = LookupTopic("employment_service_license", "", (), "", applicability_query=query, exact_chunk_ids=(cid,))
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    rule = " ".join(context.evidence_blocks[0].content.split())
    period = re.search(r"áp dụng từ (\d{2}/\d{2}/\d{4}) đến hết (\d{2}/\d{2}/\d{4})", rule)
    if not period or "không thực hiện các thủ tục cấp mới, cấp lại, gia hạn, thu hồi" not in rule:
        return None
    window = f"Từ {period[1]} đến hết {period[2]}"
    principle = (f"{window}, doanh nghiệp **không phải thực hiện thủ tục cấp mới, cấp lại, gia hạn hoặc thu hồi "
                 "giấy phép hoạt động dịch vụ việc làm** theo Phụ lục I.4, mục D của Nghị quyết 66.18/2026/NQ-CP.")
    existing = re.search(r"cap truoc|da (?:duoc )?cap|chua het han|con thoi han", q)
    if existing:
        if "tiếp tục được áp dụng, sử dụng theo pháp luật đến hết thời hạn" not in rule:
            return None
        principle = (f"### 1. Giá trị của giấy phép đã cấp\n\nGiấy phép được cấp trước {period[1]} và còn hiệu lực, "
                     "còn hạn sử dụng được tiếp tục sử dụng đến hết thời hạn của giấy phép.\n\n"
                     "### 2. Thủ tục trong thời gian áp dụng Nghị quyết\n\n" + principle)
    return replace(topic, guide=principle + " Các nghĩa vụ quản lý và hoạt động ngoài phần được cắt giảm vẫn áp dụng.")


def registration_topic(query: str, builder) -> LookupTopic | None:
    q = fold_vietnamese(query)
    if ("dang ky lao dong" not in q or re.search(r"nuoc ngoai|xu phat|muc phat|tre han|khieu nai|"
            r"giay phep|tro cap|thoi hieu|mat du lieu|cong doan|thu viec|nghi phep|nghi huu", q)):
        return None
    parts = [s.strip() for s in query.split("?") if s.strip()]
    if len(parts) > 1 and not (len(parts) == 2 and re.match(r"co chi can .*thong tin|co chi can .*ca nhan",
                                                            fold_vietnamese(parts[1]))):
        return None
    group = compulsory_coverage(q)
    if re.search(r"bao nhieu|xoa|huy|bi tu choi|bao mat|ro ri|le phi|cau hoi|quan doi nuoc|"
                 r"bao lau|may ngay|bao gio nhan|ho so (?:gom|can)|can giay to", q):
        return None
    public = re.search(r"can bo|cong chuc|vien chuc|luc luong vu trang", q)
    if public and re.search(r"khong (?:la|phai)|nghi huu|tung la|truoc day", q):
        return None
    jobless = bool(re.search(r"dang that nghiep|nguoi that nghiep", q))
    if public:
        purpose, ids = "excluded", (DECREE + "#d3-k4",)
    elif re.search(r"nhom thong tin|thong tin (?:co ban )?nao|phai (?:cung cap|ke khai) nhung gi", q):
        purpose, ids = "fields", (LAW + "#d17-k1",)
    elif re.search(r"thay doi|thay doi noi|doi (?:nghe|dia diem|chuc danh)", q) and re.search(
            r"dia diem lam viec|nghe nghiep|loai hop dong|chuc vu|chuc danh", q):
        purpose, ids = "changed", (DECREE + "#d7-k1", DECREE + "#d7-k1-a")
    elif ((group or "dang that nghiep" in q) and re.search(
            r"co (?:phai|can|the)|o dau|kenh nao|(?:voi|tai) co quan nao|truc tuyen|thu tuc rieng|cung ho so|tu khi nao|tu ngay nao", q)):
        outside = group == "outside" or "dang that nghiep" in q
        member_ids = []
        if group:
            member_ids.append(DECREE + ("#d3-k2" if outside else "#d3-k1"))
        if jobless:
            member_ids.append(DECREE + "#d3-k3")
        if not member_ids or jobless and group == "inside":
            return None
        purpose = "outside" if outside else "inside"
        procedure = (DECREE + "#d6-k3-a",) if outside else tuple(DECREE + "#d5-k2-" + p for p in "abc")
        ids = (*member_ids, *procedure, DECREE + ("#d25-k3" if outside else "#d25-k2"))
    else:
        return None
    topic = LookupTopic("labor_registration", "", (), "", applicability_query=query, exact_chunk_ids=ids)
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    rules = {b.chunk_id: b.content for b in context.evidence_blocks}
    if purpose == "excluded":
        if "không thực hiện việc đăng ký" not in rules[ids[0]]:
            return None
        guide = ("Cán bộ, công chức, viên chức và lực lượng vũ trang nhân dân **không phải đăng ký hoặc điều chỉnh "
                 "thông tin đăng ký lao động theo Nghị định 318/2025/NĐ-CP**. Khoản 4 Điều 3 quy định riêng cho các nhóm này.")
    elif purpose == "fields":
        points = enumerated_clause_points(rules[ids[0]])
        if not points:
            return None
        guide = ("Khi đăng ký lao động, bạn cần cung cấp các nhóm thông tin sau theo khoản 1 Điều 17 Luật Việc làm."
                 + "\n\n" + "\n\n".join(f"{i}. {point}." for i, point in enumerate(points, 1)))
    elif purpose == "changed":
        if "địa điểm làm việc" not in rules[DECREE + "#d7-k1-a"]:
            return None
        guide = ("**Có.** Khi thay đổi nghề nghiệp, chức vụ, chức danh nghề, loại hợp đồng hoặc địa điểm làm việc, "
                 "người đã đăng ký lao động phải cập nhật thông tin. Chỉ cần một trong các thông tin này thay đổi "
                 "là phát sinh việc điều chỉnh (điểm a khoản 1 Điều 7 Nghị định 318/2025/NĐ-CP).")
    else:
        deadline = re.search(r"được thực hiện từ ngày (\d+) tháng (\d+) năm (\d+)", rules[ids[-1]])
        if not deadline:
            return None
        day, month, year = map(int, deadline.groups())
        start = date(year, month, day)
        event = query_event_time(query)
        timing = f"Thủ tục của nhóm này được thực hiện từ **{start:%d/%m/%Y}**"
        if event.end < start:
            timing += ", nên tại thời điểm bạn hỏi vẫn chưa đến ngày thực hiện"
        if purpose == "outside":
            if "VNeID" not in rules[DECREE + "#d6-k3-a"]:
                return None
            workers = ("Người đang có việc làm và không thuộc diện BHXH bắt buộc" if group == "outside" else "")
            if jobless:
                workers += (", cũng như người thất nghiệp," if workers else "Người thất nghiệp")
            clause = "khoản 2 và khoản 3" if group == "outside" and jobless else "khoản 3" if jobless else "khoản 2"
            guide = (f"{workers} thuộc đối tượng đăng ký lao động theo {clause} Điều 3 Nghị định 318/2025/NĐ-CP. "
                     f"{timing} (khoản 3 Điều 25).\n\nTừ mốc này, bạn có thể điền tờ khai điện tử tại Sàn giao dịch việc làm "
                     "quốc gia (vieclam.gov.vn) hoặc trên ứng dụng VNeID, theo điểm a khoản 3 Điều 6.")
        else:
            if "khi nộp hồ sơ" not in rules[DECREE + "#d5-k2-b"] or "đồng bộ" not in rules[DECREE + "#d5-k2-c"]:
                return None
            guide = ("Nếu bạn thuộc diện BHXH bắt buộc, **người sử dụng lao động đăng ký hoặc cập nhật thông tin lao động "
                     "cho bạn khi nộp hồ sơ BHXH**. Bạn cung cấp thông tin cho người sử dụng lao động. Sau khi cơ quan BHXH "
                     "tiếp nhận và xử lý, dữ liệu được đồng bộ với cơ sở dữ liệu về người lao động "
                     f"(khoản 2 Điều 5 Nghị định 318/2025/NĐ-CP). {timing} (khoản 2 Điều 25).")
    return replace(topic, guide=guide)
