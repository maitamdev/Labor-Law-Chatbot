"""Read the contract field being asked about and its implementing provision."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace

from rag.context_builder import ContextBuilder
from rag.statutory_lookup import LABOR, LookupTopic, complete_topic_context
from rag.statutory_reference import invalid_instrument


def workplace_rule_and_collective_agreement(text: str, query: str) -> LookupTopic | None:
    if (not re.search(r"thoa uoc (?:lao dong )?tap the|tuldtt", text)
            or not re.search(r"noi quy|quy che|quy dinh cua (?:nguoi su dung lao dong|nsdld|cong ty|doanh nghiep)", text)
            or not re.search(r"(?:chua|khong) phu hop|mau thuan|trai voi|chua sua doi", text)
            or re.search(r"vo hieu|het hieu luc|khieu nai|khoi kien|xu phat|bao nhieu tien|boi thuong|"
                         r"\d+ (?:ngay phep|trieu|phan tram)|thoa uoc (?:trai|vi pham) (?:phap )?luat", text)):
        return None
    guide = ("**Công ty phải sửa quy định nội bộ cho phù hợp với thỏa ước lao động tập thể đang áp dụng.** "
             "Trong thời gian công ty chưa sửa, hai bên thực hiện theo nội dung tương ứng của thỏa ước. "
             "Đó là nghĩa vụ của công ty theo khoản 2 Điều 79 Bộ luật Lao động.")
    if re.search(r"thoi han|bao lau|\d+ ngay", text):
        guide += " Khoản này không ấn định số ngày cụ thể để sửa quy định."
    return LookupTopic("workplace_rule_and_collective_agreement", "", (), guide,
                       applicability_query=query, exact_chunk_ids=(f"{LABOR}#d79-k2",))


def contract_invalidity_topic(text: str, query: str) -> LookupTopic | None:
    if invalid_instrument(text) != "contract" or re.search(
            r"khieu nai|khoi kien|thoi hieu|tham quyen (?:ky|giao ket) cua|hieu luc tu ngay|"
            r"boi thuong|tien luong|bao hiem|tien phat|sa thai|cham dut|tranh chap|\bdieu (?:8[678])\b", text):
        return None
    grounds = []
    if re.search(r"toan bo noi dung.{0,48}(?:vi pham|trai) (?:phap )?luat", text):
        grounds.append(("a", "toàn bộ nội dung của hợp đồng vi phạm pháp luật"))
    if re.search(r"(?:nguoi (?:ky|giao ket)|(?:giao ket|ky) (?:hop dong|hdld)).{0,20}(?:sai|khong dung) tham quyen", text):
        grounds.append(("b", "người giao kết hợp đồng không đúng thẩm quyền"))
    if re.search(r"cong viec.{0,55}(?:phap luat cam|bi (?:phap luat )?cam)", text):
        grounds.append(("c", "công việc đã giao kết là công việc mà pháp luật cấm"))
    partial = bool(re.search(r"khong anh huong den (?:cac )?phan con lai", text))
    authority = bool(re.search(r"(?:ai|co quan nao|chu the nao).{0,38}(?:tuyen|quyet dinh|xac dinh).{0,32}vo hieu|"
                               r"(?:tham quyen|quyen) tuyen", text))
    if (not (grounds or partial or authority) or (grounds and partial)
            or re.search(r"khong vi pham|khong (?:bi (?:phap luat )?cam|phai (?:la )?cong viec.{0,18}cam)|"
                         r"khong phai toan bo|chua xac dinh|chua ro", text)):
        return None
    ids = []
    parts = []
    if grounds:
        explanations = " hoặc ".join(reason for _, reason in grounds)
        parts.append(f"**Hợp đồng lao động vô hiệu toàn bộ** nếu {explanations}. Khoản 1 Điều 49 Bộ luật Lao động quy định các căn cứ này.")
        ids.extend(f"{LABOR}#d49-k1-{point}" for point, _ in grounds)
    elif partial:
        parts.append("**Hợp đồng vô hiệu từng phần** nếu nội dung của phần đó vi phạm pháp luật và không ảnh hưởng đến các phần còn lại, theo khoản 2 Điều 49 Bộ luật Lao động.")
        ids.append(f"{LABOR}#d49-k2")
    parts.append("**Tòa án nhân dân** có quyền tuyên bố hợp đồng lao động vô hiệu theo Điều 50 Bộ luật Lao động.")
    ids.append(f"{LABOR}#d50")
    if grounds:
        parts.append("Khi Tòa án tuyên hợp đồng vô hiệu toàn bộ, quyền, nghĩa vụ và lợi ích của người lao động được giải quyết theo pháp luật. Nếu lý do vô hiệu là ký sai thẩm quyền thì hai bên ký lại hợp đồng theo khoản 2 Điều 51.")
        ids.append(f"{LABOR}#d51-k2")
    elif partial:
        parts.append("Theo khoản 1 Điều 51, hai bên sửa phần nội dung đã bị tuyên vô hiệu. Quyền, nghĩa vụ và lợi ích của hai bên được giải quyết theo thỏa ước lao động tập thể đang áp dụng. Nếu không có thỏa ước thì áp dụng pháp luật.")
        ids.extend((f"{LABOR}#d51-k1-a", f"{LABOR}#d51-k1-b"))
    guide = parts[0] if len(parts) == 1 else "\n\n".join(f"{i}. {part}" for i, part in enumerate(parts, 1))
    return LookupTopic("contract_invalidity", "", (), guide, applicability_query=query, exact_chunk_ids=tuple(ids))


def contract_amendment_topic(text: str, query: str) -> LookupTopic | None:
    if not re.search(r"\b(?:hdld|hop dong lao dong)\b", text):
        return None
    if not re.search(r"sua doi|thay doi (?:noi dung|dieu khoan)|bo sung (?:noi dung|dieu khoan)", text):
        return None
    if re.search(r"dien tu|chu ky so|thu viec|cham dut|nghi viec|chuyen tam thoi|"
                 r"bao hiem|khieu nai|khoi kien|tranh chap|het han|boi thuong|xu phat|"
                 r"(?:keo dai|doi|sua doi|gia han) thoi han", text):
        return None
    no_agreement = re.search(r"khong (?:dat duoc |dat |co )?thoa thuan|khong thoa thuan duoc|"
                             r"(?:chua|khong) (?:(?:duoc|ben kia|mot ben) ){0,2}(?:thong nhat|dong y|chap nhan|chap thuan)|"
                             r"(?:ben kia|mot ben) (?:bac bo|tu choi|phan doi)|thuong luong khong thanh", text)
    notice = re.search(r"bao (?:.{0,30} )?truoc|thong bao|bao lau|may ngay|bao nhieu ngay", text)
    procedure = re.search(r"thu tuc|quy trinh|cac buoc", text)
    form = re.search(r"hinh thuc|phu luc|ky .{0,15}hop dong moi|van ban|thoa thuan duoc|dat duoc thoa thuan", text)
    if not (no_agreement or notice or procedure or form):
        return None
    parts, ids = [], []
    if notice or procedure:
        parts.append("Bên muốn sửa đổi, bổ sung hợp đồng phải báo cho bên kia **trước ít nhất 3 ngày làm việc** "
                     "và nêu rõ nội dung muốn thay đổi. Thông báo này là đề nghị để hai bên thương lượng "
                     "(khoản 1 Điều 33 Bộ luật Lao động).")
        ids.append(f"{LABOR}#d33-k1")
    if (form and not no_agreement) or procedure:
        parts.append("Khi hai bên đồng ý, hai bên có thể **ký phụ lục hợp đồng hoặc giao kết hợp đồng lao động mới** "
                     "(khoản 2 Điều 33). Nếu dùng phụ lục, phải ghi rõ phần sửa đổi, bổ sung và thời điểm có hiệu lực. "
                     "Hai bên không được dùng phụ lục để sửa thời hạn hợp đồng (khoản 2 Điều 22).")
        ids.extend((f"{LABOR}#d33-k2", f"{LABOR}#d22-k2"))
    if no_agreement or procedure:
        parts.append("Khi hai bên chưa thống nhất việc sửa đổi, **hai bên tiếp tục thực hiện hợp đồng đã giao kết**. "
                     "Một bên không thể áp dụng nội dung mới chỉ vì đã gửi đề nghị (khoản 3 Điều 33 Bộ luật Lao động).")
        ids.append(f"{LABOR}#d33-k3")
    guide = parts[0] if len(parts) == 1 else "\n\n".join(f"{i}. {p}" for i, p in enumerate(parts, 1))
    return LookupTopic("employment_contract_amendment", "", (), guide, applicability_query=query, exact_chunk_ids=tuple(ids))


def workplace_change_topic(text: str, query: str) -> LookupTopic | None:
    """Distinguish a lasting change of workplace from temporary assignment to another job."""
    if not re.search(r"\b(?:dia diem|noi lam viec|chi nhanh|co so khac)\b", text):
        return None
    if not re.search(r"thuong xuyen|vinh vien|lau dai|han sang|doi han|chuyen han", text):
        return None
    if not re.search(r"\b(?:chuyen|doi|thay doi|bo tri|dieu dong|bat.{1,20}lam)\b", text):
        return None
    if re.search(r"thu viec|cham dut|nghi viec|nghi phep|boi thuong|tro cap|tien luong|bao hiem|"
                 r"tam thoi|muc phat|may ngay|bao nhieu ngay|nuoc ngoai|giay phep|ky luat|sa thai", text):
        return None
    return LookupTopic("permanent_workplace_change", "", (),
        "1. **Đổi địa điểm làm việc lâu dài.** Nếu địa điểm mới nằm ngoài phạm vi đã thỏa thuận trong hợp đồng, "
        "công ty phải được bạn đồng ý mới có thể bố trí bạn làm việc lâu dài ở đó. Nếu hai bên chưa thỏa thuận "
        "được, bạn tiếp tục làm việc theo địa điểm trong hợp đồng (Điều 28 và khoản 3 Điều 33 Bộ luật Lao động)."
        "\n\n2. **Khi công ty viện dẫn việc điều chuyển.** Khoản 1 Điều 29 cho phép công ty tạm thời giao "
        "một công việc khác trong những trường hợp luật quy định. Điều này không cho công ty quyền tự đổi "
        "địa điểm làm việc của bạn lâu dài.", applicability_query=query,
        exact_chunk_ids=(f"{LABOR}#d28", f"{LABOR}#d33-k3", f"{LABOR}#d29-k1"))


def part_time_topic(text: str, query: str) -> LookupTopic | None:
    if not re.search(r"khong tron thoi gian|ban thoi gian|part ?time", text):
        return None
    if re.search(r"bao hiem|bhxh|bhyt|bhtn|thu viec|thue|luong toi thieu|tien luong theo gio|"
                 r"lam them|nghi phep|nghi hang|thai san|cham dut|bao truoc|\d+ (?:gio|trieu|ngay|thang)|"
                 r"sa thai|phat|nghi huu|ky lai|doi tu|chuyen (?:tu|sang)", text):
        return None
    topics = []
    if re.search(r"the nao la|la (?:gi|nguoi|nhu the nao)|hieu (?:the|nhu the|nhu) nao|duoc hieu|"
                 r"dinh nghia|xac dinh|ngan hon|thoi gian lam viec binh thuong|phan biet", text):
        topics.append((1, "Người làm việc không trọn thời gian làm ít giờ hơn thời gian làm việc bình thường tính "
                          "theo ngày, tuần hoặc tháng. Mốc so sánh là thời gian làm việc bình thường quy định trong "
                          "pháp luật lao động, thỏa ước lao động tập thể hoặc nội quy lao động (khoản 1 Điều 32)."))
    if topics or re.search(r"khi (?:nao|giao ket|ky)|thoi diem|thoa thuan", text):
        topics.append((2, "Bạn và công ty thỏa thuận làm việc không trọn thời gian khi giao kết hợp đồng lao động "
                          "(khoản 2 Điều 32 Bộ luật Lao động)."))
    if re.search(r"binh dang|phan biet doi xu|quyen (?:loi|va nghia vu)|(?:giam|cat|bot|mat) (?:bot )?quyen|co hoi|quyen gi|"
                 r"an toan|huong luong|duoc doi xu", text):
        topics.append((3, "Người làm việc không trọn thời gian được hưởng lương và bình đẳng với người làm việc "
                          "trọn thời gian trong việc thực hiện quyền, nghĩa vụ. Công ty phải bảo đảm bình đẳng về "
                          "cơ hội, không phân biệt đối xử và bảo đảm an toàn, vệ sinh lao động (khoản 3 Điều 32 Bộ luật Lao động)."))
    if not topics:
        return None
    guide = topics[0][1] if len(topics) == 1 else "\n\n".join(f"{i}. {s}" for i, (_, s) in enumerate(topics, 1))
    return LookupTopic("part_time_employment", "", (), guide, applicability_query=query,
                       exact_chunk_ids=tuple(f"{LABOR}#d32-k{n}" for n, _ in topics))


def electronic_change_topic(text: str, query: str) -> LookupTopic | None:
    """Electronic form and identifier are distinct from the grounds to change a contract."""
    if not re.search(r"dien tu|econtract|thong diep du lieu", text) or not re.search(r"hop dong|hdld", text):
        return None
    if not re.search(r"sua doi|bo sung|phu luc|tam hoan|thong bao cham dut|cham dut", text):
        return None
    if re.search(r"boi thuong|xu phat|trai luat|luong|nghi viec|bao hiem|hop dong vo hieu|thoi han bao truoc|"
                 r"ly do|can cu cham dut|truong hop nao duoc|gia han|giai quyet tranh chap", text):
        return None
    identifier = re.search(r"\bid\b|ma dinh danh", text)
    asks_form = re.search(r"thu tuc|quy trinh|cach thuc|hinh thuc|thuc hien (?:the|nhu|ra) (?:the )?(?:nao|sao)|"
                          r"ky so|giao ket|can cu (?:nao|phap ly)|thoa thuan khac|tu ngay|phai (?:lam|thuc hien)", text)
    paper = re.search(r"(?:hop dong|hdld|van ban|ban) giay|giao ket bang giay", text)
    if not (identifier or asks_form or paper):
        return None
    ids, paragraphs = [], []
    if paper and not identifier:
        paragraphs.append("Nếu hợp đồng ban đầu là bản giấy và hai bên muốn thực hiện thay đổi bằng thông điệp dữ liệu, "
                          "trước hết phải chuyển hợp đồng giấy sang hợp đồng điện tử theo khoản 1 Điều 8. Sau đó, hai bên "
                          "thực hiện việc thay đổi theo thủ tục áp dụng cho hợp đồng điện tử (khoản 2 Điều 9 Nghị định 337/2025/NĐ-CP).")
        ids.extend(("ND_337_2025#d9-k2", "ND_337_2025#d8-k1"))
    if asks_form or not identifier:
        paragraphs.append("Đối với hợp đồng lao động đã giao kết bằng phương tiện điện tử, hai bên thực hiện việc sửa đổi, "
                          "bổ sung, tạm hoãn hoặc chấm dứt theo thủ tục giao kết hợp đồng điện tử tại Điều 5, 6 và 7 "
                          "Nghị định 337/2025/NĐ-CP, trừ khi hai bên có thỏa thuận khác (khoản 1 Điều 9).")
        ids.append("ND_337_2025#d9-k1")
    paragraphs.append("Phụ lục, thỏa thuận tạm hoãn và thông báo chấm dứt phải gắn **cùng ID của hợp đồng lao động** "
                      "để giữ thống nhất hồ sơ và truy xuất được lịch sử giao dịch. Quy tắc này áp dụng cả với hợp đồng "
                      "điện tử đã chuyển đổi từ bản giấy (khoản 3 Điều 9 Nghị định 337/2025/NĐ-CP).")
    ids.append("ND_337_2025#d9-k3")
    paragraphs.append("Nghị định có hiệu lực ngày 01/01/2026. Các quy định về giao kết và thực hiện hợp đồng lao động điện tử "
                      "áp dụng từ ngày **01/07/2026** (khoản 1 Điều 28).")
    ids.append("ND_337_2025#d28-k1")
    guide = "\n\n".join(f"{i}. {item}" for i, item in enumerate(paragraphs, 1))
    return LookupTopic("electronic_contract_changes", "", (), guide, applicability_query=query, exact_chunk_ids=tuple(ids))


def contract_effect_topic(text: str, query: str) -> LookupTopic | None:
    """Distinguish an appendix's effect from the date when a contract takes effect."""
    if not re.search(r"\b(?:hdld|hop dong lao dong)\b", text):
        return None
    if re.search(r"tranh chap|boi thuong|vo hieu|gia mao|don phuong|khong ky|chu ky gia|"
                 r"luong|bao hiem|bhxh|bhyt|bhtn|phep nam|thu viec|dieu chuyen|khoi kien", text):
        return None
    if "phu luc" in text:
        priority = ("Nếu phụ lục chỉ giải thích chi tiết một điều khoản mà dẫn đến cách hiểu khác, "
                    "hai bên phải thực hiện theo **nội dung hợp đồng lao động** (khoản 2 Điều 22 Bộ luật Lao động).")
        if re.search(r"(?:keo dai|gia han|sua doi|thay doi|rut ngan) (?:them )?thoi han|gia han (?:hop dong|hdld)", text):
            guide = ("Hai bên **không được dùng phụ lục để thay đổi thời hạn hợp đồng lao động**, kể cả khi cùng đồng ý. "
                     "Khoản 2 Điều 22 Bộ luật Lao động cho phép phụ lục quy định chi tiết, sửa đổi hoặc bổ sung "
                     "một số điều khoản khác. Khi sửa đổi hoặc bổ sung, phụ lục phải ghi rõ nội dung thay đổi "
                     "và thời điểm nội dung đó có hiệu lực.")
            clauses = (2,)
        elif re.search(r"cach hieu khac|uu tien ap dung|giai thich khac", text):
            guide = priority + ("\n\nNếu hai bên dùng phụ lục để **sửa đổi hoặc bổ sung** một điều khoản, "
                                "phụ lục phải ghi rõ nội dung thay đổi và thời điểm có hiệu lực.")
            clauses = (2,)
        elif re.search(r"gia tri phap ly|hieu luc (?:nhu|the nao|so voi)|gia tri (?:nhu|so voi)", text):
            guide = ("Phụ lục là **một bộ phận của hợp đồng lao động và có hiệu lực như hợp đồng** "
                     "(khoản 1 Điều 22 Bộ luật Lao động).\n\n" + priority)
            clauses = (1, 2)
        else:
            return None
        return LookupTopic("employment_contract_appendix", "", ((LABOR, 22, clauses),), guide, applicability_query=query)
    if not re.search(r"hieu luc (?:tu|ke tu|khi nao)|thoi diem (?:nao )?(?:bat dau )?co hieu luc", text):
        return None
    if re.search(r"dien tu|thong diep du lieu|ky so", text):
        guide = ("Đối với hợp đồng lao động điện tử giao kết theo Nghị định 337/2025/NĐ-CP, nếu hai bên không "
                 "thỏa thuận khác, hợp đồng có hiệu lực **từ thời điểm bên sau cùng ký số**. Chữ ký số của các "
                 "bên phải gắn dấu thời gian và nhà cung cấp eContract phải chứng thực thông điệp dữ liệu của "
                 "hợp đồng (Điều 7).\n\nNghị định có hiệu lực từ ngày 01/01/2026. Việc giao kết và thực hiện "
                 "hợp đồng điện tử theo nghị định này áp dụng từ ngày **01/07/2026** (khoản 1 Điều 28).")
        return LookupTopic("electronic_employment_contract_effect", "", (), guide, applicability_query=query,
                           exact_chunk_ids=("ND_337_2025#d7", "ND_337_2025#d28-k1"))
    if re.search(r"\d|het han|gia han|mieng|thu hoi|bao truoc|doi ngay|lui ngay", text):
        return None
    return LookupTopic("employment_contract_effect", "", ((LABOR, 23, ()),),
                       "Hợp đồng lao động có hiệu lực **kể từ ngày hai bên giao kết**. Nếu hai bên thỏa thuận "
                       "một ngày có hiệu lực khác hoặc pháp luật có quy định khác, thời điểm có hiệu lực được xác "
                       "định theo thỏa thuận hoặc quy định đó (Điều 23 Bộ luật Lao động).", applicability_query=query)


@dataclass(frozen=True)
class ContractField:
    point: str
    signal: str
    guidance: str = ""
    sources: tuple[str, ...] = ()


_FIELDS = (
    ContractField("a", r"(?:dia chi|ten|chuc danh).{0,35}(?:nguoi su dung lao dong|nsdld|ben cong ty)|"
                       r"(?:nguoi su dung lao dong|nsdld).{0,35}(?:ho ten|chuc danh|dia chi)"),
    ContractField("b", r"(?:thong tin (?:nhan dien|nhan than|ca nhan)|ho ten|ngay sinh|noi cu tru|"
                       r"so (?:the )?can cuoc).{0,35}(?:nguoi lao dong|nld|nguoi lam thue)"),
    ContractField("c", r"dia diem (?:lam viec|khac nhau)|noi lam viec",
                  "Hai bên ghi địa điểm hoặc phạm vi làm việc đã thỏa thuận. Nếu công việc thường xuyên "
                  "diễn ra ở nhiều địa điểm, hợp đồng phải ghi đầy đủ các địa điểm đó.", ("TT_10_2020#d3-k3-b",)),
    ContractField("d", r"(?:noi dung|ghi|the hien) (?:ve )?thoi han|thoi han hop dong.{0,35}(?:moc|ghi|the hien)",
                  "Với hợp đồng xác định thời hạn, hai bên ghi thời gian thực hiện (số tháng hoặc số ngày), "
                  "thời điểm bắt đầu và thời điểm kết thúc. Thời hạn tối đa là 36 tháng kể từ khi hợp đồng có hiệu lực. "
                  "Với hợp đồng không xác định thời hạn, hai bên ghi thời điểm bắt đầu thực hiện.",
                  ("TT_10_2020#d3-k4", f"{LABOR}#d20-k1-b")),
    ContractField("đ", r"noi dung (?:ve )?(?:tien )?luong|cac khoan (?:tien )?luong|hinh thuc tra luong|"
                       r"phu cap luong|muc luong (?:theo|cua)",
                  "Nếu trả lương theo sản phẩm hoặc lương khoán, hai bên ghi mức lương theo thời gian dùng để "
                  "xác định đơn giá sản phẩm hoặc lương khoán.", ("TT_10_2020#d3-k5",)),
    ContractField("e", r"nang bac|nang luong",
                  "Hai bên có thể thỏa thuận điều kiện, thời gian và mức lương sau khi nâng bậc, nâng lương, "
                  "hoặc thỏa thuận áp dụng thỏa ước lao động tập thể, quy định của người sử dụng lao động.",
                  ("TT_10_2020#d3-k6",)),
    ContractField("g", r"thoi gio (?:lam viec|nghi ngoi)|lich lam viec",
                  "Hai bên có thể thỏa thuận trực tiếp hoặc thỏa thuận áp dụng nội quy lao động, quy định của "
                  "người sử dụng lao động hay thỏa ước lao động tập thể. Lịch áp dụng phải phù hợp pháp luật.",
                  ("TT_10_2020#d3-k7",)),
    ContractField("h", r"bao ho lao dong|phuong tien bao ve ca nhan",
                  "Hợp đồng ghi các loại phương tiện bảo vệ cá nhân theo thỏa thuận, thỏa ước lao động tập thể "
                  "hoặc quy định của người sử dụng lao động và pháp luật về an toàn, vệ sinh lao động.",
                  ("TT_10_2020#d3-k8",)),
    ContractField("i", r"\b(?:bhxh|bhyt|bhtn|bao hiem (?:xa hoi|y te|that nghiep))\b",
                  "Các bên thực hiện theo pháp luật về lao động và quy định của từng loại bảo hiểm.",
                  ("TT_10_2020#d3-k9",)),
    ContractField("k", r"dao tao|boi duong|ky nang nghe",
                  "Hai bên xác định quyền, nghĩa vụ và lợi ích về thời gian, kinh phí đào tạo. Nếu người lao động "
                  "được đào tạo nâng cao trình độ, kỹ năng hoặc đào tạo lại bằng kinh phí của người sử dụng lao động, "
                  "kể cả kinh phí do đối tác tài trợ cho họ, hai bên còn phải ký hợp đồng đào tạo nghề thành hai bản, mỗi bên giữ một bản.",
                  ("TT_10_2020#d3-k10", f"{LABOR}#d62-k1")),
)


def contract_content_topic(text: str, query: str, builder: ContextBuilder) -> LookupTopic | None:
    if not re.search(r"\b(?:hdld|hop dong lao dong)\b", text):
        return None
    # Qualify the requested operation. A term already recorded in a contract
    # is often just evidence for a different question (pay, leave, insurance).
    asks_about_field = re.search(
        r"\b(?:phai|can|nen|bat buoc|co the|co duoc) (?:duoc )?(?:ghi|the hien|de cap|dien|quy dinh)\b|"
        r"\b(?:noi dung|thong tin)\b.{0,65}\b(?:nao|gi|ra sao|the nao|phai co)\b|"
        r"\b(?:la|thuoc) (?:nhom )?noi dung (?:chu yeu|bat buoc|cua)\b|"
        r"\b(?:ghi|the hien|de cap|dien)\b.{0,75}\b(?:nhu the nao|ra sao|nhung gi|muc nao|moc nao)\b|"
        r"\b(?:trong|tren) (?:hdld|hop dong lao dong)\b.{0,45}\b(?:ghi|dien) (?:gi|the nao)\b",
        text,
    )
    if not asks_about_field:
        return None
    # Disputes, exceptions and individual calculations need their other facts.
    if re.search(r"thieu|bo sot|khong ghi|ghi sai|khong dong|tron dong|huong che do|muc dong|"
                 r"tranh chap|boi thuong|xu phat|muc phat|sua doi|phu luc|gia han|cham dut|thu viec|"
                 r"lam them|ca dem|khau tru|hoan tra|can cuoc het han|lao dong nuoc ngoai|"
                 r"nong nghiep|lam nghiep|ngu nghiep|diem nghiep|giam doc|\d+ (?:gio|thang|trieu|dong)", text):
        return None
    fields = [f for f in _FIELDS if re.search(f.signal, text)]
    if len(fields) != 1:
        return None
    field = fields[0]
    cid = f"{LABOR}#d21-k1-{field.point}"
    topic = LookupTopic("employment_contract_field", "", (), "", applicability_query=query,
                        exact_chunk_ids=(cid, *field.sources))
    context = complete_topic_context(builder, topic, query)
    if not context or {b.chunk_id for b in context.evidence_blocks} != set(topic.exact_chunk_ids):
        return None
    block = next(b for b in context.evidence_blocks if b.chunk_id == cid)
    marker = re.search(rf"(?m)^\s*{field.point}\)\s+", block.content)
    if not marker:
        return None
    point_text = " ".join(block.content[marker.end():].split()).rstrip(" ;.")
    if not point_text:
        return None
    # The field list comes from the actual point, including every required item.
    opening = "Có. " if re.search(r"\bco (?:bat buoc|phai|can)\b", text) and text.endswith(" khong") else ""
    guide = (f"{opening}Theo điểm {field.point} khoản 1 Điều 21 Bộ luật Lao động, hợp đồng lao động phải ghi "
             f"{point_text[0].lower() + point_text[1:]}.")
    if field.guidance:
        guide += "\n\n" + field.guidance
    return replace(topic, guide=guide)
