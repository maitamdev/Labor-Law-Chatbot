"""Legal personality, representation and property of workplace organizations."""
from __future__ import annotations

import re

from rag.statutory_lookup import LABOR, LookupTopic


def organization_lifecycle(request: str, query: str) -> LookupTopic | None:
    union = "cong doan" in request
    workers = bool(re.search(r"to chuc (?:dai dien|(?:cua )?(?:nguoi lao dong|nld))", request))
    if not (union or workers):
        return None
    assets = bool(re.search(r"tai chinh|tai san|kinh phi|tien quy|quy cua to chuc", request))
    dissolution = bool(re.search(r"giai the|pha san|cham dut (?:su )?ton tai", request))
    revoke = bool(re.search(r"thu hoi (?:giay (?:chung nhan )?)?dang ky", request))
    union_law = "VBHN_90_2025"
    if dissolution and assets:
        if re.search(r"tien luong|che do bao hiem|thu tu uu tien|no (?:luong|thue)|muc (?:phi|dong)|thu tuc pha san", request):
            return None
        organization = ("Với **tổ chức của người lao động tại doanh nghiệp**, điều lệ phải quy định nguồn tài sản, "
                        "tài chính và cách quản lý, sử dụng. Nếu tổ chức chấm dứt tồn tại do doanh nghiệp giải thể "
                        "hoặc phá sản, tổ chức bị thu hồi đăng ký. Khi xử lý số tiền còn lại, cần đối chiếu điều lệ "
                        "và quy định áp dụng cho tổ chức. Điều 172 và Điều 174 Bộ luật Lao động không quy định một "
                        "tỷ lệ chia tiền cho các thành viên.")
        trade_union = ("Với **công đoàn cơ sở**, tài sản hình thành từ đoàn phí, tài chính công đoàn và các nguồn "
                       "luật định thuộc Công đoàn. Công đoàn quản lý, sử dụng tài chính và xử lý tài sản theo pháp "
                       "luật và quy định của Tổng Liên đoàn Lao động Việt Nam (Điều 31 và Điều 32 Luật Công đoàn). "
                       "Việc công ty đóng cửa tự nó không làm số tiền này trở thành tài sản của công ty.")
        if workers:
            guide = organization
            ids = [f"{LABOR}#{part}" for part in ("d174-k1-g", "d172-k2", "d172-k4")]
        else:
            guide, ids = "", []
        if union or "to chuc dai dien" in request:
            guide = f"1. {guide}\n\n2. {trade_union}" if guide else trade_union
            ids.extend(f"{union_law}#{part}" for part in ("d31-k1-c", "d32-k1", "d32-k2-b"))
    elif workers and revoke and not re.search(r"thu tuc|ho so|bao lau|thoi han|co quan nao|khieu nai", request):
        guide = ("Theo khoản 2 Điều 172 Bộ luật Lao động, tổ chức của người lao động tại doanh nghiệp bị thu hồi "
                 "đăng ký trong hai trường hợp.\n\n"
                 "1. **Tổ chức vi phạm tôn chỉ, mục đích.** Điểm b khoản 1 Điều 174 yêu cầu tổ chức bảo vệ quyền, "
                 "lợi ích hợp pháp của thành viên trong quan hệ lao động, cùng người sử dụng lao động giải quyết các "
                 "vấn đề về quyền, nghĩa vụ và lợi ích của hai bên, xây dựng quan hệ lao động hài hòa, ổn định và tiến bộ.\n\n"
                 "2. **Tổ chức chấm dứt tồn tại** do chia, tách, hợp nhất, sáp nhập, giải thể hoặc do doanh nghiệp "
                 "giải thể, phá sản.")
        ids = [f"{LABOR}#d172-k2", f"{LABOR}#d174-k1-b"]
    elif union and re.search(r"chua (?:thanh lap|co)|khong co", request) and re.search(
            r"vai tro|dai dien|bao ve|trach nhiem|ho tro", request) and not re.search(
            r"doan phi|luong|sa thai|ky luat|lay y kien|kinh phi|thu tuc thanh lap", request):
        guide = ("1. **Hỗ trợ thành lập công đoàn cơ sở.** Công đoàn cấp trên cơ sở có quyền và trách nhiệm cử cán bộ "
                 "đến doanh nghiệp để vận động, hướng dẫn người lao động gia nhập hoặc thành lập công đoàn cơ sở "
                 "(khoản 2 Điều 19 Luật Công đoàn).\n\n"
                 "2. **Đại diện và bảo vệ người lao động.** Nếu nơi làm việc chưa có bất kỳ tổ chức đại diện người lao "
                 "động tại cơ sở nào, Công đoàn đại diện, bảo vệ người lao động khi họ yêu cầu hoặc khi Công đoàn phát "
                 "hiện dấu hiệu công ty xâm phạm quyền, lợi ích hợp pháp, chính đáng của họ (khoản 1 Điều 20). Nếu doanh "
                 "nghiệp đã có một tổ chức đại diện khác thì điều kiện này chưa được đáp ứng.\n\n"
                 "3. **Đối thoại và thương lượng tập thể.** Hai hoạt động này thực hiện theo pháp luật lao động "
                 "(khoản 2 Điều 20).")
        ids = [f"{union_law}#{part}" for part in ("d19-k2", "d20-k1", "d20-k2")]
    else:
        return None
    return LookupTopic("worker_organization_lifecycle", "", (), guide, applicability_query=query, exact_chunk_ids=tuple(ids))
