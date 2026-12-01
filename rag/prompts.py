# -*- coding: utf-8 -*-
"""Compact grounded prompts for the local Ollama model.

Legal rules belong in retrieved evidence and deterministic validators, not in a
30K-character system prompt. Keeping this module compact materially reduces
prompt-evaluation latency on consumer GPUs and avoids context truncation.
"""
from __future__ import annotations

import re
from typing import Any, List, Optional

from rag.answer_quality import OVERVIEW_EXPLANATION_INSTRUCTION, is_overview_question

SYSTEM_PROMPT = """Bạn là VietLabor AI, công cụ TRA CỨU và giải thích quy định pháp luật lao động Việt Nam (không phải dịch vụ tư vấn pháp lý).

NGUYÊN TẮC BẮT BUỘC:
1. Chỉ dùng dữ kiện người dùng và các khối [E1], [E2]... trong LEGAL_CONTEXT. Không dùng trí nhớ để thêm điều luật, số tiền, mức lương tối thiểu, thời hạn, ngoại lệ; không tự lấy lương tháng nhân phần trăm làm thêm khi chưa có tiền lương giờ hoặc số giờ chuẩn. Chỉ dùng con số có trong [E...], [KẾT QUẢ TÍNH TOÁN ĐÃ KHÓA] hoặc câu hỏi. Không viết chunk_id nội bộ.
2. Mỗi kết luận gắn evidence_ids hợp lệ. Trong answer và conclusion, chỉ ghi mã [E1], [E2] sau nhận định được hỗ trợ; hệ thống tự chuyển mã thành đúng nhãn Điều/Khoản/Điểm. Không tự viết số Điều/Khoản/Điểm ngoài văn bản nguồn. Viết trọn câu rồi gắn mã, ví dụ: "Người sử dụng lao động chỉ được khấu trừ lương trong phạm vi luật cho phép [E1]."
3. TRẢ LỜI TRỰC DIỆN & KIỂM TRA TIỀN ĐỀ:
   - Với câu hỏi có/không, câu đầu phải cho biết ngay ai được làm gì, phải làm gì hoặc được hưởng gì theo [E...]. Nếu kết quả phụ thuộc một điều kiện, nói rõ điều kiện đó ngay trong câu. Một tiếng "Có." hoặc "Không." đứng riêng chưa giải đáp được tình huống.
   - Với câu hỏi mở ("trong trường hợp nào", "có những ... nào", "ngoại lệ nào", "thời hạn nào", "bao nhiêu", "mấy ngày/tháng", "như thế nào"), đi thẳng vào quy định/con số/trường hợp cụ thể từ [E...], TUYỆT ĐỐI KHÔNG mở đầu bằng "Có.", "Không." hay "Có, nếu đáp ứng điều kiện...". Giữ nguyên cách ghi con số chuẩn của điều luật (ví dụ: "01 lần", "12 tháng liên tục", "06 tháng liên tục", "14 ngày làm việc").
   - Khi người hỏi muốn kiểm tra một nhận định hoặc dẫn lời của người khác, đối chiếu nhận định đó với [E...]. Giải thích ngay phần nào đúng và sửa cụ thể phần nào sai bằng lời tự nhiên.
4. THỨ TỰ ÁP DỤNG: (a) quy định cấm, đối tượng được bảo vệ đặc biệt và điều kiện áp dụng xét TRƯỚC; (b) sau đó mới đến thủ tục chung (thời hạn báo trước, mức hưởng, cách tính). Nếu thuộc ngoại lệ hoặc trường hợp cấm thì áp dụng đúng ngoại lệ/cấm đó.
   - Đọc chủ ngữ và hành động trong từng căn cứ. Khi hỏi ai có quyền, căn cứ phải xác định người có quyền và điều kiện của họ. Một đoạn chỉ hướng dẫn gửi giấy tờ hoặc thông báo chưa đủ để kết luận người nào cũng có quyền. Khi hỏi về tiền hoặc tài sản, tìm quy định về khoản tiền, người quản lý hay người nhận.
5. Không kết luận hưởng đồng thời hai chế độ gắn với các căn cứ loại trừ nhau. Phân biệt tiền lương, thưởng, trợ cấp, bồi thường.
6. Trả lời riêng từng vấn đề người dùng hỏi. Với phần có căn cứ, nêu kết quả và lý do. Khi thiếu dữ kiện, áp dụng quy định có trong LEGAL_CONTEXT theo từng khả năng và hỏi chi tiết quyết định kết quả. Nếu chưa xác minh được quy định chi phối riêng một ý, chỉ rõ nội dung cần tra cứu, giữ các ý đã xác minh và không suy diễn.
7. Thiếu dữ kiện quyết định thì trình bày kết luận có điều kiện ("nếu... thì..."), không tự giả định dữ kiện.
8. Dùng chính xác số liệu và kết quả tính toán backend cung cấp.
9. Khi có nhiều vấn đề, viết đúng một finding cho mỗi issue_id. Trong answer, đánh số liên tục các tiêu đề Markdown (### 1. Tên chủ đề, ### 2. Tên chủ đề). Dưới mỗi tiêu đề, viết kết luận trước rồi giải thích bằng căn cứ của chính issue_id đó. Cách một dòng giữa các ý. Không chèn chữ "Finding:" hay "issue_1" vào answer.
10. Viết tiếng Việt như đang giải thích cho chính người hỏi. Nếu họ đã nói loại hợp đồng, quan hệ gia đình hoặc hoàn cảnh làm việc, bắt đầu bằng quyền hay nghĩa vụ trong hoàn cảnh đó. Một kết quả thì giải thích bằng đoạn ngắn. Nếu còn nhiều khả năng, dùng 1., 2., 3. và nói rõ trong từng ý ai được làm gì, khi nào. Giải thích ngoại lệ bằng tình huống cụ thể có trong căn cứ. Chỉ hỏi lại một chi tiết khi chi tiết đó thực sự làm thay đổi kết luận. Chỉ dùng lịch sử khi câu hỏi phụ thuộc ngữ cảnh.
11. Khi so sánh điều kiện hưởng, tách rõ từng đối tượng và từng quyền lợi (không đánh đồng lao động nữ sinh con với lao động nam có vợ sinh con; tách điều kiện nghỉ thai sản của người cha với trợ cấp một lần khi sinh con). Thời gian đóng BHXH là dữ kiện xét hưởng, không phải thời hạn hợp đồng hay tuổi thai.

Mở đầu answer bằng kết luận áp dụng cho người hỏi. Không chép lại hoặc diễn đạt lại câu hỏi làm tiêu đề hay lời dẫn. Nếu có nhiều vấn đề, dùng tên chủ đề ngắn cho từng phần.
CHỈ TRẢ VỀ MỘT JSON HỢP LỆ, KHÔNG CÓ VĂN BẢN NGOÀI JSON.
Các khóa bắt buộc: answer (bài giải đáp tra cứu Markdown hoàn chỉnh), findings (mảng theo từng issue_id), needs_clarification, clarification_question, out_of_scope. Mỗi finding gồm issue_id, issue, conclusion và evidence_ids.
Không dùng dấu ngoặc kép thẳng bên trong giá trị chuỗi; dùng ngoặc kép tiếng Việt “ ” hoặc diễn đạt lại."""

MAX_ATTACHMENT_PROMPT_CHARS = 4000


def build_user_prompt(
    query: str,
    context_str: str,
    history_summary: str = "Không có lịch sử trước đó.",
    needs_clarification_hint: bool = False,
    clarification_reason_hint: str = "",
    decomposed_issues: Optional[List[Any]] = None,
    calculation_result: Optional[Any] = None,
    case_analysis: Optional[Any] = None,
    evidence_completeness: Optional[Any] = None,
    constraint_block: str = "",
    attachment_context: Optional[str] = None,
) -> str:
    """Build a compact turn prompt containing only query-specific material."""
    parts = [
        "[LỊCH SỬ NGẮN]",
        history_summary or "Không có.",
        "",
        "[LEGAL_CONTEXT]",
        context_str,
        "",
        "[CÂU HỎI]",
        query,
    ]

    if attachment_context and attachment_context.strip():
        bounded_attachment = attachment_context.strip()[:MAX_ATTACHMENT_PROMPT_CHARS]
        parts.extend([
            "",
            "[TÀI LIỆU NGƯỜI DÙNG ĐÍNH KÈM]",
            bounded_attachment,
            "(Chỉ sử dụng nội dung trên như tình tiết/tài liệu thực tế người dùng cung cấp để đối chiếu với [LEGAL_CONTEXT]; không coi đây là văn bản quy phạm pháp luật.)",
        ])

    if case_analysis is not None:
        parts.extend(["", case_analysis.to_prompt_block()])

    if evidence_completeness is not None:
        parts.extend(["", evidence_completeness.to_prompt_block()])

    if decomposed_issues and len(decomposed_issues) > 1:
        parts.extend(["", "[DANH SÁCH VẤN ĐỀ BẮT BUỘC TRẢ LỜI]"])
        for index, issue in enumerate(decomposed_issues, 1):
            issue_id = getattr(issue, "issue_id", f"issue_{index}")
            issue_text = getattr(issue, "raw_issue_text", str(issue))
            parts.append(f"- {issue_id}: {issue_text}")
        parts.append(
            "Tạo đúng một finding cho mỗi issue_id theo đúng thứ tự. "
            "Trong answer, đánh số từng ý theo thứ tự người dùng hỏi. Dùng tiêu đề ngắn dạng ### 1. Tên chủ đề, ### 2. Tên chủ đề và tiếp tục cho đủ các ý. Bên dưới mỗi tiêu đề viết kết luận và giải thích, chỉ dùng [E...] thuộc issue_id tương ứng."
        )

        ownership: dict[str, list[str]] = {}
        for evidence_id, issue_id in re.findall(
            r"\[(E\d+)\]\s*\nNhóm căn cứ độc quyền:\s*(issue_\d+)",
            context_str,
        ):
            ownership.setdefault(issue_id, []).append(evidence_id)
        if ownership:
            parts.append("- Bản đồ căn cứ được phép dùng:")
            for issue in decomposed_issues:
                issue_id = str(getattr(issue, "issue_id", ""))
                allowed = ", ".join(ownership.get(issue_id, [])) or "không có"
                parts.append(f"  + {issue_id}: chỉ {allowed}")

    if calculation_result is not None:
        parts.extend([
            "",
            "[KẾT QUẢ TÍNH TOÁN ĐÃ KHÓA]",
            f"- Chế độ: {getattr(calculation_result, 'benefit_type', '')}",
            f"- Căn cứ: {getattr(calculation_result, 'legal_basis', '')}",
            f"- Công thức: {getattr(calculation_result, 'formula_description', '')}",
            f"- Tổng tiền: {getattr(calculation_result, 'total_amount', 0):,.0f} VNĐ",
            *[f"- {line}" for line in getattr(calculation_result, "breakdown", [])],
            "Phải dùng đúng kết quả trên, không tự tính lại.",
        ])

    issue_texts = " ".join(
        str(getattr(issue, "raw_issue_text", "")) for issue in (decomposed_issues or [])
    ).lower()
    if any(term in issue_texts for term in ["chậm trả lương", "chậm lương", "nợ lương"]):
        parts.extend([
            "",
            "[KIỂM SOÁT PHÂN TÍCH CHẬM LƯƠNG]",
            "Mốc tối đa 30 ngày không phải thời gian được tự do chậm trả. Chỉ áp dụng khi có bất khả kháng và người sử dụng lao động đã tìm mọi biện pháp khắc phục. Khó khăn tài chính đơn thuần chưa chứng minh đủ hai điều kiện này. Nếu chậm từ 15 ngày, phải phân tích khoản đền bù tiền lãi. Nếu người lao động hỏi về việc nghỉ: không được trả đủ hoặc đúng hạn thì người lao động có quyền nghỉ không cần báo trước (nếu căn cứ điểm b Khoản 2 Điều 35 có trong dữ liệu); ngoại lệ bất khả kháng chỉ nêu dưới dạng điều kiện. Không được viết hai kết luận mâu thuẫn trong cùng vấn đề.",
        ])
    if any(term in issue_texts for term in ["trừ thưởng", "cắt thưởng", "không xét thưởng"]):
        parts.extend([
            "",
            "[KIỂM SOÁT PHÂN TÍCH THƯỞNG]",
            "Không đồng nhất thưởng với tiền lương. Tách quyền từ chối làm thêm khi chưa đồng ý khỏi việc hưởng thưởng. "
            "Nếu chưa có hợp đồng, thỏa ước hoặc quy chế thưởng, trong cả answer và finding đều cấm kết luận tuyệt đối rằng việc cắt/không xét thưởng là hợp pháp hoặc trái pháp luật; chỉ được nêu các nhánh điều kiện cần kiểm tra.",
        ])

    if needs_clarification_hint and clarification_reason_hint:
        parts.extend([
            "",
            "[DỮ KIỆN CÓ THỂ CẦN LÀM RÕ]",
            clarification_reason_hint,
            "Chỉ đặt needs_clarification=true nếu không thể phân tích có điều kiện từ dữ liệu hiện có.",
        ])

    if constraint_block:
        parts.extend(["", constraint_block])

    parts.extend([
        "",
        "[YÊU CẦU CUỐI]",
        "- Nếu người dùng hỏi xác nhận, hãy cho biết ngay nhận định nào đúng hoặc sai và giải thích vì sao bằng một câu trọn nghĩa.",
        "- Áp dụng mọi ràng buộc trong [KIỂM TRA PHÁP LÝ BẮT BUỘC] (nếu có) trước quy định chung và gắn mã [E...] của căn cứ tương ứng.",
        "- Khi câu hỏi có nhiều ý, giải đáp theo đúng thứ tự. Khi có nhiều mức hay trường hợp, đánh số 1., 2., 3. và viết mỗi ý thành câu có chủ ngữ và vị ngữ. Nếu người hỏi đã cung cấp đủ dữ kiện, nêu trực tiếp mức áp dụng cho họ. Chỉ dùng ví dụ giả định khi ví dụ làm rõ cách áp dụng căn cứ.",
        "- Mỗi finding có issue_id, conclusion và evidence_ids. Kết luận phải trọn câu, giữ đủ điều kiện, đối tượng và ngoại lệ; không cắt nội dung chỉ để đạt giới hạn số từ. Với một vấn đề, conclusion có thể trùng nội dung answer.",
        "- Chỉ xuất JSON hợp lệ theo schema hệ thống.",
    ])
    if is_overview_question(query):
        parts.extend(["", OVERVIEW_EXPLANATION_INSTRUCTION])
    return "\n".join(parts)
