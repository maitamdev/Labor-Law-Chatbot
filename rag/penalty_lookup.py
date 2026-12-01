"""Dispatch supported fine calculations and bounded, explicit provision lookups."""
from __future__ import annotations

import re
from datetime import date

from rag.context_builder import ContextBuilder
from rag.conversational import fold_vietnamese
from rag.legal_time import query_event_time, resolve_source_version
from rag.penalty_calculator import wage_penalty, wage_penalty_request
from rag.penalty_common import (
    BOUNDARY,
    PenaltyAssessment,
    PenaltyScope,
    actor_basis,
    checked_rows,
    fixed_money_range,
    money,
    penalty_scope,
    range_guide,
)
from rag.statutory_lookup import LookupTopic, _has_separate_requests

_EMPLOYMENT = re.compile(
    r"người lao động|người sử dụng lao động|nhân viên|công nhân|hợp đồng lao động|bộ luật lao động|"
    r"\b(?:hđlđ|nlđ|bllđ)\b|làm việc|đi làm|chỗ làm|tuyển dụng|thử việc|"
    r"(?:công ty|xưởng|doanh nghiệp).{0,100}(?:để|nhằm) (?:buộc|giữ|bắt) (?:tôi|em|mình) (?:ở lại|làm tiếp)",
    re.I,
)
_DOCUMENT = re.compile(r"(?:giữ|nộp|giao).{0,35}(?:bản chính|bản gốc|bằng gốc|bằng đại học gốc|căn cước gốc)", re.I)
_DEPOSIT = re.compile(r"(?:buộc|bắt|yêu cầu).{0,65}(?:đặt cọc|nộp cọc|bảo đảm bằng (?:tiền|tài sản))", re.I)
_PERSONAL_DOCUMENT = re.compile(r"giấy tờ tùy thân|văn bằng|chứng chỉ|bằng (?:đại học|tốt nghiệp|gốc)|căn cước|cmnd|cccd|hộ chiếu", re.I)
_HOUSEHOLD_WORKER = re.compile(r"giúp việc (?:gia đình|nhà)|người giúp việc", re.I)
_IDENTITY_PAPER = re.compile(r"giấy tờ tùy thân|căn cước|cmnd|cccd|hộ chiếu", re.I)


def _contract_acts(query: str) -> tuple[bool, bool]:
    if _HOUSEHOLD_WORKER.search(query) and re.search(r"giữ", query, re.I) and _IDENTITY_PAPER.search(query):
        return True, bool(_DEPOSIT.search(query))
    if not _EMPLOYMENT.search(query):
        return False, False
    return bool(_DOCUMENT.search(query)), bool(_DEPOSIT.search(query))


def contract_penalty(query: str, builder: ContextBuilder, *, today: date | None = None
                     ) -> PenaltyAssessment | None:
    q = query.lower()
    if "phạt" not in q:
        return None
    if (_PERSONAL_DOCUMENT.search(q) and re.search(r"bản (?:chính|gốc)|bằng gốc", q)
            and re.search(r"tuyển dụng|nhận việc|nhân sự|công ty|hợp đồng lao động", q)
            and re.search(r"đối chiếu|xem rồi trả|kiểm tra rồi trả", q)
            and re.search(r"chưa (?:rõ|biết)|không (?:rõ|biết)|(?:trả|đối chiếu) hay giữ", q)):
        return PenaltyAssessment(clarification=(
            "Bạn cần xác định phòng nhân sự chỉ xem bản gốc để đối chiếu rồi trả lại, hay đã giữ bản gốc sau khi "
            "đối chiếu. Khoản 1 Điều 17 Bộ luật Lao động cấm người sử dụng lao động giữ bản chính giấy tờ tùy thân, "
            "văn bằng, chứng chỉ của người lao động. Công ty hiện vẫn giữ bằng của bạn hay đã trả lại?"))
    documents, deposit = _contract_acts(q)
    copies = bool(_EMPLOYMENT.search(q) and re.search(r"giữ.{0,25}(?:bản sao|bản photo|bản photocopy)", q))
    if not documents and not deposit and not copies:
        return None
    if documents and deposit:
        return PenaltyAssessment(clarification="Có cả hành vi giữ giấy tờ gốc và yêu cầu bảo đảm bằng tiền/tài sản. Cần tách từng hành vi, chủ thể và thời điểm; chưa thể cộng thành một mức phạt chung.")
    negated = any(re.search(r"(?:không|chưa)\s+(?:(?:có|hề|được|được phép)\s+)*$", q[max(0, match.start() - 40):match.start()])
                  for pattern in (_DOCUMENT, _DEPOSIT) for match in pattern.finditer(q))
    if negated or (copies and not documents) or re.search(
        r"(?:không|chưa)\s+(?:(?:có|hề|yêu cầu|buộc|bắt)\s+)*(?:giữ|nộp|giao|đặt cọc)|"
        r"(?:không phải|chỉ là)\s+(?:giữ\s+)?bản (?:chính|gốc|sao)", q
    ):
        return PenaltyAssessment(clarification="Thông tin hiện tại chưa xác lập hành vi giữ bản chính giấy tờ hoặc buộc bảo đảm bằng tiền/tài sản cho hợp đồng lao động. Cần làm rõ giấy tờ thực tế và yêu cầu của người sử dụng lao động; không áp khung phạt chỉ từ việc giữ bản sao hoặc một hành vi đã được phủ định.")
    if documents and re.search(r"đối chiếu|trả lại ngay|xuất trình", q):
        return PenaltyAssessment(clarification="Cần phân biệt việc xuất trình bản chính để đối chiếu và trả lại ngay với việc người sử dụng lao động giữ bản chính. Chưa đủ dữ kiện để áp khung phạt giữ giấy tờ.")
    if documents and not _PERSONAL_DOCUMENT.search(q):
        return PenaltyAssessment(clarification="Cần xác định loại bản chính đã giữ có phải giấy tờ tùy thân, văn bằng hoặc chứng chỉ của người lao động hay không; không áp khung này cho mọi loại giấy tờ/tài sản.")
    household_papers = documents and bool(_HOUSEHOLD_WORKER.search(q) and _IDENTITY_PAPER.search(q))
    if household_papers and re.search(r"bản (?:sao|photo)|văn bằng|chứng chỉ", q):
        return PenaltyAssessment(clarification="Cần phân biệt giấy tờ tùy thân của người giúp việc với bản sao, văn bằng hoặc chứng chỉ để xác định đúng hành vi và khung phạt.")
    recipient = re.search(r"tiền phạt.{0,115}(?:tài khoản|trả (?:trực tiếp )?cho|ai (?:được )?nhận)|"
                          r"(?:người lao động|tôi).{0,28}(?:được )?nhận.{0,16}tiền phạt", q)
    if (documents and recipient and not re.search(r"phạt (?:là )?(?:bao nhiêu|mức nào)|khung (?:tiền )?phạt nào", q)):
        event = query_event_time(query, today)
        if not event.error and event.start >= date(2022, 1, 17):
            if event.end < BOUNDARY or event.start >= BOUNDARY:
                doc, art = ("ND_12_2022", 9) if event.end < BOUNDARY else ("ND_283_2026", 15)
                name = "12/2022/NĐ-CP" if art == 9 else "283/2026/NĐ-CP"
                if household_papers:
                    art = 30 if event.end < BOUNDARY else 28
                    return PenaltyAssessment(topic=LookupTopic("household_worker_penalty_recipient", "", (),
                        "Tiền phạt hành chính được nộp vào ngân sách nhà nước. Người giúp việc được nhận lại "
                        f"giấy tờ tùy thân theo điểm c khoản 5 Điều {art} Nghị định {name}.",
                        applicability_query=query, exact_chunk_ids=(f"{doc}#d{art}-k3-a", f"{doc}#d{art}-k5-c")))
                body = (
                    "Tiền phạt hành chính được nộp vào **ngân sách nhà nước**. "
                    "Công ty không chuyển tiền phạt vào tài khoản của người lao động. "
                    "[Luật Xử lý vi phạm hành chính](https://vanban.chinhphu.vn/default.aspx?docid=163070&pageid=27160)\n\n"
                    "Công ty **phải trả lại bản chính văn bằng** đã giữ cho người lao động. "
                    f"Đây là biện pháp khắc phục hậu quả theo điểm d khoản 3 Điều {art} Nghị định {name}."
                )
                return PenaltyAssessment(topic=LookupTopic("contract_penalty_recipient", "", (), body,
                    applicability_query=query, exact_chunk_ids=(f"{doc}#d{art}-k2-a", f"{doc}#d{art}-k3-d")))
    scope = penalty_scope(query, today)
    if isinstance(scope, PenaltyAssessment):
        return scope
    article, point, remedy = (9 if scope.old else 15), ("a" if documents else "b"), ("d" if documents else "đ")
    fine_clause, remedy_clause = 2, 3
    if household_papers:
        article, fine_clause, remedy_clause, remedy = (30 if scope.old else 28), 3, 5, "c"
    parent = f"{scope.doc}#d{article}-k{fine_clause}"
    fine_id, remedy_id = f"{parent}-{point}", f"{scope.doc}#d{article}-k{remedy_clause}-{remedy}"
    rows = checked_rows(builder, scope, (parent, fine_id, remedy_id))
    if not rows:
        return PenaltyAssessment(clarification="Thiếu điều khoản xử phạt hoặc biện pháp khắc phục đã kiểm chứng cho thời điểm này.")
    base = fixed_money_range(rows[0]["content"])
    if base is None:
        return PenaltyAssessment(clarification="Chưa đọc được khung tiền phạt từ nguồn; hệ thống không tự suy đoán số tiền.")
    basis = actor_basis(builder, scope, article, fine_clause)
    if isinstance(basis, PenaltyAssessment):
        return basis
    multiplier, actor_ids, organization_base = basis
    lo, hi = (value * multiplier for value in base)
    guide = range_guide(scope, base, multiplier, f"Đối chiếu điểm {point} khoản {fine_clause} Điều {article}", organization_base)
    substantive_ids: tuple[str, ...] = ()
    asks_substantive = bool(
        re.search(
            r"bộ luật lao động|bllđ|điều cấm|vi phạm.{0,25}luật|biện pháp khắc phục|"
            r"có được (?:phép )?(?:giữ|thu|yêu cầu|buộc)|có hợp pháp|trái (?:pháp )?luật",
            q,
        )
    )
    if asks_substantive:
        sub_base = builder._get_chunk_by_id("VBHN_18_2026#d165-k3" if household_papers else f"VBHN_18_2026#d17-k{1 if documents else 2}")
        sub_resolved = resolve_source_version(sub_base, scope.event, builder._get_chunk_by_id) if sub_base else None
        if sub_resolved is not None:
            substantive_ids = (str(sub_resolved["chunk_id"]),)
            if household_papers:
                sub_lead = ("**1. Chủ nhà không được giữ giấy tờ tùy thân của người giúp việc gia đình.** "
                            "Khoản 3 Điều 165 Bộ luật Lao động cấm hành vi này.\n\n")
            elif documents:
                sub_lead = (
                    "**1. Đối chiếu quy định cấm của Bộ luật Lao động:** Hành vi giữ bản chính giấy tờ tùy thân, "
                    "văn bằng, chứng chỉ của người lao động **có vi phạm điều cấm tại khoản 1 Điều 17 Bộ luật Lao động**.\n\n"
                )
            else:
                sub_lead = (
                    "**1. Đối chiếu quy định cấm của Bộ luật Lao động:** Hành vi yêu cầu người lao động thực hiện "
                    "biện pháp bảo đảm bằng tiền hoặc tài sản khác cho việc thực hiện hợp đồng lao động "
                    "**có vi phạm điều cấm tại khoản 2 Điều 17 Bộ luật Lao động**.\n\n"
                )
            if re.search(r"xác nhận thời gian đóng|chốt sổ|trả sổ|chấm dứt hợp đồng", q):
                d48_3 = builder._get_chunk_by_id("VBHN_18_2026#d48-k3-a")
                r48_3 = resolve_source_version(d48_3, scope.event, builder._get_chunk_by_id) if d48_3 else None
                if r48_3:
                    substantive_ids = (*substantive_ids, str(r48_3["chunk_id"]))
                    sub_lead += (
                        "Đồng thời, theo **điểm a khoản 3 Điều 48 Bộ luật Lao động**, khi hợp đồng chấm dứt, "
                        "người sử dụng lao động có trách nhiệm hoàn thành thủ tục xác nhận thời gian đóng bảo hiểm xã hội, "
                        "bảo hiểm thất nghiệp và trả lại cùng với bản chính giấy tờ khác nếu đã giữ của người lao động.\n\n"
                    )
            guide = sub_lead + "**2. Mức xử phạt vi phạm hành chính:**\n\n" + guide
    if household_papers:
        guide += (f"\n\nTheo điểm c khoản 5 Điều {article}, người sử dụng lao động phải trả lại giấy tờ tùy thân "
                  "đã giữ cho người giúp việc gia đình.")
    elif documents:
        guide += (f"\n\nTheo điểm d khoản 3 Điều {article}, người sử dụng lao động phải trả lại bản chính giấy tờ tùy thân, "
                  "văn bằng, chứng chỉ đã giữ. Đây là biện pháp khắc phục riêng với tiền phạt.")
    else:
        guide += (f"\n\nTheo điểm đ khoản 3 Điều {article}, người sử dụng lao động phải trả lại tiền/tài sản đã giữ và "
                  "tiền lãi của số tiền đã giữ, theo lãi suất tiền gửi không kỳ hạn cao nhất của các ngân hàng thương mại "
                  "nhà nước công bố tại thời điểm xử phạt. Chưa tính số tiền lãi trong khung phạt trên. "
                  "Khoản lãi phụ thuộc vào số tiền thực tế đã giữ, thời gian giữ và lãi suất áp dụng. "
                  "Người lao động nhận lại tiền cọc và tiền lãi.")
        paid = re.search(r"(?:nộp|đặt) cọc\s+(\d+(?:[,.]\d+)?\s*(?:triệu|nghìn)(?: đồng)?)(?: tiền mặt)?", q)
        if paid and not re.search(r"\b(?:khoảng|chưa nộp|chưa đặt|chưa giao|không nộp|không giao)\b", q):
            guide += f" Nếu công ty đã giữ đủ {paid[1]}, người lao động được nhận lại toàn bộ khoản này cùng tiền lãi."
    topic = LookupTopic("contract_penalty", "", ((scope.doc, article, (fine_clause,)),), guide,
                        applicability_query=f"ngày {scope.event.end.isoformat()}",
                        exact_chunk_ids=(*substantive_ids, fine_id, remedy_id, *actor_ids))
    return PenaltyAssessment(
        topic,
        minimum=lo,
        maximum=hi,
        unit="đồng",
        formula=f"[{base[0]}; {base[1]}] × {multiplier} = [{lo}; {hi}] đồng",
        statutory_basis=f"điểm {point} khoản {fine_clause} và điểm {remedy} khoản {remedy_clause} Điều {article}, khoản 1 Điều {scope.actor_article} Nghị định {scope.name}",
        inputs={
            "actor": scope.actor,
            "act": "keep_original_documents" if documents else "require_deposit",
            "event_date": scope.event.end.isoformat(),
            "ongoing": scope.ongoing,
            "multiplier": multiplier,
            "base_range": list(base),
        },
        remedial_measures=(remedy_id,),
        organization_base=organization_base,
    )


def explicit_penalty(query: str, builder: ContextBuilder, *, today: date | None = None
                     ) -> PenaltyAssessment | None:
    """Read a simple fixed range, conditional on the user's exact legal reference.

    This does not infer the offence from a story or add several offences. A
    percentage, per-person cap, absent point or unknown version needs review.
    """
    q = query.lower()
    if "phạt" not in q:
        return None
    documents = set(re.findall(r"(?:nghị định\s*(?:số\s*)?)(12/2022|283/2026)(?:/nđ-cp)?", q))
    articles = set(re.findall(r"\bđiều\s+(\d+)\b", q))
    clauses = set(re.findall(r"\bkhoản\s+(\d+)\b", q))
    points = set(re.findall(r"\bđiểm\s+([a-zđ](?:\d+)?)\b", q))
    if not documents or not articles:
        return None
    multiple_refs = re.search(r"(?:điều|khoản|điểm)\s+\w+\s*(?:,|và\b|hoặc\b)", q)
    if len(documents) != 1 or len(articles) != 1 or len(clauses) != 1 or len(points) > 1 or multiple_refs:
        return PenaltyAssessment(clarification="Cần một nghị định, điều, khoản và điểm cụ thể (nếu có nhiều khung) để tra tiền phạt; không gộp các căn cứ khác nhau thành một mức.")
    scope = penalty_scope(query, today)
    if isinstance(scope, PenaltyAssessment):
        return scope
    expected_doc = "ND_12_2022" if "12/2022" in documents else "ND_283_2026"
    if expected_doc != scope.doc:
        return PenaltyAssessment(clarification="Nghị định được nêu không cùng giai đoạn áp dụng với thời điểm hành vi đã khai. Cần đối chiếu điều khoản tương ứng của văn bản áp dụng; không lấy số điều của văn bản mới thay trực tiếp cho văn bản cũ.")
    article, clause = int(next(iter(articles))), int(next(iter(clauses)))
    # Only the offence chapters governed by the decree's subject rule.
    if not (7 <= article <= 46 if scope.old else 8 <= article <= 53):
        return PenaltyAssessment(clarification="Điều được nêu không thuộc phạm vi các điều quy định hành vi xử phạt mà bộ tính này đã kiểm chứng.")
    parent = f"{scope.doc}#d{article}-k{clause}"
    point = next(iter(points), "")
    cid = parent + (f"-{point}" if point else "")
    rows = checked_rows(builder, scope, tuple(dict.fromkeys((parent, cid))))
    if not rows:
        return PenaltyAssessment(clarification="Không có đủ điều, khoản, điểm còn hiệu lực đúng định danh đã nêu; chưa thể tính tiền phạt.")
    contents = " ".join(row["content"] for row in rows)
    base = fixed_money_range(rows[-1]["content"]) or fixed_money_range(rows[0]["content"])
    if base is None or "phạt tiền" not in contents.lower() or re.search(
        r"%|phần trăm|đối với mỗi|cho mỗi|trên mỗi|mỗi (?:người|lao động|lần|hành vi)|tối đa|không (?:quá|vượt quá)", contents, re.I
    ):
        return PenaltyAssessment(clarification="Điều khoản chưa xác định một khung tiền cố định duy nhất. Cần chọn đúng điểm/điều kiện, số người hoặc cơ sở tính tỷ lệ và mức trần; hệ thống không tự lấy một con số để suy ra tổng phạt.")
    basis = actor_basis(builder, scope, article, clause)
    if isinstance(basis, PenaltyAssessment):
        return basis
    multiplier, actor_ids, organization_base = basis
    lo, hi = (value * multiplier for value in base)
    reference = (f"điểm {point} " if point else "") + f"khoản {clause} Điều {article}"
    guide = range_guide(scope, base, multiplier, f"Tra khung tại {reference}", organization_base)
    guide += ("\n\nKết quả này là phép tính theo căn cứ bạn chỉ định, với điều kiện đúng hành vi và loại chủ thể "
              "trong nguyên văn dưới đây. Việc nêu số điều chưa đủ để kết luận một tình huống thực tế vi phạm. "
              "Chưa bao gồm hình thức xử phạt bổ sung và các biện pháp khắc phục hậu quả.")
    topic = LookupTopic("explicit_penalty", "", ((scope.doc, article, (clause,)),), guide,
                        applicability_query=f"ngày {scope.event.end.isoformat()}", exact_chunk_ids=(cid, *actor_ids))
    return PenaltyAssessment(
        topic,
        minimum=lo,
        maximum=hi,
        unit="đồng",
        formula=f"[{base[0]}; {base[1]}] × {multiplier} = [{lo}; {hi}] đồng",
        statutory_basis=f"{reference}, khoản 1 Điều {scope.actor_article} Nghị định {scope.name}",
        inputs={
            "actor": scope.actor,
            "doc": scope.doc,
            "article": article,
            "clause": clause,
            "point": point or None,
            "event_date": scope.event.end.isoformat(),
            "ongoing": scope.ongoing,
            "multiplier": multiplier,
            "base_range": list(base),
        },
        organization_base=organization_base,
    )


_OTHER_SANCTION_ACT_RE = re.compile(
    r"không\s+giao\s+kết\s+hợp\s+đồng\s+lao\s+động\s+bằng\s+văn\s+bản|"
    r"ép\s+(?:buộc\s+)?làm\s+thêm\s+giờ|làm\s+thêm\s+quá\s+số\s+giờ|"
    r"sa\s+thải\s+trái\s+(?:pháp\s+)?luật|trốn\s+đóng\s+(?:bảo\s+hiểm\s+xã\s+hội|bhxh)",
    re.I,
)


def penalty_decree_transition(query: str, today: date | None = None) -> LookupTopic | None:
    q = fold_vietnamese(query)
    if (not re.search(r"(?:nghi dinh|nd)(?: so)? (?:12 2022|283 2026)\b", q)
            or not re.search(r"chuyen tiep|hieu luc|con (?:ap dung|la can cu)|thay the|hien hanh", q)
            or re.search(r"muc phat|khung phat|phat bao nhieu|tham quyen|cuc truong|"
                         r"nguoi nuoc ngoai|to chuc nuoc ngoai|truong hop cua|cua toi|cong ty (?:toi|em)", q)):
        return None
    if (_has_separate_requests(query) or any(_contract_acts(query)) or wage_penalty_request(query)
            or _OTHER_SANCTION_ACT_RE.search(query)):
        return None
    event = query_event_time(query, today)
    if event.error or event.end < BOUNDARY:
        return None
    day = BOUNDARY.strftime("%d/%m/%Y")
    guide = (f"**Từ ngày {day}, Nghị định 283/2026/NĐ-CP có hiệu lực và Nghị định 12/2022/NĐ-CP hết hiệu lực** "
             "(khoản 1 và khoản 4 Điều 66 Nghị định 283). Với vụ việc kéo dài qua mốc này, Điều 67 quy định ba trường hợp.\n\n"
             f"1. **Hành vi xảy ra và đã kết thúc trước {day}.** Nếu sau đó mới phát hiện hoặc vẫn đang xem xét, "
             "giải quyết, cơ quan xử lý áp dụng quy định có hiệu lực tại thời điểm thực hiện hành vi.\n\n"
             f"2. **Hành vi bắt đầu trước {day} và vẫn đang diễn ra khi nghị định mới có hiệu lực.** "
             "Cơ quan xử lý áp dụng Nghị định 283/2026/NĐ-CP.\n\n"
             f"3. **Quyết định xử phạt đã ban hành hoặc đã thi hành xong trước {day}, nhưng cá nhân, tổ chức bị xử phạt còn "
             "khiếu nại.** Cơ quan giải quyết khiếu nại áp dụng các quy định có hiệu lực tại thời điểm ban hành quyết định xử phạt.")
    ids = tuple(f"ND_283_2026#{clause}" for clause in ("d66-k1", "d66-k4", "d67-k1", "d67-k2", "d67-k3"))
    return LookupTopic("sanction_decree_transition", "", (), guide, applicability_query=query, exact_chunk_ids=ids)


def representation_penalty(query: str, builder: ContextBuilder, *, today: date | None = None) -> PenaltyAssessment | None:
    q = fold_vietnamese(query)
    if (not re.search(r"to chuc dai dien (?:nguoi lao dong|nld)|cong doan", q)
            or not re.search(r"thao tung|tai tro (?:de )?chi phoi|can thiep (?:vao )?(?:viec |qua trinh )?(?:bau cu|thanh lap)", q)
            or not re.search(r"bi (?:xu ly|phat)|xu phat|che tai|muc phat", q)
            or re.search(r"khong (?:nham |he |co )?(?:chi phoi|thao tung|can thiep)|hinh su|boi thuong|thoi hieu", q)):
        return None
    event = query_event_time(query, today)
    if event.explicit and (event.error or event.start < BOUNDARY):
        scope = penalty_scope(query, today)
        if isinstance(scope, PenaltyAssessment):
            return scope
        event = scope.event
    scope = PenaltyScope(event, False, "tổ chức", query.lower())
    article = 37 if scope.old else 41
    base_id = f"{scope.doc}#d{article}-k2"
    conduct = () if scope.old else (base_id + "-a",)
    ids = ("VBHN_18_2026#d175-k2", base_id, *conduct, "VBHN_18_2026#d179-k2-c")
    rows = checked_rows(builder, scope, ids)
    bounds = fixed_money_range(rows[1]["content"]) if rows else None
    basis = actor_basis(builder, scope, article, 2)
    if not bounds or isinstance(basis, PenaltyAssessment):
        return None
    multiplier, actor_ids, organization_base = basis
    if organization_base:
        return None
    low, high = bounds
    guide = ("1. **Hành vi bị cấm.** Khoản 2 Điều 175 Bộ luật Lao động cấm người sử dụng lao động can thiệp, "
             "thao túng việc thành lập, bầu cử và hoạt động của tổ chức đại diện người lao động. Lệnh cấm bao gồm "
             "hỗ trợ tài chính nhằm làm suy yếu chức năng đại diện hoặc phân biệt đối xử giữa các tổ chức.\n\n"
             f"2. **Khung tiền phạt.** Theo khoản 2 Điều {article} và khoản 1 Điều {scope.actor_article} Nghị định "
             f"{scope.name}, người sử dụng lao động là cá nhân bị phạt **{money(low)}–{money(high)} đồng**. "
             f"Nếu người sử dụng lao động là tổ chức, khung phạt là **{money(low * multiplier)}–{money(high * multiplier)} đồng**.\n\n"
             "3. Hành vi can thiệp, thao túng cũng có thể làm phát sinh tranh chấp lao động tập thể về quyền "
             "theo điểm c khoản 2 Điều 179 Bộ luật Lao động.")
    return PenaltyAssessment(topic=LookupTopic("representation_penalty", "", (), guide,
                             applicability_query=query, exact_chunk_ids=(*ids, *actor_ids)))


def assess_penalty(query: str, builder: ContextBuilder, *, today: date | None = None
                   ) -> PenaltyAssessment | None:
    documents, deposit = _contract_acts(query)
    has_wage = wage_penalty_request(query)
    has_other_act = bool(_OTHER_SANCTION_ACT_RE.search(query))
    if has_wage and (documents or deposit):
        return PenaltyAssessment(clarification="Có nhiều hành vi khác nhau về lương và giao kết hợp đồng. Cần tách hành vi, số người bị ảnh hưởng, chủ thể và thời điểm để tính từng khung; chưa thể kết luận tổng tiền phạt.")
    if (has_wage or documents or deposit) and has_other_act:
        return PenaltyAssessment(clarification="Câu hỏi kết hợp nhiều hành vi vi phạm hành chính khác nhau. Theo nguyên tắc xử phạt, cần tách từng hành vi, chủ thể, thời điểm và số người bị ảnh hưởng để xác định từng khung phạt riêng; không tự gộp thành một mức phạt duy nhất.")
    for handler in (wage_penalty, contract_penalty, explicit_penalty, representation_penalty):
        result = handler(query, builder, today=today)
        if result is not None:
            return result
    return None
