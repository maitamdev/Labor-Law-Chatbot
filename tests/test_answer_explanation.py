"""Keep complete legal explanations and their supporting provisions available."""

import json
from types import SimpleNamespace
from typing import Any, cast

import pytest

from app.chat_service import ChatService
from rag.answer_quality import (
    complete_rate_basis,
    needs_overview_expansion,
    overview_evidence_is_complete,
    scoped_statutory_alternative,
)
from rag.chain import VietLaborRAGChain
from rag.context_builder import ContextBuilder
from rag.output_validator import ValidatedResponse
from rag.statutory_constraints import StatutoryConstraintEngine


@pytest.mark.local_data
def test_rate_without_its_averaging_period_can_only_be_completed_from_its_cited_provision():
    corpus = ContextBuilder()
    row = corpus._get_chunk_by_id("VBHN_58_2025#d59-k1")
    block = SimpleNamespace(content=row["content"], evidence_id="E1", article_number=59, clause_number=1)
    question = "Trợ cấp thai sản hằng tháng bằng bao nhiêu phần trăm lương bình quân?"
    answer = "Trợ cấp tháng bằng 100% mức bình quân tiền lương đóng BHXH."
    repaired = complete_rate_basis(question, answer, block)
    assert repaired and "06 tháng gần nhất" in repaired and "các tháng đã đóng" in repaired
    assert complete_rate_basis(question, answer + " Kỳ bình quân là 6 tháng gần nhất.", block) is None
    assert complete_rate_basis(question, answer.replace("100%", "75%"), block) is None
    assert complete_rate_basis("Tôi có được nghỉ thai sản không?", answer, block) is None


@pytest.mark.local_data
def test_point_citation_preserves_its_numbered_exceptions_and_their_governing_text():
    builder = ContextBuilder()
    heading_id = "ND_145_2020#d89-k1-d"
    first = builder._get_chunk_by_id(heading_id + "1")
    second = builder._get_chunk_by_id(heading_id + "2")
    heading = builder._get_chunk_by_id(heading_id)
    assembled = builder._create_compact_evidence_block(heading, 1)
    assert heading["content"] in assembled.content
    assert first["content"] in assembled.content and second["content"] in assembled.content
    specific = builder._create_compact_evidence_block(second, 1)
    assert heading["content"] in specific.content and second["content"] in specific.content
    assert first["content"] not in specific.content


def test_conditional_outcome_is_not_rendered_as_an_unconditional_right():
    text = ("Người lao động được trở lại công việc cũ; trường hợp công việc cũ không còn thì doanh nghiệp "
            "phải bố trí công việc khác với mức lương không thấp hơn trước.")
    block = SimpleNamespace(content=text, evidence_id="E3")
    draft = "Bạn được trở lại công việc cũ với mức lương không thấp hơn trước."
    complete = scoped_statutory_alternative("Quyền lợi khi trở lại làm việc?", draft, block)
    assert complete and "2. Trường hợp công việc cũ không còn" in complete
    assert complete.count("[E3]") == 2
    assert scoped_statutory_alternative("Nếu công việc cũ không còn thì sao?", draft, block) is None
    assert scoped_statutory_alternative("Tôi có được trở lại làm việc?", "Bạn được trở lại làm việc.", block) is None


@pytest.mark.local_data
def test_dismissal_context_contains_cases_procedure_and_protected_periods():
    question = 'Quy định về sa thải người lao động?'
    plan = StatutoryConstraintEngine().plan(question)
    builder = ContextBuilder(max_context_chars=5500, max_chunks=8)
    context = builder.build_context([], query=question, expand_siblings=False,
                                    priority_chunk_ids=plan.priority_chunk_ids)
    blocks = {block.chunk_id: block.content for block in context.evidence_blocks}
    for clause in range(1, 5):
        assert f'VBHN_18_2026#d125-k{clause}' in blocks
    procedure = blocks['VBHN_18_2026#d122-k1']
    assert 'chứng minh' in procedure
    assert 'bào chữa' in procedure
    assert 'biên bản' in procedure
    protections = blocks['VBHN_18_2026#d122-k4']
    for phrase in ['ốm đau', 'tạm giữ', 'điều tra', 'mang thai', 'dưới 12 tháng']:
        assert phrase in protections
    assert len(context.prompt_context) <= 5500


@pytest.mark.local_data
def test_a_point_does_not_inherit_other_points_from_its_clause():
    builder = ContextBuilder()
    point = builder._get_chunk_by_id('VBHN_18_2026#d122-k4-b')
    assert point is not None
    context = builder.build_context([point], expand_siblings=False, enforce_statutory_bridge=False)
    content = context.evidence_blocks[0].content
    assert 'Không được xử lý kỷ luật' in content
    assert 'tạm giữ' in content
    assert 'mang thai' not in content


def test_overview_expansion_respects_brief_requests_and_limited_evidence():
    summary = 'Sa thải chỉ được áp dụng theo Điều 125 và đúng thủ tục.'
    assert needs_overview_expansion('Quy định về sa thải?', summary, 8)
    assert not needs_overview_expansion('Tóm tắt ngắn gọn quy định về sa thải?', summary, 8)
    assert needs_overview_expansion('Thử việc tối đa bao nhiêu ngày?', summary, 8)
    assert needs_overview_expansion('Quy định về sa thải?', summary, 1)
    assert not needs_overview_expansion('Quy định về sa thải?', summary, 0)
    assert not needs_overview_expansion('Thử việc tối đa bao nhiêu ngày?',
                                         'Với công việc cần trình độ cao đẳng, bạn được thử việc tối đa 60 ngày theo Điều 25.', 2)


@pytest.mark.local_data
def test_citing_a_single_point_does_not_cover_its_whole_clause():
    builder = ContextBuilder()
    plan = StatutoryConstraintEngine().plan('Quy định về sa thải người lao động?')
    context = builder.build_context([], expand_siblings=False, enforce_statutory_bridge=False,
                                    priority_chunk_ids=plan.priority_chunk_ids)
    blocks = [block for block in context.evidence_blocks if block.article_number == 122 and block.clause_number == 1]
    point = next(block for block in blocks if block.point)
    clause = next(block for block in blocks if not block.point)
    assert not overview_evidence_is_complete(blocks, [point.evidence_id])
    assert overview_evidence_is_complete(blocks, [clause.evidence_id])


@pytest.mark.local_data
@pytest.mark.parametrize('retry_kind', ['all_sources', 'sparse'])
def test_thin_overview_retries_only_for_missing_statutory_safeguards(retry_kind):
    question = 'Quy định về sa thải người lao động?'
    builder = ContextBuilder(max_context_chars=5500, max_chunks=8)
    plan = StatutoryConstraintEngine().plan(question)
    context = builder.build_context([], query=question, expand_siblings=False,
                                    priority_chunk_ids=plan.priority_chunk_ids)
    summary = 'Sa thải chỉ được áp dụng theo Điều 125 và đúng thủ tục tại Điều 122.'
    if retry_kind == 'sparse':
        summary = 'Sa thải chỉ được áp dụng trong các trường hợp luật định và phải tuân thủ thủ tục xử lý kỷ luật.'
    evidence_ids = [block.evidence_id for block in context.evidence_blocks]
    calls = []

    def invoke(messages):
        calls.append(messages)
        answer = summary
        ids = evidence_ids
        if retry_kind == 'sparse':
            ids = evidence_ids[:1]
        return SimpleNamespace(content=json.dumps({
            'answer': answer, 'needs_clarification': False, 'out_of_scope': False,
            'findings': [{'issue_id': 'issue_1', 'issue': question,
                          'conclusion': answer, 'evidence_ids': ids}],
        }, ensure_ascii=False))

    manager = SimpleNamespace(get_llm=lambda: SimpleNamespace(invoke=invoke))
    retriever = SimpleNamespace(bm25_retriever=SimpleNamespace(corpus_path=builder.corpus_path))
    chain = VietLaborRAGChain(hybrid_retriever=cast(Any, retriever), llm_manager=cast(Any, manager))
    issues = chain.decomposer.decompose(question)
    case = chain.case_analyzer.analyze(question, issues)
    premise = chain.premise_gate.evaluate(chain.issue_parser.parse(question))
    result = chain._generate_and_validate(
        question, question, chain.router.route(question), premise, [], [], {}, issues, case, {},
    )
    answer = chain._answer_body(result['validated_resp'].final_answer)
    # A short but grounded explanation costs no second generation. Missing
    # safeguards still receive the existing bounded substantive correction.
    assert len(calls) == (2 if retry_kind == 'sparse' else 1)
    assert 'Nguyên tắc, trình tự, thủ tục xử lý kỷ luật lao động' in answer
    assert 'Áp dụng hình thức xử lý kỷ luật sa thải' in answer
    assert all(term in answer for term in ('05 ngày', '30 ngày', '20 ngày', '365 ngày', 'biên bản', 'mang thai'))
    assert '\n\nTheo Khoản' not in answer
    assert result['validated_resp'].is_fully_grounded
    assert not result['validated_resp'].phantom_citations


@pytest.mark.parametrize('with_footer', [False, True])
def test_ui_preserves_analysis_after_citation_heading_and_full_source(with_footer):
    explanation = (
        'Cần đối chiếu điều kiện áp dụng.\n\nCĂN CỨ PHÁP LÝ:\n'
        'Điều 125 quy định các trường hợp sa thải.\n\n'
        'PHÂN TÍCH:\nCần kiểm tra hành vi, chứng cứ và thủ tục trong trường hợp cụ thể.'
    )
    footer = 'CĂN CỨ PHÁP LÝ:\n[1] Bộ luật Lao động, Điều 125.' if with_footer else ''
    notice = 'Lưu ý: giữ lại thông báo sau phần căn cứ.'
    full_source = 'Nội dung khoản được dùng để trả lời. ' * 20 + 'Điểm cuối cần kiểm tra.'
    cid = 'TEST#d125-k1'
    response = ValidatedResponse(raw_answer=explanation,
                                 final_answer=explanation + '\n\n' + footer + '\n\n' + notice,
                                 formatted_citations=footer, cited_chunk_ids=[cid], rejected_chunk_ids=[])
    result = SimpleNamespace(
        is_smalltalk=False, validated_response=response,
        formatted_context=SimpleNamespace(chunk_metadata_registry={
            cid: {'document_title': 'Bộ luật Lao động', 'article_number': 125,
                  'clause_number': 1, 'content': full_source},
        }),
        retrieved_chunks=[{'chunk_id': cid, 'content': 'Câu dẫn chưa đầy đủ:'}],
        route_decision=SimpleNamespace(strategy='hybrid'), total_latency_ms=1,
        locked_chunk_ids=[cid], retrieval_method='test', graph_expanded_chunk_ids=[],
    )
    chain = SimpleNamespace(memory=SimpleNamespace(history=[]), run=lambda *args, **kwargs: result)
    payload = ChatService(chain=cast(Any, chain)).ask('Quy định về sa thải?', update_memory=False)
    assert 'Cần kiểm tra hành vi, chứng cứ và thủ tục' in payload['answer']
    assert notice in payload['answer']
    if footer:
        assert footer not in payload['answer']
    assert payload['citations'][0]['excerpt'] == full_source


@pytest.mark.local_data
def test_thin_maternity_model_cannot_swap_parents_conditions():
    from rag.statutory_lookup import TOPICS, complete_topic_context
    question = 'Tôi là lao động nữ đóng BHXH 7 tháng trong 12 tháng trước sinh. Chồng đang đóng BHXH. Điều kiện hưởng thai sản có giống nhau không?'
    builder = ContextBuilder()
    topic = next(t for t in TOPICS if t.key == 'maternity_eligibility')
    context = complete_topic_context(builder, topic)
    bad = 'Lao động nam chỉ được nghỉ thai sản nếu vợ đáp ứng đủ sáu tháng đóng BHXH.'
    ids = [b.evidence_id for b in context.evidence_blocks]
    output = json.dumps({'answer': bad, 'findings': [{'issue_id': 'issue_1', 'issue': question, 'conclusion': bad, 'evidence_ids': ids}], 'needs_clarification': False}, ensure_ascii=False)
    manager = SimpleNamespace(get_llm=lambda: SimpleNamespace(invoke=lambda _: SimpleNamespace(content=output)))
    retriever = SimpleNamespace(bm25_retriever=SimpleNamespace(corpus_path=builder.corpus_path))
    chain = VietLaborRAGChain(hybrid_retriever=cast(Any, retriever), llm_manager=cast(Any, manager))
    issues = chain.decomposer.decompose(question)
    result = chain._generate_and_validate(question, question, chain.router.route(question), chain.premise_gate.evaluate(chain.issue_parser.parse(question)),
        [builder._get_chunk_by_id(b.chunk_id) for b in context.evidence_blocks], list(context.available_chunk_ids), {}, issues, chain.case_analyzer.analyze(question, issues), {})
    response = result['validated_resp']
    assert bad not in response.final_answer
    assert 'Không lấy điều kiện đóng BHXH của người mẹ' in response.final_answer
    assert 'Trợ cấp một lần' in response.final_answer
    assert response.is_fully_grounded
    assert response.verbatim_legal_text
    assert response.verbatim_legal_text not in response.final_answer
    assert '\n\nTheo Khoản' not in response.final_answer


@pytest.mark.local_data
def test_thin_personal_wage_answer_uses_complete_pay_rules():
    from rag.statutory_lookup import TOPICS, complete_topic_context
    question = 'Công ty chậm trả lương 20 ngày thì phải trả thêm tiền lãi không?'
    builder = ContextBuilder()
    context = complete_topic_context(builder, next(t for t in TOPICS if t.key == 'wage_delay_interest'))
    bad = 'Chỉ phải trả lãi nếu không chứng minh được bất khả kháng.'
    output = json.dumps({'answer': bad, 'findings': [{'issue_id': 'issue_1', 'issue': question, 'conclusion': bad, 'evidence_ids': ['E1', 'E2']}], 'needs_clarification': False}, ensure_ascii=False)
    manager = SimpleNamespace(get_llm=lambda: SimpleNamespace(invoke=lambda _: SimpleNamespace(content=output)))
    retriever = SimpleNamespace(bm25_retriever=SimpleNamespace(corpus_path=builder.corpus_path))
    chain = VietLaborRAGChain(hybrid_retriever=cast(Any, retriever), llm_manager=cast(Any, manager))
    issues = chain.decomposer.decompose(question)
    result = chain._generate_and_validate(question, question, chain.router.route(question), chain.premise_gate.evaluate(chain.issue_parser.parse(question)),
        [builder._get_chunk_by_id(b.chunk_id) for b in context.evidence_blocks], list(context.available_chunk_ids), {}, issues, chain.case_analyzer.analyze(question, issues), {})
    response = result['validated_resp']
    assert bad not in response.final_answer
    assert 'từ 15 ngày trở lên' in response.final_answer
    assert '1 tháng' in response.final_answer
    assert 'đơn phương' not in response.final_answer.lower()
    assert 'Lưu ý đối chiếu bắt buộc' not in response.final_answer
    assert response.is_fully_grounded
