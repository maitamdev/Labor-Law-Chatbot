"""Cross-topic regression coverage for full answers, provenance and fast lookup."""
import json
from pathlib import Path

import pytest

from app.chat_service import ChatService
from rag.chain import ConversationMemory, VietLaborRAGChain
from rag.context_builder import ContextBuilder
from rag.followup_rewriter import looks_like_followup
from rag.legal_issue_parser import LegalIssueParser
from rag.query_router import QueryRouter
from rag.statutory_constraints import StatutoryConstraintEngine
from rag.statutory_lookup import (
    TOPICS,
    complete_topic_context,
    full_cited_provisions,
    independent_overviews,
    lookup_topic,
    primary_coverage_ids,
)

QUESTIONS = [
    ('personal_leave', 'Quy định về số ngày nghỉ việc riêng hưởng nguyên lương khi kết hôn hoặc tang lễ?'),
    ('severance', 'Điều kiện và cách tính tiền trợ cấp thôi việc khi chấm dứt hợp đồng lao động?'),
    ('maternity_eligibility', 'Điều kiện hưởng chế độ thai sản đối với lao động nữ và lao động nam khi sinh con?'),
    ('annual_leave', 'Quy định về nghỉ phép năm?'),
    ('probation', 'Quy định chung về thử việc?'),
    ('dismissal', 'Quy định về sa thải người lao động?'),
    ('overtime_pay', 'Làm thêm ngày lễ được tính lương thế nào?'),
    ('overtime_hours', 'Làm thêm giờ tối đa bao nhiêu?'),
    ('working_hours', 'Thời giờ làm việc bình thường được quy định thế nào?'),
    ('holidays', 'Những ngày nghỉ lễ tết được hưởng nguyên lương?'),
    ('weekly_rest', 'Quy định về nghỉ hằng tuần?'),
    ('notice', 'Thời hạn báo trước khi nghỉ việc?'),
    ('contract_types', 'Quy định về các loại hợp đồng lao động?'),
    ('contract_contents', 'Nội dung hợp đồng lao động gồm những gì?'),
    ('contract_form', 'Hình thức hợp đồng lao động được quy định thế nào?'),
    ('salary_payment', 'Kỳ hạn trả lương được quy định thế nào?'),
    ('bonus', 'Quy định về tiền thưởng?'),
    ('wage_delay_interest', 'Công ty chậm trả lương bao lâu thì phải trả thêm tiền lãi cho nhân viên?'),
]


@pytest.fixture
def chain():
    chain = VietLaborRAGChain.__new__(VietLaborRAGChain)
    chain.router = QueryRouter()
    chain.context_builder = ContextBuilder()
    chain.memory = ConversationMemory()
    # Fail if a complete lookup starts either retrieval or model generation.
    chain._resolve_followup = lambda *a, **kw: pytest.fail('Unexpected expensive pipeline')
    return chain


@pytest.mark.local_data
@pytest.mark.parametrize('topic_key,question', QUESTIONS)
def test_all_supported_topics_keep_complete_sources_without_model_calls(chain, topic_key, question):
    chain.memory.add_turn('Thời hạn báo trước khi nghỉ việc?', 'Bạn làm hợp đồng loại nào?')
    result = chain.run(question, update_memory=False)
    assert result.validated_response.evidence_coverage['topic'] == topic_key
    assert result.resolved_query == question.rstrip('?')
    assert not result.validated_response.needs_clarification
    assert result.llm_latency_ms == 0
    assert result.validated_response.is_fully_grounded
    assert result.answer.strip() and not result.answer.startswith('###')
    assert not any(line.startswith('>') for line in result.answer.splitlines())
    for block in result.formatted_context.evidence_blocks:
        assert all(line in result.validated_response.verbatim_legal_text for line in block.content.splitlines())
        assert block.chunk_id in result.cited_chunk_ids
    assert not any(block.content.rstrip().endswith(':') for block in result.formatted_context.evidence_blocks)


@pytest.mark.parametrize('question', [
    'Quy định sa thải người đang nghỉ việc riêng?',
    'Tôi bị công ty sa thải khi đang mang thai có đúng không?',
    'Thử việc có phải đóng bảo hiểm xã hội không?',
    'Hồ sơ hưởng chế độ thai sản gồm những gì?',
    'Điều kiện hưởng thai sản và mức hưởng bao nhiêu tiền?',
    'Trợ cấp thôi việc khác trợ cấp mất việc làm thế nào?',
    'Thời hạn công ty phải báo trước khi chấm dứt hợp đồng?',
    'Quy định tiền lương làm thêm giờ và nghỉ phép năm?',
    'Tôi đóng bảo hiểm 3 tháng thì có được hưởng thai sản không?',
    'Còn trường hợp đó thì trợ cấp thôi việc như thế nào?',
    'Tiền lương thử việc bị tính thuế thế nào?',
    'Điều kiện thai sản theo luật năm 2014?',
    'Hợp đồng lao động có những loại nào & nội quy lao động đăng ký ở đâu?',
    'Đăng ký nội quy lao động ở đâu và thử việc tối đa mấy ngày?',
])
def test_fact_cases_mixed_subjects_and_other_regimes_keep_reasoning_pipeline(question):
    assert lookup_topic(question) is None


@pytest.mark.local_data
@pytest.mark.parametrize('question,first', [
    ('Hợp đồng lao động có những loại nào & thời hạn thử việc tối đa?', 'Có hai loại'),
    ('Thời gian thử việc tối đa là bao lâu và có mấy loại hợp đồng lao động?', 'Thời gian thử việc'),
    ('Cho em hỏi HĐLĐ gồm những loại nào? Thử việc tối đa bao nhiêu ngày?', 'Có hai loại'),
    ('Hop dong lao dong co may loai, thoi gian thu viec la bao lau?', 'Có hai loại'),
])
def test_contract_types_and_probation_have_two_short_answers_and_precise_citations(chain, question, first):
    reply = ChatService(chain=chain).ask(question, bypass_cache=True)
    answer = reply['answer']
    titles = ['Các loại hợp đồng lao động', 'Thời gian thử việc tối đa']
    if first == 'Thời gian thử việc':
        titles.reverse()
    assert answer.startswith(f'### 1. {titles[0]}\n\n**' + first)
    assert f'\n\n### 2. {titles[1]}\n\n' in answer
    assert all(x in answer for x in ('hợp đồng không xác định thời hạn', 'hợp đồng xác định thời hạn', '36 tháng',
                                     '180 ngày', '60 ngày', '30 ngày', '6 ngày làm việc',
                                     'một lần', 'dưới 1 tháng'))
    assert 'Nguyên văn' not in answer and 'Tiền lương thử việc' not in answer
    citations = {c['chunk_id'].split('#')[1]: c['excerpt'] for c in reply['citations']}
    assert set(citations) == {'d20-k1', 'd25', 'd24-k3'}
    assert '36 tháng' in citations['d20-k1'] and '06 ngày làm việc' in citations['d25']
    assert 'dưới 01 tháng' in citations['d24-k3']


@pytest.mark.local_data
def test_annual_leave_explains_entitlement_in_sentences(chain):
    payload = ChatService(chain=chain).ask('Nghỉ phép năm được bao nhiêu ngày?', bypass_cache=True)
    answer = payload['answer']
    for days in (12, 14, 16):
        assert f'bạn được nghỉ **{days} ngày làm việc' in answer
    assert 'nguyên lương' in answer and '5 năm' in answer
    assert 'nếu bạn mới vào công ty' in answer and '12 × 6 / 12 = 6' in answer
    assert {'113', '114', '66'} == {c['article'] for c in payload['citations']}


_LEAVE_AND_INSURANCE = 'Quy định về số ngày nghỉ phép năm và chế độ bảo hiểm xã hội?'


def test_official_start_date_is_not_the_contract_form_topic():
    assert lookup_topic('Doanh nghiệp cho một người vào làm chính thức rồi cuối tuần mới ký hợp đồng lao động được không?') is None
    assert lookup_topic('Hình thức hợp đồng lao động được quy định thế nào?').key == 'contract_form'


@pytest.mark.local_data
def test_paper_copy_count_has_only_the_written_form_provision(chain):
    result = ChatService(chain=chain).ask('HĐLĐ bằng văn bản thông thường lập mấy bản và mỗi bên giữ thế nào?', bypass_cache=True)
    assert [c['chunk_id'] for c in result['citations']] == ['VBHN_18_2026#d14-k1']
    assert '02 bản' in result['answer'] and result['answer'].count('giữ 01 bản') == 2


@pytest.mark.local_data
@pytest.mark.parametrize('question,point,extra,terms', [
    ('HĐLĐ có cần ghi tên, địa chỉ của người sử dụng lao động không?', 'a', set(), ('chức danh', 'họ tên')),
    ('Hợp đồng lao động phải thể hiện thông tin nhân thân của người lao động thế nào?',
     'b', set(), ('ngày tháng năm sinh', 'nơi cư trú', 'hộ chiếu')),
    ('Tôi thường xuyên làm ở hai kho. HĐLĐ ghi địa điểm làm việc như thế nào?',
     'c', {'TT_10_2020#d3-k3-b'}, ('đầy đủ các địa điểm',)),
    ('Quy định về nâng bậc, nâng lương phải ghi trong HĐLĐ thế nào?',
     'e', {'TT_10_2020#d3-k6'}, ('điều kiện', 'mức lương sau khi', 'thỏa ước')),
])
def test_mandatory_contract_fields_keep_only_the_point_and_its_guidance(chain, question, point, extra, terms):
    result = ChatService(chain=chain).ask(question, bypass_cache=True)
    assert {c['chunk_id'] for c in result['citations']} == {f'VBHN_18_2026#d21-k1-{point}', *extra}
    assert all(term in result['answer'] for term in terms)
    assert 'phải ghi 1.' not in result['answer'] and result['is_fully_grounded']


def test_contract_field_lookup_does_not_answer_a_dispute(chain):
    from rag.contract_terms import contract_content_topic
    from rag.conversational import fold_vietnamese
    q = 'Công ty ghi sai địa điểm làm việc trong HĐLĐ thì tôi có được bồi thường không?'
    assert contract_content_topic(fold_vietnamese(q), q, chain.context_builder) is None


@pytest.mark.local_data
@pytest.mark.parametrize('question,ids,terms', [
    ('Một bên muốn sửa đổi nội dung HĐLĐ thì phải báo cho bên kia trước ít nhất bao lâu?',
     ('d33-k1',), ('3 ngày làm việc', 'nêu rõ nội dung')),
    ('Nếu hai bên đã thỏa thuận được thì việc sửa đổi nội dung hợp đồng lao động được ghi nhận bằng hình thức nào?',
     ('d33-k2', 'd22-k2'), ('phụ lục', 'hợp đồng lao động mới', 'thời hạn')),
    ('Nếu chưa thể thống nhất và tôi không đồng ý sửa đổi nội dung hợp đồng lao động, có áp dụng nội dung mới không?',
     ('d33-k3',), ('tiếp tục thực hiện hợp đồng đã giao kết',)),
    ('Nếu đề nghị sửa đổi HĐLĐ không được bên kia chấp thuận thì hợp đồng hiện tại xử lý thế nào?',
     ('d33-k3',), ('tiếp tục thực hiện hợp đồng đã giao kết',)),
])
def test_contract_amendment_is_not_contract_contents_or_notice_of_resignation(chain, question, ids, terms):
    reply = ChatService(chain=chain).ask(question, bypass_cache=True)
    assert {c['chunk_id'] for c in reply['citations']} == {f'VBHN_18_2026#{s}' for s in ids}
    assert all(t in reply['answer'] for t in terms)
    assert lookup_topic(question) is None


@pytest.mark.local_data
def test_part_time_definition_includes_when_the_parties_agree(chain):
    reply = ChatService(chain=chain).ask('Làm việc bán thời gian được hiểu như thế nào?', bypass_cache=True)
    assert {c['chunk_id'] for c in reply['citations']} == {'VBHN_18_2026#d32-k1', 'VBHN_18_2026#d32-k2'}
    assert 'ngày, tuần hoặc tháng' in reply['answer'] and 'khi giao kết' in reply['answer']


@pytest.mark.local_data
@pytest.mark.parametrize('term,days,point,unrelated', [
    ('không xác định thời hạn', '45 ngày', 'a', '03 ngày làm việc'),
    ('xác định thời hạn từ đủ 12 tháng đến 36 tháng', '30 ngày', 'b', '45 ngày'),
    ('có thời hạn dưới 12 tháng', '03 ngày làm việc', 'c', '45 ngày'),
])
def test_ordinary_employee_notice_reuses_supplied_contract_category(chain, term, days, point, unrelated):
    q = f'Người lao động làm theo HĐLĐ {term} muốn đơn phương nghỉ việc theo quyền thông thường phải báo trước ít nhất bao lâu?'
    reply = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert days in reply['answer'].split('.')[0] and unrelated not in reply['answer']
    assert f'VBHN_18_2026#d35-k1-{point}' in {c['chunk_id'] for c in reply['citations']}


@pytest.mark.local_data
@pytest.mark.parametrize('question', [
    'Người lao động có HĐLĐ xác định thời hạn 24 tháng muốn nghỉ theo quyền thông thường phải báo trước ít nhất bao lâu?',
    'Tôi phải báo trước bao nhiêu ngày nếu chủ động nghỉ việc khi đang làm theo HĐLĐ 24 tháng?',
])
def test_notice_period_follows_contract_not_word_order(chain, question):
    reply = ChatService(chain=chain).ask(question, bypass_cache=True)
    assert '30 ngày' in reply['answer'].split('.')[0] and '45 ngày' not in reply['answer']
    ids = {c['chunk_id'] for c in reply['citations']}
    assert 'VBHN_18_2026#d35-k1-b' in ids and 'VBHN_18_2026#d35-k1-a' not in ids


@pytest.mark.local_data
def test_part_time_equal_rights_and_electronic_appendix_have_distinct_sources(chain):
    rights = ChatService(chain=chain).ask('Người làm bán thời gian có bị cắt bớt quyền so với người làm đủ giờ không?', bypass_cache=True)
    assert [c['chunk_id'] for c in rights['citations']] == ['VBHN_18_2026#d32-k3']
    assert all(t in rights['answer'] for t in ('cơ hội', 'không phân biệt đối xử', 'an toàn, vệ sinh'))
    doc = ChatService(chain=chain).ask('Phụ lục hợp đồng lao động điện tử phải gắn cùng mã định danh với hợp đồng không?', bypass_cache=True)
    assert {c['chunk_id'] for c in doc['citations']} == {'ND_337_2025#d9-k3', 'ND_337_2025#d28-k1'}
    assert 'cùng ID' in doc['answer'] and '01/07/2026' in doc['answer']


@pytest.mark.local_data
@pytest.mark.parametrize('question,sources,terms', [
    ('Tôi nhập ngũ có được tạm hoãn hợp đồng lao động không?', ('d30-k1-a', 'd30-k2'),
     ('nghĩa vụ quân sự', 'không hưởng lương', 'thỏa thuận khác')),
    ('Người lao động bị tạm giữ theo tố tụng hình sự thì hợp đồng lao động xử lý thế nào?',
     ('d30-k1-b', 'd31'), ('tạm giữ hoặc tạm giam', '15 ngày kể từ', 'còn thời hạn')),
    ('Việc chấp hành quyết định đưa vào trường giáo dưỡng có thuộc diện tạm hoãn HĐLĐ không?',
     ('d30-k1-c', 'd31'), ('quyết định', 'không tự chấm dứt', '15 ngày kể từ')),
    ('Tôi được ủy quyền quản lý phần vốn của doanh nghiệp đầu tư tại doanh nghiệp khác, có được tạm hoãn HĐLĐ không?',
     ('d30-k1-g', 'd31'), ('phần vốn của chính doanh nghiệp', '15 ngày kể từ', 'còn thời hạn')),
    ('Hết tạm hoãn HĐLĐ, khi nào phải có mặt trở lại?', ('d31',), ('15 ngày kể từ', 'còn thời hạn')),
    ('Hai bên có thể thỏa thuận vẫn trả một khoản quyền lợi cho người lao động trong thời gian tạm hoãn HĐLĐ không?',
     ('d30-k2',), ('Có. Hai bên có thể thỏa thuận', 'quyền lợi cụ thể')),
    ('Khi tạm hoãn hợp đồng lao động vì mang thai thì thời gian tối thiểu bao lâu?',
     ('d30-k1-d', 'd138-k1', 'd138-k2'), ('xác nhận', 'thông báo cho công ty', 'ít nhất bằng thời gian')),
    ('Chỉ vì đang mang thai thì tôi đương nhiên được tạm hoãn hợp đồng lao động không?',
     ('d30-k1-d', 'd138-k1'), ('đang mang thai chưa đủ', 'ảnh hưởng xấu tới thai nhi', 'thông báo cho công ty')),
])
def test_contract_suspension_matches_ground_and_effect(chain, question, sources, terms):
    reply = ChatService(chain=chain).ask(question, bypass_cache=True)
    assert {c['chunk_id'] for c in reply['citations']} == {f'VBHN_18_2026#{s}' for s in sources}
    assert all(t in reply['answer'] for t in terms)


@pytest.mark.local_data
def test_return_after_suspension_starts_with_already_expired_contract(chain):
    q = 'Nếu HĐLĐ đã hết hạn trong thời gian tạm hoãn thì công ty có phải nhận tôi trở lại không?'
    reply = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert reply['answer'].find('không đương nhiên phải') < reply['answer'].find('15 ngày')
    assert {c['chunk_id'] for c in reply['citations']} == {
        'VBHN_18_2026#d31', 'VBHN_18_2026#d34-k1', 'VBHN_18_2026#d177-k4',
    }


@pytest.mark.local_data
def test_electronic_change_is_not_applied_before_its_own_go_live(chain):
    from rag.contract_terms import electronic_change_topic
    from rag.conversational import fold_vietnamese
    q = 'Ngày 30/06/2026, phụ lục hợp đồng điện tử phải gắn cùng mã định danh với hợp đồng không?'
    topic = electronic_change_topic(fold_vietnamese(q), q)
    assert topic and complete_topic_context(chain.context_builder, topic, q) is None
    assert complete_topic_context(chain.context_builder, topic, q.replace('30/06', '01/07'))


@pytest.mark.local_data
@pytest.mark.parametrize('question', [
    'Công ty có được thường xuyên bố trí tôi làm ở địa điểm khác hẳn địa điểm ghi trong HĐLĐ không?',
    'Sếp muốn chuyển hẳn tôi sang chi nhánh khác dù tôi chưa đồng ý, có được không?',
])
def test_lasting_relocation_requires_agreement_and_explains_scope_of_reassignment(chain, question):
    reply = ChatService(chain=chain).ask(question, bypass_cache=True)
    assert {c['chunk_id'] for c in reply['citations']} == {
        'VBHN_18_2026#d28', 'VBHN_18_2026#d33-k3', 'VBHN_18_2026#d29-k1',
    }
    assert 'ngoài phạm vi đã thỏa thuận' in reply['answer'] and 'tạm thời giao' in reply['answer']
    assert reply['is_fully_grounded']


@pytest.mark.local_data
@pytest.mark.parametrize('question,cause', [
    ('Thiên tai khiến xưởng ngừng sản xuất. Công ty có thể tạm chuyển tôi làm công việc khác không?', 'thiên tai'),
    ('Công ty có thể tạm điều tôi sang công việc khác do nhu cầu sản xuất không?', 'nội quy lao động'),
])
def test_temporary_assignment_conditions_include_notice_consent_and_wage_protection(chain, question, cause):
    reply = ChatService(chain=chain).ask(question, bypass_cache=True)
    assert {c['chunk_id'] for c in reply['citations']} == {f'VBHN_18_2026#d29-k{i}' for i in (1, 2, 3)}
    assert all(term in reply['answer'] for term in (cause, '60 ngày làm việc', 'đồng ý bằng văn bản',
        'ít nhất 3 ngày làm việc', 'sức khỏe, giới tính', '30 ngày làm việc', '85%', 'mức lương tối thiểu'))
    assert reply['is_fully_grounded']


@pytest.mark.local_data
def test_reassignment_business_grounds_work_rule_only_uses_clause_one(chain):
    q = 'Để tạm chuyển người lao động sang việc khác do nhu cầu kinh doanh, công ty cần quy định nội bộ gì?'
    reply = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert [c['chunk_id'] for c in reply['citations']] == ['VBHN_18_2026#d29-k1']
    assert 'cụ thể trong nội quy lao động' in reply['answer'] and 'tiền lương' not in reply['answer'].lower()


@pytest.mark.local_data
@pytest.mark.parametrize('question,number,words', [
    ('Khi công ty tạm chuyển tôi sang công việc khác thì tổng thời gian tối đa trong một năm là bao lâu?',
     1, ('60 ngày làm việc cộng dồn', 'tất cả các đợt', 'đồng ý bằng văn bản')),
    ('Để tạm điều tôi sang công việc khác công ty phải báo trước mấy ngày?',
     2, ('ít nhất 3 ngày làm việc', 'sức khỏe, giới tính')),
    ('Công ty tạm điều tôi làm công việc khác thì phải giữ nguyên lương cũ bao lâu?',
     3, ('30 ngày làm việc', '85%', 'không thấp hơn mức lương tối thiểu')),
    ('Nếu lương công việc mới thấp hơn lương công việc cũ, người lao động được giữ nguyên lương cũ trong bao lâu?',
     3, ('Khi công ty tạm chuyển', '30 ngày làm việc', '85%')),
])
def test_one_assignment_question_displays_only_its_governing_clause(chain, question, number, words):
    reply = ChatService(chain=chain).ask(question, bypass_cache=True)
    assert [c['chunk_id'] for c in reply['citations']] == [f'VBHN_18_2026#d29-k{number}']
    assert all(word in reply['answer'] for word in words)
    if number == 3:
        assert reply['answer'].count('30 ngày làm việc') == 1


@pytest.mark.local_data
@pytest.mark.parametrize('question', [
    'Sau thời gian bảo lưu, lương ở công việc mới bằng bao nhiêu phần trăm lương cũ khi tôi được tạm điều làm công việc khác?',
    'Sau 30 ngày bảo lưu, tiền lương công việc mới thấp nhất phải đạt tỷ lệ bao nhiêu so với lương công việc cũ?',
])
def test_pay_after_protected_period_answers_both_floors_without_a_model(chain, question):
    reply = ChatService(chain=chain).ask(question, bypass_cache=True)
    assert [c['chunk_id'] for c in reply['citations']] == ['VBHN_18_2026#d29-k3']
    assert all(t in reply['answer'] for t in ('85%', '30 ngày làm việc', 'không được thấp hơn mức lương tối thiểu'))
    assert reply['is_fully_grounded']


@pytest.mark.local_data
def test_refusal_to_extend_assignment_does_not_imply_fault_or_economic_stoppage(chain):
    q = 'Tôi không đồng ý tạm chuyển quá 60 ngày cộng dồn và phải ngừng việc thì lương ngừng việc tính theo quy định nào?'
    reply = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert {c['chunk_id'] for c in reply['citations']} == {f'VBHN_18_2026#{s}' for s in
        ('d29-k1', 'd29-k4', 'd99-k1', 'd99-k2', 'd99-k3')}
    assert all(t in reply['answer'] for t in ('phụ thuộc vào nguyên nhân', 'chưa đủ để kết luận bạn có lỗi',
                                               'đủ lương theo hợp đồng', '14 ngày làm việc đầu tiên'))


@pytest.mark.local_data
def test_employer_ending_probation_is_not_an_employee_quitting_or_compensation_for_damage(chain):
    from rag.employee_questions import employee_question
    q = 'Công ty hủy bỏ hợp đồng thử việc trong thời gian thử việc có phải bồi thường cho người lao động không?'
    reply = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert 'công ty không cần báo trước' in reply['answer'] and 'chỉ vì quyết định hủy đó' in reply['answer']
    assert {c['chunk_id'] for c in reply['citations']} == {'VBHN_18_2026#d27-k2'}
    assert employee_question(q + ' Nếu công ty gây thiệt hại tài sản thì sao?') is None


@pytest.mark.local_data
@pytest.mark.parametrize('question,insurance_first', [
    (_LEAVE_AND_INSURANCE, False),
    ('Cty cho nghỉ phép năm có mấy ngày á? BHXH gồm mấy chế độ vậy?', False),
    ('Theo luật thì công nhân một năm nghỉ được mấy ngày phép, bảo hiểm xã hội thì được hưởng những chế độ nào ạ?', False),
    ('Mình làm ở xưởng may, có HĐLĐ. Mỗi năm có mấy ngày nghỉ phép, với BHXH thì có những chế độ nào vậy?', False),
    ('nghi phep nam bn ngay + bhxh co nhung che do nao', False),
    ('Ngày nghỉ phép năm được bao nhiêu ngày, với bảo hiểm xã hội mình được hưởng những gì?', False),
    ('Bên em có phép năm không, BHXH chi trả cho các trường hợp nào vậy?', False),
    ('Xin hỏi chế độ BHXH & số ngày nghỉ hằng năm?', True),
    ('Phep nam duoc may ngay va BHXH gom nhung che do nao?', False),
    ('Tôi được bao nhiêu ngày nghỉ phép năm và BHXH chi trả những chế độ nào?', False),
    ('Nghỉ phép năm được mấy ngày và người lao động được hưởng những chế độ BHXH nào?', False),
    ('Chế độ BHXH bắt buộc và tự nguyện gồm những gì? Số ngày nghỉ phép năm?', True),
    ('Mỗi năm tôi được nghỉ phép bao nhiêu ngày và nếu đóng BHXH thì được hưởng những quyền lợi nào?', False),
    ('Một năm người lao động có bao nhiêu ngày phép và được hưởng những chế độ gì khi tham gia BHXH?', False),
    ('Đóng BHXH thì được hưởng gì? Một năm được nghỉ phép mấy ngày?', True),
    ('Mỗi năm tôi được mấy ngày phép, BHXH có những chế độ nào?', False),
    ('Mình có bao nhiêu ngày phép trong năm và được hưởng quyền lợi gì từ BHXH?', False),
    ('Tôi có hợp đồng lao động. Trong một năm tôi được bao nhiêu ngày nghỉ phép, và bảo hiểm xã hội có những chế độ gì?', False),
    ('Công ty cho nghỉ phép năm bao nhiêu ngày và chế độ BHXH gồm những gì?', False),
    ('Nghỉ phép năm được mấy ngày, còn bên bảo hiểm xã hội có chế độ gì vậy?', False),
    ('Phép năm mỗi năm được mấy ngày? BHXH được hưởng gì?', False),
    ('Tôi được nghỉ mấy ngày phép một năm với BHXH có những chế độ nào?', False),
    ('Cho hỏi số ngày nghỉ phép trong năm và các quyền lợi BHXH?', False),
    ('Xin hỏi về ngày nghỉ phép năm với chế độ BHXH.', False),
    ('Tôi ký hợp đồng 12 tháng. Tôi được mấy ngày nghỉ phép trong năm và tham gia BHXH thì được hưởng quyền lợi gì?', False),
    ('Cho mình hỏi một năm nhân viên được nghỉ phép bao nhiêu ngày? Còn BHXH có những chế độ gì?', False),
    ('Tôi có HĐLĐ 24 tháng. Tham gia BHXH thì được hưởng quyền lợi gì? Còn mỗi năm tôi được nghỉ phép mấy ngày?', True),
])
def test_leave_and_insurance_each_use_their_own_provisions(chain, question, insurance_first):
    chain.memory.add_turn('Hợp đồng lao động là gì?', 'Điều 13 quy định về hợp đồng lao động.')
    answer = ChatService(chain=chain).ask(question, bypass_cache=True)
    findings = answer['findings']
    assert len(findings) == 2
    insurance, leave = findings if insurance_first else findings[::-1]
    assert answer['answer'].startswith('### 1. ' + findings[0]['issue'])
    assert '### 2. ' + findings[1]['issue'] in answer['answer']
    assert all(s in leave['text'] for s in ('12 ngày', '14 ngày', '16 ngày', '5 năm', 'tỷ lệ'))
    for term in ('ốm đau', 'trợ cấp thai sản', 'hưu trí', 'tử tuất', 'tai nạn lao động', 'bệnh nghề nghiệp'):
        assert term in insurance['text']
    assert {c['chunk_id'] for c in leave['citations']} == {
        'VBHN_18_2026#d113-k1','VBHN_18_2026#d113-k2','VBHN_18_2026#d114','ND_145_2020#d66-k1'}
    assert {c['chunk_id'] for c in insurance['citations']} == {'VBHN_58_2025#d4-k2','VBHN_58_2025#d4-k3'}
    assert not answer['needs_clarification'] and answer['is_fully_grounded']
    assert all(s not in answer['answer'].lower() for s in ('1995', '2023', 'hợp đồng lao động', question.lower()))


@pytest.mark.local_data
@pytest.mark.parametrize('question,clause,other', [
    ('Theo quy định về chế độ BHXH bắt buộc?', '2', 'tự nguyện'),
    ('Tham gia BHXH tự nguyện được hưởng những chế độ gì?', '3', 'ốm đau'),
])
def test_insurance_overview_respects_selected_participation(chain, question, clause, other):
    answer = ChatService(chain=chain).ask(question, bypass_cache=True)
    assert [x['chunk_id'] for x in answer['citations']] == ['VBHN_58_2025#d4-k' + clause]
    assert other not in answer['answer'] and 'thai sản' in answer['answer']


@pytest.mark.parametrize('question', [
    'Tôi còn mấy ngày phép năm?', 'Tôi thử việc thì được mấy ngày phép năm?',
    'Tôi chưa đủ 18 tuổi thì được mấy ngày phép năm?', 'Cty phải thanh toán cho mấy ngày phép năm khi nghỉ việc?',
    'Tôi không được cho nghỉ phép năm mấy ngày rồi thì khiếu nại ở đâu?',
])
def test_generic_leave_word_order_preserves_personal_and_disputed_facts(question):
    from rag.statutory_lookup import _annual_leave_entitlement, _overview_wording
    assert _annual_leave_entitlement(_overview_wording(question)) is None


@pytest.mark.local_data
def test_annual_days_in_everyday_word_order_after_a_contract_question(chain):
    chain.memory.add_turn('Hợp đồng lao động là gì?', 'Điều 13 quy định về hợp đồng lao động.')
    answer = ChatService(chain=chain).ask('Mỗi năm tôi được mấy ngày phép?', bypass_cache=True)
    assert all(s in answer['answer'] for s in ('12 ngày', '14 ngày', '16 ngày'))
    assert {c['article'] for c in answer['citations']} == {'113', '114', '66'}
    assert answer['is_fully_grounded'] and not answer['needs_clarification']


@pytest.mark.local_data
@pytest.mark.parametrize('after_contract', [False, True])
def test_unspecified_days_off_explain_the_difference_then_ask_which(chain, after_contract):
    service = ChatService(chain=chain)
    if after_contract:
        service.ask('Hợp đồng lao động có những loại nào?', bypass_cache=True)
    reply = service.ask('Người lao động được mấy ngày nghỉ?', bypass_cache=True)
    assert reply['needs_clarification'] and '24 giờ liên tục' in reply['answer'] and '12 ngày làm việc' in reply['answer']
    assert {c['article'] for c in reply['citations']} == {'111', '113'}
    followup = service.ask('Phép năm', bypass_cache=True)
    assert not followup['needs_clarification'] and '16 ngày làm việc' in followup['answer']
    assert {c['article'] for c in followup['citations']} == {'113', '114', '66'}


@pytest.mark.local_data
@pytest.mark.parametrize('previous', [
    'Tôi nghỉ việc theo hợp đồng xác định thời hạn thì cần báo trước bao lâu?',
    'Nghị định nào quy định về hợp đồng điện tử?',
])
def test_asking_days_off_starts_a_new_subject_after_contract_notice_or_decree(chain, previous):
    chain.memory.add_turn(previous, 'Câu trả lời về hợp đồng lao động.')
    reply = ChatService(chain=chain).ask('Nghỉ bao nhiêu ngày vậy?', bypass_cache=True)
    assert reply['needs_clarification'] and 'Bạn đang hỏi' in reply['answer']
    assert {c['article'] for c in reply['citations']} == {'111', '113'}


@pytest.mark.local_data
def test_asking_days_off_after_childs_wedding_uses_that_event(chain):
    chain.memory.add_turn('Con tôi sắp kết hôn.', 'Bạn muốn hỏi về quyền lợi nào?')
    reply = ChatService(chain=chain).ask('Tôi được nghỉ mấy ngày vậy?', bypass_cache=True)
    assert not reply['needs_clarification'] and '01 ngày hưởng nguyên lương' in reply['answer']
    assert [c['chunk_id'] for c in reply['citations']] == ['VBHN_18_2026#d115-k1-b']
    assert reply['citations'][0]['source_chunk_ids'] == ['VBHN_18_2026#d115-k1', 'VBHN_18_2026#d115-k1-b']


@pytest.mark.local_data
def test_service_before_1995_is_scoped_by_question_as_well_as_law_in_force(chain):
    rows = [chain.context_builder._get_chunk_by_id(key) for key in (
        'VBHN_18_2026#d113-k1', 'VBHN_58_2025#d4-k2', 'ND_158_2025#d34-k1-b', 'ND_158_2025#d38-k3-b')]
    q = 'Quyền lợi về BHXH và ngày nghỉ trong năm cho nhân viên là gì?'
    assert [r['chunk_id'] for r in chain._eligible_candidates(rows, q)] == [r['chunk_id'] for r in rows[:2]]
    definition = chain.context_builder._get_chunk_by_id('VBHN_18_2026#d13-k1')
    assert definition not in chain._eligible_candidates([definition, *rows], q)
    disputed = "Em được trả công và chịu quản lý như nhân viên, chỉ thỏa thuận bằng miệng. Em có phép năm không?"
    assert definition in chain._eligible_candidates([definition, *rows], disputed)
    q = 'Theo Điều 113 Bộ luật Lao động, tôi có bao nhiêu ngày phép năm và được hưởng những chế độ BHXH nào?'
    assert [r['chunk_id'] for r in chain._eligible_candidates(rows, q)] == [r['chunk_id'] for r in rows[:2]]
    q = 'Tôi muốn tính thời gian công tác trong khu vực nhà nước trước đây để hưởng BHXH.'
    assert [r['chunk_id'] for r in chain._eligible_candidates(rows, q)] == [r['chunk_id'] for r in rows]
    assert chain._eligible_candidates(rows[-1:], 'Khoản 3 Điều 38 Nghị định 158/2025/NĐ-CP quy định những gì?')
    q = 'Tôi muốn hỏi số ngày phép năm và cách tính thời gian công tác theo Điều 34 Nghị định 158/2025/NĐ-CP.'
    assert chain._eligible_candidates(rows[2:], q, issue_text='Số ngày phép năm là bao nhiêu?') == []
    assert chain._eligible_candidates(rows[2:3], q, issue_text='Cách tính thời gian công tác theo Điều 34 Nghị định 158?')


@pytest.mark.local_data
def test_benefit_fallback_only_keeps_sources_that_can_answer_this_part(chain):
    ids = ('VBHN_18_2026#d13-k1', 'VBHN_18_2026#d113-k1', 'VBHN_58_2025#d4-k2',
           'VBHN_58_2025#d43-k1', 'ND_158_2025#d34-k1-b')
    chunks = [chain.context_builder._get_chunk_by_id(key) for key in ids]
    q = 'Tôi ký hợp đồng 12 tháng. Mỗi năm tôi được nghỉ phép mấy ngày và đóng BHXH thì được hưởng gì?'
    assert [c["chunk_id"] for c in chain._eligible_candidates(chunks, q)] == list(ids[1:3])
    assert [c["chunk_id"] for c in chain._eligible_candidates(chunks, q, issue_text='BHXH có những chế độ gì?')] == [ids[2]]
    disputed = 'Hợp đồng cộng tác viên của tôi có phải là hợp đồng lao động để tham gia BHXH không?'
    assert chain._eligible_candidates(chunks[:1], disputed) == chunks[:1]
    leave_clause = "Hợp đồng của tôi ghi mỗi năm chỉ có 6 ngày nghỉ phép dù tôi làm đủ năm. Tôi được nghỉ mấy ngày?"
    assert not chain._eligible_candidates(chunks[:1], leave_clause)
    actual_dispute = "Tôi chưa ký HĐLĐ mà công ty vẫn quản lý ca làm của tôi. Tôi có phép năm không?"
    assert chain._eligible_candidates(chunks[:1], actual_dispute) == chunks[:1]


@pytest.mark.local_data
@pytest.mark.parametrize("birth", ["năm 1993", "ngày 01.04.1993"])
def test_birth_year_does_not_turn_current_leave_and_benefits_into_service_before_1995(chain, birth):
    q = f"Tôi sinh {birth}. Quy định về số ngày nghỉ phép năm và chế độ bảo hiểm xã hội?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert r["is_fully_grounded"] and "1. Số ngày nghỉ phép năm" in r["answer"] and "2. Các chế độ bảo hiểm xã hội" in r["answer"]
    assert {"113", "114", "66", "4"} == {c["article"] for c in r["citations"]}
    assert "1995" not in r["answer"] and "Điều 13 " not in r["answer"]
    ids = ("VBHN_18_2026#d13-k1", "ND_158_2025#d34-k1-b", "VBHN_18_2026#d113-k1", "VBHN_58_2025#d4-k2")
    rows = [chain.context_builder._get_chunk_by_id(key) for key in ids]
    assert [c["chunk_id"] for c in chain._eligible_candidates(rows, q)] == list(ids[2:])


@pytest.mark.local_data
def test_year_of_old_work_does_not_date_an_explicitly_current_annual_leave_overview(chain):
    q = "Tôi có giai đoạn công tác trước năm 1995. Hiện tôi muốn biết mỗi năm được nghỉ phép bao nhiêu ngày?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert r["is_fully_grounded"] and not r["needs_clarification"]
    assert all(s in r["answer"] for s in ("12 ngày làm việc", "14 ngày làm việc", "16 ngày làm việc"))
    assert {c["article"] for c in r["citations"]} == {"113", "114", "66"}


@pytest.mark.local_data
def test_underage_workers_birth_year_changes_leave_entitlement(chain):
    q = "Em sinh năm 2010. Em đã làm đủ 12 tháng trong điều kiện bình thường. Em được nghỉ phép năm bao nhiêu ngày?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert r["is_fully_grounded"] and "14 ngày làm việc hưởng nguyên lương" in r["answer"]
    assert "chưa đủ 18 tuổi" in r["answer"] and {c["article"] for c in r["citations"]} == {"113", "114", "143"}


@pytest.mark.local_data
def test_employee_asking_for_a_wage_advance_on_leave_does_not_get_leave_quotas(chain):
    q = "Tôi nghỉ phép năm 4 ngày nhưng chưa tới kỳ trả lương. Tôi có được tạm ứng lương không?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert r["is_fully_grounded"] and "tiền lương của 4 ngày đó" in r["answer"]
    assert "12 ngày làm việc" not in r["answer"]
    assert {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d113-k5", "VBHN_18_2026#d101-k3"}


@pytest.mark.local_data
def test_immediate_resignation_when_temporary_transfer_is_explicitly_ruled_out(chain):
    question = ("Người lao động không được bố trí đúng công việc hoặc địa điểm làm việc đã thỏa thuận, "
                "không thuộc trường hợp chuyển tạm thời hợp pháp theo Điều 29, có thể nghỉ ngay không báo trước không?")
    reply = ChatService(chain=chain).ask(question, bypass_cache=True)
    assert reply["answer"].startswith("**Có. Người lao động có quyền nghỉ việc ngay, không cần báo trước.**")
    assert "tháng" not in reply["answer"]
    assert {c["chunk_id"] for c in reply["citations"]} == {"VBHN_18_2026#d35-k2-a", "VBHN_18_2026#d29-k1"}


@pytest.mark.local_data
@pytest.mark.parametrize("circumstance,point", [
    ("người sử dụng lao động đánh đập", "c"), ("cưỡng bức lao động", "c"), ("quấy rối tình dục tại nơi làm việc", "d"),
])
def test_right_to_leave_after_abuse_uses_only_relevant_grounds(chain, circumstance, point):
    reply = ChatService(chain=chain).ask(f"Tôi bị {circumstance}. Tôi có phải chờ hết thời hạn báo trước mới nghỉ không?",
                                         bypass_cache=True)
    assert "ngay" in reply["answer"] and "mức phạt" not in reply["answer"]
    assert {c["chunk_id"] for c in reply["citations"]} == {f"VBHN_18_2026#d35-k2-{point}"}


@pytest.mark.local_data
def test_forced_labor_allows_immediate_end_of_contract(chain):
    q = "Người lao động bị cưỡng bức lao động có quyền đơn phương chấm dứt HĐLĐ ngay không?"
    reply = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert "cưỡng bức lao động là căn cứ" in reply["answer"]
    assert {c["chunk_id"] for c in reply["citations"]} == {"VBHN_18_2026#d35-k2-c"}


@pytest.mark.local_data
def test_pregnant_worker_can_leave_with_medical_confirmation_and_notification(chain):
    q = ("Lao động nữ mang thai phải nghỉ việc theo quy định tại khoản 1 Điều 138 có phải tuân thủ "
         "thời hạn báo trước thông thường tại khoản 1 Điều 35 không?")
    reply = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert not reply["needs_clarification"] and "thông báo cho công ty và gửi kèm xác nhận" in reply["answer"]
    assert {c["chunk_id"] for c in reply["citations"]} == {"VBHN_18_2026#d35-k2-đ", "VBHN_18_2026#d138-k1"}


@pytest.mark.local_data
def test_retirement_resignation_is_not_unlawful_or_contract_renewal(chain):
    q = "Người lao động đã đủ tuổi nghỉ hưu theo Điều 169 có được đơn phương chấm dứt HĐLĐ không cần báo trước không?"
    reply = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert "thỏa thuận khác" in reply["answer"] and "bồi thường" not in reply["answer"] and "ký thêm" not in reply["answer"]
    assert {c["chunk_id"] for c in reply["citations"]} == {"VBHN_18_2026#d35-k2-e"}
    assert not any("#d149-" in cid for cid, _ in StatutoryConstraintEngine().plan(q).priority_chunk_ids)


@pytest.mark.local_data
def test_false_recruitment_information_requires_impact_on_performance(chain):
    question = ("Nếu khi tuyển dụng người sử dụng lao động cung cấp thông tin không trung thực làm ảnh hưởng "
                "đến việc thực hiện HĐLĐ, người lao động có thể nghỉ không báo trước không?")
    reply = ChatService(chain=chain).ask(question, bypass_cache=True)
    assert "ảnh hưởng đến việc thực hiện hợp đồng" in reply["answer"]
    assert {c["chunk_id"] for c in reply["citations"]} == {"VBHN_18_2026#d35-k2-g", "VBHN_18_2026#d16-k1"}


@pytest.mark.local_data
def test_severance_question_uses_only_the_requested_consequence(chain):
    q = "Người lao động đơn phương chấm dứt HĐLĐ trái pháp luật có được hưởng trợ cấp thôi việc không?"
    reply = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert "không được hưởng trợ cấp thôi việc" in reply["answer"]
    assert {c["chunk_id"] for c in reply["citations"]} == {"VBHN_18_2026#d40-k1"}


@pytest.mark.local_data
@pytest.mark.parametrize("term,period,expected,point", [
    ("11 tháng", "03 ngày làm việc", "3 ngày làm việc là đủ", "c"),
    ("11 tháng", "03 ngày", "có đủ 03 ngày làm việc hay không", "c"),
    ("24 tháng", "20 ngày", "20 ngày là chưa đủ", "b"),
])
def test_actual_notice_period_matches_the_clause_and_day_unit(chain, term, period, expected, point):
    q = f"Người lao động có HĐLĐ {term} nghỉ việc sau khi đã báo trước {period}, xét riêng thời hạn báo trước có đúng luật không?"
    reply = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert expected in reply["answer"]
    assert {c["chunk_id"] for c in reply["citations"]} == {f"VBHN_18_2026#d35-k1-{point}"}


@pytest.mark.local_data
def test_performance_termination_uses_policy_and_consultation(chain):
    q = "Công ty có thể đơn phương chấm dứt HĐLĐ vì người lao động thường xuyên không hoàn thành công việc không?"
    result = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert all(term in result["answer"] for term in ("tiêu chí", "quy chế", "phải tham khảo ý kiến"))
    assert {c["chunk_id"] for c in result["citations"]} == {"VBHN_18_2026#d36-k1-a"}
    from rag.employer_termination import employer_termination_topic
    assert employer_termination_topic(q + " Còn tiền thưởng do ai quyết định?") is None


@pytest.mark.local_data
@pytest.mark.parametrize("term,duration,qualifies", [
    ("không xác định thời hạn", 12, True), ("24 tháng", 5, False),
    ("10 tháng", 5, False), ("10 tháng", 6, True),
])
def test_employer_medical_termination_follows_the_illness_threshold_and_its_own_notice(chain, term, duration, qualifies):
    q = (f"Người lao động có hợp đồng {term} bị tai nạn, đã điều trị {duration} tháng liên tục mà khả năng lao động "
         "chưa hồi phục. Công ty có thể đơn phương chấm dứt hợp đồng không?")
    result = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert result["answer"].startswith("**Có." if qualifies else "**Chưa đủ thời gian")
    assert "03 ngày làm việc" in result["answer"] and "tiếp tục giao kết" in result["answer"]
    assert {c["chunk_id"] for c in result["citations"]} == {"VBHN_18_2026#d36-k1-b", "VBHN_18_2026#d36-k2-c"}


@pytest.mark.local_data
@pytest.mark.parametrize("term,limit", [
    ("từ 12 đến 36 tháng", "06 tháng liên tục"), ("từ 12 tháng đến 36 tháng", "06 tháng liên tục"),
    ("dưới 12 tháng", "quá một nửa thời hạn hợp đồng"),
])
def test_treatment_duration_question_only_cites_the_applicable_ground(chain, term, limit):
    q = (f"Với HĐLĐ xác định thời hạn {term}, thời gian điều trị liên tục bao lâu mà chưa hồi phục "
         "thì công ty có căn cứ đơn phương chấm dứt?")
    result = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert limit in result["answer"] and "khả năng lao động vẫn chưa hồi phục" in result["answer"]
    assert {c["chunk_id"] for c in result["citations"]} == {"VBHN_18_2026#d36-k1-b"}


@pytest.mark.local_data
def test_short_contract_illness_fraction_is_strictly_more_than_half(chain):
    q = ("Với HĐLĐ dưới 12 tháng, căn cứ đơn phương do ốm đau được xác định theo tỷ lệ nào "
         "của thời hạn hợp đồng?")
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert "quá một nửa thời hạn hợp đồng" in r["answer"] and "chưa hồi phục" in r["answer"]
    assert [c["chunk_id"] for c in r["citations"]] == ["VBHN_18_2026#d36-k1-b"]


@pytest.mark.local_data
def test_employer_ending_employment_at_retirement_age_includes_notice(chain):
    r = ChatService(chain=chain).ask("Khi nhân viên đủ tuổi nghỉ hưu, công ty có được đơn phương chấm dứt hợp đồng không?",
                                    bypass_cache=True)
    assert all(x in r["answer"] for x in ("thỏa thuận khác", "45 ngày", "30 ngày", "03 ngày làm việc", "đặc thù"))
    assert {c["chunk_id"] for c in r["citations"]} == {
        "VBHN_18_2026#d36-k1-đ", "VBHN_18_2026#d169-k2",
        *(f"VBHN_18_2026#d36-k2-{point}" for point in "abcd"),
    }


@pytest.mark.local_data
@pytest.mark.parametrize("days,opening", [(5, "**Có."), (4, "**Chưa đủ.")])
def test_employee_facing_termination_for_absence_is_not_disciplinary_dismissal(chain, days, opening):
    q = (f"Người lao động tự ý bỏ việc {days} ngày làm việc liên tục không có lý do chính đáng "
         "có thể bị đơn phương chấm dứt HĐLĐ không?")
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert r["answer"].startswith(opening) and "không cần báo trước" in r["answer"]
    assert {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d36-k1-e", "VBHN_18_2026#d36-k3"}


@pytest.mark.local_data
def test_asking_about_notice_after_abandonment_answers_the_notice_question(chain):
    q = "Công ty chấm dứt HĐLĐ vì nhân viên tự ý bỏ việc 05 ngày làm việc liên tục không có lý do chính đáng có phải báo trước không?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert r["answer"].startswith("**Công ty không phải báo trước.")
    assert {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d36-k1-e", "VBHN_18_2026#d36-k3"}


@pytest.mark.local_data
@pytest.mark.parametrize("period,article", [
    ("đang điều trị ốm đau theo chỉ định của bác sĩ", "k1"),
    ("đang nghỉ phép năm", "k2"), ("đang nghỉ việc riêng", "k2"),
    ("đang nuôi con dưới 12 tháng tuổi", "k3"),
])
def test_employer_protection_during_an_identified_period(chain, period, article):
    q = f"Người lao động {period} có được bảo vệ khỏi việc người sử dụng lao động đơn phương chấm dứt hợp đồng không?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert "không được đơn phương chấm dứt" in r["answer"]
    expected = {f"VBHN_18_2026#d37-{article}"}
    if article == "k1":
        expected.add("VBHN_18_2026#d36-k1-b")
        assert "khả năng lao động vẫn chưa hồi phục" in r["answer"]
    assert {c["chunk_id"] for c in r["citations"]} == expected


@pytest.mark.local_data
def test_employer_withdrawing_its_notice_does_not_require_the_contract_duration(chain):
    q = ("Công ty đã thông báo đơn phương chấm dứt hợp đồng rồi muốn rút lại trước khi hết thời hạn "
         "báo trước thì cần điều kiện gì?")
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert "thông báo bằng văn bản và được bên kia đồng ý" in r["answer"] and "cho người lao động" in r["answer"]
    assert not r["needs_clarification"] and [c["chunk_id"] for c in r["citations"]] == ["VBHN_18_2026#d38"]


@pytest.mark.local_data
@pytest.mark.parametrize("q,phrase,clauses", [
    ("HĐLĐ hết hạn có phải là căn cứ chấm dứt HĐLĐ không?", "gia hạn hợp đồng đến hết nhiệm kỳ", ["d34-k1", "d177-k4"]),
    ("Đã hoàn thành công việc theo hợp đồng lao động có là căn cứ chấm dứt HĐLĐ không?", "đã hoàn thành công việc", ["d34-k2"]),
    ("Công việc cụ thể theo HĐLĐ đã hoàn thành thì HĐLĐ có chấm dứt không?", "không phải chứng minh", ["d34-k2"]),
    ("Hai bên thỏa thuận chấm dứt HĐLĐ có được không?", "cùng đồng ý", ["d34-k3"]),
    ("Hai bên cùng thống nhất kết thúc HĐLĐ trước thời hạn thì pháp luật có công nhận không?", "ngày làm việc cuối", ["d34-k3"]),
    ("Người lao động bị kết án tù, không được hưởng án treo và không thuộc trường hợp được trả tự do thì HĐLĐ có chấm dứt không?", "khi bản án phạt tù có hiệu lực", ["d34-k4"]),
    ("Người nước ngoài bị trục xuất có là căn cứ chấm dứt HĐLĐ không?", "cơ quan nhà nước có thẩm quyền", ["d34-k5"]),
    ("Người lao động nước ngoài bị trục xuất theo quyết định có hiệu lực thì HĐLĐ xử lý thế nào?", "Hợp đồng chấm dứt", ["d34-k5"]),
    ("Người lao động mất tích thì HĐLĐ có chấm dứt không?", "Tòa án tuyên bố", ["d34-k6"]),
    ("Khi người sử dụng lao động là cá nhân chết thì HĐLĐ có chấm dứt hay không?", "khoản 7 Điều 34", ["d34-k7"]),
    ("Người lao động bị xử lý kỷ luật sa thải thì HĐLĐ có chấm dứt theo Điều 34 không?", "chứng minh được lỗi",
     ["d34-k8", "d125", "d122-k1-a", "d122-k1-d"]),
    ("Giấy phép lao động hết hiệu lực thì HĐLĐ của người nước ngoài xử lý thế nào?", "Khoản 12 Điều 34", ["d34-k12", "d156-k1"]),
])
def test_end_of_contract_is_not_contract_conversion_or_unilateral_termination(chain, q, phrase, clauses):
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert phrase in r["answer"] and [c["chunk_id"] for c in r["citations"]] == ["VBHN_18_2026#" + p for p in clauses]


@pytest.mark.local_data
def test_unsuccessful_probation_in_an_employment_contract_identifies_what_ends(chain):
    q = "Thử việc ghi trong HĐLĐ nhưng kết quả không đạt yêu cầu thì hợp đồng có chấm dứt không?"
    reply = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert "hợp đồng lao động chấm dứt" in reply["answer"] and "không cần báo trước" in reply["answer"]
    assert {s["chunk_id"] for s in reply["citations"]} == {"VBHN_18_2026#d34-k13", "VBHN_18_2026#d27-k1", "VBHN_18_2026#d27-k2"}


@pytest.mark.local_data
@pytest.mark.parametrize("benefit,article,rate", [
    ("trợ cấp thôi việc", 46, "1/2 tháng tiền lương"),
    ("trợ cấp mất việc làm", 47, "ít nhất bằng 02 tháng tiền lương"),
])
def test_statutory_allowance_rate_multiplies_the_compensable_years(chain, benefit, article, rate):
    q = f"Người lao động đã làm việc thường xuyên từ đủ 12 tháng, đủ điều kiện Điều {article} thì mức {benefit} cơ bản là bao nhiêu?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert all(x in r["answer"] for x in ("mỗi năm làm việc", rate, "bảo hiểm thất nghiệp", "06 tháng liền kề"))
    assert {c["chunk_id"] for c in r["citations"]} == {f"VBHN_18_2026#d{article}-k{i}" for i in (1, 2, 3)}


@pytest.mark.local_data
@pytest.mark.parametrize("condition,opening", [
    ("đủ điều kiện hưởng lương hưu", "**Không."), ("đủ tuổi nghỉ hưu", "Khoản 1 Điều 46"),
    ("chưa đủ điều kiện hưởng lương hưu", "Khoản 1 Điều 46"),
])
def test_pension_status_is_a_fact_in_a_severance_eligibility_question(chain, condition, opening):
    from rag.legal_calculator import BenefitCalculator
    q = f"Người lao động {condition} khi chấm dứt HĐLĐ có được hưởng trợ cấp thôi việc theo Điều 46 không?"
    assert BenefitCalculator.extract_and_calculate(q, {"gender": "female", "contribution_years": 22}) is None
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert r["answer"].startswith(opening) and "trợ cấp thôi việc" in r["answer"] and not r["needs_clarification"]
    assert [c["chunk_id"] for c in r["citations"]] == ["VBHN_18_2026#d46-k1"]


@pytest.mark.local_data
def test_settlement_period_after_the_contract_ends_answers_with_limits_and_exceptions(chain):
    q = "Sau khi HĐLĐ chấm dứt, thời hạn thông thường để hai bên thanh toán đầy đủ các khoản liên quan đến quyền lợi là bao lâu?"
    response = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert all(s in response["answer"] for s in ("14 ngày làm việc", "30 ngày", "thay đổi cơ cấu", "dịch bệnh nguy hiểm"))
    assert not response["needs_clarification"]
    assert {s["article"] for s in response["citations"]} == {"48"}


@pytest.mark.local_data
@pytest.mark.parametrize("question,asks_time", [
    ("Sau khi chấm dứt HĐLĐ, người sử dụng lao động có trách nhiệm gì đối với việc xác nhận thời gian đóng BHXH, bảo hiểm thất nghiệp và giấy tờ của người lao động?", False),
    ("Khi tôi nghỉ việc, công ty phải trả lại giấy tờ và chốt sổ BHXH trong bao lâu?", True),
])
def test_records_and_insurance_do_not_inherit_the_payment_deadline(chain, question, asks_time):
    reply = ChatService(chain=chain).ask(question, bypass_cache=True)
    assert all(s in reply["answer"] for s in ("bảo hiểm thất nghiệp", "bản chính", "bản sao", "chi phí sao và gửi"))
    assert ("14 ngày làm việc" in reply["answer"]) == asks_time
    if asks_time:
        assert "áp dụng cho việc thanh toán" in reply["answer"]
    ids = {"VBHN_18_2026#d48-k3-a", "VBHN_18_2026#d48-k3-b"}
    if asks_time:
        ids.add("VBHN_18_2026#d48-k1")
    assert {c["chunk_id"] for c in reply["citations"]} == ids


@pytest.mark.local_data
def test_invalidity_authority_and_evidence_follow_the_legal_instrument(chain):
    q = ("HĐLĐ có toàn bộ nội dung vi phạm pháp luật hoặc công việc đã giao kết là công việc pháp luật cấm "
         "thì hợp đồng vô hiệu ở mức nào và ai có thẩm quyền tuyên vô hiệu?")
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert all(x in r["answer"] for x in ("vô hiệu toàn bộ", "Tòa án nhân dân", "khoản 2 Điều 51"))
    assert {s["chunk_id"] for s in r["citations"]} == {
        "VBHN_18_2026#d49-k1-a", "VBHN_18_2026#d49-k1-c", "VBHN_18_2026#d50", "VBHN_18_2026#d51-k2"}
    ids = ["VBHN_18_2026#d50", "VBHN_18_2026#d87"]
    candidates = [chain.context_builder._get_chunk_by_id(cid) for cid in ids]
    def eligible(question):
        return [c["chunk_id"] for c in chain._eligible_candidates(candidates, question)]
    assert eligible(q) == ids[:1]
    assert eligible("Ai có quyền tuyên bố thỏa ước lao động tập thể vô hiệu?") == ids[1:]
    assert eligible("Ai có quyền tuyên bố HĐLĐ và thỏa ước lao động tập thể vô hiệu?") == ids
    assert eligible("Điều 87 có nói về thẩm quyền tuyên HĐLĐ vô hiệu hay không?") == ids


@pytest.mark.local_data
def test_workplace_representatives_are_identified_by_the_definition_and_formation_rules(chain):
    q = "Tổ chức đại diện người lao động đang tư vấn cho đoàn viên. Tổ chức đại diện người lao động tại cơ sở bao gồm những tổ chức nào?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert all(s in r["answer"] for s in ("1. **Công đoàn cơ sở", "2. **Tổ chức của người lao động tại doanh nghiệp", "cấp đăng ký"))
    assert {c["chunk_id"] for c in r["citations"]} == {f"VBHN_18_2026#{p}" for p in ("d3-k3", "d170-k1", "d170-k2", "d172-k1")}


@pytest.mark.local_data
def test_prohibited_interference_includes_economic_pressure_and_discrimination_between_organizations(chain):
    q = "Những hành vi nào bị nghiêm cấm đối với người sử dụng lao động liên quan đến tổ chức đại diện người lao động?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert all(s in r["answer"] for s in ("1. **Phân biệt", "2. **Can thiệp", "hỗ trợ tài chính", "phân biệt đối xử giữa các tổ chức"))
    assert {c["chunk_id"] for c in r["citations"]} == {f"VBHN_18_2026#d175-k{i}" for i in ("1", "1-a", "1-b", "1-c", "1-d", "2")}


@pytest.mark.local_data
@pytest.mark.parametrize("question,required,absent", [
    ("Doanh nghiệp phá sản thì tài sản của tổ chức đại diện người lao động xử lý thế nào?",
     {"VBHN_18_2026#d174-k1-g", "VBHN_18_2026#d172-k2", "VBHN_90_2025#d32-k1"}, set()),
    ("Công ty giải thể thì quỹ của tổ chức công đoàn cơ sở xử lý thế nào?",
     {"VBHN_90_2025#d31-k1-c", "VBHN_90_2025#d32-k1"}, {"VBHN_18_2026#d172-k2"}),
    ("Ai được tổ chức đình công?", {"VBHN_18_2026#d198", "VBHN_18_2026#d199-k1", "VBHN_18_2026#d199-k2"}, set()),
])
def test_organization_type_and_right_holder_control_legal_sources(chain, question, required, absent):
    reply = ChatService(chain=chain).ask(question, bypass_cache=True, update_memory=False)
    ids = {citation["chunk_id"] for citation in reply["citations"]}
    assert required <= ids and not (absent & ids)
    assert reply["is_fully_grounded"] and question not in reply["answer"]


@pytest.mark.local_data
def test_joining_a_worker_organization_distinguishes_worker_choice_from_registration(chain):
    q = "Quyền gia nhập của người lao động vào tổ chức của người lao động tại doanh nghiệp được thực hiện như thế nào?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert all(s in r["answer"] for s in ("gia nhập", "cấp đăng ký", "không được buộc"))
    assert {c["chunk_id"] for c in r["citations"]} == {f"VBHN_18_2026#{p}" for p in ("d170-k2", "d172-k1", "d170-k1", "d175-k1-a")}


@pytest.mark.local_data
def test_workplace_resources_distinguish_employer_duties_from_bargained_equipment(chain):
    q = "Trách nhiệm hỗ trợ địa điểm, phương tiện làm việc cho tổ chức đại diện người lao động là gì?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert all(x in r["answer"] for x in ("bố trí nơi làm việc", "cung cấp thông tin", "thương lượng tập thể"))
    assert {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d178-k7", "VBHN_18_2026#d67-k5"}
    from rag.conversational import fold_vietnamese
    from rag.worker_representation import representation_rule
    q = "Công đoàn đang tham gia đối thoại tại nơi làm việc. Doanh nghiệp bị cấm làm những gì khi tuyển dụng người chưa thành niên?"
    assert representation_rule(fold_vietnamese(q), q) is None


@pytest.mark.local_data
def test_worker_leadership_eligibility_is_available_without_model_generation(chain):
    q = "Điều kiện đối với thành viên Ban lãnh đạo tổ chức của người lao động tại doanh nghiệp?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert all(x in r["answer"] for x in ("bầu ban lãnh đạo", "người lao động Việt Nam", "truy cứu", "xóa án tích", "quyền sở hữu"))
    assert [c["chunk_id"] for c in r["citations"]] == ["VBHN_18_2026#d173-k2"]


@pytest.mark.local_data
@pytest.mark.parametrize("requested,needs_dialogue", [
    ("đối thoại và thương lượng tập thể", True), ("thương lượng tập thể", False),
])
def test_bargaining_request_has_its_own_threshold_even_in_a_dialogue_scenario(chain, requested, needs_dialogue):
    q = ("Các bên đang chuẩn bị một cuộc đối thoại tại nơi làm việc. "
         f"Quyền yêu cầu {requested} của tổ chức đại diện người lao động?")
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert all(s in r["answer"] for s in ("thành viên tối thiểu", "nhiều thành viên nhất", "tự nguyện kết hợp"))
    assert ("phải tổ chức đối thoại" in r["answer"]) == needs_dialogue
    ids = {c["chunk_id"] for c in r["citations"]}
    assert {"VBHN_18_2026#d68-k2", "VBHN_18_2026#d68-k3"} <= ids
    assert ("VBHN_18_2026#d63-k2-b" in ids) == needs_dialogue


@pytest.mark.local_data
def test_compulsory_dialogue_includes_its_controlling_rule_and_each_of_the_seven_events(chain):
    q = "Những trường hợp vụ việc cụ thể nào bắt buộc NSDLĐ phải tổ chức đối thoại?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert all(s in r["answer"] for s in ("quy chế đánh giá", "lý do kinh tế", "phương án sử dụng",
        "thang lương", "quy chế thưởng", "nội quy lao động", "Tạm đình chỉ", "mỗi năm một lần", "các bên yêu cầu"))
    assert not r["needs_clarification"] and r["is_fully_grounded"]
    assert {f"VBHN_18_2026#{s}" for s in ("d63-k2-c", "d36-k1-a", "d42-k6", "d44-k2", "d93-k3",
            "d104-k2", "d118-k3", "d128-k1")} <= {c["chunk_id"] for c in r["citations"]}


@pytest.mark.local_data
def test_dialogue_participants_include_nonmembers_and_the_employers_legal_representative(chain):
    q = "Thành phần tham gia đối thoại tại nơi làm việc gồm những ai?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert all(x in r["answer"] for x in ("ít nhất 03 người", "người đại diện theo pháp luật", "tự chọn người đại diện", "tỷ lệ thành viên"))
    assert {"ND_145_2020#d37-k1", "ND_145_2020#d38-k1", "ND_145_2020#d38-k2-b"} <= {c["chunk_id"] for c in r["citations"]}


@pytest.mark.local_data
def test_dialogue_context_keeps_the_question_about_bargaining(chain):
    q = "Các bên đang chuẩn bị một cuộc đối thoại tại nơi làm việc. Thương lượng tập thể là gì và nhằm mục đích gì?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert all(s in r["answer"] for s in ("một hoặc nhiều", "1. Xác lập", "2. Quy định", "3. Xây dựng"))
    assert {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d65"}


@pytest.mark.local_data
@pytest.mark.parametrize("question,source,phrase", [
    ("Doanh nghiệp có bắt buộc tổ chức đối thoại tại nơi làm việc không?", "VBHN_18_2026#d63-k2-a", "mỗi năm một lần"),
    ("Ngoài các trường hợp bắt buộc, hai bên có được đối thoại không?", "VBHN_18_2026#d63-k3", "chủ động đối thoại"),
    ("Khi nào được tổ chức đối thoại theo yêu cầu của một bên?", "ND_145_2020#d40-k1-b", "30%"),
    ("Ai bố trí địa điểm cho đối thoại tại nơi làm việc?", "ND_145_2020#d37-k3-b", "Người sử dụng lao động"),
])
def test_dialogue_questions_select_the_rule_for_the_actual_request(chain, question, source, phrase):
    reply = ChatService(chain=chain).ask(question, bypass_cache=True, update_memory=False)
    assert phrase in reply["answer"]
    assert source in {cite["chunk_id"] for cite in reply["citations"]}
    assert reply["is_fully_grounded"]


@pytest.mark.local_data
def test_collective_bargaining_distinguishes_who_sets_the_number_and_who_names_the_delegates(chain):
    q = "Số người tham gia thương lượng tập thể của hai bên có bắt buộc ngang nhau không?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert "cùng thỏa thuận số người" in r["answer"] and "tự chọn những người cụ thể" in r["answer"]
    assert {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d69-k1", "VBHN_18_2026#d69-k2"}


@pytest.mark.local_data
def test_bargaining_council_distinguishes_applicant_from_decision_maker(chain):
    r = ChatService(chain=chain).ask("Cơ quan nào có thẩm quyền thành lập hội đồng thương lượng tập thể?", bypass_cache=True)
    assert "Ủy ban nhân dân cấp tỉnh quyết định thành lập" in r["answer"] and "nhiều tỉnh" in r["answer"]
    assert {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d73-k1", "VBHN_18_2026#d73-k2"}


@pytest.mark.local_data
@pytest.mark.parametrize("question,authority,required", [
    ("Ai quyết định thành lập Hội đồng trọng tài lao động?", "Chủ tịch Ủy ban nhân dân cấp tỉnh", "VBHN_18_2026#d185-k1"),
    ("Nếu hai trọng tài viên không thống nhất chọn được Trưởng Ban trọng tài, ai chọn?", "Chủ tịch Hội đồng trọng tài lao động", "ND_145_2020#d102-k2"),
])
def test_arbitration_appointments_use_the_authority_for_the_specific_role(chain, question, authority, required):
    r = ChatService(chain=chain).ask(question, bypass_cache=True)
    assert authority in r["answer"] and r["is_fully_grounded"]
    excerpt = next(c["excerpt"] for c in r["citations"] if c["chunk_id"] == required)
    assert authority in excerpt and "thongtinchinhphu@" not in excerpt


@pytest.mark.local_data
@pytest.mark.parametrize("question,article,phrase", [
    ("Tranh chấp lao động cá nhân đang được trọng tài giải quyết có được đồng thời khởi kiện ra Tòa không?", "189", "07 ngày làm việc"),
    ("Tranh chấp lao động tập thể về quyền mà công ty không thi hành quyết định của Ban trọng tài thì có thể khởi kiện không?", "193", "có quyền yêu cầu Tòa án"),
    ("Tranh chấp lao động tập thể về lợi ích đang yêu cầu trọng tài thì có thể đồng thời yêu cầu Tòa án không?", "195", "tổ chức đại diện người lao động không được đình công"),
])
def test_arbitration_and_court_keep_dispute_types_and_deadlines_separate(chain, question, article, phrase):
    r = ChatService(chain=chain).ask(question, bypass_cache=True)
    assert phrase in r["answer"] and r["is_fully_grounded"]
    expected = {"195", "197"} if article == "195" else {article}
    assert {c["article"] for c in r["citations"]} == expected


@pytest.mark.local_data
def test_company_agreement_requires_a_strict_majority_of_the_whole_workforce(chain):
    q = "Công ty tôi có 100 người lao động. Bao nhiêu người phải đồng ý để ký thỏa ước lao động tập thể doanh nghiệp?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert all(t in r["answer"] for t in ("trên 50%", "toàn bộ người lao động", "chưa đủ", "51 người"))
    assert {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d76-k1"}


@pytest.mark.local_data
@pytest.mark.parametrize("period,recipient,other", [
    ("Hiện nay", "cấp xã", "cấp huyện"),
    ("Tháng 2/2025", "cấp huyện", "cấp xã"),
])
def test_strike_notice_uses_the_recipient_in_office_at_event_time(chain, period, recipient, other):
    question = f"{period}, phải báo trước việc đình công cho ai, bao nhiêu ngày?"
    result = ChatService(chain=chain).ask(question, bypass_cache=True)
    assert result["is_fully_grounded"] and not result["needs_clarification"]
    assert "05 ngày làm việc trước ngày bắt đầu đình công" in result["answer"]
    assert recipient in result["answer"] and other not in result["answer"]


@pytest.mark.local_data
def test_midterm_labor_arbitrator_only_serves_the_remainder(chain):
    result = ChatService(chain=chain).ask("Nhiệm kỳ của trọng tài viên lao động khi được bổ sung giữa nhiệm kỳ là bao lâu?", bypass_cache=True)
    assert "phần thời gian còn lại" in result["answer"] and "05 năm" in result["answer"]
    assert {c["chunk_id"] for c in result["citations"]} == {"VBHN_18_2026#d185-k1", "ND_145_2020#d99-k4"}


@pytest.mark.local_data
@pytest.mark.parametrize("entity,expected,other", [
    ("Ban trọng tài lao động", "03 người", "15 trọng tài viên"),
    ("Hội đồng trọng tài lao động", "15 trọng tài viên", "03 người"),
])
def test_arbitration_membership_depends_on_which_body_is_asked_about(chain, entity, expected, other):
    result = ChatService(chain=chain).ask(f"{entity} gồm bao nhiêu người?", bypass_cache=True)
    assert expected in result["answer"] and other not in result["answer"]
    assert result["is_fully_grounded"]


@pytest.mark.local_data
@pytest.mark.parametrize("injury,days,point", [
    ("bị thương nhẹ", "04 ngày", "a"),
    ("làm một công nhân bị thương nặng", "07 ngày", "b"),
    ("làm từ 02 người lao động bị thương nặng trở lên", "20 ngày", "c"),
    ("làm chết người", "30 ngày", "d"),
])
def test_investigation_time_is_bound_to_injury_severity(chain, injury, days, point):
    result = ChatService(chain=chain).ask(f"Thời hạn điều tra vụ tai nạn lao động {injury} là bao lâu?", bypass_cache=True)
    assert result["is_fully_grounded"] and days in result["answer"] and "công bố biên bản" in result["answer"]
    assert f"L_84_2015#d35-k6-{point}" in {c["chunk_id"] for c in result["citations"]}
    if point in ("b", "c"):
        assert result["answer"].count(days) == 2 and "một lần" in result["answer"]


@pytest.mark.local_data
def test_options_after_collective_interest_mediation_need_consent_for_arbitration(chain):
    question = "Hòa giải không thành trong tranh chấp tập thể về lợi ích thì bên người lao động còn quyền gì?"
    result = ChatService(chain=chain).ask(question, bypass_cache=True)
    assert result["is_fully_grounded"]
    assert all(part in result["answer"] for part in ("hai bên đồng thuận", "là bên tranh chấp", "Hội đồng đang giải quyết"))
    assert {"VBHN_18_2026#d196-k3", "VBHN_18_2026#d197-k1"} <= {c["chunk_id"] for c in result["citations"]}


@pytest.mark.local_data
def test_strike_vote_uses_people_consulted_not_the_company_headcount(chain):
    q = ("Doanh nghiệp có 100 người lao động. Khi lấy ý kiến đình công của 10 thành viên ban lãnh đạo các tổ "
         "chức đại diện tham gia thương lượng, cần bao nhiêu người đồng ý?")
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert all(s in r["answer"] for s in ("trên 50% số người được lấy ý kiến", "6 người", "quyết định đình công bằng văn bản"))
    assert {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d201-k1", "VBHN_18_2026#d202-k1"}


@pytest.mark.local_data
def test_strike_decision_lists_each_required_item(chain):
    r = ChatService(chain=chain).ask("Quyết định đình công phải ghi những gì?", bypass_cache=True)
    assert r["is_fully_grounded"]
    assert all(number in r["answer"] for number in ("1. Kết quả", "2. Thời điểm", "3. Phạm vi", "4. Yêu cầu", "5. Họ tên"))
    assert "địa chỉ liên hệ" in r["answer"]
    assert {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d202-k2"}


@pytest.mark.local_data
def test_court_hearing_on_strike_uses_two_procedural_deadlines(chain):
    r = ChatService(chain=chain).ask("Sau khi Tòa án nhận đơn yêu cầu xét tính hợp pháp của cuộc đình công thì bao lâu phải mở phiên họp?", bypass_cache=True)
    assert r["is_fully_grounded"] and r["answer"].count("05 ngày làm việc") == 2
    assert "Kể từ ngày Tòa án nhận đơn" in r["answer"] and "Kể từ ngày ra quyết định" in r["answer"]
    assert {c["chunk_id"] for c in r["citations"]} == {"VBHN_99_2025#d410-k2", "VBHN_99_2025#d410-k3"}


@pytest.mark.local_data
@pytest.mark.parametrize("question,individual", [
    ("Tranh chấp lao động gồm những loại nào?", True),
    ("Tranh chấp lao động tập thể được phân thành mấy loại?", False),
])
def test_labor_dispute_classification_respects_scope(chain, question, individual):
    r = ChatService(chain=chain).ask(question, bypass_cache=True)
    assert r["is_fully_grounded"] and ("chấp lao động cá nhân" in r["answer"]) == individual
    assert all(label in r["answer"] for label in ("**về quyền**", "**về lợi ích**"))
    assert {c["article"] for c in r["citations"]} == {"179"}


@pytest.mark.local_data
def test_referral_of_collective_interest_dispute_requires_consent_after_conciliation(chain):
    q = "Khi nào các bên có thể yêu cầu Hội đồng trọng tài lao động giải quyết tranh chấp tập thể về lợi ích?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert r["is_fully_grounded"] and all(s in r["answer"] for s in ("đồng thuận", "hòa giải trước", "30 ngày"))
    assert {c["article"] for c in r["citations"]} == {"195", "197"}


@pytest.mark.local_data
@pytest.mark.parametrize("question,phrase,ids", [
    ("Tôi không tham gia đình công nhưng phải ngừng việc. Công ty có trả lương cho tôi không?",
     "không được thấp hơn mức lương tối thiểu", {"d207-k1", "d99-k2"}),
    ("Những người tham gia đình công có được trả lương không?",
     "trừ khi các bên có thỏa thuận khác", {"d207-k2"}),
])
def test_strike_pay_follows_participation(chain, question, phrase, ids):
    r = ChatService(chain=chain).ask(question, bypass_cache=True)
    assert r["is_fully_grounded"] and phrase in r["answer"]
    assert {c["chunk_id"].split("#")[1] for c in r["citations"]} == ids


@pytest.mark.local_data
def test_sanction_replacement_includes_all_transition_rules(chain):
    q = "Nghị định 12/2022/NĐ-CP xử phạt về lao động còn hiệu lực hiện nay không?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert r["is_fully_grounded"] and "10/09/2026" in r["answer"]
    assert all(t in r["answer"] for t in ("đã kết thúc", "vẫn đang diễn ra", "ban hành quyết định xử phạt"))
    assert {c["chunk_id"] for c in r["citations"]} == {f"ND_283_2026#{part}" for part in
                                                        ("d66-k1", "d66-k4", "d67-k1", "d67-k2", "d67-k3")}


@pytest.mark.local_data
@pytest.mark.parametrize("question,articles,phrase", [
    ("Có phải lập biên bản và công bố kết quả đối thoại tại nơi làm việc không?", {"39", "40", "41"}, "03 ngày làm việc"),
    ("Đối thoại định kỳ tại nơi làm việc phải công khai những gì?", {"39"}, "nội dung chính"),
    ("Đối thoại về việc tạm đình chỉ công việc có phải lập biên bản không?", {"41"}, "trao đổi bằng văn bản"),
])
def test_workplace_dialogue_records_are_distinct_from_collective_bargaining(chain, question, articles, phrase):
    r = ChatService(chain=chain).ask(question, bypass_cache=True)
    assert r["is_fully_grounded"] and phrase in r["answer"]
    assert {c["article"] for c in r["citations"]} == articles
    assert all(c["chunk_id"].startswith("ND_145_2020#") for c in r["citations"])


@pytest.mark.local_data
def test_foreign_employer_does_not_change_currency_rule_for_vietnamese_worker(chain):
    r = ChatService(chain=chain).ask("Công ty nước ngoài có được trả lương bằng USD cho người lao động là công dân Việt Nam không?", bypass_cache=True)
    assert r["is_fully_grounded"] and r["answer"].startswith("Không.")
    assert "tiền lương thực trả đều phải bằng đồng Việt Nam" in r["answer"]
    assert {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d95-k2"}


@pytest.mark.local_data
def test_goods_cannot_replace_payment_of_wages(chain):
    r = ChatService(chain=chain).ask("Xưởng có thể trả lương bằng chính sản phẩm của xưởng không?", bypass_cache=True)
    assert r["is_fully_grounded"] and "tài khoản ngân hàng cá nhân" in r["answer"]
    assert "ép người lao động" in r["answer"] and {c["article"] for c in r["citations"]} == {"94", "96"}


@pytest.mark.local_data
def test_relationship_alone_does_not_authorize_receiving_pay(chain):
    r = ChatService(chain=chain).ask("Em không thể trực tiếp nhận lương. Công ty có thể giao tiền lương cho người nhà của em không?", bypass_cache=True)
    assert r["is_fully_grounded"] and "đã ủy quyền hợp pháp" in r["answer"]
    assert "chưa được ủy quyền" in r["answer"] and {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d94-k1"}


@pytest.mark.local_data
def test_wage_statement_scope_is_the_information_disclosed(chain):
    question = "Mỗi kỳ trả lương, công ty phải ghi những nội dung gì trên bảng kê, kể cả khi có khoản khấu trừ?"
    r = ChatService(chain=chain).ask(question, bypass_cache=True)
    assert r["is_fully_grounded"] and all(x in r["answer"] for x in ("làm thêm giờ", "ban đêm", "nội dung và số tiền bị khấu trừ"))
    assert {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d95-k3"}


@pytest.mark.local_data
@pytest.mark.parametrize("form,clause,phrase", [("tháng", 2, "nửa tháng"), ("tuần", 1, "15 ngày"), ("sản phẩm", 3, "tạm ứng")])
def test_pay_schedule_only_gives_the_requested_pay_basis(chain, form, clause, phrase):
    r = ChatService(chain=chain).ask(f"Tôi hưởng lương theo {form}. Kỳ hạn trả lương được quy định thế nào?", bypass_cache=True)
    assert r["is_fully_grounded"] and phrase in r["answer"]
    assert {c["chunk_id"] for c in r["citations"]} == {f"VBHN_18_2026#d97-k{clause}"}


@pytest.mark.local_data
def test_compensation_for_delayed_salary_uses_the_relevant_clause_once(chain):
    q = "Người sử dụng lao động chậm trả lương từ 15 ngày trở lên thì phải bồi thường cho người lao động như thế nào?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert r["is_fully_grounded"] and "lãi suất huy động tiền gửi" in r["answer"]
    assert "Lưu ý đối chiếu bắt buộc" not in r["answer"] and {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d97-k4"}


@pytest.mark.local_data
def test_piecework_spanning_months_gives_both_payment_agreement_and_monthly_advance(chain):
    q = "Công việc của tôi hưởng lương theo sản phẩm và kéo dài nhiều tháng. Công ty chi trả tiền lương thế nào?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert r["is_fully_grounded"] and all(t in r["answer"] for t in ("thỏa thuận", "hằng tháng", "khối lượng"))
    assert {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d97-k3"}


@pytest.mark.local_data
def test_piece_rate_minimum_compares_normal_hours_not_total_monthly_income(chain):
    q = "Tôi hưởng lương theo sản phẩm. Có cần đối chiếu thu nhập thực tế trong tháng với lương tối thiểu vùng không?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert all(s in r["answer"] for s in ("thời giờ làm việc bình thường", "chia", "lương làm thêm", "mức tối thiểu giờ"))
    assert r["is_fully_grounded"] and {c["chunk_id"] for c in r["citations"]} == {f"ND_293_2025#d4-k3{s}" for s in ("", "-a", "-b")}


@pytest.mark.local_data
def test_definition_of_minimum_wage_includes_its_statutory_reference_worker(chain):
    r = ChatService(chain=chain).ask("Mức lương tối thiểu là gì và có ý nghĩa gì đối với người lao động?", bypass_cache=True)
    assert all(t in r["answer"] for t in ("giản đơn nhất", "điều kiện lao động bình thường", "mức sống tối thiểu", "theo giờ"))
    assert r["is_fully_grounded"] and {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d91-k1", "VBHN_18_2026#d91-k2", "VBHN_18_2026#d90-k2"}


@pytest.mark.local_data
def test_contract_wage_floor_is_stated_once(chain):
    q = "Lương theo chức danh ghi trong hợp đồng có được thấp hơn lương tối thiểu không?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert r["is_fully_grounded"] and r["answer"].count("thấp hơn") == 1
    assert {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d90-k2"}


@pytest.mark.local_data
def test_bonus_used_to_top_up_minimum_wage_does_not_trigger_tet_bonus_overview(chain):
    q = "Công ty có được cộng phụ cấp và tiền thưởng cho đủ mức lương tối thiểu vùng không?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert "không được lấy tiền thưởng" in r["answer"] and "Tết" not in r["answer"]
    assert r["is_fully_grounded"] and {c["article"] for c in r["citations"]} == {"90", "4"}


@pytest.mark.local_data
def test_vocational_training_premium_depends_on_existing_commitments(chain):
    q = "Tôi đã học nghề. Công ty có phải trả cao hơn lương tối thiểu vùng ít nhất 7% không?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert "không bắt buộc" in r["answer"] and "tiếp tục thực hiện cam kết" in r["answer"]
    assert "hai bên có thỏa thuận khác" in r["answer"] and r["is_fully_grounded"]
    assert {c["chunk_id"] for c in r["citations"]} == {"ND_293_2025#d5-k4", "VBHN_18_2026#d90-k2"}


@pytest.mark.local_data
@pytest.mark.parametrize("rate,phrase", [("85", "chưa đủ để kết luận"), ("80", "thấp hơn mức luật cho phép")])
def test_probation_percentage_and_regional_floor_are_distinct(chain, rate, phrase):
    q = f"Trong thời gian thử việc, lương chính thức bằng mức lương tối thiểu vùng. Trả lương thử việc {rate}% lương của công việc có vi phạm không?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert r["is_fully_grounded"] and phrase in r["answer"] and "ít nhất" in r["answer"]
    assert "VBHN_18_2026#d26" in {c["chunk_id"] for c in r["citations"]}
    if rate == "85":
        assert "hợp đồng thử việc riêng" in r["answer"] and "hình thức trả lương" in r["answer"]


@pytest.mark.local_data
@pytest.mark.parametrize("region", ["II", "IV"])
def test_minimum_wage_follows_working_branch_even_if_headquarters_is_named_last(chain, region):
    q = f"Tôi làm việc thường xuyên tại chi nhánh ở Vùng {region}, trụ sở chính tại Vùng I. Lương tối thiểu theo vùng nào?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert f"áp dụng mức lương tối thiểu Vùng {region}" in r["answer"] and r["is_fully_grounded"]
    assert {c["chunk_id"] for c in r["citations"]} == {"ND_293_2025#d3-k3-b"}


@pytest.mark.local_data
def test_unapproved_donation_and_union_charges_do_not_trigger_wage_delay(chain):
    q = "Công ty có được tự trừ lương để đóng quỹ từ thiện và quỹ công đoàn khi nhân viên chưa đồng ý không?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert r["is_fully_grounded"] and not r["needs_clarification"]
    assert all(s in r["answer"] for s in ("tự quyết định", "2% quỹ tiền lương", "Đoàn viên đóng đoàn phí"))
    assert {c["article"] for c in r["citations"]} == {"94", "102", "29"}


@pytest.mark.local_data
@pytest.mark.parametrize("period,point,phrase", [("14 ngày trở xuống", "a", "14 ngày làm việc trở xuống"),
                                                ("18 ngày làm việc", "b", "14 ngày đầu tiên")])
def test_outage_pay_floor_uses_working_day_threshold(chain, period, point, phrase):
    q = f"Công ty bị mất điện, không do lỗi của công ty. Tôi phải ngừng việc {period} thì tiền lương ngừng việc thế nào?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert r["is_fully_grounded"] and phrase in r["answer"] and "mức lương tối thiểu" in r["answer"]
    assert f"VBHN_18_2026#d99-k3-{point}" in [c["chunk_id"] for c in r["citations"]]


@pytest.mark.local_data
@pytest.mark.parametrize("cause,clause,phrase", [
    ("do lỗi của công ty", 1, "trả đủ tiền lương theo hợp đồng"),
    ("không do lỗi công ty mà do lỗi của tôi", 2, "khác trong cùng đơn vị"),
])
def test_outage_pay_depends_on_whose_fault_caused_it(chain, cause, clause, phrase):
    q = f"Xưởng bị mất điện {cause}. Mọi người phải ngừng việc 3 ngày làm việc thì lương ngừng việc thế nào?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert r["is_fully_grounded"] and phrase in r["answer"]
    assert {c["chunk_id"] for c in r["citations"]} == {f"VBHN_18_2026#d99-k{clause}"}


@pytest.mark.local_data
def test_wage_fine_as_discipline_only_cites_the_prohibition(chain):
    q = "Công ty có quyền cắt giảm tiền lương của nhân viên thay cho việc xử lý kỷ luật không?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert r["is_fully_grounded"] and "không được phạt tiền hoặc cắt lương" in r["answer"]
    assert {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d127-k2"}


@pytest.mark.local_data
def test_deposit_from_first_salary_does_not_imply_confiscated_documents(chain):
    q = "Công ty đòi đặt cọc để thực hiện HĐLĐ bằng cách trích từ tháng lương đầu. Như vậy có đúng pháp luật không?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert "không được trích tiền từ lương" in r["answer"] and r["is_fully_grounded"]
    assert {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d17-k2"}


@pytest.mark.local_data
@pytest.mark.parametrize("question", [
    "Thời gian làm thêm giờ trong năm có được cộng dồn vào quỹ thời gian làm việc để tính số ngày nghỉ hằng năm không?",
    "Nếu tôi tăng ca 8 giờ thì có được thêm một ngày phép năm không?",
])
def test_overtime_hours_do_not_convert_to_statutory_annual_leave(chain, question):
    reply = ChatService(chain=chain).ask(question, bypass_cache=True)
    assert reply["is_fully_grounded"] and "không tự làm tăng số ngày phép" in reply["answer"]
    assert "số tháng làm việc thực tế" in reply["answer"] and "150%" not in reply["answer"]
    assert {c["article"] for c in reply["citations"]} == {"113", "114", "66"}


@pytest.mark.local_data
def test_normal_day_and_week_limits_use_only_the_ordinary_scheduling_provisions(chain):
    q = "Thời giờ làm việc bình thường tối đa là bao nhiêu giờ trong một ngày và trong một tuần?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert all(item in r["answer"] for item in ("8 giờ mỗi ngày", "48 giờ mỗi tuần", "10 giờ trong một ngày"))
    assert {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d105-k1", "VBHN_18_2026#d105-k2"}
    assert "ban đêm" not in r["answer"]


@pytest.mark.local_data
def test_weekly_schedule_fact_applies_before_giving_the_daily_limit(chain):
    r = ChatService(chain=chain).ask("Công ty quy định thời giờ làm việc theo tuần thì một ngày được làm tối đa bao nhiêu?",
                                     bypass_cache=True)
    assert "10 giờ trong một ngày" in r["answer"] and "8 giờ mỗi ngày" not in r["answer"]
    assert {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d105-k2"}


@pytest.mark.local_data
def test_hazardous_work_is_subject_to_the_applicable_exposure_time_limit(chain):
    q = "Công việc đặc biệt nặng nhọc, độc hại, nguy hiểm có giới hạn riêng về thời giờ làm việc bình thường không?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert r["is_fully_grounded"] and "phải giới hạn thời gian" in r["answer"] and "quy chuẩn kỹ thuật quốc gia" in r["answer"]
    assert {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d105-k3"}


@pytest.mark.local_data
def test_unused_leave_wage_base_uses_the_previous_month(chain):
    q = "Khi thôi việc tôi còn 4 ngày phép. Công ty căn cứ tiền lương của tháng nào để thanh toán?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert r["is_fully_grounded"] and "tháng liền trước" in r["answer"] and "nhân với số ngày phép" in r["answer"]
    assert {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d113-k3", "ND_145_2020#d67-k3", "ND_145_2020#d54-k1-a3"}
    assert "12 ngày làm việc" not in r["answer"]


@pytest.mark.local_data
def test_outstanding_leave_while_still_employed_is_not_a_termination_payout(chain):
    q = "Tôi vẫn đang làm ở công ty, chưa nghỉ việc và còn 4 ngày phép năm. Công ty có bắt buộc đổi ra tiền cho tôi không?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert r["is_fully_grounded"] and "không bắt buộc phải đổi" in r["answer"] and "tháng liền trước" not in r["answer"]
    assert {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d113-k3", "VBHN_18_2026#d113-k4"}


@pytest.mark.local_data
def test_first_condition_for_overtime_is_consent_not_wage_rates(chain):
    q = "Điều kiện tiên quyết để doanh nghiệp huy động nhân viên làm thêm giờ là gì?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert r["is_fully_grounded"] and "thời gian, địa điểm và công việc làm thêm" in r["answer"]
    assert all(s in r["answer"] for s in ("quốc phòng", "vẫn được từ chối", "tính mạng"))
    assert {c["article"] for c in r["citations"]} == {"107", "108", "59"}
    assert "150%" not in r["answer"]


@pytest.mark.local_data
@pytest.mark.parametrize("work,clause,answer", [
    ("ngày làm việc bình thường", 1, "tối đa 4 giờ"),
    ("ngày nghỉ hằng tuần", 4, "12 giờ trong một ngày"),
    ("một ngày khi làm việc bán thời gian", 3, "12 giờ trong một ngày"),
])
def test_daily_overtime_limit_uses_the_relevant_working_arrangement(chain, work, clause, answer):
    q = f"Số giờ làm thêm tối đa trong {work} là bao nhiêu?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert r["is_fully_grounded"] and answer in r["answer"] and "150%" not in r["answer"]
    assert f"ND_145_2020#d60-k{clause}" in {c["chunk_id"] for c in r["citations"]}


@pytest.mark.local_data
@pytest.mark.parametrize("period,phrase,point", [("tháng", "40 giờ", "b"), ("năm", "200 giờ", "c")])
def test_ordinary_overtime_limit_comes_before_exception_and_excludes_pay(chain, period, phrase, point):
    q = f"Trong điều kiện bình thường, giới hạn tổng số giờ làm thêm trong một {period} là bao nhiêu giờ?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert r["is_fully_grounded"] and phrase in r["answer"].split("\n")[0]
    assert f"VBHN_18_2026#d107-k2-{point}" in {c["chunk_id"] for c in r["citations"]}
    assert "150%" not in r["answer"] and (period == "tháng" or "300 giờ" in r["answer"])


@pytest.mark.local_data
@pytest.mark.parametrize("question", [
    "Công ty muốn huy động làm thêm ngày thường thì điều kiện về sự đồng ý và giới hạn theo ngày, theo tháng là gì?",
    "Doanh nghiệp có được huy động làm thêm 80 giờ trong một tháng nếu người lao động đồng ý?",
])
def test_overtime_conditions_cite_the_exact_points_for_consent_monthly_and_yearly_limits(chain, question):
    result = ChatService(chain=chain).ask(question, bypass_cache=True)
    points = {c["chunk_id"] for c in result["citations"]}
    assert {f"VBHN_18_2026#d107-k2-{point}" for point in "abc"} <= points
    assert "40 giờ" in result["answer"] and "200 giờ" in result["answer"]


@pytest.mark.local_data
def test_300_overtime_hours_includes_government_defined_sectors(chain):
    q = "Những ngành nào được tổ chức làm thêm từ trên 200 giờ đến 300 giờ trong một năm?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert all(s in r["answer"] for s in ("gia công xuất khẩu", "dịch vụ công", "giáo dục nghề nghiệp", "44 giờ/tuần", "40 giờ"))
    assert r["is_fully_grounded"] and {c["article"] for c in r["citations"]} == {"107", "61"}


@pytest.mark.local_data
def test_more_than_200_overtime_hours_require_notice_to_relevant_provinces(chain):
    q = "Khi tổ chức làm thêm trên 200 giờ đến 300 giờ trong một năm công ty phải xin phép hay chỉ cần thông báo?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert r["is_fully_grounded"] and all(t in r["answer"] for t in ("không phải xin phép trước", "Sở Nội vụ", "trụ sở chính", "15 ngày", "02/PLIV"))
    assert {c["article"] for c in r["citations"]} == {"107", "62", "24"}


@pytest.mark.local_data
def test_overtime_notification_deadline_opens_with_the_due_date(chain):
    q = "Doanh nghiệp phải thông báo khi làm thêm trên 200 đến 300 giờ chậm nhất sau bao nhiêu ngày?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert r["is_fully_grounded"] and "15 ngày kể từ ngày" in r["answer"].split(".")[0]
    assert {c["chunk_id"] for c in r["citations"]} == {"ND_145_2020#d62-k2"}


@pytest.mark.parametrize("detail", ["chuyển sang năm sau", "được thanh toán lần cuối vào ngày nào", "phải đăng ký trước mấy ngày"])
def test_substantive_leave_question_cannot_default_to_the_day_count(detail):
    topic = lookup_topic(f"Ngày phép năm {detail}?")
    assert topic is None or topic.key != "annual_leave"


@pytest.mark.local_data
def test_conflicting_company_rule_does_not_require_worker_to_request_its_amendment(chain):
    q = "Nội quy công ty chưa phù hợp với thỏa ước lao động tập thể. Công ty có 15 ngày để sửa không?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert all(s in r["answer"] for s in ("Công ty phải sửa", "thực hiện theo nội dung tương ứng của thỏa ước", "không ấn định số ngày"))
    assert {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d79-k2"}


@pytest.mark.local_data
@pytest.mark.parametrize("question,overlap", [
    ("Ngày nghỉ phép năm của tôi là do công ty hay BHXH trả tiền?", False),
    ("Tôi bị ốm trong hai ngày đã đăng ký nghỉ phép năm hưởng nguyên lương. Hai ngày này tôi còn được hưởng chế độ ốm đau từ BHXH không?", True),
])
def test_annual_leave_pay_and_overlapping_sickness_use_their_own_evidence(chain, question, overlap):
    from rag.issue_decomposer import IssueDecomposer
    result = ChatService(chain=chain).ask(question, bypass_cache=True)
    assert "Công ty trả nguyên lương" in result["answer"]
    ids = {c["chunk_id"] for c in result["citations"]}
    expected = {"VBHN_18_2026#d113-k1", "VBHN_18_2026#d94-k1", "ND_145_2020#d67-k2"}
    if overlap:
        expected |= {"VBHN_58_2025#d42-k2", "VBHN_58_2025#d42-k2-d"}
        assert "không được hưởng thêm chế độ ốm đau" in result["answer"]
    else:
        issues = IssueDecomposer().decompose(question)
        assert len(issues) == 1 and "phép năm" in issues[0].raw_issue_text
    assert ids == expected and result["is_fully_grounded"]


@pytest.mark.local_data
@pytest.mark.parametrize("question,clause,first", [
    ("Từ khi nhận yêu cầu, chậm nhất bao lâu phải bắt đầu thương lượng tập thể?", 1, "chậm nhất 30 ngày"),
    ("Hai bên phải thỏa thuận lịch họp thương lượng tập thể trong bao nhiêu ngày?", 1, "07 ngày làm việc"),
    ("Sau khi đã ngồi vào bàn, thương lượng tập thể được kéo dài tối đa bao lâu?", 2, "90 ngày"),
])
def test_bargaining_distinguishes_scheduling_start_and_duration(chain, question, clause, first):
    result = ChatService(chain=chain).ask(question, bypass_cache=True)
    assert first in result["answer"].split(".")[0]
    assert "30 ngày làm việc" not in result["answer"]
    assert result["is_fully_grounded"] and {c["chunk_id"] for c in result["citations"]} == {f"VBHN_18_2026#d70-k{clause}"}


@pytest.mark.local_data
@pytest.mark.parametrize("agreed,expect,article", [(6, "thấp hơn mức luật định", 15), (15, "theo thỏa thuận có lợi hơn", 4)])
def test_contractual_annual_days_are_compared_with_actual_entitlement(chain, agreed, expect, article):
    q = (f"Tôi làm việc trong điều kiện bình thường, đã làm đủ 12 tháng. Hợp đồng của tôi ghi mỗi năm chỉ cho "
         f"nghỉ {agreed} ngày phép. Tôi được nghỉ bao nhiêu ngày?")
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert expect in r["answer"] and "12 ngày làm việc" in r["answer"]
    assert {c["article"] for c in r["citations"]} == {"113", "114", str(article)}


@pytest.mark.local_data
@pytest.mark.parametrize("period", ["Tôi chưa làm đủ 12 tháng, mới làm 6 tháng", "Tôi đã làm 6 tháng"])
def test_incomplete_work_year_uses_worked_months_not_the_contract_term(chain, period):
    q = f"Hợp đồng của tôi có thời hạn 12 tháng. {period} trong điều kiện bình thường. Tôi được nghỉ phép năm bao nhiêu ngày?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert "**6 ngày làm việc**" in r["answer"] and "12 × 6 / 12" in r["answer"]
    assert {c["article"] for c in r["citations"]} == {"113", "66"}


@pytest.mark.local_data
def test_abandonment_as_ground_for_employer_termination_excludes_severance(chain):
    q = ("Tôi bị công ty đơn phương chấm dứt theo điểm e khoản 1 Điều 36 vì tự ý bỏ việc. "
         "Tôi có được trợ cấp thôi việc không?")
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert r["answer"].startswith("**Không.") and "05 ngày làm việc liên tục" in r["answer"]
    assert {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d36-k1-e", "VBHN_18_2026#d46-k1"}


@pytest.mark.local_data
@pytest.mark.parametrize("period,matched", [
    ("thử việc", "Thời gian thử việc được tính"), ("ngừng việc", "không do lỗi của người lao động"),
    ("nghỉ phép năm", "nghỉ hằng năm"),
])
def test_service_period_question_never_asks_for_a_salary(chain, period, matched):
    from rag.legal_calculator import BenefitCalculator
    q = f"Thời gian {period} có được tính vào thời gian làm việc thực tế để xét trợ cấp thôi việc và trợ cấp mất việc không?"
    assert BenefitCalculator.extract_and_calculate(q, {"worked_months": 18}) is None
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert matched in r["answer"] and "trừ thời gian" in r["answer"] and not r["needs_clarification"]
    assert {c["chunk_id"] for c in r["citations"]} == {"ND_145_2020#d8-k3-a", "ND_145_2020#d8-k3"}


@pytest.mark.local_data
@pytest.mark.parametrize("remainder,years", [(1, "1/2 năm"), (6, "1/2 năm"), (7, "01 năm"), (11, "01 năm")])
def test_severance_fraction_applies_the_stated_remainder(chain, remainder, years):
    q = f"Khi tính trợ cấp thôi việc/mất việc, {remainder} tháng lẻ được quy đổi thế nào?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert r["answer"].startswith(f"**{remainder:02d} tháng lẻ được tính bằng {years}")
    assert [c["chunk_id"] for c in r["citations"]] == ["ND_145_2020#d8-k3-c"]


@pytest.mark.local_data
@pytest.mark.parametrize("benefits,articles", [
    ("trợ cấp thôi việc hoặc trợ cấp mất việc làm", (46, 47)),
    ("trợ cấp thôi việc", (46,)), ("trợ cấp mất việc", (47,)),
])
def test_allowance_wage_reference_period_is_answered_without_calculator_inputs(chain, benefits, articles):
    from rag.legal_calculator import BenefitCalculator
    q = f"Tiền lương để tính {benefits} được xác định theo thời kỳ nào?"
    assert BenefitCalculator.extract_and_calculate(q, {"worked_months": 24}) is None
    reply = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert "06 tháng liền kề" in reply["answer"] and "khoản bổ sung" in reply["answer"]
    assert not reply["needs_clarification"]
    ids = {c["chunk_id"] for c in reply["citations"]}
    assert ids == ({f"VBHN_18_2026#d{article}-k3" for article in articles} |
                   {"TT_10_2020#d12-k3", "TT_10_2020#d3-k5-b1", "TT_10_2020#d3-k5-c1"})


@pytest.mark.local_data
@pytest.mark.parametrize("choice,clause", [
    ("người lao động muốn quay lại làm việc", 1), ("người lao động không muốn tiếp tục làm việc", 2),
    ("công ty không muốn nhận lại và người lao động đồng ý", 3),
])
def test_employer_remedies_follow_the_parties_choice(chain, choice, clause):
    q = f"Người sử dụng lao động đơn phương chấm dứt HĐLĐ trái pháp luật và {choice}. Công ty có nghĩa vụ gì?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert "1. Công ty" in r["answer"] and "2. Công ty" in r["answer"] and "3. " in r["answer"]
    assert "ít nhất 02 tháng tiền lương" in r["answer"] and "những ngày thiếu báo trước" in r["answer"]
    expected = {"VBHN_18_2026#d41-k1"} if clause == 1 else {
        "VBHN_18_2026#d41-k1", f"VBHN_18_2026#d41-k{clause}", "VBHN_18_2026#d46-k1"}
    assert {c["chunk_id"] for c in r["citations"]} == expected


@pytest.mark.local_data
def test_immaterial_discrepancies_do_not_always_allow_employer_termination(chain):
    q = ("Người lao động cung cấp thông tin không trung thực khi giao kết hợp đồng. Mọi sai sót đều cho phép "
         "công ty đơn phương chấm dứt hợp đồng không?")
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert r["answer"].startswith("**Không.**") and "ảnh hưởng đến việc tuyển dụng" in r["answer"]
    assert {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d36-k1-g", "VBHN_18_2026#d16-k2"}


@pytest.mark.local_data
@pytest.mark.parametrize("term,period,point,special", [
    ("không xác định thời hạn", "45 ngày", "a", "a"),
    ("xác định thời hạn từ 12 đến 36 tháng", "30 ngày", "b", "a"),
    ("8 tháng", "03 ngày làm việc", "c", "b"),
])
def test_ordinary_employer_notice_does_not_apply_the_special_job_period_first(chain, term, period, point, special):
    q = f"Khi người sử dụng lao động đơn phương chấm dứt HĐLĐ {term} theo căn cứ phải báo trước, thời hạn thông thường là bao lâu?"
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert f"ít nhất {period}**" in r["answer"].split("\n")[0] and "03 ngày làm việc" in r["answer"]
    assert {c["chunk_id"] for c in r["citations"]} == {
        "VBHN_18_2026#d36-k2", f"VBHN_18_2026#d36-k2-{point}", "VBHN_18_2026#d36-k1-b",
        "VBHN_18_2026#d36-k2-c", "VBHN_18_2026#d36-k2-d", f"ND_145_2020#d7-k2-{special}",
    }


@pytest.mark.local_data
@pytest.mark.parametrize("role,term,expected,ground", [
    ("ngành nghề đặc thù theo Điều 7 Nghị định 145", "không xác định thời hạn", "120 ngày", "ND_145_2020#d7-k1"),
    ("phi công", "8 tháng", "một phần tư thời hạn hợp đồng", "ND_145_2020#d7-k1-a"),
])
def test_employer_notice_for_special_occupations_uses_article_36(chain, role, term, expected, ground):
    r = ChatService(chain=chain).ask(f"Đối với {role}, công ty đơn phương chấm dứt HĐLĐ {term} phải báo trước bao lâu?",
                                    bypass_cache=True)
    assert f"ít nhất {expected}**" in r["answer"] and "căn cứ phải báo trước" in r["answer"]
    assert ground in {c["chunk_id"] for c in r["citations"]}
    assert {c["article"] for c in r["citations"]} == {"7", "36"}


@pytest.mark.local_data
@pytest.mark.parametrize("q", [
    "Cho hỏi tôi có bao nhiêu ngày phép thường niên và quyền lợi BHXH gồm những gì?",
    "Trong năm người lao động được nghỉ mấy ngày phép có lương? Đóng bảo hiểm xã hội được hưởng những chế độ nào?",
    "Tôi có 2 câu hỏi. Phép năm được mấy ngày? BHXH gồm những chế độ nào?",
])
def test_informal_paid_leave_and_benefits_keep_their_separate_sources(chain, q):
    r = ChatService(chain=chain).ask(q, bypass_cache=True)
    assert [f["issue"] for f in r["findings"]] == ["Số ngày nghỉ phép năm", "Các chế độ bảo hiểm xã hội"]
    assert {c["article"] for c in r["findings"][0]["citations"]} == {"113", "114", "66"}
    assert {c["chunk_id"] for c in r["findings"][1]["citations"]} == {"VBHN_58_2025#d4-k2", "VBHN_58_2025#d4-k3"}


@pytest.mark.local_data
@pytest.mark.parametrize("job,needs_category", [("trong điều kiện bình thường", False), ("ở công ty", True)])
def test_personal_annual_leave_does_not_swallow_a_second_insurance_question(chain, job, needs_category):
    q = f"Tôi đã làm đủ 12 tháng {job}. Tôi được nghỉ phép năm bao nhiêu ngày và BHXH có những chế độ gì?"
    service = ChatService(chain=chain)
    reply = service.ask(q, bypass_cache=True)
    assert [f["issue"] for f in reply["findings"]] == ["Số ngày nghỉ phép năm", "Các chế độ bảo hiểm xã hội"]
    assert "12 ngày làm việc" in reply["answer"] and "BHXH tự nguyện" in reply["answer"]
    assert reply["needs_clarification"] == needs_category
    assert {c["article"] for c in reply["findings"][1]["citations"]} == {"4"}
    if needs_category:
        follow = service.ask("Tôi làm việc trong điều kiện bình thường.", bypass_cache=True)
        assert "12 ngày làm việc hưởng nguyên lương" in follow["answer"] and not follow["needs_clarification"]


@pytest.mark.local_data
def test_contract_signatory_is_not_a_formation_principle(chain):
    from rag.legal_issue_parser import detect_legal_events
    question = 'Theo nguyên tắc chung, ai là người trực tiếp giao kết HĐLĐ bên phía người lao động?'
    assert 'CONTRACT_FORMATION_PRINCIPLES' not in detect_legal_events(question)
    reply = ChatService(chain=chain).ask(question, bypass_cache=True)
    assert {c['chunk_id'] for c in reply['citations']} == {'VBHN_18_2026#d18-k1', 'VBHN_18_2026#d18-k2', 'VBHN_18_2026#d18-k5'}
    assert 'trực tiếp giao kết' in reply['answer'] and 'không được ủy quyền lại' in reply['answer']


@pytest.mark.local_data
@pytest.mark.parametrize('question,ids,phrases', [
    ('Người lao động 16 tuổi có thể tự ký HĐLĐ mà không cần người đại diện đồng ý không?',
     {'d18-k4-b'}, ('tự ký', 'sự đồng ý bằng văn bản')),
    ('Ai ký hợp đồng lao động với người lao động chưa đủ 15 tuổi?',
     {'d18-k4-c', 'd145-k1-a'}, ('cả người chưa đủ 15 tuổi', 'người đại diện', 'bằng văn bản')),
    ('Bên phía người sử dụng lao động, những chủ thể nào có thẩm quyền giao kết HĐLĐ?',
     {'d18-k3'}, ('tư cách pháp nhân', 'được ủy quyền', 'Cá nhân trực tiếp')),
    ('HĐLĐ có những loại nào và hợp đồng xác định thời hạn tối đa bao nhiêu tháng?',
     {'d20-k1'}, ('hai loại', '36 tháng', 'có hiệu lực')),
])
def test_contract_answers_identify_parties_and_limited_terms(chain, question, ids, phrases):
    reply = ChatService(chain=chain).ask(question, bypass_cache=True)
    assert {c['chunk_id'] for c in reply['citations']} == {'VBHN_18_2026#' + k for k in ids}
    assert all(p in reply['answer'] for p in phrases)


@pytest.mark.parametrize('question', [
    'Nghỉ phép năm có phải đóng BHXH không?',
    'Số ngày nghỉ phép năm và tiền thai sản của tôi cụ thể là bao nhiêu?',
    'BHXH trước năm 1995 được tính như thế nào?',
    'Năm 2020, BHXH tự nguyện có những chế độ nào?',
])
def test_benefit_index_does_not_swallow_related_or_historical_questions(chain, question):
    assert not independent_overviews(question, chain.context_builder)
    result = lookup_topic(question)
    assert result is None or 'insurance_benefits' not in result.key


@pytest.mark.local_data
def test_compound_lookup_keeps_verified_leave_when_an_insurance_point_is_missing(chain, tmp_path):
    corpus = Path(chain.context_builder.corpus_path)
    reduced = tmp_path / 'provisions.jsonl'
    prefixes = ('VBHN_18_2026#d113-', 'VBHN_18_2026#d114', 'ND_145_2020#d66-', 'VBHN_58_2025#d4-')
    with corpus.open(encoding='utf8') as src, reduced.open('w', encoding='utf8') as target:
        for line in src:
            cid = json.loads(line)['chunk_id']
            if cid.startswith(prefixes) and cid != 'VBHN_58_2025#d4-k3-d':
                target.write(line)
    chain.context_builder = ContextBuilder(corpus_path=reduced)
    answer = ChatService(chain=chain).ask(_LEAVE_AND_INSURANCE, bypass_cache=True)
    assert '12 ngày' in answer['answer'] and '1995' not in answer['answer']
    assert not answer['is_fully_grounded'] and answer['evidence_coverage']['status'] == 'PARTIAL'
    assert not answer['findings'][1]['citations'] and 'ốm đau' not in answer['answer']


@pytest.mark.local_data
@pytest.mark.parametrize('question,days,point', [
    ('Con tôi kết hôn, tôi được nghỉ mấy ngày?', '01 ngày hưởng nguyên lương', 'k1-b'),
    ('Con tôi kết hôn, tôi được nghỉ mấy ngày và có hưởng lương không?', '01 ngày hưởng nguyên lương', 'k1-b'),
    ('Con gái ruột đi lấy chồng thì bố mẹ đang đi làm công ty được nghỉ hưởng nguyên lương mấy ngày?', '01 ngày hưởng nguyên lương', 'k1-b'),
    ('Con trai nuôi của tôi sắp đi lấy vợ. Tôi làm ở xưởng, được nghỉ hưởng lương mấy ngày?', '01 ngày hưởng nguyên lương', 'k1-b'),
    ('Cuối tháng này mình tổ chức đám cưới của chính mình thì được nghỉ ăn lương mấy ngày?', '03 ngày hưởng nguyên lương', 'k1-a'),
    ('Xin hỏi, mẹ chồng tôi qua đời, tôi được nghỉ mấy ngày?', '03 ngày hưởng nguyên lương', 'k1-c'),
    ('Cho em hỏi em được nghỉ bao nhiêu ngày khi em kết hôn?', '03 ngày hưởng nguyên lương', 'k1-a'),
    ('Chị ruột tôi kết hôn, tôi được nghỉ mấy ngày?', '01 ngày không hưởng lương', 'k2'),
    ('Anh ruột tôi kết hôn, tôi có được nghỉ hưởng lương không?', '01 ngày không hưởng lương', 'k2'),
    ('Bà ngoại tôi mất, tôi được nghỉ mấy ngày?', '01 ngày không hưởng lương', 'k2'),
])
def test_family_event_applies_only_the_relevant_leave(chain, question, days, point):
    result = ChatService(chain=chain).ask(question, bypass_cache=True)
    assert days in result['answer'].split('.')[0] and 'thông báo' in result['answer']
    assert 'Điều 113' not in result['answer'] and not result['needs_clarification']
    assert 'VBHN_18_2026#d115-' + point in {c['chunk_id'] for c in result['citations']}
    assert all(c['article'] == '115' for c in result['citations'])


@pytest.mark.local_data
def test_resigning_during_probation_does_not_open_with_duration_limits(chain):
    service = ChatService(chain=chain)
    service.ask('Thời gian thử việc tối đa là bao lâu?')
    result = service.ask('Tôi đang thử việc, muốn nghỉ thì có phải báo trước không?', bypass_cache=True)
    assert 'không cần báo trước' in result['answer'].split('.')[0]
    assert 'không phải bồi thường' in result['answer'] and '180 ngày' not in result['answer']
    assert [c['chunk_id'] for c in result['citations']] == ['VBHN_18_2026#d27-k2']


@pytest.mark.local_data
def test_request_to_surrender_an_original_gets_the_workers_answer(chain):
    q = 'Nếu công ty giữ bản chính bằng đại học của tôi để bảo đảm tôi không nghỉ sớm, tôi có phải giao bằng không?'
    result = ChatService(chain=chain).ask(q)
    assert result['answer'].startswith('Bạn có quyền từ chối giao bản chính')
    assert [c['chunk_id'] for c in result['citations']] == ['VBHN_18_2026#d17-k1']
    assert lookup_topic(q.replace('tôi có phải giao bằng không', 'thủ tục đòi lại bằng là gì')) is None


@pytest.mark.local_data
@pytest.mark.parametrize('term,notice,point,special', [
    ('6 tháng', '03 ngày làm việc', 'c', 'một phần tư'), ('12 tháng', '30 ngày', 'b', '120 ngày'),
    ('24 tháng', '30 ngày', 'b', '120 ngày'), ('3 năm', '30 ngày', 'b', '120 ngày'),
    ('không xác định thời hạn', '45 ngày', 'a', '120 ngày'),
])
def test_known_contract_term_leads_with_only_its_notice(chain, term, notice, point, special):
    result = ChatService(chain=chain).ask(f'Tôi ký hợp đồng {term}. Nếu tự nghỉ việc thì tôi phải báo trước bao lâu?')
    answer = result['answer']
    assert notice in answer.split('.')[0] and answer.count(notice) == 1
    assert 'quấy rối tình dục' in answer and special in answer
    assert {'VBHN_18_2026#d35-k1-' + point, 'ND_145_2020#d7-k2'} <= {c['chunk_id'] for c in result['citations']}


@pytest.mark.local_data
@pytest.mark.parametrize('order', [(0, 1), (1, 0), (1, 2, 0)])
def test_separate_overviews_keep_each_answer_and_its_own_source(chain, order):
    questions = ('Nghỉ phép năm được mấy ngày', 'Lương thử việc tối thiểu là bao nhiêu phần trăm',
                 'Thời hạn báo trước khi nghỉ việc')
    topics = ('Số ngày nghỉ phép năm', 'Mức lương thử việc', 'Thời hạn báo trước khi nghỉ việc')
    sources = ({'113', '114', '66'}, {'26'}, {'35', '7'})
    question = ' và '.join(questions[i] for i in order) + '?'
    reply = ChatService(chain=chain).ask(question, bypass_cache=True)
    assert [f['issue'] for f in reply['findings']] == [topics[i] for i in order]
    for number, (i, finding) in enumerate(zip(order, reply['findings'], strict=True), 1):
        assert f'### {number}. {topics[i]}' in reply['answer']
        assert {c['article'] for c in finding['citations']} == sources[i]
    assert all(word in reply['answer'] for word in ('12 ngày', '14 ngày', '16 ngày', '85%'))
    assert reply['is_fully_grounded'] and not reply['needs_clarification']


@pytest.mark.local_data
@pytest.mark.parametrize("role,term,expected,job_point,term_point", [
    ("thành viên tổ lái tàu bay", "không xác định thời hạn", "120 ngày", "a", "a"),
    ("người quản lý doanh nghiệp", "10 tháng", "một phần tư", "b", "b"),
    ("thuyền viên thuộc thuyền bộ làm việc trên tàu Việt Nam đang hoạt động ở nước ngoài",
     "8 tháng", "2 tháng", "c", "b"),
])
def test_special_employee_notice_uses_job_and_contract(chain, role, term, expected, job_point, term_point):
    question = f"Tôi là {role}, ký hợp đồng {term}. Khi muốn đơn phương nghỉ việc thì thời hạn báo trước là bao lâu?"
    reply = ChatService(chain=chain).ask(question, bypass_cache=True)
    assert expected in reply["answer"] and "45 ngày" not in reply["answer"] and "30 ngày" not in reply["answer"]
    assert {c["chunk_id"] for c in reply["citations"]} == {
        f"ND_145_2020#d7-k1-{job_point}", f"ND_145_2020#d7-k2-{term_point}",
        "VBHN_18_2026#d35-k1-d", "VBHN_18_2026#d35-k2",
    }


def test_special_notice_requires_qualifying_role_and_only_notice_question():
    from rag.employee_questions import employee_followup, employee_question

    question = "Tôi là phi công, ký hợp đồng 24 tháng. Khi nghỉ việc thì phải báo trước bao lâu?"
    changed = employee_followup("Còn hợp đồng 8 tháng thì sao?", question)
    assert changed and "2 tháng" in changed.guide and "120 ngày" not in changed.guide
    for other in ("tiếp viên hàng không", "thuyền viên", "nhân viên của người quản lý doanh nghiệp"):
        candidate = employee_question(question.replace("phi công", other))
        assert candidate is None or candidate.key != "special_resignation_notice"
    assert employee_question(question + " Mức trợ cấp thôi việc được tính thế nào?") is None


@pytest.mark.local_data
def test_personal_shortcuts_preserve_context_and_unrecognized_parts(chain):
    from rag.employee_questions import employee_followup, employee_question
    from rag.statutory_lookup import complete_source_guide, independent_overviews
    assert employee_question('Tôi đã hết thử việc, muốn nghỉ có phải báo trước không?') is None
    assert employee_question('Công ty muốn cho tôi nghỉ hợp đồng 24 tháng, phải báo trước bao lâu?') is None
    assert employee_question('Hợp đồng 24 tháng, tôi muốn chấm dứt hợp đồng thử việc thì phải báo trước bao lâu?') is None
    assert employee_question('Tôi ký hợp đồng 24 tháng, bị nợ lương thì phải báo trước bao lâu?') is None
    assert employee_question('Con tôi kết hôn ở tuổi nào?') is None
    assert QueryRouter().route('Con tôi kết hôn ở tuổi nào?').is_out_of_scope
    assert not independent_overviews('Nghỉ phép năm được mấy ngày và tôi có được đòi tiền thuế?', chain.context_builder)
    assert not independent_overviews('Nghỉ phép năm được mấy ngày và lương thử việc tối thiểu là bao nhiêu năm 2010?',
                                     chain.context_builder)
    q = 'Nghỉ phép năm được mấy ngày và nộp đơn ở đâu?'
    assert lookup_topic(q) is None
    annual = lookup_topic('Nghỉ phép năm được mấy ngày?')
    blocks = complete_topic_context(chain.context_builder, annual).evidence_blocks
    assert complete_source_guide(chain.context_builder, q, blocks) is None
    assert employee_followup('Còn hợp đồng 6 tháng thì sao?', 'Tôi là phi công, nghỉ việc cần báo trước bao lâu?') is None


@pytest.mark.local_data
def test_followup_applies_the_changed_fact_without_repeating_the_other_cases(chain):
    service = ChatService(chain=chain)
    service.ask('Con tôi kết hôn, tôi được nghỉ mấy ngày?')
    leave = service.ask('Còn nếu chị ruột tôi kết hôn thì sao?')
    assert '01 ngày không hưởng lương' in leave['answer']
    assert [c['chunk_id'] for c in leave['citations']] == ['VBHN_18_2026#d115-k2']
    service.ask('Tôi ký hợp đồng 24 tháng, nếu nghỉ việc thì phải báo trước bao lâu?')
    notice = service.ask('Còn hợp đồng 6 tháng thì sao?')
    assert '03 ngày làm việc' in notice['answer'].split('.')[0] and '30 ngày' not in notice['answer']


@pytest.mark.local_data
@pytest.mark.parametrize('days,interest,over_cap', [(14, False, False), (15, True, False), (20, True, False),
                                                     (30, True, False), (31, True, True)])
def test_late_salary_and_no_notice_have_distinct_conditions(chain, days, interest, over_cap):
    question = (f'Công ty đã hẹn trả lương vào ngày 5. Tháng này tôi nhận lương trễ {days} ngày. '
                'Kế toán nói khách hàng chưa thanh toán. Tôi có được đền bù tiền lãi và được nghỉ việc '
                'không báo trước vì công ty trả trễ không?')
    result = ChatService(chain=chain).ask(question, bypass_cache=True)
    pay, quit_job = result['findings']
    assert not result['needs_clarification'] and result['is_fully_grounded']
    assert result['answer'].startswith('### 1. Tiền lãi') and '### 2. Quyền nghỉ việc' in result['answer']
    assert ('phải đền bù' if interest else 'chưa tới mốc') in pay['text']
    assert ('vượt cả giới hạn' if over_cap else 'chưa đủ để kết luận') in quit_job['text']
    assert {c['chunk_id'] for c in pay['citations']} == {'VBHN_18_2026#d97-k4'}
    assert {c['chunk_id'] for c in quit_job['citations']} == {'VBHN_18_2026#d35-k2-b', 'VBHN_18_2026#d97-k4'}


@pytest.mark.local_data
def test_mixed_pay_question_reverses_order_and_does_not_swallow_other_requests(chain):
    from rag.employee_questions import late_pay_questions

    question = 'Công ty trả lương trễ 20 ngày. Tôi có được nghỉ ngay và được đền bù tiền lãi không?'
    reply = ChatService(chain=chain).ask(question, bypass_cache=True)
    assert reply['answer'].startswith('### 1. Quyền nghỉ việc') and '### 2. Tiền lãi' in reply['answer']
    assert not late_pay_questions(question + ' Tôi có được trợ cấp thôi việc không?', chain.context_builder)
    assert not late_pay_questions(question.replace('20 ngày', '20 ngày vì tôi cung cấp sai số tài khoản'), chain.context_builder)


@pytest.mark.parametrize('extra', ['và lương thử việc bao nhiêu', 'theo quy định năm 2010',
                                   'nếu tôi đã thử việc hai lần'])
def test_compound_employment_lookup_does_not_drop_extra_requests(extra):
    assert lookup_topic('Hợp đồng lao động có những loại nào và thời hạn thử việc tối đa ' + extra) is None


@pytest.mark.local_data
def test_screenshot_regressions(chain):
    service = ChatService(chain=chain)
    leave, severance, maternity = [service.ask(q, bypass_cache=True) for _, q in QUESTIONS[:3]]
    assert all(x in leave['answer'].lower() for x in ['con đẻ', 'cha mẹ đẻ', '03 ngày', '01 ngày'])
    assert all(x not in leave['answer'] for x in ['Điều 37', 'Điều 122'])
    assert all(x in severance['answer'] for x in ['06 tháng', 'bảo hiểm thất nghiệp', '1/2', 'Điều 34'])
    assert all(x in maternity['answer'] for x in ['6 tháng', '12 tháng', '3 tháng', '24 tháng', 'Lao động nam'])
    assert {str(c['article']) for c in maternity['citations']} == {'50', '53', '58'}
    assert not any('Hợp đồng' in q for r in (severance, maternity) for q in r['suggested_followups'])


def test_no_termination_event_or_protection_injection_for_personal_leave():
    query = QUESTIONS[0][1]
    assert 'TERMINATION' not in LegalIssueParser().parse(query).legal_events
    assert QueryRouter().route(query).intent != 'termination_notice'
    assert not StatutoryConstraintEngine().plan(query).priority_chunk_ids
    actual_dismissal = StatutoryConstraintEngine().plan('Công ty sa thải tôi khi đang nghỉ việc riêng')
    assert any(cid == 'VBHN_18_2026#d37-k2' for cid, _ in actual_dismissal.priority_chunk_ids)


def test_independent_questions_do_not_inherit_probation_or_notice():
    memory = ConversationMemory()
    memory.add_turn('Tôi là tổ lái tàu bay, hợp đồng 24 tháng, nghỉ việc báo trước bao lâu?', 'Theo hợp đồng.')
    for _, question in QUESTIONS[:5]:
        assert not looks_like_followup(question, True)
        assert memory.resolve_context(question) == question
    assert looks_like_followup('Còn hợp đồng dưới 12 tháng thì sao?', True)
    assert looks_like_followup('Hợp đồng 12 tháng', True)


def required_chunk(builder: ContextBuilder, chunk_id: str):
    chunk = builder._get_chunk_by_id(chunk_id)
    assert chunk is not None, f'Missing statutory evidence {chunk_id}'
    return chunk


@pytest.mark.local_data
def test_quoting_point_includes_entire_clause_and_preserves_cross_reference():
    builder = ContextBuilder()
    point = required_chunk(builder, 'VBHN_18_2026#d115-k1-a')
    context = builder.build_context([point], expand_siblings=False, enforce_statutory_bridge=False)
    quoted = full_cited_provisions(builder, context, [point['chunk_id']])
    assert len(quoted) == 1
    assert 'Con đẻ' in quoted[0].content
    assert 'cha đẻ' in quoted[0].content
    assert 'thông báo' in quoted[0].content


@pytest.mark.local_data
def test_missing_required_clause_does_not_claim_complete_answer():
    builder = ContextBuilder()
    topic = next(t for t in TOPICS if t.key == 'maternity_eligibility')
    assert builder._corpus_cache is not None
    key = ('VBHN_58_2025', '50')
    rows = builder._corpus_cache['by_article'][key]
    builder._corpus_cache = {'by_article': {key: [r for r in rows if str(r.get('clause_number')) != '2']}}
    assert complete_topic_context(builder, topic) is None


@pytest.mark.local_data
@pytest.mark.parametrize('query,seed,required', [
    ('Tôi cần biết điều kiện hưởng thai sản khi sinh con', 'VBHN_58_2025#d50-k1-g', 'VBHN_58_2025#d50-k5'),
    ('Cách tính trợ cấp thôi việc của tôi', 'VBHN_18_2026#d46-k1', 'VBHN_18_2026#d46-k3'),
    ('Tôi kết hôn được nghỉ bao nhiêu ngày theo quy định?', 'VBHN_18_2026#d115-k1-a', 'VBHN_18_2026#d115-k2'),
])
def test_reasoning_cases_also_receive_qualifying_clauses(query, seed, required):
    builder = ContextBuilder()
    ids = primary_coverage_ids(builder, query, [required_chunk(builder, seed)])
    assert required in ids
    context = builder.build_context([], priority_chunk_ids=[(cid, None) for cid in ids], enforce_statutory_bridge=False)
    assert required in context.available_chunk_ids


@pytest.mark.local_data
def test_coverage_does_not_inject_a_different_topic():
    builder = ContextBuilder()
    selected = [required_chunk(builder, 'VBHN_18_2026#d46-k1')]
    assert not primary_coverage_ids(builder, 'Điều kiện hưởng thai sản?', selected)


@pytest.mark.local_data
def test_ui_keeps_canonical_cross_references_and_distinct_maternity_benefits(chain):
    result = chain.run(QUESTIONS[2][1], update_memory=False)
    payload = ChatService(chain=chain).ask(QUESTIONS[2][1], update_memory=False, bypass_cache=True)
    assert 'Không lấy điều kiện đóng BHXH của người mẹ' in payload['answer']
    assert 'Trợ cấp một lần khi sinh con' in payload['answer']
    assert 'quy định pháp luật Luật này' not in payload['answer']
    excerpts = {citation['chunk_id']: citation['excerpt'] for citation in payload['citations']}
    for block in result.formatted_context.evidence_blocks:
        assert block.content == excerpts[block.chunk_id]


def test_contribution_history_is_not_contract_duration_or_pregnancy_month():
    issue = LegalIssueParser().parse('Tôi là lao động nữ đã đóng BHXH bắt buộc 7 tháng trong 12 tháng trước sinh. Chồng đang đóng BHXH. Điều kiện hưởng thai sản có giống nhau không?')
    assert issue.legal_events == ['MATERNITY']
    assert 'MATERNITY_ELIGIBILITY' in issue.required_evidence_roles
    assert 'EMPLOYER_INSURANCE_OBLIGATION' not in issue.required_evidence_roles
    assert 'pregnancy_month_7' not in issue.qualifiers
    assert not any(q.startswith('contract_') for q in issue.qualifiers)


@pytest.mark.local_data
@pytest.mark.parametrize('article,event', [(31, 'INSURANCE_CONTRIBUTION'), (34, 'INSURANCE_CONTRIBUTION'), (43, 'ORDINARY_SICKNESS'), (45, 'ORDINARY_SICKNESS'), (50, 'MATERNITY'), (59, 'MATERNITY'), (66, 'RETIREMENT'), (85, 'SURVIVORSHIP'), (94, 'MATERNITY')])
def test_social_insurance_events_use_current_article_numbers(article, event):
    from rag.evidence_selector import EvidenceSelector
    builder = ContextBuilder()
    assert builder._corpus_cache is not None
    rows = builder._corpus_cache['by_article'][('VBHN_58_2025', str(article))]
    row = rows[0]
    assert EvidenceSelector._classify_chunk_legal_event('VBHN_58_2025', article, row['article_title'], row['content']) == event


@pytest.mark.local_data
def test_maternity_eligibility_requires_eligibility_evidence_not_contribution_or_rate():
    from rag.evidence_completeness import EvidenceCompletenessGate
    from rag.evidence_selector import EvidenceSelector
    builder = ContextBuilder()
    issue = LegalIssueParser().parse('Điều kiện hưởng chế độ thai sản?')
    assert 'MATERNITY_ELIGIBILITY' in issue.required_evidence_roles
    for cid in ['VBHN_58_2025#d31-k2', 'VBHN_58_2025#d59-k1']:
        chunk = required_chunk(builder, cid)
        roles = EvidenceSelector._classify_chunk_evidence_roles(cid, 'VBHN_58_2025', int(chunk['article_number']), int(chunk['clause_number']), None, chunk['article_title'], chunk['content'])
        assert 'MATERNITY_ELIGIBILITY' not in roles
        if 'd31-' in cid:
            assert 'MATERNITY_BENEFIT' not in roles
        coverage = EvidenceCompletenessGate().evaluate([issue], {'issue_1': [chunk]})
        assert not coverage.all_issues_grounded


@pytest.mark.local_data
def test_voluntary_insurance_does_not_use_compulsory_maternity_guide():
    from rag.statutory_lookup import complete_source_guide
    question = 'Điều kiện hưởng thai sản khi tham gia BHXH tự nguyện?'
    builder = ContextBuilder()
    topic = next(t for t in TOPICS if t.key == 'maternity_eligibility')
    context = complete_topic_context(builder, topic)
    assert context is not None
    assert lookup_topic(question) is None
    assert complete_source_guide(builder, question, context.evidence_blocks) is None
    assert primary_coverage_ids(builder, question, [required_chunk(builder, 'VBHN_58_2025#d50-k1')]) == []


@pytest.mark.local_data
def test_wage_interest_does_not_add_termination_or_resignation(chain):
    question = 'Công ty chậm trả lương bao lâu thì phải trả thêm tiền lãi cho nhân viên?'
    answer = ChatService(chain=chain).ask(question, update_memory=False, bypass_cache=True)
    assert '15 ngày' in answer['answer']
    assert '1 tháng' in answer['answer']
    assert '30 ngày' in answer['answer']
    assert 'đơn phương' not in answer['answer'].lower()
    assert {str(c['article']) for c in answer['citations']} == {'94', '97'}
    plan = StatutoryConstraintEngine().plan(question)
    assert all('#d35-' not in cid for cid, _ in plan.priority_chunk_ids)
    assert lookup_topic('Công ty chậm trả lương, tôi muốn nghỉ việc không báo trước và đòi tiền lãi?') is None
    quitting = StatutoryConstraintEngine().plan('Công ty nợ lương, tôi có được nghỉ việc không cần báo trước không?')
    assert any('#d35-k2-b' in cid for cid, _ in quitting.priority_chunk_ids)


@pytest.mark.local_data
def test_underpaid_worker_gets_a_direct_answer_and_the_delay_exception(chain):
    question = "Người lao động không được trả đủ lương hoặc trả lương không đúng hạn có được nghỉ không báo trước không?"
    reply = ChatService(chain=chain).ask(question, bypass_cache=True)
    assert all(text in reply["answer"] for text in ("trả thiếu lương", "quyền nghỉ việc", "30 ngày", "15 ngày"))
    assert "trường hợp sau đây:" not in reply["answer"]
    assert {c["chunk_id"] for c in reply["citations"]} == {"VBHN_18_2026#d35-k2-b", "VBHN_18_2026#d97-k4"}


@pytest.mark.local_data
def test_retrieval_filters_termination_from_pay_only_question():
    from rag.evidence_selector import EvidenceSelector
    builder = ContextBuilder()
    candidates = [required_chunk(builder, cid) for cid in ['VBHN_18_2026#d35-k2-b', 'VBHN_18_2026#d97-k4', 'VBHN_18_2026#d94-k1']]
    issue = LegalIssueParser().parse('Công ty chậm trả lương 20 ngày thì phải trả thêm tiền lãi không?')
    selected = EvidenceSelector().select_evidence(issue, candidates)
    assert selected.selected_chunk_ids
    assert all('#d35-' not in cid for cid in selected.selected_chunk_ids)
    quitting = LegalIssueParser().parse('Công ty nợ lương, tôi có quyền nghỉ việc không cần báo trước không?')
    selected = EvidenceSelector().select_evidence(quitting, candidates)
    assert any('#d35-k2-b' in cid for cid in selected.selected_chunk_ids)


@pytest.mark.local_data
@pytest.mark.parametrize(("query", "answer", "source"), [
    ("Năm 2026 có bao nhiêu ngày nghỉ lễ?", "12 ngày", "NQ_28_2026#d2-k1"),
    ("Ngày 24/11/2025 có được nghỉ hưởng nguyên lương không?", "chưa phải", "VBHN_18_2026#d112-k1"),
    ("Ngày 24/11/2026 có được nghỉ hưởng nguyên lương không?", "Ngày Văn hóa", "NQ_28_2026#d2-k1"),
    ("Ngày 27/7/2026 có được nghỉ hưởng nguyên lương không?", "không thuộc", "VBHN_18_2026#d112-k1"),
    ("Mức trợ cấp hưu trí xã hội hiện nay là bao nhiêu?", "540.000", "ND_335_2026#d31-k1"),
    ("Mức trợ cấp hưu trí xã hội là bao nhiêu tháng 12/2025?", "500.000", "ND_176_2025#d3-k1"),
])
def test_entitlements_cite_the_version_for_the_event(chain, query, answer, source):
    result = chain.run(query, update_memory=False)
    assert answer in result.answer
    assert source in result.cited_chunk_ids


@pytest.mark.local_data
@pytest.mark.parametrize("query,expected", [
    ("Năm sau có bao nhiêu ngày nghỉ lễ?", "13 ngày"),
    ("Ngày 27/7/2027 có được nghỉ hưởng nguyên lương không?", "27/7/2027"),
    ("Ngày Tổ quốc tri ân năm 2027 có được nghỉ hưởng nguyên lương không?", "27/7/2027"),
])
def test_future_holiday_distinguishes_government_announcement_from_statute(chain, monkeypatch, query, expected):
    from datetime import date

    monkeypatch.setattr("rag.legal_time.vietnam_today", lambda: date(2026, 12, 1))
    result = chain.run(query, update_memory=False)
    assert expected in result.answer and "01/03/2027" in result.answer
    assert "chinhphu.vn" in result.answer and not result.validated_response.is_fully_grounded
    assert result.validated_response.evidence_coverage["status"] == "PARTIAL"


@pytest.mark.local_data
def test_audited_excerpts_match_the_served_corpus_and_repeal_boundaries():
    from ingestion.reviewed_excerpts import FILES, reviewed_rows
    from rag.legal_time import assess_source, query_event_time
    builder = ContextBuilder()
    for doc in FILES:
        for row in reviewed_rows(doc):
            actual = builder._get_chunk_by_id(row["chunk_id"])
            assert actual and actual["content"] == row["content"]
            assert actual["source_page_start"] == row["source_page_start"] > 0
    for cid in ("ND_176_2025#d3-k1", "ND_176_2025#d4-k1-a"):
        row = builder._get_chunk_by_id(cid)
        assert assess_source(row, query_event_time("04/10/2026"))[0]
        assert not assess_source(row, query_event_time("05/10/2026"))[0]
    clause = builder._get_chunk_by_id("ND_176_2025#d2-k1-b")
    assert "thấp hơn" in clause["content"] and assess_source(clause, query_event_time("05/10/2026"))[0]
