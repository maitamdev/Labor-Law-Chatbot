"""Compare issue-level search strategies against exact gold chunk IDs on identical infrastructure."""
from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path
from unittest.mock import patch

from config.settings import PRODUCTION_CORPUS_PATH
from rag.context_builder import ContextBuilder
from rag.corpus_effective_status import ranking_event
from rag.hybrid_graph_retriever import HybridGraphRetriever
from rag.issue_decomposer import IssueDecomposer
from rag.legal_time import assess_source
from rag.reranker import blend_hybrid_evidence
from rag.retrieval_query import prepare_retrieval_query


def first_match(order, labels):
    return next((rank for rank, hit in enumerate(order, 1) if hit['chunk_id'] in labels), None)


def index_provision_labels(path):
    """Map statutory scopes to stored passage IDs using complete hierarchy components."""
    scopes = {}
    stored = set()
    with path.open(encoding='utf-8') as source:
        for line in source:
            if not line.strip():
                continue
            cid = json.loads(line)['chunk_id']
            stored.add(cid)
            parent = cid
            while '-' in parent.partition('#')[2]:
                parent = parent.rsplit('-', 1)[0]
                scopes.setdefault(parent, set()).add(cid)
    return stored, scopes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('questions', type=Path)
    parser.add_argument('output', type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--compare-title-scope', action='store_true',
                       help='Compare ranking conditional headings on identical user questions and indexes.')
    modes.add_argument('--compare-benefit-purpose', action='store_true',
                       help='Measure benefit eligibility, amount, duration and scope against the same live index.')
    modes.add_argument('--compare-governing-rule', action='store_true',
                       help='Compare the first substantive rule and supplementary sanctions for the same candidates.')
    modes.add_argument('--compare-effective-time', action='store_true',
                       help='Measure whether the real top results cover the expected provision and the event date with and without early validity checks.')
    modes.add_argument('--compare-vector-input', action='store_true',
                        help='Hold the lexical query and reranker fixed. Compare expanded and original text for dense search.')
    modes.add_argument('--compare-clause-context', action='store_true',
                       help='Hold all candidates fixed. Compare isolated points with points including their governing clause lead-in.')
    modes.add_argument('--compare-pool', type=int, metavar='SIZE',
                       help='Compare the current candidate cap with a wider pool in a single scoring pass.')
    modes.add_argument('--compare-fusion', action='store_true',
                       help='Compare cross-encoder order with fusion of cross-encoder and hybrid ranks on identical passages.')
    modes.add_argument('--preserve-first', action='store_true',
                       help='Blend cross-encoder and hybrid ranks below the original top result.')
    parser.add_argument('--with-graph', action='store_true', help='Require and include live Neo4j candidate expansion.')
    args = parser.parse_args()
    retriever = HybridGraphRetriever()
    if args.with_graph and not retriever.graph_available:
        raise RuntimeError('The requested live Neo4j comparison requires an available graph.')
    ranker = retriever.reranker
    if not retriever.dense_ready or ranker is None or not ranker.load_model():
        raise RuntimeError('This comparison requires a working Chroma index and a loaded cross-encoder.')
    paired = args.compare_effective_time or args.compare_benefit_purpose or args.compare_governing_rule or args.compare_title_scope
    if not paired:
        ranker.blend_hybrid_ranks = False  # Control uses the original raw order for cross-encoder experiments.
    if args.compare_pool is not None and not ranker.max_candidates < args.compare_pool <= 50:
        parser.error('The comparison pool must be larger than the current cap and at most 50.')
    decomposer = IssueDecomposer()
    builder = ContextBuilder() if args.compare_clause_context else None
    stored_ids, descendants = index_provision_labels(PRODUCTION_CORPUS_PATH)
    questions = json.loads(args.questions.read_text(encoding='utf-8'))

    def compare_question(row):
        gold = set(row['relevant_chunk_ids'])
        if not gold:
            return None
        question = row['question']
        issues = decomposer.decompose(question)
        ranks = {}
        scope_ranks = {}
        top_passages = {}
        out_of_period = {}
        scope_labels = set(gold)
        for label in gold - stored_ids:
            scope_labels.update(descendants.get(label, ()))

        def measure(issue_id, orders):
            ranks[issue_id] = [first_match(order, gold) for order in orders]
            scope_ranks[issue_id] = [first_match(order, scope_labels) for order in orders]
            top_passages[issue_id] = [[hit['chunk_id'] for hit in order[:5]] for order in orders]

        for issue in issues:
            actual = issue.semantic_query if len(issues) > 1 else question
            if paired:
                query_index = partial(
                    retriever.retrieve, issue.retrieval_query, top_k=5, expand_graph=args.with_graph,
                    rank_query=actual, case_query=question,
                )
                feature = ("prefer_applicable_scope" if args.compare_title_scope else
                           "ranking_event" if args.compare_effective_time else
                           "asks_for_substantive_rule" if args.compare_governing_rule else "benefit_request")
                control = (lambda query, rows, case_query="": rows) if args.compare_title_scope else (lambda *args: None)
                with patch(f"rag.hybrid_retriever.{feature}", side_effect=control), patch(
                        f"rag.hybrid_graph_retriever.{feature}", side_effect=control):
                    before = query_index()
                after = query_index()
                if not retriever.dense_ready or not ranker.is_initialized:
                    raise RuntimeError("The paired evaluation lost the vector index or reranker.")
                measure(issue.issue_id, (before, after))
                event = ranking_event(actual, question)
                if args.compare_effective_time and event:
                    out_of_period[issue.issue_id] = [
                        [hit["chunk_id"] for hit in hits if assess_source(hit, event)[1] == "outside_effective_interval"]
                        for hits in (before, after)]
                continue
            pool = retriever.retrieve(issue.retrieval_query, top_k=50, apply_rerank=False, expand_graph=args.with_graph,
                                      rank_query=actual if builder or args.compare_pool or args.compare_fusion or args.preserve_first
                                      else prepare_retrieval_query(issue.retrieval_query))
            if not retriever.dense_ready or not pool:
                raise RuntimeError(f'Hybrid retrieval unavailable for {row["question_id"]}')
            if args.compare_fusion or args.preserve_first:
                hits = pool[:ranker.max_candidates]
                head = ranker.rerank(actual, hits)
                if not head or any('rerank_score' not in hit for hit in head):
                    raise RuntimeError(f'Reranking unavailable for {row["question_id"]}')
                blended = blend_hybrid_evidence(head, hits, preserve_first=args.preserve_first)
                measure(issue.issue_id, (head, blended))
                continue
            if args.compare_pool:
                baseline_ids = {hit['chunk_id'] for hit in pool[:ranker.max_candidates]}
                wider = ranker.rerank(actual, pool[:args.compare_pool], max_candidates=args.compare_pool)
                if not wider or any('rerank_score' not in hit for hit in wider):
                    raise RuntimeError(f'Reranking unavailable for {row["question_id"]}')
                baseline = [hit for hit in wider if hit['chunk_id'] in baseline_ids]
                measure(issue.issue_id, (baseline, wider))
                continue
            if builder:
                contextual = []
                for hit in pool[:ranker.max_candidates]:
                    meta = hit.get('metadata') or {}
                    parent = (builder._get_clause_parent(str(meta.get('doc_id') or ''), str(meta.get('article_number') or ''),
                                                         str(meta.get('clause_number') or ''))
                              if meta.get('point') else None)
                    intro = (parent or {}).get('content', '').strip()
                    if intro.endswith(':') and len(intro) < 700:
                        hit = dict(hit, content=intro + '\n' + hit['content'])
                    contextual.append(hit)
                strategies = [(actual, pool), (actual, contextual)]
            elif args.compare_vector_input:
                strategies = [(actual, pool), (actual, retriever.retrieve(
                    issue.retrieval_query, top_k=50, apply_rerank=False, expand_graph=args.with_graph, rank_query=actual))]
            else:
                strategies = [(issue.retrieval_query, pool), (actual, pool)]
            orders = []
            for wording, candidates in strategies:
                head = ranker.rerank(wording, candidates[:ranker.max_candidates], top_k=ranker.max_candidates)
                if not retriever.dense_ready or not head or any('rerank_score' not in hit for hit in head):
                    raise RuntimeError(f'Reranking unavailable for {row["question_id"]}')
                orders.append(head)
            measure(issue.issue_id, orders)
        result = {
            'id': row['question_id'], 'topic': row['topic'], 'ranks': ranks,
            'gold_ids_in_corpus': sorted(gold & stored_ids), 'scope_ranks': scope_ranks,
            'top_passages': top_passages,
        }
        if args.compare_effective_time:
            result['out_of_period'] = out_of_period
        return result

    with args.output.open('x', encoding='utf-8') as output:
        for row in questions:
            result = compare_question(row)
            if result is not None:
                output.write(json.dumps(result) + '\n')
                output.flush()


if __name__ == '__main__':
    main()
