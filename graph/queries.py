# -*- coding: utf-8 -*-
"""
VietLabor AI - Canonical Graph Cypher Queries
Parameterized Cypher statements for the normalized (:LegalDocument) -> (:Article) -> (:Chunk/:Clause)
graph model and normative lineage traversal (REPLACES / AMENDS / GUIDES / PENALIZES / REFERENCES).
"""
from __future__ import annotations


class GraphQueries:
    """Canonical Cypher queries avoiding m x n clause cross-products and supporting full lineage."""

    # 1. Schema constraints & indexes
    CREATE_CONSTRAINTS = [
        "CREATE CONSTRAINT document_id_unique IF NOT EXISTS FOR (d:LegalDocument) REQUIRE d.doc_id IS UNIQUE",
        "CREATE CONSTRAINT article_canonical_id_unique IF NOT EXISTS FOR (a:Article) REQUIRE a.article_id IS UNIQUE",
        "CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE",
        "CREATE CONSTRAINT chapter_id_unique IF NOT EXISTS FOR (ch:Chapter) REQUIRE ch.chapter_id IS UNIQUE",
        "CREATE INDEX article_doc_number IF NOT EXISTS FOR (a:Article) ON (a.doc_id, a.number)",
        "CREATE INDEX article_doc_code IF NOT EXISTS FOR (a:Article) ON (a.doc_id, a.article_code)",
        "CREATE INDEX chunk_article_ordinal IF NOT EXISTS FOR (c:Chunk) ON (c.article_id, c.ordinal)",
    ]

    # 2. Structural node & hierarchy ingestion
    UPSERT_DOCUMENTS = """
    UNWIND $batch AS doc
    MERGE (d:LegalDocument {doc_id: doc.doc_id})
    SET d.doc_title = doc.doc_title,
        d.document_no = doc.document_no,
        d.document_type = doc.document_type,
        d.source_role = doc.source_role,
        d.issuer = doc.issuer,
        d.effective_from = doc.effective_from,
        d.effective_to = doc.effective_to,
        d.status = doc.status,
        d.domain = doc.domain,
        d.scope_tier = doc.scope_tier,
        d.in_corpus = doc.in_corpus
    """

    UPSERT_CHAPTERS = """
    UNWIND $batch AS ch_item
    MERGE (ch:Chapter {chapter_id: ch_item.chapter_id})
    SET ch.doc_id = ch_item.doc_id,
        ch.title = ch_item.title
    WITH ch, ch_item
    MATCH (d:LegalDocument {doc_id: ch_item.doc_id})
    MERGE (d)-[:HAS_CHAPTER]->(ch)
    """

    UPSERT_ARTICLES = """
    UNWIND $batch AS art
    MERGE (a:Article {article_id: art.article_id})
    SET a.doc_id = art.doc_id,
        a.number = art.number,
        a.article_code = art.article_code,
        a.title = art.title,
        a.chapter = art.chapter,
        a.chunk_id = art.chunk_id,
        a.chunk_ids = art.chunk_ids,
        a.content = art.content
    WITH a, art
    MATCH (d:LegalDocument {doc_id: art.doc_id})
    MERGE (d)-[:HAS_ARTICLE]->(a)
    WITH a, art
    OPTIONAL MATCH (ch:Chapter {chapter_id: art.chapter_id})
    FOREACH (_ IN CASE WHEN ch IS NOT NULL THEN [1] ELSE [] END |
        MERGE (ch)-[:HAS_ARTICLE]->(a)
    )
    """

    UPSERT_CHUNKS = """
    UNWIND $batch AS ck
    MERGE (c:Chunk {chunk_id: ck.chunk_id})
    SET c:Clause,
        c.article_id = ck.article_id,
        c.doc_id = ck.doc_id,
        c.article_number = ck.article_number,
        c.clause_number = ck.clause_number,
        c.point = ck.point,
        c.status = ck.status,
        c.ordinal = ck.ordinal
    WITH c, ck
    MATCH (a:Article {article_id: ck.article_id})
    MERGE (a)-[:HAS_CHUNK]->(c)
    FOREACH (_ IN CASE WHEN ck.clause_number IS NOT NULL AND ck.clause_number <> '' THEN [1] ELSE [] END |
        MERGE (a)-[:HAS_CLAUSE]->(c)
    )
    """

    # 3. Canonical 1-to-1 article & document relationships (zero m x n explosion)
    UPSERT_ARTICLE_REFERENCES = """
    UNWIND $batch AS ref
    MATCH (src_art:Article {article_id: ref.source_article_id})
    MATCH (tgt_art:Article {article_id: ref.target_article_id})
    MERGE (src_art)-[r:REFERENCES]->(tgt_art)
    SET r.citation = ref.citation,
        r.target_clause = ref.target_clause,
        r.target_point = ref.target_point
    """

    UPSERT_ARTICLE_GUIDES = """
    UNWIND $batch AS bridge
    MATCH (src_art:Article {article_id: bridge.source_article_id})
    MATCH (tgt_art:Article {article_id: bridge.target_article_id})
    MERGE (src_art)-[r:GUIDES]->(tgt_art)
    SET r.description = bridge.description
    """

    UPSERT_ARTICLE_PENALIZES = """
    UNWIND $batch AS bridge
    MATCH (src_art:Article {article_id: bridge.source_article_id})
    MATCH (tgt_art:Article {article_id: bridge.target_article_id})
    MERGE (src_art)-[r:PENALIZES]->(tgt_art)
    SET r.description = bridge.description
    """

    UPSERT_ARTICLE_AMENDS = """
    UNWIND $batch AS edge
    MATCH (src_art:Article {article_id: edge.source_article_id})
    MATCH (tgt_art:Article {article_id: edge.target_article_id})
    MERGE (src_art)-[r:AMENDS]->(tgt_art)
    SET r.citation = edge.citation,
        r.description = edge.description
    """

    UPSERT_DOCUMENT_REPLACES = """
    UNWIND $batch AS edge
    MATCH (src:LegalDocument {doc_id: edge.source_doc_id})
    MATCH (tgt:LegalDocument {doc_id: edge.target_doc_id})
    MERGE (src)-[r:REPLACES]->(tgt)
    SET r.note = edge.note
    """

    UPSERT_DOCUMENT_AMENDS = """
    UNWIND $batch AS edge
    MATCH (src:LegalDocument {doc_id: edge.source_doc_id})
    MATCH (tgt:LegalDocument {doc_id: edge.target_doc_id})
    MERGE (src)-[r:AMENDS]->(tgt)
    SET r.note = edge.note
    """

    UPSERT_DOCUMENT_GUIDES = """
    UNWIND $batch AS edge
    MATCH (src:LegalDocument {doc_id: edge.source_doc_id})
    MATCH (tgt:LegalDocument {doc_id: edge.target_doc_id})
    MERGE (src)-[r:GUIDES]->(tgt)
    SET r.note = edge.note
    """

    # 4. Retrieval & Subgraph Traversal Queries
    GET_STATUTORY_BRIDGE = """
    MATCH (doc:LegalDocument {doc_id: $doc_id})-[:HAS_ARTICLE]->(art:Article)
    WHERE art.number = $article_number OR art.article_code = toString($article_number)
    MATCH (guiding_doc:LegalDocument)-[:HAS_ARTICLE]->(guiding_art:Article)-[r:GUIDES]->(art)
    RETURN guiding_doc.doc_id AS guiding_doc_id,
           guiding_doc.doc_title AS guiding_doc_title,
           guiding_art.number AS guiding_article_number,
           guiding_art.title AS guiding_article_title,
           guiding_art.chunk_id AS guiding_chunk_id,
           guiding_art.content AS guiding_content,
           type(r) AS relation_type
    """

    GET_FRAMEWORK_FROM_DECREE = """
    MATCH (guiding_doc:LegalDocument {doc_id: $guiding_doc_id})-[:HAS_ARTICLE]->(guiding_art:Article)
    WHERE guiding_art.number = $guiding_article_number OR guiding_art.article_code = toString($guiding_article_number)
    MATCH (guiding_art)-[:GUIDES]->(framework_art:Article)<-[:HAS_ARTICLE]-(framework_doc:LegalDocument)
    RETURN framework_doc.doc_id AS framework_doc_id,
           framework_doc.doc_title AS framework_doc_title,
           framework_art.number AS framework_article_number,
           framework_art.title AS framework_article_title,
           framework_art.chunk_id AS framework_chunk_id,
           framework_art.content AS framework_content
    """

    GET_PENALTIES_FOR_ARTICLE = """
    MATCH (violated_art:Article)
    WHERE violated_art.doc_id = $doc_id
      AND (violated_art.number = $article_number OR violated_art.article_code = toString($article_number))
    MATCH (penalty_art:Article)-[:PENALIZES]->(violated_art)
    MATCH (penalty_doc:LegalDocument)-[:HAS_ARTICLE]->(penalty_art)
    WHERE COALESCE(toUpper(penalty_doc.status), '') <> 'REPEALED'
    RETURN penalty_doc.doc_id AS penalty_doc_id,
           penalty_doc.doc_title AS penalty_doc_title,
           penalty_art.number AS penalty_article_number,
           penalty_art.title AS penalty_article_title,
           penalty_art.chunk_id AS penalty_chunk_id,
           penalty_art.content AS penalty_content
    """

    MULTI_HOP_LEGAL_CHAIN = """
    MATCH (doc:LegalDocument {doc_id: $doc_id})-[:HAS_ARTICLE]->(art:Article)
    WHERE art.number = $article_number OR art.article_code = toString($article_number)
    OPTIONAL MATCH (guiding_art:Article)-[:GUIDES]->(art)
    OPTIONAL MATCH (guiding_doc:LegalDocument)-[:HAS_ARTICLE]->(guiding_art)
    OPTIONAL MATCH (penalty_art:Article)-[:PENALIZES]->(art)
    OPTIONAL MATCH (penalty_doc:LegalDocument)-[:HAS_ARTICLE]->(penalty_art)
    WHERE penalty_doc IS NULL OR COALESCE(toUpper(penalty_doc.status), '') <> 'REPEALED'
    RETURN art.doc_id AS framework_doc_id,
           art.number AS framework_article_number,
           art.title AS framework_title,
           art.chunk_id AS framework_chunk_id,
           art.content AS framework_content,
           collect(DISTINCT {
               doc_id: guiding_doc.doc_id,
               article: guiding_art.number,
               chunk_id: guiding_art.chunk_id,
               content: guiding_art.content
           }) AS guiding_articles,
           collect(DISTINCT {
               doc_id: penalty_doc.doc_id,
               article: penalty_art.number,
               chunk_id: penalty_art.chunk_id,
               content: penalty_art.content
           }) AS penalty_articles
    """

    # 5. Full Hierarchical & Normative Lineage (OPTIONAL MATCH on Chapter + REPLACES / AMENDS / GUIDES)
    GET_ARTICLE_LINEAGE = """
    MATCH (doc:LegalDocument {doc_id: $doc_id})-[:HAS_ARTICLE]->(art:Article)
    WHERE art.number = $article_number OR art.article_code = toString($article_number)
    OPTIONAL MATCH (doc)-[:HAS_CHAPTER]->(ch:Chapter)-[:HAS_ARTICLE]->(art)
    OPTIONAL MATCH (doc)-[:REPLACES]->(replaces_doc:LegalDocument)
    OPTIONAL MATCH (replaced_by_doc:LegalDocument)-[:REPLACES]->(doc)
    OPTIONAL MATCH (doc)-[:AMENDS]->(amends_doc:LegalDocument)
    OPTIONAL MATCH (amended_by_doc:LegalDocument)-[:AMENDS]->(doc)
    OPTIONAL MATCH (guiding_doc:LegalDocument)-[:GUIDES]->(doc)
    OPTIONAL MATCH (art)-[:AMENDS]->(amends_art:Article)
    OPTIONAL MATCH (amended_by_art:Article)-[:AMENDS]->(art)
    RETURN doc.doc_id AS doc_id,
           doc.doc_title AS doc_title,
           doc.document_no AS document_no,
           doc.status AS status,
           COALESCE(ch.title, art.chapter, '') AS chapter_title,
           art.article_id AS article_id,
           art.number AS article_number,
           art.title AS article_title,
           art.chunk_id AS chunk_id,
           art.content AS article_content,
           collect(DISTINCT replaces_doc.doc_id) AS replaces_docs,
           collect(DISTINCT replaced_by_doc.doc_id) AS replaced_by_docs,
           collect(DISTINCT amends_doc.doc_id) AS amends_docs,
           collect(DISTINCT amended_by_doc.doc_id) AS amended_by_docs,
           collect(DISTINCT guiding_doc.doc_id) AS guiding_docs,
           collect(DISTINCT amends_art.article_id) AS amends_articles,
           collect(DISTINCT amended_by_art.article_id) AS amended_by_articles
    """

    GET_DOCUMENT_LINEAGE = """
    MATCH (doc:LegalDocument {doc_id: $doc_id})
    OPTIONAL MATCH (doc)-[:REPLACES]->(replaces_doc:LegalDocument)
    OPTIONAL MATCH (replaced_by_doc:LegalDocument)-[:REPLACES]->(doc)
    OPTIONAL MATCH (doc)-[:AMENDS]->(amends_doc:LegalDocument)
    OPTIONAL MATCH (amended_by_doc:LegalDocument)-[:AMENDS]->(doc)
    OPTIONAL MATCH (doc)-[:GUIDES]->(guides_doc:LegalDocument)
    OPTIONAL MATCH (guided_by_doc:LegalDocument)-[:GUIDES]->(doc)
    RETURN doc.doc_id AS doc_id,
           doc.document_no AS document_no,
           doc.doc_title AS doc_title,
           doc.status AS status,
           collect(DISTINCT replaces_doc.doc_id) AS replaces_docs,
           collect(DISTINCT replaced_by_doc.doc_id) AS replaced_by_docs,
           collect(DISTINCT amends_doc.doc_id) AS amends_docs,
           collect(DISTINCT amended_by_doc.doc_id) AS amended_by_docs,
           collect(DISTINCT guides_doc.doc_id) AS guides_docs,
           collect(DISTINCT guided_by_doc.doc_id) AS guided_by_docs
    """

    # 6. Live Retrieval Expansion: Resolves canonical Article links into valid corpus chunk_ids
    RELATED_ARTICLE_CHUNKS = """
    UNWIND $seeds AS seed
    MATCH (a:Article)
    WHERE a.doc_id = seed.doc_id
      AND (a.number = seed.number OR a.article_code = toString(seed.number))
    MATCH (a)-[r:GUIDES|PENALIZES|REFERENCES|AMENDS]-(b:Article)
    WHERE NOT (b.doc_id = seed.doc_id AND (b.number = seed.number OR b.article_code = toString(seed.number)))
    OPTIONAL MATCH (b_doc:LegalDocument {doc_id: b.doc_id})
    WHERE b_doc IS NULL OR COALESCE(toUpper(b_doc.status), '') <> 'REPEALED'
    OPTIONAL MATCH (b)-[:HAS_CHUNK]->(ch:Chunk)
    WITH seed, b, ch, type(r) AS relation, startNode(r) = b AS b_is_source
    ORDER BY b.doc_id, b.article_code, COALESCE(ch.ordinal, 0)
    WITH seed, b, relation, b_is_source,
         CASE
             WHEN count(ch) > 0 THEN collect(ch.chunk_id)[0..3]
             WHEN b.chunk_id IS NOT NULL THEN [b.chunk_id]
             ELSE []
         END AS chunk_ids
    UNWIND chunk_ids AS cid
    RETURN DISTINCT seed.doc_id AS seed_doc_id,
           seed.number AS seed_article,
           cid AS chunk_id,
           b.doc_id AS doc_id,
           b.number AS article_number,
           relation,
           b_is_source
    LIMIT $limit
    """

    # 7. Statutory References
    GET_REFERENCES_FOR_ARTICLE = """
    MATCH (art:Article)
    WHERE art.doc_id = $doc_id
      AND (art.number = $article_number OR art.article_code = toString($article_number))
    MATCH (art)-[r:REFERENCES]->(target:Article)
    RETURN target.doc_id AS target_doc_id,
           target.number AS target_article_number,
           target.article_id AS target_article_id,
           target.chunk_id AS target_chunk_id,
           target.title AS target_title,
           r.citation AS citation,
           r.target_clause AS target_clause,
           r.target_point AS target_point
    """


# Module-level aliases for convenience
CREATE_CONSTRAINTS = GraphQueries.CREATE_CONSTRAINTS
GET_STATUTORY_BRIDGE = GraphQueries.GET_STATUTORY_BRIDGE
GET_FRAMEWORK_FROM_DECREE = GraphQueries.GET_FRAMEWORK_FROM_DECREE
GET_PENALTIES_FOR_ARTICLE = GraphQueries.GET_PENALTIES_FOR_ARTICLE
MULTI_HOP_LEGAL_CHAIN = GraphQueries.MULTI_HOP_LEGAL_CHAIN
GET_ARTICLE_LINEAGE = GraphQueries.GET_ARTICLE_LINEAGE
GET_DOCUMENT_LINEAGE = GraphQueries.GET_DOCUMENT_LINEAGE
RELATED_ARTICLE_CHUNKS = GraphQueries.RELATED_ARTICLE_CHUNKS
GET_REFERENCES_FOR_ARTICLE = GraphQueries.GET_REFERENCES_FOR_ARTICLE
