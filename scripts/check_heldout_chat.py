"""Replay sealed scenarios on the public chat service without exposing expected answers to it."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

import requests

from config.settings import OLLAMA_BASE_URL
from scripts.audit_question_bank import create_service


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('criteria', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    sealed = args.criteria.read_bytes()
    digest = hashlib.sha256(sealed).hexdigest()
    cases = json.loads(sealed)
    engine = hashlib.sha256()
    project = Path.cwd()
    for folder in ('app', 'rag', 'config'):
        for path in sorted((project / folder).glob('*.py')):
            engine.update(path.name.encode() + b'\0' + path.read_bytes())
    version = engine.hexdigest()
    previous = [json.loads(line) for line in args.output.read_text(encoding='utf-8').splitlines()] if args.output.exists() else []
    if any(r['criteria'] != digest or r['engine'] != version or r['question'] != c['question'] or r['id'] != c['id']
           for r, c in zip(previous, cases, strict=False)) or len(previous) > len(cases):
        raise ValueError('Cannot append to a different evaluation snapshot')
    service = create_service()
    with args.output.open('a', encoding='utf-8') as journal:
        for case in cases[len(previous):]:
            with requests.get(OLLAMA_BASE_URL.rstrip('/') + '/api/tags', timeout=(2, 5)) as health:
                health.raise_for_status()
                if not health.json().get('models'):
                    raise RuntimeError('No local model available')
            service.reset_conversation()
            start = monotonic()
            result = service.ask(case['question'], bypass_cache=True, update_memory=False)
            row = dict(id=case['id'], topic=case['topic'], question=case['question'], engine=version, criteria=digest,
                       time=datetime.now(timezone.utc).isoformat(), seconds=round(monotonic() - start, 3),
                       answer=result['answer'], sources=[c['chunk_id'] for c in result['citations']],
                       grounded=result['is_fully_grounded'], clarification=result['needs_clarification'],
                       cache_hit=result.get('cache_hit'), abstain=result.get('abstain'), method=result.get('retrieval_method'))
            journal.write(json.dumps(row, ensure_ascii=False) + '\n')
            journal.flush()
            print(f"{case['id']}/{len(cases)}", flush=True)


if __name__ == '__main__':
    main()
