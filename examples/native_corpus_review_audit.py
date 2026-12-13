"""Audit archived review candidates; byte integrity never grants training rights."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath


def audit_review_bundle(root):
    root = Path(root).resolve()
    manifest = json.loads((root/'sha256-manifest.json').read_text(encoding='utf-8-sig'))
    entries = manifest['files']
    if not isinstance(entries, list) or not entries:
        raise ValueError('nonempty file manifest required')
    verified = set()
    identities = {}
    for entry in entries:
        name = entry['path']
        if (not isinstance(name, str) or not name or '\\' in name or ':' in name
                or PurePosixPath(name).is_absolute() or any(x in ('', '.', '..') for x in name.split('/'))
                or name.casefold() in verified):
            raise ValueError('unsafe or duplicate manifest path')
        verified.add(name.casefold())
        identities[name] = entry['sha256']
        path = (root/name).resolve()
        if not path.is_relative_to(root):
            raise ValueError('path outside bundle')
        h = hashlib.sha256()
        with path.open('rb') as source:
            before = os.fstat(source.fileno())
            size = 0
            for chunk in iter(lambda: source.read(1024*1024), b''):
                h.update(chunk); size += len(chunk)
            after = os.fstat(source.fileno())
            if any(getattr(before,k) != getattr(after,k) for k in ('st_size','st_mtime_ns','st_ctime_ns','st_ino','st_dev')):
                raise ValueError('bundle file changed during hash')
        if type(entry['bytes']) is not int or size != entry['bytes'] or h.hexdigest() != entry['sha256']:
            raise ValueError('bundle file digest mismatch')
    required = {'candidates/train-review-v3.jsonl', 'parent-source-identity.json', 'parent-rights-review.json'}
    if not required.issubset(verified):
        raise ValueError('required evidence not in manifest')
    sources = json.loads((root/'parent-source-identity.json').read_text(encoding='utf-8-sig'))
    source_ids = {x['id']: x for x in sources}
    if len(source_ids) != len(sources):
        raise ValueError('duplicate source identity')
    for source in sources:
        for name, key in [('raw_body', 'raw_body_sha256'), ('extracted_text', 'extracted_sha256')]:
            if identities.get(source[name]) != source[key]:
                raise ValueError('source identity not bound to verified file')
    rights = json.loads((root/'parent-rights-review.json').read_text(encoding='utf-8-sig'))
    rights_ids = {x['source_id'] for x in rights['sources']}
    rows = [json.loads(line) for line in (root/'candidates/train-review-v3.jsonl').read_text(encoding='utf-8').splitlines() if line]
    if not rows:
        raise ValueError('empty candidate set')
    problems = []
    for row in rows:
        source = source_ids.get(row.get('source_id'))
        if source is None or source['raw_body_sha256'] != row.get('source_revision'):
            problems.append('source_revision_mismatch')
        if row.get('source_id') not in rights_ids:
            problems.append('rights_evidence_missing')
        if not row.get('group_id') or not row.get('attribution'):
            problems.append('group_or_attribution_missing')
        if row.get('split') != 'train_review_only' or row.get('approved') is not False or row.get('training_allowed') is not False:
            problems.append('historical_review_scope_changed')
    return {'listed_files_verified': len(entries), 'candidate_rows': len(rows),
            'groups': len({r.get('group_id') for r in rows}), 'problems': sorted(set(problems)),
            'source_links_verified': not problems, 'formal_training_allowed': False,
            'scope': 'Historical review-only evidence audit, not corpus rights approval, semantic decontamination or formal native corpus acceptance'}
