import hashlib
import json
try:
    import pytest
except ImportError:
    # v5.301: also executed directly by the daily gate (no pytest installed).
    from helioslm_v5.tests._pytest_shim import pytest
from examples.native_corpus_review_audit import audit_review_bundle


def bundle(root, approved=False):
    files = {'parent-source-identity.json': [{'id':'s','raw_body_sha256':hashlib.sha256(b'fixture').hexdigest(),'raw_body':'source.txt','extracted_text':'source.txt','extracted_sha256':hashlib.sha256(b'fixture').hexdigest()}],
             'parent-rights-review.json': {'sources':[{'source_id':'s'}]}}
    entries=[]
    (root/'source.txt').write_bytes(b'fixture')
    for name,obj in files.items():
        (root/name).write_text(json.dumps(obj),encoding='utf-8')
    (root/'candidates').mkdir()
    (root/'candidates/train-review-v3.jsonl').write_text(json.dumps({'source_id':'s','source_revision':hashlib.sha256(b'fixture').hexdigest(),'group_id':'g','attribution':'fixture','split':'train_review_only','approved':approved,'training_allowed':False})+'\n',encoding='utf-8')
    for name in [*files,'source.txt','candidates/train-review-v3.jsonl']:
        data=(root/name).read_bytes()
        entries.append(dict(path=name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
    (root/'sha256-manifest.json').write_text(json.dumps({'files':entries}),encoding='utf-8')


def test_valid_bytes_never_grant_training_rights(tmp_path):
    bundle(tmp_path)
    r=audit_review_bundle(tmp_path)
    assert r['source_links_verified'] and not r['formal_training_allowed']


def test_changed_rights_scope_is_reported(tmp_path):
    bundle(tmp_path,approved=True)
    r=audit_review_bundle(tmp_path)
    assert r['problems']==['historical_review_scope_changed']
    assert not r['formal_training_allowed']


def test_corrupt_evidence_refused(tmp_path):
    bundle(tmp_path)
    (tmp_path/'parent-rights-review.json').write_text('{}',encoding='utf-8')
    with pytest.raises(ValueError,match='digest'):
        audit_review_bundle(tmp_path)
