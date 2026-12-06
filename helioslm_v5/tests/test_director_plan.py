import copy
import json
from pathlib import Path

import pytest

from helioslm_v5.agent.director_plan import validate_director_plan


CONTRACT = json.loads((Path(__file__).resolve().parents[2] / 'docs/world-physics-v1.json').read_text(encoding='utf-8'))
SHA = 'a' * 64
SHOT = dict(shot_id='s1', scene_id='scene', actor_ids=['actor'], start_ms=0,
            end_ms=1000, action='walk', camera='fixed', rules=['body_contact'], asset_sha256=SHA)


def plan():
    return dict(version='world-physics-v1', profile='realistic', shots=[copy.deepcopy(SHOT)])


def test_valid_is_not_physics_approval():
    p = plan()
    p['shots'].append(dict(SHOT, shot_id='s2', start_ms=1000, end_ms=2000))
    assert validate_director_plan(p, CONTRACT, {SHA}) == dict(shot_count=2, duration_ms=2000, physics_status='unknown')


@pytest.mark.parametrize('field,value', [('start_ms', 1), ('end_ms', True), ('end_ms', 0),
                                        ('rules', ['invented']), ('actor_ids', ['a', 'a']),
                                        ('asset_sha256', 'b' * 64), ('camera', ''),
                                        ('exception', {'approved': True})])
def test_invalid_shot(field, value):
    p = plan()
    p['shots'][0][field] = value
    with pytest.raises(ValueError):
        validate_director_plan(p, CONTRACT, {SHA})


def test_duplicate_shot():
    p = plan()
    p['shots'].append(dict(SHOT, start_ms=1000, end_ms=2000))
    with pytest.raises(ValueError):
        validate_director_plan(p, CONTRACT, {SHA})


def test_missing_host_evidence():
    with pytest.raises(ValueError):
        validate_director_plan(plan(), CONTRACT, set())
