import copy
import json
from pathlib import Path

try:
    import pytest
except ImportError:
    # v5.294: this file is also executed directly by the daily TESTS
    # suite (case_upstream_suites.test_director_plan_suite), where
    # pytest is not installed. The shim covers exactly the two pytest
    # features used below: raises (pytest semantics: re.search on
    # str(exception) when match is given) and mark.parametrize. Unlike
    # the older identity shims, parametrize here must RECORD the mark
    # on the function as ``pytestmark`` — the daily-gate wrapper reads
    # the case list back from that attribute (same attribute real
    # pytest sets) and iterates the cases itself.
    import contextlib as _contextlib
    import re as _re

    class _ParametrizeMark:
        def __init__(self, args, kwargs):
            self.name = "parametrize"
            self.args = args
            self.kwargs = kwargs

    class _Mark:
        @staticmethod
        def parametrize(*args, **kwargs):
            def deco(f):
                f.pytestmark = [_ParametrizeMark(args, kwargs)]
                return f
            return deco

    class _PytestShim:
        mark = _Mark()

        @staticmethod
        @_contextlib.contextmanager
        def raises(exc, match=None):
            try:
                yield
            except exc as e:
                if match is not None and not _re.search(match, str(e)):
                    raise AssertionError(
                        f"raised {e!r}, which does not match /{match}/"
                    ) from None
                return
            raise AssertionError(f"{exc.__name__} was not raised")

    pytest = _PytestShim()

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


def test_vehicle_direction_oracle():
    from helioslm_v5.agent.vehicle_motion_oracle import evaluate_vehicle_direction
    shot = dict(shot_id='s1', scene_id='scene', asset_sha256='a' * 64,
                start_ms=0, end_ms=1000, rules=['vehicle_motion'], actor_ids=['car1', 'car2'])
    observation = {k: shot[k] for k in ('shot_id', 'scene_id', 'asset_sha256', 'start_ms', 'end_ms')}
    observation.update(actor_id='car1', version='world-physics-v1', coordinate_space='world_m', calibrated=True,
                       straight_segment=True, gear='forward', start_position=[0, 0, 0],
                       end_position=[2, 1, 0], heading=[0.8944271909999159, 0.4472135954999579, 0])
    cases = [
        ({}, 'pass'),
        ({'gear': 'reverse'}, 'fail'),
        ({'end_position': [-2, -1, 0]}, 'fail'),
        ({'gear': 'reverse', 'end_position': [-2, -1, 0]}, 'pass'),
        ({'end_position': [0, 0, 2]}, 'unknown'),
        ({'end_position': [0, 0, 0]}, 'unknown'),
        ({'heading': [0, 0, 0]}, 'unknown'),
        ({'end_position': [float('nan'), 0, 0]}, 'unknown'),
        ({'end_position': [True, 0, 0]}, 'unknown'),
        ({'coordinate_space': 'camera'}, 'unknown'),
        ({'calibrated': False}, 'unknown'),
        ({'straight_segment': False}, 'unknown'),
        ({'asset_sha256': 'b' * 64}, 'unknown'),
        ({'shot_id': 's2'}, 'unknown'),
        ({'end_ms': 999}, 'unknown'),
        ({'version': 'world-physics-v2'}, 'unknown'),
        ({'gear': 'neutral'}, 'unknown'),
        ({'start_ms': False}, 'unknown'),
        ({'actor_id': 'car2'}, 'unknown'),
        ({'actor_id': None}, 'unknown'),
    ]
    for changes, status in cases:
        result = evaluate_vehicle_direction(shot, dict(observation, **changes), expected_actor_id='car1')
        assert result['status'] == status, (changes, result)
        assert result['physics_status'] == 'unknown'
    assert evaluate_vehicle_direction(shot, None, expected_actor_id='car1')['status'] == 'unknown'
    assert evaluate_vehicle_direction(dict(shot, rules=[]), observation, expected_actor_id='car1')['status'] == 'unknown'
    assert evaluate_vehicle_direction(shot, observation)['reason'] == 'actor_binding'
    assert evaluate_vehicle_direction(dict(shot, actor_ids=['car2']), observation,
                                      expected_actor_id='car1')['reason'] == 'actor_binding'
    malformed = [
        dict(shot, actor_ids=['car1', 'car1']),
        dict(shot, actor_ids=['car1', ' ']),
        dict(shot, actor_ids=['car1', {}]),
        dict(shot, actor_ids=['car1', False]),
        dict(shot, rules=['vehicle_motion', 'vehicle_motion']),
        dict(shot, rules=['vehicle_motion', ' ']),
        dict(shot, rules=['vehicle_motion', {}]),
    ]
    results = [evaluate_vehicle_direction(item, observation, expected_actor_id='car1')
               for item in malformed]
    assert all(r['status'] == r['physics_status'] == 'unknown' for r in results), results


@pytest.mark.parametrize('end_ms,accepted', [(2**53 - 1, True), (2**53, False), (2**53 + 1, False)])
def test_director_wire_time_bounds(end_ms, accepted):
    p = plan()
    p['shots'][0]['end_ms'] = end_ms
    if accepted:
        assert validate_director_plan(p, CONTRACT, {SHA})['duration_ms'] == end_ms
    else:
        with pytest.raises(ValueError, match='shot timeline'):
            validate_director_plan(p, CONTRACT, {SHA})


@pytest.mark.parametrize('end_ms,status', [(2**53 - 1, 'pass'), (2**53, 'unknown'), (2**53 + 1, 'unknown')])
def test_vehicle_wire_time_bounds(end_ms, status):
    from helioslm_v5.agent.vehicle_motion_oracle import evaluate_vehicle_direction
    shot = dict(SHOT, end_ms=end_ms, rules=['vehicle_motion'])
    observation = {k: shot[k] for k in ('shot_id', 'scene_id', 'asset_sha256', 'start_ms', 'end_ms')}
    observation.update(actor_id='actor', version='world-physics-v1', coordinate_space='world_m', calibrated=True,
                       straight_segment=True, gear='forward', start_position=[0, 0, 0],
                       end_position=[1, 0, 0], heading=[1, 0, 0])
    result = evaluate_vehicle_direction(shot, observation, expected_actor_id='actor')
    assert result['status'] == status
    assert result['physics_status'] == 'unknown'


def test_vehicle_coordinate_invariance_and_host_binding():
    """Independent axis fixtures: moving the world cannot change direction.

    Expected labels come from the signed axis motion, not the production
    cosine calculation. A local pass never becomes full physics approval.
    """
    from helioslm_v5.agent.vehicle_motion_oracle import evaluate_vehicle_direction

    shot = dict(SHOT, rules=['vehicle_motion'])
    bindings = {k: shot[k] for k in
                ('shot_id', 'scene_id', 'asset_sha256', 'start_ms', 'end_ms')}
    for gear in ('forward', 'reverse'):
        for direction in (-1, 0, 1):
            expected = ('unknown' if direction == 0 else
                        'pass' if (direction == 1) == (gear == 'forward') else 'fail')
            heading = [1, 0, 0]
            displacement = [direction, 1 if direction == 0 else 0, 0]
            for _ in range(4):
                for origin in ([0, 0, 0], [10, -7, 4]):
                    observation = dict(bindings, actor_id='actor',
                                       version='world-physics-v1', coordinate_space='world_m',
                                       calibrated=True, straight_segment=True, gear=gear,
                                       start_position=origin, heading=heading,
                                       end_position=[a + b for a, b in zip(origin, displacement)])
                    result = evaluate_vehicle_direction(shot, observation, expected_actor_id='actor')
                    assert result['status'] == expected, (gear, direction, origin, heading)
                    assert result['physics_status'] == 'unknown'
                    for field, bad in [('actor_id', 'other'), ('asset_sha256', 'b' * 64),
                                       ('coordinate_space', 'camera'), ('calibrated', False)]:
                        rejected = evaluate_vehicle_direction(
                            shot, dict(observation, **{field: bad}), expected_actor_id='actor')
                        assert rejected['status'] == rejected['physics_status'] == 'unknown'
                heading = [-heading[1], heading[0], heading[2]]
                displacement = [-displacement[1], displacement[0], displacement[2]]
