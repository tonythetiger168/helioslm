"""CPU-only structural gate; not a physics oracle or execution permission."""
import re

# Millisecond timestamps must round-trip through JavaScript exactly.
MAX_WIRE_INTEGER = (1 << 53) - 1


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def validate_director_plan(plan, contract, trusted_assets):
    """Reject ungrounded shot plans. trusted_assets is supplied by the host.

    A valid structure does not establish physical correctness or authorize
    generation. Exceptions are deliberately unsupported until a trusted
    approval adapter exists.
    """
    def require(ok, message):
        if not ok:
            raise ValueError(message)

    require(contract.get('version') == 'world-physics-v1', 'contract version')
    require(isinstance(plan, dict) and set(plan) == {'version', 'profile', 'shots'}, 'plan fields')
    require(plan['version'] == contract['version'], 'plan version')
    require(plan['profile'] in contract['profiles'], 'profile')
    shots = plan['shots']
    require(isinstance(shots, list) and bool(shots), 'shots')
    ids = set()
    cursor = 0
    for shot in shots:
        fields = {'shot_id', 'scene_id', 'actor_ids', 'start_ms', 'end_ms',
                  'action', 'camera', 'rules', 'asset_sha256'}
        require(isinstance(shot, dict) and set(shot) == fields, 'shot fields')
        sid = shot['shot_id']
        require(_text(sid) and sid not in ids and _text(shot['scene_id']), 'shot identity')
        ids.add(sid)
        actors = shot['actor_ids']
        require(isinstance(actors, list) and all(_text(a) for a in actors)
                and len(actors) == len(set(actors)), 'actor identity')
        start, end = shot['start_ms'], shot['end_ms']
        require(type(start) is int and type(end) is int and start == cursor and 0 <= start < end <= MAX_WIRE_INTEGER, 'shot timeline')
        cursor = end
        require(_text(shot['action']) and _text(shot['camera']), 'shot description')
        rules = shot['rules']
        require(isinstance(rules, list) and all(_text(r) and r in contract['ruleIds'] for r in rules)
                and len(rules) == len(set(rules)) and bool(rules), 'rule IDs')
        sha = shot['asset_sha256']
        require(isinstance(sha, str) and re.fullmatch(r'[0-9a-f]{64}', sha)
                and sha in trusted_assets, 'untrusted asset')
    return {'shot_count': len(shots), 'duration_ms': cursor, 'physics_status': 'unknown'}
