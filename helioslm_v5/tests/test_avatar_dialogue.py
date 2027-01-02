"""Avatar schema oracle; no live provider, user data or runtime actions."""
import json

try:
    import pytest
except ImportError:
    from helioslm_v5.tests._pytest_shim import pytest

from helioslm_v5.agent.avatar_dialogue import parse_avatar_dialogue


def test_parse_and_reject_unsafe_fields():
    x = parse_avatar_dialogue('{"speech":"你好","emotion":"happy","action_hint":"wave"}')
    assert (x.speech, x.emotion, x.action_hint) == ("你好", "happy", "wave")
    for raw in (
        '{"speech":"hi","emotion":"happy","action_hint":"shell"}',
        '{"speech":"hi","emotion":"happy","action_hint":"wave","tool":"exec"}',
        '{"speech":"","emotion":"neutral","action_hint":"none"}',
        '{"speech":"hi","speech":"second","emotion":"happy","action_hint":"wave"}',
        '{"speech":"hi","emotion":{},"action_hint":"wave"}',
        "[]", "{", "x" * 4097,
        json.dumps({"speech": "a" * 301, "emotion": "neutral", "action_hint": "none"}),
    ):
        with pytest.raises(ValueError):
            parse_avatar_dialogue(raw)
