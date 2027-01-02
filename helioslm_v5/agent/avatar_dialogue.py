"""Pure model-output adapter for interactive avatar dialogue, not a tool executor."""
import json
from dataclasses import dataclass

@dataclass(frozen=True)
class AvatarDialogue:
    speech: str
    emotion: str
    action_hint: str

_EMOTIONS = frozenset({"neutral", "happy", "surprised", "sad", "shy"})
_ACTIONS = frozenset({"none", "nod", "wave", "smile"})

def parse_avatar_dialogue(raw: str) -> AvatarDialogue:
    """Strict, bounded response contract: no URLs, tool calls or user identifiers are accepted as fields."""
    if not isinstance(raw, str) or len(raw) > 4096:
        raise ValueError("invalid avatar response")
    obj = json.loads(raw)
    if not isinstance(obj, dict) or set(obj) != {"speech","emotion","action_hint"}:
        raise ValueError("unexpected avatar response fields")
    speech, emotion, action = obj["speech"], obj["emotion"], obj["action_hint"]
    if not isinstance(speech,str) or not speech.strip() or len(speech)>300 or not isinstance(emotion,str) or emotion not in _EMOTIONS or not isinstance(action,str) or action not in _ACTIONS:
        raise ValueError("invalid avatar response")
    return AvatarDialogue(speech.strip(), emotion, action)

AVATAR_RESPONSE_INSTRUCTION = (
    'Reply as JSON only with keys speech (1–300 characters), emotion '
    '(neutral/happy/surprised/sad/shy), and action_hint (none/nod/wave/smile). '
    'Action hints are visual suggestions, not executable commands.'
)
