import unittest
from agent.avatar_dialogue import parse_avatar_dialogue
class AvatarDialogueTest(unittest.TestCase):
    def test_parse_and_reject_unsafe_fields(self):
        x=parse_avatar_dialogue('{"speech":"你好","emotion":"happy","action_hint":"wave"}')
        self.assertEqual(x.speech,"你好")
        for raw in ('{"speech":"hi","emotion":"happy","action_hint":"shell"}','{"speech":"hi","emotion":"happy","action_hint":"wave","tool":"exec"}','{"speech":"","emotion":"neutral","action_hint":"none"}'):
            with self.assertRaises(ValueError): parse_avatar_dialogue(raw)
if __name__=="__main__": unittest.main()
