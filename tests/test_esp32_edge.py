import unittest
from robotics_shared.esp32 import EdgeGate, Heartbeat, board_roles, S3, P4, C6
from robotics_shared.agents import PROFILE_AGENTS

class EdgeTests(unittest.TestCase):
    def normal(self, tick=0):
        return [Heartbeat(S3,tick,True), Heartbeat(C6,tick,True)]
    def test_all_profiles_and_both_configurations(self):
        for profile in PROFILE_AGENTS:
            self.assertEqual(set(board_roles(profile)), {S3,P4,C6})
            self.assertEqual(set(board_roles(profile, advanced=False)), {S3,C6})
            self.assertIn('vision', board_roles(profile, advanced=False)[S3])
            for advanced in (False,True):
                gate = EdgeGate(profile,advanced=advanced)
                for tick in range(3):
                    frames = self.normal(tick)
                    if advanced: frames.append(Heartbeat(P4,tick,True))
                    self.assertTrue(gate.admit(tick,frames))
    def test_missing_duplicate_stale_wrong_board_unhealthy(self):
        for frames in ([Heartbeat(S3,0,True)], [Heartbeat(S3,0,True)]*2,
                       [Heartbeat(S3,1,True),Heartbeat(C6,0,True)],
                       [Heartbeat(S3,0,True),Heartbeat(P4,0,True)],
                       [Heartbeat(S3,0,True),Heartbeat(C6,0,False)],
                       [Heartbeat(S3,0,True),Heartbeat(C6,0,True,mode="hardware")],
                       [Heartbeat(S3,0,True),Heartbeat(C6,0,True,schema="v2")],
                       [Heartbeat(S3,False,True),Heartbeat(C6,0,True)],
                       [Heartbeat(S3,0,True),Heartbeat([],0,True)]):
            gate=EdgeGate("cleanbot")
            self.assertFalse(gate.admit(0,frames))
            self.assertFalse(gate.admit(0,self.normal()))
    def test_replay_and_estop(self):
        gate=EdgeGate("cleanbot")
        self.assertTrue(gate.admit(0,self.normal()))
        self.assertFalse(gate.admit(0,self.normal()))
        self.assertFalse(gate.admit(1,self.normal(1)))
        self.assertFalse(EdgeGate("cleanbot").admit(0,self.normal(),estop=True))
    def test_advanced_requires_p4(self):
        self.assertFalse(EdgeGate("cleanbot",advanced=True).admit(0,self.normal()))
    def test_no_wire_or_hardware_authority(self):
        self.assertFalse(EdgeGate("cleanbot").admit(0,[{},{}]))
        with self.assertRaises(ValueError): EdgeGate("unknown")
if __name__ == "__main__": unittest.main()
