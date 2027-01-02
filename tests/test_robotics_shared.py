import unittest
from robotics_shared.agents import AGENTS, PROFILE_AGENTS, IMPLEMENTED
from robotics_shared.localization import Localization, Fix

class SharedTests(unittest.TestCase):
    def test_profiles(self):
        self.assertEqual(len(AGENTS),17)
        self.assertEqual(len(PROFILE_AGENTS),5)
        for roles in PROFILE_AGENTS.values():
            self.assertTrue({"gps","imu","slam","localization","safety"} <= roles)
        self.assertLess(len(IMPLEMENTED), len(AGENTS))

    def test_sensor_fusion(self):
        loc=Localization()
        for i in range(1,11):
            self.assertTrue(loc.advance(i*.1,.09,0.))
        self.assertAlmostEqual(loc.x,.9)
        self.assertTrue(loc.correct(Fix("rtk",1.,1.,0.,.02)))
        self.assertLess(abs(loc.x-1.),.01)
        self.assertFalse(loc.correct(Fix("rtk",1.,1.,0.,.02)))
        self.assertFalse(loc.correct(Fix("gps",.1,1.,0.,1.)))
        self.assertFalse(loc.correct(Fix("slam",1.,100.,0.,.02)))
        self.assertTrue(loc.correct(Fix("slam",1.,1.,0.,.1)))
        self.assertFalse(loc.correct(Fix("gps",1.,float("nan"),0.,1.)))
        self.assertFalse(loc.advance(1.,.1,0.))
        self.assertFalse(loc.healthy)
