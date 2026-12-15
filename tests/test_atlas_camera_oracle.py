import unittest
from helioslm_v5.agent.atlas_camera_oracle import inspect_shots
def shot(n,p,q):return {"index":n,"camera":{"intrinsics":{"width":720,"height":1280,"fx":600,"fy":600,"cx":360,"cy":640},"extrinsics":{"position":p,"quaternion":q,"coordinateSystem":"rub"}}}
class AtlasOracle(unittest.TestCase):
 def test_motion(self):
    r=inspect_shots({"schema":"bitstar.zaolang-shots.v1","shots":[shot(0,[0,0,0],[0,0,0,1]),shot(1,[3,4,0],[0,0,0,-1])]})
    self.assertEqual(r["shots"][1]["translation_scene_units"],5);self.assertEqual(r["shots"][1]["rotation_degrees"],0);self.assertFalse(r["physical_consistency_verified"])
 def test_invalid(self):
    with self.assertRaises(ValueError):inspect_shots({"schema":"bitstar.zaolang-shots.v1","shots":[shot(0,[0,0,0],[0,0,0,0])]})
