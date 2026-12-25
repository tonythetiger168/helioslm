import unittest
from helioslm_v5.agent.atlas_camera_oracle import inspect_shots
def shot(n,p,q):return {"index":n,"camera":{"intrinsics":{"width":720,"height":1280,"fx":600,"fy":600,"cx":360,"cy":640},"extrinsics":{"position":p,"quaternion":q,"coordinateSystem":"rub"}}}
class AtlasOracle(unittest.TestCase):
 def test_motion(self):
    r=inspect_shots({"schema":"bitstar.zaolang-shots.v1","shots":[shot(0,[0,0,0],[0,0,0,1]),shot(1,[3,4,0],[0,0,0,-1])]})
    self.assertEqual(r["shots"][1]["translation_scene_units"],5);self.assertEqual(r["shots"][1]["rotation_degrees"],0);self.assertFalse(r["physical_consistency_verified"])
 def test_invalid(self):
    with self.assertRaises(ValueError):inspect_shots({"schema":"bitstar.zaolang-shots.v1","shots":[shot(0,[0,0,0],[0,0,0,0])]})
 def test_rejects_malformed_numeric_camera(self):
    from copy import deepcopy
    base=shot(0,[0,0,0],[0,0,0,1])
    for path,value in [
        (("index",),True), (("index",),160),
        (("camera","extrinsics","position"),[True,0,0]),
        (("camera","extrinsics","quaternion"),[0,0,0,True]),
        (("camera","extrinsics","position"),[1e309,0,0]),
        (("camera","intrinsics","fx"),True),
        (("camera","intrinsics","cx"),False),
        (("camera","intrinsics","width"),720.0),
        (("camera","extrinsics","position"),[10**400,0,0]),
        (("camera","extrinsics","position"),["0",0,0]),
        (("camera","extrinsics","position"),None),
    ]:
        with self.subTest(path=path,value=str(value)[:50]):
            bad=deepcopy(base); target=bad
            for key in path[:-1]: target=target[key]
            target[path[-1]]=value
            with self.assertRaises(ValueError):
                inspect_shots({"schema":"bitstar.zaolang-shots.v1","shots":[bad]})
 def test_rejects_invalid_shape(self):
    for plan in (None, [], {"schema":"bitstar.zaolang-shots.v1","shots":{}},
                 {"schema":"bitstar.zaolang-shots.v1","shots":[{}]}):
        with self.subTest(plan=plan), self.assertRaises(ValueError):
            inspect_shots(plan)
 def test_normalizes_near_unit_quaternions(self):
    r=inspect_shots({"schema":"bitstar.zaolang-shots.v1","shots":[
        shot(0,[0,0,0],[0,0,0,0.9995]),shot(1,[0,0,0],[0,0,0,-0.9995])]})
    self.assertAlmostEqual(r["shots"][1]["rotation_degrees"],0)
 def test_rejects_nonfinite_derived_translation(self):
    with self.assertRaises(ValueError):
        inspect_shots({"schema":"bitstar.zaolang-shots.v1","shots":[
            shot(0,[-1e308,0,0],[0,0,0,1]),shot(1,[1e308,0,0],[0,0,0,1])]})
 def test_valid_rotation_and_order(self):
    from math import sqrt
    r=inspect_shots({"schema":"bitstar.zaolang-shots.v1","shots":[
        shot(159,[0,0,0],[0,0,0,1]),shot(0,[0,0,1],[0,0,sqrt(.5),sqrt(.5)])]})
    self.assertEqual([s["index"] for s in r["shots"]],[159,0])
    self.assertAlmostEqual(r["shots"][1]["rotation_degrees"],90)
    self.assertFalse(r["physical_consistency_verified"])
 def test_duplicate_index_and_mixed_basis_rejected(self):
    first=shot(0,[0,0,0],[0,0,0,1])
    duplicate=shot(0,[1,0,0],[0,0,0,1])
    mixed=shot(1,[1,0,0],[0,0,0,1])
    mixed["camera"]["extrinsics"]["coordinateSystem"]="rdf"
    for second in (duplicate,mixed):
        with self.subTest(second=second), self.assertRaises(ValueError):
            inspect_shots({"schema":"bitstar.zaolang-shots.v1","shots":[first,second]})
 def test_analytic_rotation_sign_invariance(self):
    from math import radians, sin, cos
    for degrees in (30,90,180):
        half=radians(degrees)/2
        for sign in (-1,1):
            with self.subTest(degrees=degrees,sign=sign):
                q=[0,0,sign*sin(half),sign*cos(half)]
                r=inspect_shots({"schema":"bitstar.zaolang-shots.v1","shots":[
                    shot(0,[0,0,0],[0,0,0,1]),shot(1,[0,0,0],q)]})
                self.assertIsNone(r["shots"][0]["rotation_degrees"])
                self.assertAlmostEqual(r["shots"][1]["rotation_degrees"],degrees,places=7)
                self.assertFalse(r["physical_consistency_verified"])
