"""CPU reference oracle for Atlas/Zaolang camera metadata, not a world-model prediction."""
import math


def _finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def inspect_shots(plan):
    if not isinstance(plan, dict) or plan.get("schema") != "bitstar.zaolang-shots.v1":
        raise ValueError("invalid shot list")
    shots = plan.get("shots")
    if not isinstance(shots, list) or not shots:
        raise ValueError("empty or invalid plan")
    last = None
    rows = []
    seen = set()
    for shot in shots:
        try:
            idx = shot["index"]
            c = shot["camera"]
            e = c["extrinsics"]
            i = c["intrinsics"]
            p, q = e["position"], e["quaternion"]
            axes = e["coordinateSystem"]
            width, height = i["width"], i["height"]
            intrinsics = [i[k] for k in ("fx", "fy", "cx", "cy")]
        except (KeyError, TypeError) as exc:
            raise ValueError("invalid camera structure") from exc
        if (type(idx) is not int or not 0 <= idx < 160 or idx in seen
                or not isinstance(p, list) or len(p) != 3
                or not isinstance(q, list) or len(q) != 4
                or not all(_finite_number(x) for x in p + q)
                or axes not in ("rub", "rdf")):
            raise ValueError("invalid camera")
        norm = math.hypot(*q)
        if abs(norm - 1) > .001:
            raise ValueError("invalid camera quaternion")
        q = [value / norm for value in q]
        if (type(width) is not int or type(height) is not int
                or (width, height) not in [(1280, 720), (720, 1280), (960, 720), (528, 704)]
                or not all(_finite_number(x) for x in intrinsics)
                or min(intrinsics[:2]) <= 0):
            raise ValueError("bad intrinsics")
        seen.add(idx)
        step = angle = None
        if last:
            lp, lq, previous_axes = last
            if previous_axes != axes:
                raise ValueError("mixed camera basis requires explicit conversion")
            step = math.dist(lp, p)
            if not math.isfinite(step):
                raise ValueError("nonfinite camera displacement")
            dot = abs(sum(a * b for a, b in zip(lq, q)))
            angle = 2 * math.degrees(math.acos(min(1, dot)))
        rows.append({"index": idx, "translation_scene_units": step, "rotation_degrees": angle})
        last = (p, q, axes)
    return {"measurement": "camera-metadata-only", "shots": rows, "physical_consistency_verified": False}
