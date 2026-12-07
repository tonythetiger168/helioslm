"""Narrow CPU oracle for signed, ground-relative vehicle motion.

The host must independently authenticate the observation and its calibration.
This checks one condition, not the entire vehicle_motion rule or publish rights.
"""
import math
import re

if __package__:
    from .director_plan import MAX_WIRE_INTEGER
else:
    from director_plan import MAX_WIRE_INTEGER


def evaluate_vehicle_direction(shot, observation, *, expected_actor_id=None):
    """Compare measured world displacement with heading and declared gear.

    Only calibrated, straight-segment observations are supported. Missing or
    ambiguous evidence abstains; matching direction is not a full QA verdict.
    The expected actor ID must come from the host, not the observation.
    """
    def result(status, reason):
        return {"rule": "vehicle_motion", "check": "signed_ground_direction",
                "status": status, "reason": reason, "physics_status": "unknown"}

    def vector(value):
        return (isinstance(value, (list, tuple)) and len(value) == 3
                and all(type(v) in (int, float) and -1e9 <= v <= 1e9 for v in value))

    def unique_text_list(value):
        return (isinstance(value, list)
                and all(isinstance(item, str) and item.strip() for item in value)
                and len(value) == len(set(value)))

    if not isinstance(shot, dict) or not isinstance(observation, dict):
        return result("unknown", "missing_observation")
    sha = shot.get("asset_sha256")
    if (not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha)
            or not isinstance(shot.get("shot_id"), str) or not shot["shot_id"].strip()
            or not isinstance(shot.get("scene_id"), str) or not shot["scene_id"].strip()
            or type(shot.get("start_ms")) is not int or type(shot.get("end_ms")) is not int
            or not 0 <= shot["start_ms"] < shot["end_ms"] <= MAX_WIRE_INTEGER
            or not unique_text_list(shot.get("rules")) or "vehicle_motion" not in shot["rules"]):
        return result("unknown", "invalid_shot")
    actors = shot.get("actor_ids")
    if (not isinstance(expected_actor_id, str) or not expected_actor_id.strip()
            or not unique_text_list(actors) or expected_actor_id not in actors
            or observation.get("actor_id") != expected_actor_id):
        return result("unknown", "actor_binding")
    for key in ("shot_id", "scene_id", "asset_sha256", "start_ms", "end_ms"):
        if type(observation.get(key)) is not type(shot[key]) or observation[key] != shot[key]:
            return result("unknown", "observation_binding")
    if (observation.get("version") != "world-physics-v1"
            or observation.get("coordinate_space") != "world_m"
            or observation.get("calibrated") is not True
            or observation.get("straight_segment") is not True):
        return result("unknown", "unsupported_geometry")
    gear = observation.get("gear")
    if gear not in ("forward", "reverse"):
        return result("unknown", "unsupported_gear")
    start, end, heading = (observation.get(k) for k in ("start_position", "end_position", "heading"))
    if not all(vector(v) for v in (start, end, heading)):
        return result("unknown", "invalid_vectors")
    displacement = tuple(b - a for a, b in zip(start, end))
    distance, heading_norm = math.hypot(*displacement), math.hypot(*heading)
    if distance < 0.05 or abs(heading_norm - 1.0) > 1e-3:
        return result("unknown", "insufficient_motion_or_heading")
    cosine = sum(a * b for a, b in zip(displacement, heading)) / (distance * heading_norm)
    signed = cosine if gear == "forward" else -cosine
    if signed >= 0.9:
        return result("pass", "direction_consistent")
    if signed <= -0.9:
        return result("fail", "direction_opposes_gear")
    return result("unknown", "ambiguous_lateral_motion")
