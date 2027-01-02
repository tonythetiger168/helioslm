"""Simulation-only Helios Robotics high-level output adapter prototype."""
import json

PROFILES = ("humanoid", "quadruped", "drone", "electric_vehicle", "cleanbot")


def to_intent(model_output: str, profile: str, tick: int) -> dict:
    """An exact JSON intent is accepted; free-form or malformed output holds."""
    if profile not in PROFILES or type(tick) is not int or tick < 0:
        raise ValueError("invalid simulation context")
    intent = "hold"
    try:
        parsed = json.loads(model_output)
        if type(parsed) is dict and set(parsed) == {"intent"}:
            if parsed["intent"] == "approach_marker":
                intent = "approach_marker"
    except (ValueError, TypeError):
        pass
    return dict(schema="helios.robotics.intent.v1", mode="simulation",
                profile=profile, tick=tick, intent=intent)


if __name__ == "__main__":
    import unittest

    class Tests(unittest.TestCase):
        def test_valid(self):
            for profile in PROFILES:
                self.assertEqual(to_intent('{"intent":"approach_marker"}', profile, 0)["intent"],
                                 "approach_marker")

        def test_fail_closed(self):
            for raw in ('{"intent":"motor_command"}', 'move', '{"intent":"approach_marker","torque":5}'):
                self.assertEqual(to_intent(raw, "humanoid", 0)["intent"], "hold")

        def test_invalid_tick(self):
            with self.assertRaises(ValueError):
                to_intent("{}", "humanoid", True)

    unittest.main()
