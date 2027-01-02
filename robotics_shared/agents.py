"""Original capability registry. A registered role is not an implemented agent."""
AGENTS = {
    "helioslm": "task reasoning", "vision": "camera perception",
    "ip_camera": "network camera adapter", "gps": "GNSS and RTK observations",
    "slam": "local mapping and pose observations", "imu": "inertial observations",
    "localization": "pose fusion", "world_model": "environment state",
    "motion": "trajectory intent", "joint_control": "joint feedback",
    "torque_control": "bounded torque feedback", "tactile": "touch observation",
    "dexterous_hand": "grasp planning", "voice": "speech interface",
    "battery": "energy monitoring", "safety": "independent stop",
    "task": "platform mission",
}
COMMON = frozenset(AGENTS) - {"dexterous_hand", "tactile", "joint_control"}
PROFILE_AGENTS = {
    "cleanbot": COMMON,
    "drone": COMMON,
    "quadruped": COMMON | {"joint_control", "tactile"},
    "humanoid": frozenset(AGENTS),
    "electric_vehicle": COMMON,
}
# Only these local contract functions exist today; no hardware or model runtime.
IMPLEMENTED = frozenset({"gps", "imu", "localization", "slam"})
