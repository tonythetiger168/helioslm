"""Simulation-only ESP32 board roles and fail-closed heartbeat admission."""
from dataclasses import dataclass
from .agents import PROFILE_AGENTS

S3, P4, C6 = "esp32s3", "esp32p4", "esp32c6"
BOARDS = {
    S3: ("motion", "imu", "battery", "safety"),
    P4: ("vision", "slam", "localization"),
    C6: ("ip_camera", "gps"),
}
SCHEMA = "helios.robotics.esp32.heartbeat.v1"
MAX_TICK = 2**31 - 1

def board_roles(profile, *, advanced=True):
    """Proposed routing, not a hardware capability or implemented-agent claim."""
    allowed = PROFILE_AGENTS[profile]
    if type(advanced) is not bool:
        raise ValueError('invalid configuration')
    routes = BOARDS if advanced else {S3: BOARDS[S3] + BOARDS[P4], C6: BOARDS[C6]}
    return {board: tuple(role for role in roles if role in allowed)
            for board, roles in routes.items()}

@dataclass(frozen=True)
class Heartbeat:
    board: str
    tick: int
    healthy: bool
    schema: str = SCHEMA
    mode: str = "simulation"

class EdgeGate:
    """One receipt per required board and simulation tick; no physical I/O."""
    def __init__(self, profile, *, advanced=False):
        if profile not in PROFILE_AGENTS or type(advanced) is not bool:
            raise ValueError("unknown profile/config")
        self.required = frozenset((S3, P4, C6) if advanced else (S3, C6))
        self.profile = profile
        self.tick = 0
        self.stopped = False

    def admit(self, tick, frames, *, estop=False):
        if self.stopped:
            return False
        if (type(tick) is not int or tick != self.tick or tick > MAX_TICK
                or type(estop) is not bool or estop
                or type(frames) not in (tuple, list)
                or len(frames) != len(self.required)):
            self.stopped = True
            return False
        seen = set()
        for frame in frames:
            if (type(frame) is not Heartbeat or type(frame.board) is not str
                    or frame.board not in self.required or frame.board in seen
                    or type(frame.tick) is not int or frame.tick != tick
                    or frame.healthy is not True or frame.schema != SCHEMA
                    or frame.mode != "simulation"):
                self.stopped = True
                return False
            seen.add(frame.board)
        self.tick += 1
        return True
