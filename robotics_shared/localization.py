"""Small planar local-ENU fusion reference. Not flight/road navigation or a SLAM solver."""
from dataclasses import dataclass
from math import sin, cos, atan2, hypot, isfinite

def numeric(x):
    return type(x) in (int, float) and isfinite(x)

@dataclass(frozen=True)
class Fix:
    source: str  # gps, rtk, slam; local ENU meters from a configured origin
    time_s: float
    x_m: float
    y_m: float
    sigma_m: float

class Localization:
    def __init__(self):
        self.x = self.y = self.yaw = self.time = 0.
        self.variance = .04
        self.last = {}
        self.healthy = True

    def advance(self, time_s, wheel_distance_m, gyro_rad_s):
        """Wheel increment and IMU yaw rate; timestamps must progress."""
        if not all(numeric(v) for v in (time_s, wheel_distance_m, gyro_rad_s)):
            self.healthy = False
            return False
        dt = time_s - self.time
        if not 0 < dt <= .25 or abs(wheel_distance_m) > 2*dt or abs(gyro_rad_s)>12:
            self.healthy = False
            return False
        da = gyro_rad_s*dt
        self.x += wheel_distance_m*cos(self.yaw+da/2)
        self.y += wheel_distance_m*sin(self.yaw+da/2)
        self.yaw = atan2(sin(self.yaw+da),cos(self.yaw+da))
        self.time = time_s
        self.variance += .02*dt
        return True

    def correct(self, fix):
        """GNSS/RTK or SLAM pose fix; reject invalid, stale, duplicate and outlier observations."""
        if type(fix) is not Fix or fix.source not in ("gps","rtk","slam"):
            return False
        if not all(numeric(v) for v in (fix.time_s, fix.x_m, fix.y_m, fix.sigma_m)):
            return False
        if not (0 <= self.time-fix.time_s <= .25 and
                fix.time_s > self.last.get(fix.source,-1) and .005 <= fix.sigma_m <= 10):
            return False
        distance=hypot(fix.x_m-self.x,fix.y_m-self.y)
        if distance > 4*(self.variance+fix.sigma_m**2)**.5:
            return False
        gain=self.variance/(self.variance+fix.sigma_m**2)
        self.x += gain*(fix.x_m-self.x)
        self.y += gain*(fix.y_m-self.y)
        self.variance *= 1-gain
        self.last[fix.source]=fix.time_s
        return True
