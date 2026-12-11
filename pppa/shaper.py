"""The downlink shaper used in the primary configuration (Section 5.1).

The shaper counts scheduled application bytes in fixed windows (50 ms). At the
end of a window with v > 0 application bytes it requests max(0, target - v)
padding bytes (target = 2048). Idle windows request nothing.
"""
from dataclasses import dataclass


@dataclass
class WindowShaper:
    target_bytes: int = 2048
    window_ms: int = 50

    def padding_request(self, app_bytes_in_window: int) -> int:
        if app_bytes_in_window <= 0:
            return 0
        return max(0, self.target_bytes - app_bytes_in_window)
