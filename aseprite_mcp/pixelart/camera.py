"""The viewing angle of a sprite as one small object that every construction tool shares.

Orthographic only (game sprites have no vanishing point). World axes, in pixels of the sprite:
X recedes to the right, Y recedes to the left, Z goes up. `elevation` is how far the camera looks
down (0 = straight from the side, 90 = from the top); `yaw` turns the object about Z.

Two receding edges give the camera exactly. With slopes a (right-going) and b (left-going), rise per
pixel across: a = tan(yaw) * sin(elevation), b = sin(elevation) / tan(yaw), so
sin(elevation) = sqrt(a * b) and tan(yaw) = sqrt(a / b). A horizontal circle is an ellipse whose
height / width is sin(elevation), so round things (coins, rims) give the elevation on their own.
2:1 pixel isometric is yaw 45, elevation 30.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Camera:
    elevation: float = 30.0
    yaw: float = 45.0

    def __post_init__(self):
        if not 0 <= self.elevation <= 90:
            raise ValueError("elevation must be between 0 (side view) and 90 (top view)")
        if not 0 <= self.yaw <= 90:
            raise ValueError("yaw must be between 0 and 90")

    @classmethod
    def from_slopes(cls, right: float, left: float) -> "Camera":
        """From the rise per pixel across of an edge receding right and one receding left (both positive)."""
        if right <= 0 or left <= 0 or right * left > 1:
            raise ValueError("both slopes must be positive and their product at most 1")
        return cls(math.degrees(math.asin(math.sqrt(right * left))), math.degrees(math.atan(math.sqrt(right / left))))

    @classmethod
    def from_ellipse(cls, width: float, height: float, yaw: float = 45.0) -> "Camera":
        """From the width and height of a round thing lying flat."""
        if not 0 < height <= width:
            raise ValueError("a flat circle is at least as wide as it is high")
        return cls(math.degrees(math.asin(height / width)), yaw)

    @classmethod
    def parse(cls, value) -> "Camera":
        """'iso', 'elevation,yaw' (e.g. '30,45'), a JSON object with those keys, a dict or a Camera."""
        if isinstance(value, Camera):
            return value
        if isinstance(value, str):
            text = value.strip()
            if text.lower() in ("", "iso", "isometric", "2:1"):
                return cls()
            value = json.loads(text) if text.startswith("{") else dict(zip(("elevation", "yaw"), map(float, text.split(","))))
        return cls(float(value["elevation"]), float(value.get("yaw", 45.0)))

    @property
    def flat(self) -> float:
        """Height / width of a horizontal circle."""
        return math.sin(math.radians(self.elevation))

    @property
    def slopes(self) -> tuple[float, float]:
        """Rise per pixel across of edges receding right (X) and left (Y); inf for an edge seen end-on."""
        t = math.tan(math.radians(self.yaw))
        return (t * self.flat if self.yaw < 90 else math.inf), (self.flat / t if self.yaw > 0 else math.inf)

    def project(self, x: float, y: float, z: float = 0.0) -> tuple[float, float]:
        """World point to screen offset from the world origin (screen y grows downwards)."""
        t, e = math.radians(self.yaw), math.radians(self.elevation)
        return (x * math.cos(t) - y * math.sin(t),
                -(x * math.sin(t) + y * math.cos(t)) * math.sin(e) - z * math.cos(e))

    def toward_viewer(self) -> tuple[float, float, float]:
        """Unit vector from the object to the camera, in world axes: a face is visible when its normal points along it."""
        t, e = math.radians(self.yaw), math.radians(self.elevation)
        return (-math.sin(t) * math.cos(e), -math.cos(t) * math.cos(e), math.sin(e))

    def to_dict(self) -> dict:
        a, b = self.slopes
        return {"elevation": round(self.elevation, 2), "yaw": round(self.yaw, 2),
                "slope_right": None if math.isinf(a) else round(a, 3), "slope_left": None if math.isinf(b) else round(b, 3),
                "circle_height_per_width": round(self.flat, 3)}
