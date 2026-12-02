"""Simple orbit camera for the 3D viewport (no OpenGL required)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

WORLD_UP = np.array([0.0, 0.0, 1.0], dtype=float)


@dataclass
class OrbitCamera:
    """Camera that orbits around a target point (Z-up world)."""

    target: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))
    distance: float = 10.0
    azimuth_deg: float = 45.0      # rotation around the world Z axis
    elevation_deg: float = 25.0    # height above the XY plane
    fov_deg: float = 50.0          # vertical field of view
    near: float = 1e-4

    MIN_DISTANCE = 1e-4
    MAX_DISTANCE = 1e9
    MAX_ELEVATION = 89.0

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------
    def eye(self) -> np.ndarray:
        """Camera position in world coordinates."""
        az = math.radians(self.azimuth_deg)
        el = math.radians(self.elevation_deg)
        offset = self.distance * np.array([
            math.cos(el) * math.cos(az),
            math.cos(el) * math.sin(az),
            math.sin(el),
        ])
        return self.target + offset

    def basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (eye, forward, right, up) orthonormal camera basis."""
        eye = self.eye()
        forward = self.target - eye
        norm = np.linalg.norm(forward)
        forward = forward / norm if norm > 0 else np.array([1.0, 0.0, 0.0])

        right = np.cross(forward, WORLD_UP)
        norm = np.linalg.norm(right)
        if norm < 1e-9:
            right = np.array([1.0, 0.0, 0.0])
        else:
            right = right / norm

        up = np.cross(right, forward)
        return eye, forward, right, up

    def view_points(self, points: np.ndarray) -> np.ndarray:
        """Transform world-space points (N, 3) into camera space.

        Camera space: +x right, +y up, +z forward (in front of camera).
        """
        eye, forward, right, up = self.basis()
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        rel = pts - eye
        view = np.empty_like(rel)
        view[:, 0] = rel @ right
        view[:, 1] = rel @ up
        view[:, 2] = rel @ forward
        return view

    # ------------------------------------------------------------------
    # Projection
    # ------------------------------------------------------------------
    def focal_length_px(self, height_px: float) -> float:
        """Focal length in pixels for a given widget height."""
        half_fov = math.radians(self.fov_deg) / 2.0
        return (height_px / 2.0) / math.tan(half_fov)

    def project(
        self,
        points_world: np.ndarray,
        width_px: float,
        height_px: float,
    ) -> list[tuple[float, float, float] | None]:
        """Project world points to screen space.

        Returns a list of ``(x_px, y_px, depth)`` or ``None`` for points
        behind the camera.
        """
        view = self.view_points(points_world)
        f = self.focal_length_px(height_px)
        out: list[tuple[float, float, float] | None] = []
        for x, y, z in view:
            if z <= self.near:
                out.append(None)
            else:
                sx = width_px / 2.0 + f * x / z
                sy = height_px / 2.0 - f * y / z
                out.append((sx, sy, z))
        return out

    def project_segment(
        self,
        a_world: np.ndarray,
        b_world: np.ndarray,
        width_px: float,
        height_px: float,
    ) -> tuple[tuple[float, float], tuple[float, float]] | None:
        """Project a 3D segment, clipping it against the near plane."""
        a_view, b_view = self.view_points(np.array([a_world, b_world]))
        clipped = clip_segment_near(a_view, b_view, self.near)
        if clipped is None:
            return None
        a_view, b_view = clipped
        f = self.focal_length_px(height_px)
        a_screen = (
            width_px / 2.0 + f * a_view[0] / a_view[2],
            height_px / 2.0 - f * a_view[1] / a_view[2],
        )
        b_screen = (
            width_px / 2.0 + f * b_view[0] / b_view[2],
            height_px / 2.0 - f * b_view[1] / b_view[2],
        )
        return a_screen, b_screen

    # ------------------------------------------------------------------
    # Interaction
    # ------------------------------------------------------------------
    def orbit(self, dx_px: float, dy_px: float, sensitivity: float = 0.35) -> None:
        self.azimuth_deg = (self.azimuth_deg - dx_px * sensitivity) % 360.0
        self.elevation_deg = float(np.clip(
            self.elevation_deg + dy_px * sensitivity,
            -self.MAX_ELEVATION, self.MAX_ELEVATION,
        ))

    def pan(self, dx_px: float, dy_px: float, height_px: float) -> None:
        """Pan the target; dx/dy are pixel deltas."""
        if height_px <= 0:
            return
        _, _, right, up = self.basis()
        world_per_px = 2.0 * self.distance * math.tan(math.radians(self.fov_deg) / 2.0) / height_px
        self.target = self.target - right * dx_px * world_per_px + up * dy_px * world_per_px

    def zoom(self, steps: float) -> None:
        """Zoom by ``steps`` (positive zooms in)."""
        factor = math.exp(-steps * 0.1)
        self.distance = float(np.clip(
            self.distance * factor, self.MIN_DISTANCE, self.MAX_DISTANCE,
        ))

    def zoom_wheel(self, angle_delta_y: float) -> None:
        """Zoom from a QWheelEvent angle delta (120 per notch)."""
        self.zoom(angle_delta_y / 120.0)

    # ------------------------------------------------------------------
    # Framing
    # ------------------------------------------------------------------
    def reset(self) -> None:
        self.target = np.zeros(3, dtype=float)
        self.distance = 10.0
        self.azimuth_deg = 45.0
        self.elevation_deg = 25.0

    def fit(self, points: np.ndarray, margin: float = 1.25) -> None:
        """Frame all points."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        if pts.shape[0] == 0:
            self.reset()
            return
        center = pts.mean(axis=0)
        radius = float(np.max(np.linalg.norm(pts - center, axis=1)))
        if radius <= 0.0:
            radius = 1.0
        half_fov = math.radians(self.fov_deg) / 2.0
        self.target = center
        self.distance = radius / math.sin(half_fov) * margin


def clip_segment_near(
    a_view: np.ndarray,
    b_view: np.ndarray,
    near: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Clip a camera-space segment so both ends have z >= near."""
    a_view = np.asarray(a_view, dtype=float)
    b_view = np.asarray(b_view, dtype=float)
    az, bz = a_view[2], b_view[2]
    if az < near and bz < near:
        return None
    a = a_view.copy()
    b = b_view.copy()
    if az < near:
        t = (near - az) / (bz - az)
        a = a + t * (b - a)
    if bz < near:
        t = (near - bz) / (az - bz)
        b = b + t * (a - b)
    return a, b
