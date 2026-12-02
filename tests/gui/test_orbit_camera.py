"""Tests for the Qt-free orbit camera."""

import math

import numpy as np

from sources.gui.OrbitCamera import OrbitCamera, clip_segment_near


def test_eye_on_sphere_around_target():
    cam = OrbitCamera(target=np.array([1.0, 2.0, 3.0]), distance=5.0,
                      azimuth_deg=0.0, elevation_deg=0.0)
    eye = cam.eye()
    assert np.allclose(eye, [6.0, 2.0, 3.0])
    assert math.isclose(np.linalg.norm(eye - cam.target), 5.0)


def test_top_view_elevation():
    cam = OrbitCamera(distance=4.0, azimuth_deg=0.0, elevation_deg=89.0)
    eye = cam.eye()
    assert eye[2] > 3.9  # nearly straight above


def test_project_center_maps_to_screen_center():
    cam = OrbitCamera(distance=10.0)
    out = cam.project(np.array([[0.0, 0.0, 0.0]]), 800, 600)
    assert out[0] is not None
    sx, sy, depth = out[0]
    assert math.isclose(sx, 400.0, abs_tol=1e-6)
    assert math.isclose(sy, 300.0, abs_tol=1e-6)
    assert depth > 0


def test_project_behind_camera_returns_none():
    cam = OrbitCamera(distance=1.0, azimuth_deg=0.0, elevation_deg=0.0)
    # Camera at (1,0,0) looking at origin; point far behind the camera.
    out = cam.project(np.array([[10.0, 0.0, 0.0]]), 800, 600)
    assert out[0] is None


def test_orbit_clamps_elevation():
    cam = OrbitCamera()
    cam.orbit(0, 100000)
    assert cam.elevation_deg <= cam.MAX_ELEVATION
    cam.orbit(0, -100000)
    assert cam.elevation_deg >= -cam.MAX_ELEVATION


def test_zoom_clamps_distance():
    cam = OrbitCamera(distance=10.0)
    for _ in range(1000):
        cam.zoom(1.0)
    assert cam.distance >= cam.MIN_DISTANCE
    for _ in range(1000):
        cam.zoom(-1.0)
    assert cam.distance <= cam.MAX_DISTANCE


def test_fit_frames_all_points():
    cam = OrbitCamera()
    pts = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]])
    cam.fit(pts)
    assert np.allclose(cam.target, pts.mean(axis=0))
    assert cam.distance > 0
    # All points should project on-screen.
    projected = cam.project(pts, 800, 600)
    assert all(p is not None for p in projected)


def test_clip_segment_near():
    # Both behind -> None
    assert clip_segment_near(np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, -2.0]), 0.01) is None
    # One in front -> clipped
    a, b = clip_segment_near(np.array([0.0, 0.0, -1.0]), np.array([0.0, 0.0, 1.0]), 0.01)
    assert a[2] >= 0.01 - 1e-12
    assert b[2] == 1.0
