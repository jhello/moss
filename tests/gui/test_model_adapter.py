"""Tests for the Qt-free model adapter."""

import numpy as np

from sources.data.Case import Case
from sources.data.constraint.VertexVertexCoincident import VertexVertexCoincident
from sources.data.constraint.VertexVertexDistance import VertexVertexDistance
from sources.data.topo.Solid import Solid
from sources.data.topo.Vertex import Vertex
from sources.geometry.Point import Point
from sources.gui.ModelAdapter import (
    node_for_case,
    properties_for,
    scene_from_case,
    world_position,
)


def _make_case() -> Case:
    case = Case(case_id="demo", description="test case")
    s1 = Solid()
    v1 = Vertex(Point(0.0, 0.0, 0.0))
    v2 = Vertex(Point(1.0, 0.0, 0.0))
    s1.add_vertex(v1)
    s1.add_vertex(v2)
    s2 = Solid()
    v3 = Vertex(Point(3.0, 4.0, 0.0))
    s2.add_vertex(v3)
    case.add_solid(s1)
    case.add_solid(s2)
    case.fix_vertex(v1)
    case.add_constraint(VertexVertexDistance(v1, v3, 5.0))
    case.add_constraint(VertexVertexCoincident(v1, v2))
    return case


def test_node_for_case_structure():
    root = node_for_case(_make_case())
    assert root.kind == "Case"
    assert root.obj.case_id == "demo"
    kinds = {child.kind for child in root.children}
    assert kinds == {"group"}
    labels = [child.label for child in root.children]
    assert any("Solids" in label or "实体" in label for label in labels)
    assert any("Constraints" in label or "约束" in label for label in labels)

    solids_group = root.children[0]
    assert len(solids_group.children) == 2
    solid0 = solids_group.children[0]
    assert solid0.kind == "Solid"
    assert solid0.children[0].kind == "Cartesian"
    vertices_group = solid0.children[1]
    assert len(vertices_group.children) == 2
    assert all(child.kind == "Vertex" for child in vertices_group.children)


def test_scene_from_case_points_and_segments():
    scene = scene_from_case(_make_case())
    # 3 vertices total
    assert len(scene.points) == 3 + 1  # +1 fixed vertex duplicate
    # frames: 2 solids * 3 axes = 6, constraints: 2
    assert len(scene.segments) == 6 + 2
    pts = scene.all_points()
    assert pts.ndim == 2 and pts.shape[1] == 3
    # v3 at (3,4,0) present
    assert any(np.allclose(p.position, [3.0, 4.0, 0.0]) for p in scene.points)


def test_scene_from_empty_case():
    scene = scene_from_case(Case(case_id="e", description=""))
    assert scene.points == []
    assert scene.segments == []
    assert scene.all_points().shape == (0, 3)


def test_scene_from_none():
    scene = scene_from_case(None)
    assert scene.points == []


def test_world_position_applies_solid_transform():
    case = _make_case()
    v1 = next(iter(case.solids[0].vertices))
    pos = world_position(v1, case.solids)
    assert np.allclose(pos, [v1.point.x, v1.point.y, v1.point.z])


def test_properties_for_vertex_and_solid():
    case = _make_case()
    v = next(iter(case.solids[0].vertices))
    props = dict(properties_for(v))
    assert set(props) >= {"x", "y", "z"}
    props = dict(properties_for(case.solids[0]))
    assert "vertex_count" in props
    props = dict(properties_for(case))
    assert props["case_id"] == "demo"
