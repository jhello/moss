"""Adapters turning the moss data model into GUI-friendly structures.

Nothing in this module mutates the model; it only reads it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from sources.data.Case import Case
from sources.data.constraint.Constraint import Constraint
from sources.data.constraint.VertexVertexCoincident import VertexVertexCoincident
from sources.data.constraint.VertexVertexDistance import VertexVertexDistance
from sources.data.topo.Solid import Solid
from sources.data.topo.Vertex import Vertex
from sources.geometry.Cartesian import Cartesian
from sources.geometry.Point import Point
from sources.operation.transform import transform


# ----------------------------------------------------------------------
# Tree model
# ----------------------------------------------------------------------

@dataclass
class TreeNode:
    """A node of the model structure tree."""

    label: str
    kind: str
    obj: Any = None
    children: list["TreeNode"] = field(default_factory=list)
    properties: list[tuple[str, str]] = field(default_factory=list)


def _fmt(value: Any) -> str:
    """Format a scalar/array for display."""
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, np.ndarray):
        return "[" + ", ".join(f"{float(v):.6g}" for v in value.ravel()) + "]"
    return str(value)


def _point_str(point: Point) -> str:
    return f"({point.x:.6g}, {point.y:.6g}, {point.z:.6g})"


def node_for_cartesian(cs: Cartesian, label: str = "坐标系 (Cartesian)") -> TreeNode:
    return TreeNode(
        label=label,
        kind="Cartesian",
        obj=cs,
        properties=[
            ("origin", _fmt(np.asarray(cs.origin, dtype=float))),
            ("x_axis", _fmt(np.asarray(cs.x_axis, dtype=float))),
            ("y_axis", _fmt(np.asarray(cs.y_axis, dtype=float))),
            ("z_axis", _fmt(np.asarray(cs.z_axis, dtype=float))),
            ("type", type(cs).__name__),
        ],
    )


def node_for_vertex(vertex: Vertex, label: Optional[str] = None) -> TreeNode:
    p = vertex.point
    return TreeNode(
        label=label or f"顶点 (Vertex) {_point_str(p)}",
        kind="Vertex",
        obj=vertex,
        properties=[
            ("x", _fmt(p.x)),
            ("y", _fmt(p.y)),
            ("z", _fmt(p.z)),
            ("position", _point_str(p)),
        ],
    )


def sorted_vertices(solid: Solid) -> list[Vertex]:
    return sorted(
        solid.vertices,
        key=lambda v: (v.point.x, v.point.y, v.point.z),
    )


def node_for_solid(solid: Solid, index: int) -> TreeNode:
    vertices = sorted_vertices(solid)
    cs = solid.coordinates_system
    children = [node_for_cartesian(cs)]
    vertices_group = TreeNode(
        label=f"顶点 (Vertices) [{len(vertices)}]",
        kind="group",
        obj=None,
        children=[node_for_vertex(v, f"V{i} {_point_str(v.point)}")
                  for i, v in enumerate(vertices)],
    )
    children.append(vertices_group)
    return TreeNode(
        label=f"实体 (Solid) {index}",
        kind="Solid",
        obj=solid,
        children=children,
        properties=[
            ("coordinate_system", type(cs).__name__),
            ("origin", _fmt(np.asarray(cs.origin, dtype=float))),
            ("vertex_count", str(len(vertices))),
        ],
    )


def node_for_constraint(constraint: Constraint, index: int) -> TreeNode:
    kind = type(constraint).__name__
    props: list[tuple[str, str]] = [("type", kind)]
    children: list[TreeNode] = []
    if isinstance(constraint, VertexVertexDistance):
        props.append(("distance", _fmt(constraint.distance)))
        children.append(node_for_vertex(constraint.vertex1, "vertex1"))
        children.append(node_for_vertex(constraint.vertex2, "vertex2"))
        label = (f"距离约束 (VertexVertexDistance) {index}: "
                 f"d={constraint.distance:.6g}")
    elif isinstance(constraint, VertexVertexCoincident):
        children.append(node_for_vertex(constraint.vertex1_id, "vertex1"))
        children.append(node_for_vertex(constraint.vertex2_id, "vertex2"))
        label = f"重合约束 (VertexVertexCoincident) {index}"
    else:
        label = f"约束 (Constraint) {index}: {kind}"
    return TreeNode(label=label, kind=kind, obj=constraint,
                    children=children, properties=props)


def node_for_case(case: Case) -> TreeNode:
    solids = list(getattr(case, "solids", []) or [])
    constraints = list(getattr(case, "constraints", []) or [])
    fixed = list(getattr(case, "fixed_vertices", []) or [])

    solids_group = TreeNode(
        label=f"实体 (Solids) [{len(solids)}]",
        kind="group",
        children=[node_for_solid(s, i) for i, s in enumerate(solids)],
    )
    constraints_group = TreeNode(
        label=f"约束 (Constraints) [{len(constraints)}]",
        kind="group",
        children=[node_for_constraint(c, i) for i, c in enumerate(constraints)],
    )
    fixed_group = TreeNode(
        label=f"固定顶点 (Fixed vertices) [{len(fixed)}]",
        kind="group",
        children=[node_for_vertex(v, f"fixed {_point_str(v.point)}") for v in fixed],
    )

    return TreeNode(
        label=f"案例 (Case) {getattr(case, 'case_id', '')}".strip(),
        kind="Case",
        obj=case,
        children=[solids_group, constraints_group, fixed_group],
        properties=[
            ("case_id", _fmt(getattr(case, "case_id", ""))),
            ("description", _fmt(getattr(case, "description", ""))),
            ("solid_count", str(len(solids))),
            ("constraint_count", str(len(constraints))),
            ("fixed_vertex_count", str(len(fixed))),
        ],
    )


def properties_for(obj: Any) -> list[tuple[str, str]]:
    """Best-effort property extraction for the properties view."""
    if obj is None:
        return []
    if isinstance(obj, TreeNode):
        return list(obj.properties)
    if isinstance(obj, Case):
        return node_for_case(obj).properties
    if isinstance(obj, Solid):
        return node_for_solid(obj, 0).properties
    if isinstance(obj, Vertex):
        return node_for_vertex(obj).properties
    if isinstance(obj, Cartesian):
        return node_for_cartesian(obj).properties
    if isinstance(obj, VertexVertexDistance):
        return node_for_constraint(obj, 0).properties
    if isinstance(obj, VertexVertexCoincident):
        return node_for_constraint(obj, 0).properties
    if isinstance(obj, Point):
        return [("x", _fmt(obj.x)), ("y", _fmt(obj.y)), ("z", _fmt(obj.z))]
    # Generic fallback: public, non-callable attributes.
    props: list[tuple[str, str]] = [("type", type(obj).__name__)]
    for name in dir(obj):
        if name.startswith("_"):
            continue
        try:
            value = getattr(obj, name)
        except Exception:
            continue
        if callable(value):
            continue
        props.append((name, _fmt(value)))
    return props


# ----------------------------------------------------------------------
# 3D scene
# ----------------------------------------------------------------------

@dataclass
class ScenePoint:
    """A renderable point in world space."""

    position: np.ndarray
    label: str
    kind: str
    obj: Any = None
    color: tuple[int, int, int] = (30, 120, 220)


@dataclass
class SceneSegment:
    """A renderable line segment in world space."""

    a: np.ndarray
    b: np.ndarray
    color: tuple[int, int, int] = (120, 120, 120)
    width: float = 1.0
    dashed: bool = False
    kind: str = "edge"
    obj: Any = None


@dataclass
class SceneData:
    points: list[ScenePoint] = field(default_factory=list)
    segments: list[SceneSegment] = field(default_factory=list)

    def all_points(self) -> np.ndarray:
        pts = [p.position for p in self.points]
        for seg in self.segments:
            pts.append(seg.a)
            pts.append(seg.b)
        if not pts:
            return np.zeros((0, 3), dtype=float)
        return np.array(pts, dtype=float)


def world_position(vertex: Vertex, solids: list[Solid]) -> np.ndarray:
    """World-space position of a vertex (applies its solid's transform)."""
    for solid in solids:
        if vertex in solid.vertices:
            try:
                p = transform(vertex.point, solid.coordinates_system)
                return np.array([p.x, p.y, p.z], dtype=float)
            except Exception:
                break
    return np.array([vertex.point.x, vertex.point.y, vertex.point.z], dtype=float)


def scene_from_case(case: Optional[Case]) -> SceneData:
    """Build renderable scene data from a Case."""
    scene = SceneData()
    if case is None:
        return scene

    solids = list(getattr(case, "solids", []) or [])

    for solid_index, solid in enumerate(solids):
        cs = solid.coordinates_system
        origin = np.asarray(cs.origin, dtype=float)
        x_axis = np.asarray(cs.x_axis, dtype=float)
        y_axis = np.asarray(cs.y_axis, dtype=float)
        z_axis = np.asarray(cs.z_axis, dtype=float)

        # Local coordinate frame triad at the solid origin.
        triad_len = 1.0
        scene.segments.append(SceneSegment(origin, origin + x_axis * triad_len,
                                           (200, 60, 60), 1.5, kind="frame", obj=solid))
        scene.segments.append(SceneSegment(origin, origin + y_axis * triad_len,
                                           (60, 180, 60), 1.5, kind="frame", obj=solid))
        scene.segments.append(SceneSegment(origin, origin + z_axis * triad_len,
                                           (70, 110, 220), 1.5, kind="frame", obj=solid))

        for i, vertex in enumerate(sorted_vertices(solid)):
            try:
                world = transform(vertex.point, cs)
                position = np.array([world.x, world.y, world.z], dtype=float)
            except Exception:
                position = np.array([vertex.point.x, vertex.point.y,
                                     vertex.point.z], dtype=float)
            scene.points.append(ScenePoint(
                position=position,
                label=f"S{solid_index}.V{i}",
                kind="Vertex",
                obj=vertex,
                color=(30, 120, 220),
            ))

    # Fixed vertices.
    for vertex in getattr(case, "fixed_vertices", []) or []:
        scene.points.append(ScenePoint(
            position=world_position(vertex, solids),
            label="fixed",
            kind="FixedVertex",
            obj=vertex,
            color=(220, 60, 60),
        ))

    # Constraints between vertices.
    for constraint in getattr(case, "constraints", []) or []:
        if isinstance(constraint, VertexVertexDistance):
            a = world_position(constraint.vertex1, solids)
            b = world_position(constraint.vertex2, solids)
            scene.segments.append(SceneSegment(a, b, (230, 140, 30), 1.0,
                                               dashed=True, kind="constraint",
                                               obj=constraint))
        elif isinstance(constraint, VertexVertexCoincident):
            a = world_position(constraint.vertex1_id, solids)
            b = world_position(constraint.vertex2_id, solids)
            scene.segments.append(SceneSegment(a, b, (200, 60, 200), 1.0,
                                               dashed=True, kind="constraint",
                                               obj=constraint))

    return scene
