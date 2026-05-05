"""In-memory 3D model state for FingerForge."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Union

import numpy as np


Edge = tuple[int, int]
Face = tuple[int, int, int]


def _as_xyz(value: Iterable[float]) -> np.ndarray:
    xyz = np.asarray(list(value), dtype=float)
    if xyz.shape != (3,):
        raise ValueError("Expected an xyz coordinate with exactly three values.")
    if not np.all(np.isfinite(xyz)):
        raise ValueError("Vertex coordinates must be finite numbers.")
    return xyz


def _normalize_edge(a: int, b: int) -> Edge:
    if a == b:
        raise ValueError("An edge must connect two distinct vertices.")
    return (a, b) if a < b else (b, a)


@dataclass
class ModelState:
    vertices: list[np.ndarray] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)
    faces: list[Face] = field(default_factory=list)
    selected_vertices: list[int] = field(default_factory=list)
    selected_edge: Optional[Edge] = None

    def add_vertex(self, xyz: Iterable[float]) -> int:
        self.vertices.append(_as_xyz(xyz))
        return len(self.vertices) - 1

    def clone(self) -> "ModelState":
        return ModelState(
            vertices=[vertex.copy() for vertex in self.vertices],
            edges=list(self.edges),
            faces=list(self.faces),
            selected_vertices=list(self.selected_vertices),
            selected_edge=self.selected_edge,
        )

    def select_vertex(self, index: int) -> int:
        self._require_vertex(index)
        self.selected_edge = None

        if index in self.selected_vertices:
            self.selected_vertices.remove(index)
        self.selected_vertices.append(index)
        self.selected_vertices = self.selected_vertices[-2:]
        return index

    def select_edge(self, edge: Union[Edge, int]) -> Edge:
        if isinstance(edge, int):
            try:
                selected = self.edges[edge]
            except IndexError as exc:
                raise IndexError(f"Edge index {edge} is out of range.") from exc
        else:
            selected = _normalize_edge(*edge)
            if selected not in self.edges:
                raise ValueError(f"Edge {selected} does not exist.")

        self.selected_edge = selected
        self.selected_vertices.clear()
        return selected

    def connect_selected(self) -> Optional[Edge]:
        if len(self.selected_vertices) != 2:
            return None

        edge = _normalize_edge(self.selected_vertices[0], self.selected_vertices[1])
        if edge not in self.edges:
            self.edges.append(edge)
        self.selected_edge = edge
        return edge

    def delete_selected(self) -> bool:
        if self.selected_edge is not None:
            if self.selected_edge in self.edges:
                self.edges.remove(self.selected_edge)
            self.selected_edge = None
            return True

        if not self.selected_vertices:
            return False

        index = self.selected_vertices[-1]
        self._require_vertex(index)
        del self.vertices[index]

        self.edges = [
            self._remap_edge_after_vertex_delete(edge, index)
            for edge in self.edges
            if index not in edge
        ]
        self.faces = [
            self._remap_face_after_vertex_delete(face, index)
            for face in self.faces
            if index not in face
        ]
        self.selected_vertices.clear()
        self.selected_edge = None
        return True

    def scale(self, factor: float) -> None:
        if not np.isfinite(factor) or factor <= 0:
            raise ValueError("Scale factor must be a positive finite number.")
        if not self.vertices:
            return

        centroid = np.mean(np.vstack(self.vertices), axis=0)
        self.vertices = [centroid + (vertex - centroid) * factor for vertex in self.vertices]

    def nearest_vertex(self, xyz: Iterable[float], max_distance: Optional[float] = None) -> Optional[int]:
        if not self.vertices:
            return None

        point = _as_xyz(xyz)
        distances = [float(np.linalg.norm(vertex - point)) for vertex in self.vertices]
        nearest = int(np.argmin(distances))
        if max_distance is not None and distances[nearest] > max_distance:
            return None
        return nearest

    def export(self, path: Union[str, Path]) -> Path:
        try:
            import open3d as o3d  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Open3D is required for export. Install it with `pip install open3d`."
            ) from exc

        export_path = Path(path)
        export_path.parent.mkdir(parents=True, exist_ok=True)

        if self.faces:
            mesh = o3d.geometry.TriangleMesh()
            mesh.vertices = o3d.utility.Vector3dVector(np.vstack(self.vertices))
            mesh.triangles = o3d.utility.Vector3iVector(np.asarray(self.faces, dtype=np.int32))
            mesh.compute_vertex_normals()
            ok = o3d.io.write_triangle_mesh(str(export_path), mesh)
        elif self.edges:
            line_set = o3d.geometry.LineSet()
            line_set.points = o3d.utility.Vector3dVector(np.vstack(self.vertices))
            line_set.lines = o3d.utility.Vector2iVector(np.asarray(self.edges, dtype=np.int32))
            ok = o3d.io.write_line_set(str(export_path), line_set)
        else:
            point_cloud = o3d.geometry.PointCloud()
            if self.vertices:
                point_cloud.points = o3d.utility.Vector3dVector(np.vstack(self.vertices))
            ok = o3d.io.write_point_cloud(str(export_path), point_cloud)

        if not ok:
            raise RuntimeError(f"Open3D failed to export model to {export_path}.")
        return export_path

    @property
    def selected_element(self) -> str:
        if self.selected_edge is not None:
            return f"edge {self.selected_edge}"
        if self.selected_vertices:
            return f"vertex {self.selected_vertices[-1]}"
        return "none"

    def _require_vertex(self, index: int) -> None:
        if index < 0 or index >= len(self.vertices):
            raise IndexError(f"Vertex index {index} is out of range.")

    @staticmethod
    def _remap_index_after_vertex_delete(index: int, deleted_index: int) -> int:
        return index - 1 if index > deleted_index else index

    @classmethod
    def _remap_edge_after_vertex_delete(cls, edge: Edge, deleted_index: int) -> Edge:
        return _normalize_edge(
            cls._remap_index_after_vertex_delete(edge[0], deleted_index),
            cls._remap_index_after_vertex_delete(edge[1], deleted_index),
        )

    @classmethod
    def _remap_face_after_vertex_delete(cls, face: Face, deleted_index: int) -> Face:
        return tuple(
            cls._remap_index_after_vertex_delete(index, deleted_index) for index in face
        )
