"""Threaded Open3D renderer for FingerForge model state."""

from __future__ import annotations

import queue
import threading
import time
import math
from typing import Optional

import numpy as np

import config
from model import Edge, ModelState


class Open3DRenderer:
    def __init__(self, renderer_config: config.RendererConfig = config.RENDERER):
        self.config = renderer_config
        self._state_queue: "queue.Queue[ModelState]" = queue.Queue(maxsize=1)
        self._orbit_queue: "queue.Queue[tuple[float, float]]" = queue.Queue(maxsize=8)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._error: Optional[BaseException] = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="Open3DRenderer", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=3.0)

    def submit_state(self, state: ModelState) -> None:
        if self._error:
            raise RuntimeError(f"Renderer thread failed: {self._error}") from self._error
        self._put_latest(self._state_queue, state.clone())

    def orbit(self, delta_x: float, delta_y: float) -> None:
        try:
            self._orbit_queue.put_nowait((delta_x, delta_y))
        except queue.Full:
            try:
                self._orbit_queue.get_nowait()
            except queue.Empty:
                pass
            self._orbit_queue.put_nowait((delta_x, delta_y))

    def _run(self) -> None:
        try:
            o3d = self._load_open3d()
            visualizer = o3d.visualization.Visualizer()
            visualizer.create_window(
                window_name=self.config.window_name,
                width=self.config.width,
                height=self.config.height,
            )

            grid = self._make_grid(o3d)
            visualizer.add_geometry(grid)
            active_geometries = []
            camera_initialized = False

            while not self._stop_event.is_set():
                latest_state = self._drain_latest(self._state_queue)
                if latest_state is not None:
                    for geometry in active_geometries:
                        visualizer.remove_geometry(geometry, reset_bounding_box=False)
                    active_geometries = self._build_geometries(o3d, latest_state)
                    for geometry in active_geometries:
                        visualizer.add_geometry(geometry, reset_bounding_box=False)
                    if not camera_initialized:
                        self._set_initial_camera(visualizer, latest_state)
                        camera_initialized = True

                self._apply_orbits(visualizer)
                visualizer.poll_events()
                visualizer.update_renderer()
                time.sleep(1.0 / 60.0)

            visualizer.destroy_window()
        except BaseException as exc:
            self._error = exc

    def _build_geometries(self, o3d, state: ModelState) -> list[object]:
        geometries = []
        if state.faces and state.vertices:
            geometries.append(self._make_face_mesh(o3d, state))

        selected_edges = [state.selected_edge] if state.selected_edge is not None else []
        for edge in state.edges:
            geometries.append(self._make_edge(o3d, state, edge, edge in selected_edges))

        selected_vertices = set(state.selected_vertices)
        for index, vertex in enumerate(state.vertices):
            geometries.append(self._make_vertex(o3d, vertex, index in selected_vertices))

        return geometries

    def _make_vertex(self, o3d, vertex: np.ndarray, selected: bool):
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=self.config.vertex_radius)
        sphere.translate(vertex)
        sphere.paint_uniform_color(
            self.config.selected_color if selected else self.config.vertex_color
        )
        sphere.compute_vertex_normals()
        return sphere

    def _make_edge(self, o3d, state: ModelState, edge: Edge, selected: bool):
        start = state.vertices[edge[0]]
        end = state.vertices[edge[1]]
        radius = self.config.edge_radius * (1.7 if selected else 1.0)
        cylinder = self._cylinder_between(o3d, start, end, radius)
        cylinder.paint_uniform_color(
            self.config.selected_color if selected else self.config.edge_color
        )
        cylinder.compute_vertex_normals()
        return cylinder

    def _make_face_mesh(self, o3d, state: ModelState):
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(np.vstack(state.vertices))
        mesh.triangles = o3d.utility.Vector3iVector(np.asarray(state.faces, dtype=np.int32))
        mesh.paint_uniform_color(self.config.face_color)
        mesh.compute_vertex_normals()
        return mesh

    def _make_grid(self, o3d):
        half = self.config.grid_size * 0.5
        values = np.arange(-half, half + self.config.grid_step, self.config.grid_step)
        points = []
        lines = []

        for value in values:
            start_index = len(points)
            points.extend([[value, -half, 0.0], [value, half, 0.0]])
            lines.append([start_index, start_index + 1])

            start_index = len(points)
            points.extend([[-half, value, 0.0], [half, value, 0.0]])
            lines.append([start_index, start_index + 1])

        grid = o3d.geometry.LineSet()
        grid.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=float))
        grid.lines = o3d.utility.Vector2iVector(np.asarray(lines, dtype=np.int32))
        grid.colors = o3d.utility.Vector3dVector(
            np.tile(np.asarray([[0.28, 0.30, 0.33]], dtype=float), (len(lines), 1))
        )
        return grid

    @staticmethod
    def _cylinder_between(o3d, start: np.ndarray, end: np.ndarray, radius: float):
        vector = end - start
        length = float(np.linalg.norm(vector))
        if length <= 1e-9:
            return o3d.geometry.TriangleMesh.create_sphere(radius=radius)

        cylinder = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=length)
        direction = vector / length
        z_axis = np.asarray([0.0, 0.0, 1.0])
        dot = float(np.clip(np.dot(z_axis, direction), -1.0, 1.0))

        if dot < -0.999999:
            rotation = o3d.geometry.get_rotation_matrix_from_axis_angle(
                np.asarray([math.pi, 0.0, 0.0])
            )
        elif dot < 0.999999:
            axis = np.cross(z_axis, direction)
            axis_norm = np.linalg.norm(axis)
            angle = math.acos(dot)
            rotation = o3d.geometry.get_rotation_matrix_from_axis_angle(
                axis / axis_norm * angle
            )
        else:
            rotation = np.eye(3)

        cylinder.rotate(rotation, center=np.asarray([0.0, 0.0, 0.0]))
        cylinder.translate((start + end) * 0.5)
        return cylinder

    def _set_initial_camera(self, visualizer, state: ModelState) -> None:
        view = visualizer.get_view_control()
        if state.vertices:
            centroid = np.mean(np.vstack(state.vertices), axis=0)
        else:
            centroid = np.asarray([0.0, 0.0, 0.0])
        view.set_lookat(centroid)
        view.set_front([0.35, -0.65, -0.68])
        view.set_up([0.0, 0.0, 1.0])
        view.set_zoom(0.75)

    def _apply_orbits(self, visualizer) -> None:
        view = visualizer.get_view_control()
        while True:
            try:
                delta_x, delta_y = self._orbit_queue.get_nowait()
            except queue.Empty:
                return
            view.rotate(float(delta_x) * 900.0, float(delta_y) * 900.0)

    @staticmethod
    def _load_open3d():
        try:
            import open3d as o3d  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Open3D is not installed. Activate the project environment and run "
                "`pip install -r requirements.txt`."
            ) from exc
        return o3d

    @staticmethod
    def _drain_latest(source_queue):
        latest = None
        while True:
            try:
                latest = source_queue.get_nowait()
            except queue.Empty:
                return latest

    @staticmethod
    def _put_latest(target_queue, value) -> None:
        try:
            target_queue.put_nowait(value)
            return
        except queue.Full:
            pass

        try:
            target_queue.get_nowait()
        except queue.Empty:
            pass
        target_queue.put_nowait(value)
