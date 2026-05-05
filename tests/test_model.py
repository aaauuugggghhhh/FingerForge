import math
from pathlib import Path

import numpy as np
import pytest

from model import ModelState


def test_add_vertex_returns_index_and_stores_numpy_xyz():
    model = ModelState()

    index = model.add_vertex([1, 2, 3])

    assert index == 0
    assert isinstance(model.vertices[0], np.ndarray)
    np.testing.assert_array_equal(model.vertices[0], np.array([1.0, 2.0, 3.0]))


def test_add_vertex_rejects_non_xyz_values():
    model = ModelState()

    with pytest.raises(ValueError):
        model.add_vertex([1, 2])

    with pytest.raises(ValueError):
        model.add_vertex([1, 2, math.nan])


def test_select_vertex_tracks_last_two_selected_vertices():
    model = ModelState()
    for x in range(3):
        model.add_vertex([x, 0, 0])

    model.select_vertex(0)
    model.select_vertex(1)
    model.select_vertex(2)

    assert model.selected_vertices == [1, 2]
    assert model.selected_element == "vertex 2"


def test_connect_selected_adds_one_normalized_edge():
    model = ModelState()
    model.add_vertex([0, 0, 0])
    model.add_vertex([1, 0, 0])

    model.select_vertex(1)
    model.select_vertex(0)

    assert model.connect_selected() == (0, 1)
    assert model.connect_selected() == (0, 1)
    assert model.edges == [(0, 1)]
    assert model.selected_edge == (0, 1)


def test_connect_selected_returns_none_until_two_vertices_are_selected():
    model = ModelState()
    model.add_vertex([0, 0, 0])

    model.select_vertex(0)

    assert model.connect_selected() is None
    assert model.edges == []


def test_delete_selected_edge_leaves_vertices_in_place():
    model = ModelState()
    model.add_vertex([0, 0, 0])
    model.add_vertex([1, 0, 0])
    model.select_vertex(0)
    model.select_vertex(1)
    model.connect_selected()
    model.select_edge((0, 1))

    assert model.delete_selected() is True

    assert len(model.vertices) == 2
    assert model.edges == []
    assert model.selected_element == "none"


def test_delete_selected_vertex_removes_dependent_edges_and_faces_and_remaps():
    model = ModelState()
    for point in ([0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]):
        model.add_vertex(point)
    model.edges = [(0, 1), (1, 2), (2, 3)]
    model.faces = [(0, 1, 2), (1, 2, 3)]
    model.select_vertex(1)

    assert model.delete_selected() is True

    assert len(model.vertices) == 3
    assert model.edges == [(1, 2)]
    assert model.faces == []
    np.testing.assert_array_equal(model.vertices[1], np.array([2.0, 0.0, 0.0]))


def test_delete_selected_without_selection_is_noop():
    model = ModelState()

    assert model.delete_selected() is False


def test_scale_empty_model_is_noop():
    model = ModelState()

    model.scale(2.0)

    assert model.vertices == []


def test_scale_uniformly_around_centroid():
    model = ModelState()
    model.add_vertex([0, 0, 0])
    model.add_vertex([2, 0, 0])

    model.scale(2.0)

    np.testing.assert_array_equal(model.vertices[0], np.array([-1.0, 0.0, 0.0]))
    np.testing.assert_array_equal(model.vertices[1], np.array([3.0, 0.0, 0.0]))


def test_scale_rejects_invalid_factor():
    model = ModelState()

    with pytest.raises(ValueError):
        model.scale(0)


def test_export_requires_open3d_when_not_installed(tmp_path):
    model = ModelState()
    model.add_vertex([0, 0, 0])

    try:
        import open3d  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError):
            model.export(tmp_path / "model.ply")
    else:
        exported = model.export(tmp_path / "model.ply")
        assert exported == Path(tmp_path / "model.ply")
        assert exported.exists()
