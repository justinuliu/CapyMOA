from collections import Counter
from io import BytesIO

import numpy as np
import pytest

from capymoa.base import Clusterer
from capymoa.cluster import MONIC, Clustream_with_kmeans, Denstream_with_dbscan
from capymoa.cluster.monic import MonitorableClusterer
from capymoa.core import LabeledInstance
from capymoa.core.io import load_model, save_model
from capymoa.stream import Schema

BLOBS = np.array([[0.2, 0.2], [0.8, 0.2], [0.2, 0.8]])
SCHEMA = Schema.from_custom(
    ["x", "y", "class"], target="class", categories={"class": ["a", "b"]}
)
WINDOW = 400

CLUSTERERS = {
    "Clustream_with_kmeans": lambda: Clustream_with_kmeans(
        SCHEMA, time_window=WINDOW, k_option=3
    ),
    "Denstream_with_dbscan": lambda: Denstream_with_dbscan(
        SCHEMA, horizon=WINDOW, epsilon=0.05, init_points=100
    ),
}
all_clusterers = pytest.mark.parametrize("name", CLUSTERERS)


def _points(blobs: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    noise = np.random.default_rng(seed).normal(0.0, 0.01, (n, 2))
    return blobs[np.arange(n) % len(blobs)] + noise


def _train(clusterer: Clusterer, points: np.ndarray) -> None:
    for point in points:
        clusterer.train(LabeledInstance.from_array(SCHEMA, point, 0))


def _blob_of(point: np.ndarray) -> int:
    return int(np.linalg.norm(BLOBS - point, axis=1).argmin())


@all_clusterers
def test_clustering_is_empty_before_training(name: str):
    clustering = CLUSTERERS[name]().get_clustering()
    assert clustering.timepoint == 0
    assert clustering.clusters == {}
    assert clustering.weights == {}


@all_clusterers
def test_clustering_holds_the_window(name: str):
    clusterer = CLUSTERERS[name]()
    points = _points(BLOBS, 1000)
    _train(clusterer, points[:900])
    before = clusterer.get_clustering()
    _train(clusterer, points[900:])
    after = clusterer.get_clustering()

    assert before.timepoint < after.timepoint
    assert len(after.weights) == WINDOW
    held = np.array([after.instances[i].x for i in sorted(after.instances)])
    np.testing.assert_allclose(held, points[-WINDOW:])
    shared = before.instances.keys() & after.instances.keys()
    assert len(shared) == WINDOW - 100
    for i in shared:
        np.testing.assert_array_equal(before.instances[i].x, after.instances[i].x)


@all_clusterers
def test_clustering_has_the_instances_it_was_trained_on(name: str):
    clusterer = CLUSTERERS[name]()
    trained = [LabeledInstance.from_array(SCHEMA, x, 1) for x in _points(BLOBS, 5)]
    for instance in trained:
        clusterer.train(instance)
    held = clusterer.get_clustering().instances
    assert all(held[i] is instance for i, instance in enumerate(trained, 1))


@all_clusterers
def test_members_are_near_the_centre_with_the_cluster_id(name: str):
    clusterer = CLUSTERERS[name]()
    _train(clusterer, _points(BLOBS, 999))
    clustering = clusterer.get_clustering()
    centres = clusterer.get_clustering_result().get_centers()
    assert len(clustering.clusters) == len(BLOBS)

    for cluster_id, members in clustering.clusters.items():
        blobs = {_blob_of(clustering.instances[i].x) for i in members}
        assert blobs == {_blob_of(np.array(centres[cluster_id]))}


@all_clusterers
def test_every_instance_has_weight_one(name: str):
    clusterer = CLUSTERERS[name]()
    _train(clusterer, _points(BLOBS, 500))
    _train(clusterer, np.array([[0.5, 0.5]]))
    assert set(clusterer.get_clustering().weights.values()) == {1.0}


def test_denstream_outlier_is_noise():
    clusterer = CLUSTERERS["Denstream_with_dbscan"]()
    _train(clusterer, _points(BLOBS, 500))
    _train(clusterer, np.array([[0.5, 0.5]]))
    clustering = clusterer.get_clustering()
    outlier = max(clustering.weights)
    assert len(clustering.clusters) == len(BLOBS)
    assert all(outlier not in members for members in clustering.clusters.values())


@pytest.mark.parametrize(
    "name, n_before, n_after",
    [
        # MOA crashes on a missing value after the first ``max_num_kernels`` instances.
        ("Clustream_with_kmeans", 50, 150),
        ("Denstream_with_dbscan", 500, 0),
    ],
)
def test_instance_with_missing_value_is_noise(name: str, n_before: int, n_after: int):
    clusterer = CLUSTERERS[name]()
    _train(clusterer, _points(BLOBS, n_before))
    _train(clusterer, np.array([[np.nan, 0.2]]))
    _train(clusterer, _points(BLOBS, n_after))
    clustering = clusterer.get_clustering()
    missing = n_before + 1
    assert missing in clustering.weights
    assert clustering.clusters
    assert all(missing not in members for members in clustering.clusters.values())


def test_monic_sees_a_cluster_emerge():
    clusterer = CLUSTERERS["Denstream_with_dbscan"]()
    monic = MONIC(SCHEMA)
    with_new_blob = np.vstack([BLOBS, [0.8, 0.8]])
    kinds = []
    for seed, blobs in enumerate([BLOBS, BLOBS, with_new_blob, with_new_blob]):
        _train(clusterer, _points(blobs, 200, seed))
        report = monic.update(clusterer.get_clustering())
        kinds.append(Counter(t.kind.name for t in report.external))
    assert kinds == [
        {"EMERGED": 3},
        {"SURVIVED": 3},
        {"SURVIVED": 3, "EMERGED": 1},
        {"SURVIVED": 4},
    ]


@all_clusterers
def test_trained_clusterer_can_be_saved(name: str):
    clusterer = CLUSTERERS[name]()
    _train(clusterer, _points(BLOBS, 500))
    file = BytesIO()
    save_model(clusterer, file)
    file.seek(0)
    loaded = load_model(file)
    assert isinstance(loaded, Clusterer)
    assert isinstance(loaded, MonitorableClusterer)
    before, after = clusterer.get_clustering(), loaded.get_clustering()
    assert before.clusters
    assert after.clusters == before.clusters
    assert after.weights == before.weights
    assert before.instances is not None
    assert after.instances is not None
    for i, instance in before.instances.items():
        restored = after.instances[i]
        assert isinstance(instance, LabeledInstance)
        assert isinstance(restored, LabeledInstance)
        np.testing.assert_array_equal(restored.x, instance.x)
        assert restored.y_label == instance.y_label

    # The loaded clusterer still slides its window, and saving left the first as it was.
    for model in (clusterer, loaded):
        _train(model, _points(BLOBS, 10))
        instances = model.get_clustering().instances
        assert instances is not None
        assert len(instances) == WINDOW


@pytest.mark.parametrize(
    "cls, parameter",
    [
        (Clustream_with_kmeans, "time_window"),
        (Denstream_with_dbscan, "horizon"),
    ],
)
def test_window_can_be_a_numpy_integer(cls, parameter: str):
    clusterer = cls(SCHEMA, **{parameter: np.int64(5)})
    _train(clusterer, _points(BLOBS, 9))
    assert len(clusterer.get_clustering().weights) == 5


@pytest.mark.parametrize(
    "cls, parameters",
    [
        (Clustream_with_kmeans, {"k_option": 3}),
        (Denstream_with_dbscan, {"epsilon": 0.05, "init_points": 100}),
    ],
)
def test_target_can_be_in_any_column(cls, parameters):
    points = _points(BLOBS, 600)
    clusters = []
    for columns in (["x", "y", "class"], ["class", "x", "y"]):
        schema = Schema.from_custom(
            columns, target="class", categories={"class": ["a"]}
        )
        clusterer = cls(schema, **parameters)
        for x, y in points:
            values = {"x": str(x), "y": str(y), "class": "a"}
            row = [values[column] for column in columns]
            clusterer.train(LabeledInstance.from_csv_row(schema, row))
        clustering = clusterer.get_clustering()
        for i, instance in clustering.instances.items():
            np.testing.assert_allclose(instance.x, points[i - 1])
        clusters.append(clustering.clusters)
    assert clusters[0]
    assert clusters[0] == clusters[1]


def test_kmeans_members_are_within_the_radius_whatever_their_label():
    clusterer = CLUSTERERS["Clustream_with_kmeans"]()
    rng = np.random.default_rng(0)
    for point in rng.uniform(size=(1000, 2)):
        label = int(rng.integers(2))
        clusterer.train(LabeledInstance.from_array(SCHEMA, point, label))
    clustering = clusterer.get_clustering()
    result = clusterer.get_clustering_result()
    centres, radii = np.array(result.get_centers()), np.array(result.get_radii())

    assert clustering.instances is not None
    cluster_of = {i: c for c, members in clustering.clusters.items() for i in members}
    n_noise = n_shared = 0
    for i, instance in clustering.instances.items():
        distances = np.linalg.norm(centres - instance.x, axis=1)
        inside = np.flatnonzero(distances <= radii).tolist()
        # An instance in several clusters is put in the first.
        assert cluster_of.get(i) == (inside[0] if inside else None)
        n_noise += not inside
        n_shared += len(inside) > 1
    assert n_noise > 0
    assert n_shared > 0
