"""Tests for how S3IF uses labels. The shared detector tests are in
``test_anomaly_detectors.py``."""

import numpy as np
import pytest

from capymoa.anomaly import SemiSupervisedStreamingIsolationForest
from capymoa.anomaly.datasets import TinyBlobs
from capymoa.core import Instance, LabeledInstance

WINDOW = 50
N_INSTANCES = 500


def _learner(schema, **kwargs):
    options = {
        "window_size": WINDOW,
        "n_trees": 10,
        "budget": 0.1,
        "random_seed": 1,
    }
    return SemiSupervisedStreamingIsolationForest(schema, **(options | kwargs))


def _run(learner, change=lambda instance: instance):
    """Test then train, and return the scores. ``change`` edits each instance."""
    scores = []
    for _, instance in zip(range(N_INSTANCES), TinyBlobs()):
        instance = change(instance)
        scores.append(learner.score_instance(instance))
        learner.train(instance)
    return np.array(scores)


@pytest.fixture
def schema():
    return TinyBlobs().get_schema()


def _flip_label(instance):
    return LabeledInstance.from_array(instance.schema, instance.x, 1 - instance.y_index)


def _hide_label(instance):
    return LabeledInstance.from_array(instance.schema, instance.x, -1)


def _drop_label(instance):
    return Instance.from_array(instance.schema, instance.x)


def test_labels_change_the_scores_only_after_the_second_window(schema):
    scores = _run(_learner(schema))
    flipped = _run(_learner(schema), _flip_label)

    # The first window builds the forest without labels. The second window is the
    # first to use them, so they first matter in the third.
    assert np.all(scores[:WINDOW] == 0.5)
    assert np.array_equal(scores[: 2 * WINDOW], flipped[: 2 * WINDOW])
    assert not np.array_equal(scores[2 * WINDOW :], flipped[2 * WINDOW :])


def test_zero_budget_ignores_the_labels(schema):
    scores = _run(_learner(schema, budget=0))
    flipped = _run(_learner(schema, budget=0), _flip_label)
    assert np.array_equal(scores, flipped)


@pytest.mark.parametrize("change", [_hide_label, _drop_label])
def test_instances_without_labels_are_never_queried(schema, change):
    scores = _run(_learner(schema), change)
    assert np.array_equal(scores, _run(_learner(schema, budget=0)))


@pytest.mark.parametrize("budget, per_window", [(0.02, 1), (0.1, 5), (0.119, 5)])
def test_budget_limits_the_number_of_labels(schema, budget, per_window):
    learner = _learner(schema, budget=budget)
    _run(learner)
    n_labels = len(learner._normal) + len(learner._anomalous)
    assert n_labels == per_window * N_INSTANCES // WINDOW


def test_buffers_keep_the_latest_labels(schema):
    learner = _learner(schema, buffer_size=3, budget=0.5)
    _run(learner)
    assert len(learner._normal) == len(learner._anomalous) == 3


def test_labels_help(schema):
    """An anomaly class inside the normal data can only be found with labels."""

    def label_by_feature(instance):
        y_index = int(instance.x[0] > 5)
        return LabeledInstance.from_array(instance.schema, instance.x, y_index)

    def separation(budget):
        scores = _run(_learner(schema, budget=budget), label_by_feature)
        is_anomaly = np.array(
            [i.x[0] > 5 for _, i in zip(range(N_INSTANCES), TinyBlobs())]
        )
        late = np.arange(N_INSTANCES) >= N_INSTANCES // 2
        anomalous, normal = scores[late & is_anomaly], scores[late & ~is_anomaly]
        return np.mean(anomalous[:, None] > normal[None, :])

    assert separation(budget=0.1) > max(0.9, separation(budget=0))


def test_constant_and_missing_features(schema):
    def spoil(instance):
        x = instance.x.copy()
        x[0] = 1.0
        x[1] = np.nan
        return LabeledInstance.from_array(instance.schema, x, instance.y_index)

    assert np.all(np.isfinite(_run(_learner(schema), spoil)))


def test_params_roundtrip(schema):
    learner = _learner(schema, n_candidates=3, tournament_size=4)
    clone = SemiSupervisedStreamingIsolationForest.from_params(
        schema, learner.get_params(), learner.random_seed
    )
    assert clone.get_params() == learner.get_params()
    assert np.array_equal(_run(clone), _run(learner))


@pytest.mark.parametrize(
    "options",
    [
        {"window_size": 1},
        {"budget": -0.1},
        {"budget": 1.1},
        {"budget": 0.01},  # Less than one label in a window of 50.
        {"n_trees": 0},
        {"height": 0},
        {"buffer_size": 0},
        {"n_candidates": 0},
        {"tournament_size": 0},
    ],
)
def test_bad_parameters_raise(schema, options):
    with pytest.raises(ValueError):
        _learner(schema, **options)
