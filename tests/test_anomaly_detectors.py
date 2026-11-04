from collections.abc import Callable
from functools import partial

import numpy as np
import pytest

from capymoa.anomaly import (
    AdaptiveIsolationForest,
    HalfSpaceTrees,
    IForestASD,
    Loda,
    OnlineIsolationForest,
    RobustRandomCutForest,
    RSHash,
    StreamingIsolationForest,
    StreamRHF,
)
from capymoa.anomaly.datasets import TinyBlobs
from capymoa.base import AnomalyDetector, MOAClassifier
from capymoa.core.moa._cli import cli_str_classifier
from capymoa.evaluation import AnomalyDetectionEvaluator
from capymoa.stream._stream import Schema


def _make_autoencoder(**kwargs):
    pytest.markskip("torch")
    from capymoa.anomaly import Autoencoder

    return Autoencoder(**kwargs)


@pytest.mark.parametrize(
    "learner_constructor,auc,cli_string",
    [
        (
            partial(HalfSpaceTrees, window_size=100, number_of_trees=25, max_depth=15),
            0.84,
            None,
        ),
        (
            partial(
                OnlineIsolationForest,
                window_size=100,
                num_trees=32,
                max_leaf_samples=32,
            ),
            0.75,
            None,
        ),
        pytest.param(
            partial(
                _make_autoencoder, hidden_layer=2, learning_rate=0.5, threshold=0.6
            ),
            0.85,
            None,
            marks=pytest.mark.torch,
        ),
        (partial(StreamRHF, num_trees=5, max_height=3), 0.82, None),
        (
            partial(
                StreamingIsolationForest,
                window_size=256,
                n_trees=20,
                height=None,
                seed=42,
            ),
            0.96,
            None,
        ),
        (
            partial(
                RobustRandomCutForest,
                tree_size=50,
                n_trees=10,
                random_state=42,
            ),
            0.97,
            None,
        ),
        (
            partial(
                AdaptiveIsolationForest,
                window_size=256,
                n_trees=100,
                height=None,
                seed=42,
                m_trees=1,
                weights=0.5,
            ),
            0.97,
            None,
        ),
        (
            partial(
                IForestASD,
                window_size=256,
                sample_size=64,
                n_trees=100,
                height_limit=None,
                random_state=42,
            ),
            0.96,
            None,
        ),
        (
            partial(
                Loda,
                n_projections=10,
                window_size=100,
                random_state=42,
            ),
            0.86,
            None,
        ),
        (
            partial(RSHash, m=300, s=256, w=4, p=10000, seed=42),
            0.78,
            None,
        ),
    ],
    ids=[
        "HalfSpaceTrees",
        "OnlineIsolationForest",
        "Autoencoder",
        "StreamRHF",
        "StreamingIsolationForest",
        "RobustRandomCutForest",
        "AdaptiveIsolationForest",
        "IForestASD",
        "Loda",
        "RSHash",
    ],
)
def test_anomaly_detectors(
    learner_constructor: Callable[[Schema], AnomalyDetector],
    auc: float,
    cli_string: str | None,
):
    """Test on tiny is a fast running simple test to check if a learner's
    performance has changed.

    Notice how we use the `partial` function to creates a new function with
    hyperparameters already set. This allows us to use the same test function
    for different learners with different hyperparameters.

    :param learner_constructor: A partially applied constructor for the learner
    :param auc: Expected AUC score
    :param cli_string: Expected CLI string for the learner or None
    """
    stream = TinyBlobs()
    evaluator = AnomalyDetectionEvaluator(schema=stream.get_schema())

    learner: AnomalyDetector = learner_constructor(schema=stream.get_schema())

    for instance in stream:
        score = learner.score_instance(instance)
        evaluator.update(instance.y_index, score)
        learner.train(instance)

    # Check if the AUC score matches the expected value for both evaluator types
    actual_auc = evaluator.auc()
    assert actual_auc == pytest.approx(auc, abs=0.01), (
        f"Basic Eval: Expected accuracy of {auc:0.1f} got {actual_auc: 0.01f}"
    )

    # A pin catches "this changed". It does not catch "this never worked". AUC is
    # prevalence independent, so 0.5 is chance on any dataset and a detector below
    # it is not separating the labels it was given.
    assert actual_auc > 0.5, (
        f"AUROC floor: {actual_auc:.4f} is at or below chance, "
        f"the detector does not separate the fixture labels"
    )

    # Optionally check the CLI string if it was provided
    if isinstance(learner, MOAClassifier) and cli_string is not None:
        cli_str = cli_str_classifier(learner).strip("()")
        assert cli_str == cli_string, "CLI does not match expected value"


def _train_aif(feature_weights=..., **kwargs) -> AdaptiveIsolationForest:
    stream = TinyBlobs()
    learner = AdaptiveIsolationForest(
        schema=stream.get_schema(), window_size=64, n_trees=20, seed=42, **kwargs
    )
    if feature_weights is not ...:
        learner.set_feature_weights(feature_weights)
    for instance in stream:
        learner.train(instance)
    return learner


def _branch_features(node) -> list[int]:
    if not hasattr(node, "feature"):
        return []
    return [node.feature] + [f for c in node.children for f in _branch_features(c)]


@pytest.mark.parametrize(
    "feature_weights, allowed",
    [
        ([1.0, 0.0, 0.0, 0.0], {0}),
        (np.array([0.0, 0.3, 0.7, 0.0]), {1, 2}),
    ],
)
def test_aif_feature_weights_exclude_zero_weight_features(feature_weights, allowed):
    learner = _train_aif(feature_weights)
    used = {f for t in learner._trees for f in _branch_features(t._root)}
    assert used, "Expected trees with at least one split"
    assert used <= allowed


def test_aif_feature_weights_bias_root_splits():
    learner = _train_aif([3.0, 1.0, 0.0, 0.0])
    roots = [t._root.feature for t in learner._trees]
    assert roots.count(0) > roots.count(1) > 0


def test_aif_feature_weights_none_is_uniform():
    stream = TinyBlobs()
    default = _train_aif()
    reset = AdaptiveIsolationForest(
        schema=stream.get_schema(), window_size=64, n_trees=20, seed=42
    )
    reset.set_feature_weights([1.0, 0.0, 0.0, 0.0])
    reset.set_feature_weights(None)
    for instance in stream:
        reset.train(instance)

    for instance in TinyBlobs():
        assert reset.score_instance(instance) == default.score_instance(instance)


@pytest.mark.parametrize(
    "feature_weights",
    [
        [1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0, 1.0],
        [[1.0, 1.0, 1.0, 1.0]],
        [1.0, -1.0, 1.0, 1.0],
        [1.0, float("nan"), 1.0, 1.0],
        [1.0, float("inf"), 1.0, 1.0],
        [0.0, 0.0, 0.0, 0.0],
    ],
    ids=["too-few", "too-many", "2d", "negative", "nan", "inf", "all-zero"],
)
def test_aif_feature_weights_invalid(feature_weights):
    learner = AdaptiveIsolationForest(schema=TinyBlobs().get_schema())
    with pytest.raises(ValueError):
        learner.set_feature_weights(feature_weights)
