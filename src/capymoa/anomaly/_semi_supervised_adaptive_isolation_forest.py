from __future__ import annotations

import math
import random
from collections import deque

import numpy as np

from capymoa.base import AnomalyDetector
from capymoa.core import Instance, LabeledInstance, LabelIndex
from capymoa.stream import Schema

__all__ = ["SemiSupervisedAdaptiveIsolationForest"]

#: Class index of an anomaly. Every other class is normal.
_ANOMALY = 1
#: Class index of an instance without a label.
_MISSING = -1


def _average_path_length(n: int) -> float:
    """Average path length of an unsuccessful search in a binary tree of ``n`` instances."""
    if n < 2:
        return 0.0
    return 2 * (math.log(n - 1) + 0.5772156649) - 2 * (n - 1) / n


def _rescale(values: np.ndarray) -> np.ndarray:
    """Rescale values to run from 0 to 1. Equal values all become 1."""
    low, high = values.min(), values.max()
    if low == high:
        return np.ones(len(values))
    return (values - low) / (high - low)


class SemiSupervisedAdaptiveIsolationForest(AnomalyDetector):
    """Streaming Semi-Supervised Adaptive Isolation Forest (S3AIF) anomaly detector.

    S3AIF extends :class:`~capymoa.anomaly.AdaptiveIsolationForest` with a small number
    of labels. It builds its trees without labels, and uses the labels to find out which
    trees are good. The *discrimination power* of a tree is the mean path length of the
    labelled normal instances minus that of the labelled anomalies.

    S3AIF collects the stream in windows. The first window builds the forest. After each
    later window, S3AIF:

    1.  Asks for the labels of a few instances, set by ``budget``. It picks each one
        with a tournament: draw ``tournament_size`` instances at random and take the
        one the trees disagree on most, by the variance of its path lengths.
    2.  Keeps the latest labelled instances in two buffers, one for normal instances
        and one for anomalies.
    3.  Replaces the tree with the lowest discrimination power with a tree built from
        the window.
    4.  Sets the weight of each tree in the anomaly score to its discrimination power,
        rescaled to run from 0 for the worst tree to 1 for the best tree.

    Until it has a labelled normal instance, S3AIF cannot measure the discrimination
    power. It then gives all trees the same weight, and replaces the worst tree by the
    size of the tree and the mass of its largest leaf.

    The class with index 1 is the anomaly class. :meth:`train` gets the label of each
    instance, but the detector only uses the labels it asks for. Instances without a
    label still build the trees, but are never asked for.

    References:

    Liu, J.J., Weigert Cassales, G., Liu, F.T., Nowaczyk, S., Pfahringer, B., Bifet, A.
    (2026). Streaming Semi-Supervised Adaptive Isolation Forest. In: Proceedings of the
    35th ACM International Conference on Information and Knowledge Management. CIKM 2026,
    pp. 3158-3168. ACM, New York, NY, USA.

    Example:

    >>> from capymoa.anomaly.datasets import TinyBlobs
    >>> from capymoa.anomaly import SemiSupervisedAdaptiveIsolationForest
    >>> from capymoa.anomaly import evaluate_anomaly
    >>> stream = TinyBlobs()
    >>> learner = SemiSupervisedAdaptiveIsolationForest(
    ...     stream.get_schema(), window_size=100, budget=0.05, random_seed=1
    ... )
    >>> results = evaluate_anomaly(stream, learner)
    >>> print(f"AUC: {results['cumulative']['auc']:.2f}")
    AUC: 0.99
    """

    def __init__(
        self,
        schema: Schema,
        window_size: int = 256,
        n_trees: int = 100,
        height: int | None = None,
        budget: float = 0.01,
        buffer_size: int = 256,
        tournament_size: int = 2,
        random_seed: int | None = None,
    ) -> None:
        """Construct a Streaming Semi-Supervised Adaptive Isolation Forest detector.

        :param schema: Describes the stream's structure and types.
        :param window_size: Number of instances in a window. Each window replaces one
            tree.
        :param n_trees: Number of trees in the forest.
        :param height: Maximum height of a tree. If ``None``, it is
            ``ceil(log2(window_size))``.
        :param budget: Share of the labels to use (0 to 1). Each window after the first
            uses ``floor(budget * window_size)`` labels. Use 0 for no labels.
        :param buffer_size: Number of labelled instances to keep for each of the two
            classes.
        :param tournament_size: Number of instances to draw in each tournament. Use 1
            to pick the instances to label at random.
        :param random_seed: Seed for all random choices. ``None`` is a fresh random
            seed each run.
        :raises ValueError: If a parameter is out of range, or if ``budget`` is above
            zero but too small to label one instance per window.
        """
        super().__init__(schema=schema, random_seed=random_seed)
        if window_size < 2:
            raise ValueError(f"window_size must be at least 2, got {window_size}.")
        if not 0 <= budget <= 1:
            raise ValueError(f"budget must be from 0 to 1, got {budget}.")
        self._n_queries = int(budget * window_size)
        if budget > 0 and self._n_queries == 0:
            raise ValueError(
                f"A budget of {budget} labels no instances in a window of "
                f"{window_size}. Increase one of them, or use a budget of 0."
            )
        for name, value in {
            "n_trees": n_trees,
            "height": height,
            "buffer_size": buffer_size,
            "tournament_size": tournament_size,
        }.items():
            if value is not None and value < 1:
                raise ValueError(f"{name} must be at least 1, got {value}.")

        self.window_size = window_size
        self.n_trees = n_trees
        self.height = height or math.ceil(math.log2(window_size))
        self.tournament_size = tournament_size
        self.rng = random.Random(self.random_seed)

        self._features = list(range(schema.get_num_attributes()))
        self._window_x: list[np.ndarray] = []
        self._window_y: list[LabelIndex] = []
        self._normal: deque[np.ndarray] = deque(maxlen=buffer_size)
        self._anomalous: deque[np.ndarray] = deque(maxlen=buffer_size)

        # The trees are stored as flat arrays, so that NumPy can route an instance
        # through all of them at once. Tree i owns nodes i * size to (i + 1) * size,
        # and the first of them is its root. A leaf is its own child, so an instance
        # that reaches a leaf stays there.
        size = min(2 ** (self.height + 1), 2 * window_size)
        n_nodes = n_trees * size
        self._tree_size = size
        self._roots = np.arange(n_trees)[:, None] * size
        self._feature = np.zeros(n_nodes, dtype=np.intp)
        self._threshold = np.full(n_nodes, np.inf)
        self._left = np.arange(n_nodes)
        self._right = np.arange(n_nodes)
        self._path_length = np.zeros(n_nodes)

        self._node_count = np.zeros(n_trees, dtype=int)
        self._tree_weight = np.ones(n_trees)
        #: Trees from the oldest to the newest. Empty until the first window is full.
        self._trees_by_age: list[int] = []

    def train(self, instance: Instance) -> None:
        """Add an instance to the window, and update the forest if the window is full.

        :param instance: The instance to train on. Its label is only used if the
            detector asks for it.
        """
        self._window_x.append(instance.x)
        self._window_y.append(
            instance.y_index if isinstance(instance, LabeledInstance) else _MISSING
        )
        if len(self._window_x) < self.window_size:
            return

        x = np.array(self._window_x)
        if self._trees_by_age:
            self._update_forest(x)
        else:
            for tree in range(self.n_trees):
                self._build_tree(tree, x)
                self._trees_by_age.append(tree)
        self._window_x, self._window_y = [], []

    def score_instance(self, instance: Instance) -> float:
        """Return the anomaly score of an instance.

        :param instance: The instance to score.
        :return: A score from 0 to 1, where a high score is a likely anomaly. It is
            0.5 until the first window is full.
        """
        if not self._trees_by_age:
            return 0.5
        path_lengths = self._path_length[self._find_leaves(instance.x[None, :])[:, 0]]
        path_length = np.average(path_lengths, weights=self._tree_weight)
        return float(2 ** -(path_length / _average_path_length(self.window_size)))

    def predict(self, instance: Instance) -> LabelIndex:
        """Not supported. Use :meth:`score_instance`.

        :param instance: The instance to predict.
        :raises NotImplementedError: Always.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement predict. "
            "Use score_instance instead."
        )

    def _find_leaves(self, x: np.ndarray) -> np.ndarray:
        """Return the leaf that each row of ``x`` reaches in each tree (trees by rows)."""
        values = x.ravel()
        row_starts = np.arange(len(x)) * x.shape[1]
        node = np.broadcast_to(self._roots, (self.n_trees, len(x)))
        for _ in range(self.height):
            value = values.take(row_starts + self._feature.take(node))
            node = np.where(
                value < self._threshold.take(node),
                self._left.take(node),
                self._right.take(node),
            )
        return node

    def _update_forest(self, x: np.ndarray) -> None:
        """Query labels, replace the worst tree, and update the tree weights."""
        leaves = self._find_leaves(x)
        self._query_labels(disagreement=self._path_length[leaves].var(axis=0))

        quality = (
            self._discrimination_power()
            if self._normal
            else self._unsupervised_quality(leaves)
        )
        # The oldest tree loses a tie.
        worst = min(self._trees_by_age, key=quality.__getitem__)
        self._build_tree(worst, x)
        self._trees_by_age.remove(worst)
        self._trees_by_age.append(worst)

        if self._normal:
            self._tree_weight = _rescale(self._discrimination_power())

    def _query_labels(self, disagreement: np.ndarray) -> None:
        """Pick the instances of the window to label, and add them to the buffers."""
        indices = [i for i, y in enumerate(self._window_y) if y != _MISSING]
        n_unqueried = len(indices)
        for _ in range(min(self._n_queries, n_unqueried)):
            drawn = self.rng.sample(
                range(n_unqueried), min(self.tournament_size, n_unqueried)
            )
            winner = max(drawn, key=lambda i: disagreement[indices[i]])
            # Move the winner to the end of the list, behind the unqueried instances.
            n_unqueried -= 1
            indices[winner], indices[n_unqueried] = (
                indices[n_unqueried],
                indices[winner],
            )
        for i in indices[n_unqueried:]:
            is_anomaly = self._window_y[i] == _ANOMALY
            buffer = self._anomalous if is_anomaly else self._normal
            buffer.append(self._window_x[i])

    def _discrimination_power(self) -> np.ndarray:
        """Return how well each tree separates the labelled instances.

        It is the mean path length of the normal instances minus that of the anomalies.
        An empty buffer counts as a mean of 0.
        """

        def mean_path_length(buffer: deque[np.ndarray]) -> np.ndarray:
            if not buffer:
                return np.zeros(self.n_trees)
            return self._path_length[self._find_leaves(np.array(buffer))].mean(axis=1)

        return mean_path_length(self._normal) - mean_path_length(self._anomalous)

    def _unsupervised_quality(self, leaves: np.ndarray) -> np.ndarray:
        """Return the quality of each tree without labels.

        A good tree is small and has a leaf that holds many instances of the window.

        :param leaves: The leaf each instance of the window reaches in each tree.
        """
        mass = np.bincount(leaves.ravel(), minlength=len(self._feature))
        largest_mass = mass.reshape(self.n_trees, -1).max(axis=1)
        return 0.5 * _rescale(-self._node_count) + 0.5 * _rescale(largest_mass)

    def _build_tree(self, tree: int, x: np.ndarray) -> None:
        """Build a tree from a window, with a random split in each node."""
        first = tree * self._tree_size
        nodes = iter(range(first, first + self._tree_size))

        def grow(x: np.ndarray, depth: int) -> int:
            node = next(nodes)
            split = None
            if depth <= self.height and len(x) > 1:
                split = self._draw_split(x)
            if split is None:
                self._feature[node], self._threshold[node] = 0, np.inf
                self._left[node] = self._right[node] = node
                self._path_length[node] = depth + _average_path_length(len(x))
                return node

            feature, threshold = split
            self._feature[node], self._threshold[node] = feature, threshold
            is_left = x[:, feature] < threshold
            self._left[node] = grow(x[is_left], depth + 1)
            self._right[node] = grow(x[~is_left], depth + 1)
            return node

        grow(x, depth=1)
        self._node_count[tree] = next(nodes, first + self._tree_size) - first

    def _draw_split(self, x: np.ndarray) -> tuple[int, float] | None:
        """Return a random split, or ``None`` if all instances are the same."""
        lows, highs = x.min(axis=0), x.max(axis=0)
        features = self._features.copy()
        while features:
            feature = self.rng.choices(features)[0]
            low, high = float(lows[feature]), float(highs[feature])
            if low < high:  # Also false for a missing value (NaN).
                threshold = self.rng.uniform(low, high)
                # Rounding, or an infinite value, must not leave a side empty.
                return feature, threshold if threshold > low else high
            features.remove(feature)
        return None
