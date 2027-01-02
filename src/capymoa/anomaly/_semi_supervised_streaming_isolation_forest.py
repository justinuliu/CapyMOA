from __future__ import annotations

import math
import random
from collections import deque

import numpy as np

from capymoa.base import AnomalyDetector
from capymoa.core import Instance, LabeledInstance, LabelIndex
from capymoa.stream import Schema

__all__ = ["SemiSupervisedStreamingIsolationForest"]

#: Class index of an anomaly. Every other class is normal.
_ANOMALY = 1
#: Class index of an instance without a label.
_MISSING = -1


def _average_path_length(n: int) -> float:
    """Average path length of an unsuccessful search in a binary tree of ``n`` instances."""
    if n < 2:
        return 0.0
    return 2 * (math.log(n - 1) + 0.5772156649) - 2 * (n - 1) / n


def _gini(left: tuple[float, float], right: tuple[float, float]) -> float:
    """Gini impurity of a split. Each side is a weight of normal and anomalous labels."""
    n_left, n_right = sum(left), sum(right)
    total = n_left + n_right

    def impurity(side: tuple[float, float], n: float) -> float:
        return 1 - ((side[0] / n) ** 2 + (side[1] / n) ** 2) if n else 0.0

    return (n_left / total) * impurity(left, n_left) + (n_right / total) * impurity(
        right, n_right
    )


class SemiSupervisedStreamingIsolationForest(AnomalyDetector):
    """Semi-Supervised Streaming Isolation Forest (S3IF) anomaly detector.

    S3IF is an isolation forest that learns from a small number of labels. It
    collects the stream in windows. After each window, S3IF:

    1.  Asks for the labels of a few instances, set by ``budget``. It picks each one
        with a tournament: draw ``tournament_size`` instances at random and take the
        one with the highest anomaly score.
    2.  Keeps the latest labelled instances in two buffers, one for normal instances
        and one for anomalies.
    3.  Replaces the oldest tree with a tree built from the window. Each node draws
        some random splits and keeps the one that best separates the labelled
        instances, by the Gini index. Both classes have the same total weight, because
        there are usually many more normal instances. This step needs labels of both
        classes. Without them, each node draws one random split.
    4.  Updates the weight of each leaf in the forest from the labels that reach it.
        A leaf reached mostly by anomalies shortens the path, which gives a higher
        anomaly score. A leaf reached mostly by normal instances does the opposite.

    The first window does the same steps, but builds every tree of the forest in step 3.
    There are no scores yet, so the tournaments of step 1 pick instances at random.

    The class with index 1 is the anomaly class. :meth:`train` gets the label of each
    instance, but the detector only uses the labels it asks for. Instances without a
    label still build the trees, but are never asked for.

    >>> from capymoa.anomaly.datasets import TinyBlobs
    >>> from capymoa.anomaly import SemiSupervisedStreamingIsolationForest
    >>> from capymoa.anomaly import evaluate_anomaly
    >>> stream = TinyBlobs()
    >>> learner = SemiSupervisedStreamingIsolationForest(
    ...     stream.get_schema(), window_size=100, budget=0.05, random_seed=1
    ... )
    >>> results = evaluate_anomaly(stream, learner)
    >>> print(f"AUC: {results['cumulative']['auc']:.2f}")
    AUC: 0.95
    """

    def __init__(
        self,
        schema: Schema,
        window_size: int = 256,
        n_trees: int = 100,
        height: int | None = None,
        budget: float = 0.01,
        buffer_size: int = 256,
        n_candidates: int | None = None,
        tournament_size: int = 2,
        random_seed: int | None = None,
    ) -> None:
        """Construct a Semi-Supervised Streaming Isolation Forest anomaly detector.

        :param schema: Describes the stream's structure and types.
        :param window_size: Number of instances in a window. The first window builds the
            forest, and each later one replaces one tree.
        :param n_trees: Number of trees in the forest.
        :param height: Maximum height of a tree. If ``None``, it is
            ``ceil(log2(window_size))``.
        :param budget: Share of the labels to use (0 to 1). Each window uses
            ``floor(budget * window_size)`` labels. Use 0 for no labels.
        :param buffer_size: Number of labelled instances to keep for each of the two
            classes.
        :param n_candidates: Number of random splits to compare in each node, each on
            a different feature. If ``None``, it is the square root of the number of
            features.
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
            "n_candidates": n_candidates,
            "tournament_size": tournament_size,
        }.items():
            if value is not None and value < 1:
                raise ValueError(f"{name} must be at least 1, got {value}.")

        n_features = schema.get_num_attributes()
        self.window_size = window_size
        self.n_trees = n_trees
        self.height = height or math.ceil(math.log2(window_size))
        self.n_candidates = n_candidates or max(1, math.isqrt(n_features))
        self.tournament_size = tournament_size
        self.rng = random.Random(self.random_seed)

        self._features = list(range(n_features))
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
        self._weight = np.ones(n_nodes)
        self._is_built = False
        self._oldest_tree = 0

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
        self._query_labels(x)
        # The first window builds the whole forest, and each later one replaces a tree.
        trees = [self._oldest_tree] if self._is_built else range(self.n_trees)
        for tree in trees:
            self._build_tree(tree, x)
        if self._is_built:
            self._oldest_tree = (self._oldest_tree + 1) % self.n_trees
        self._is_built = True
        self._refresh_weights()
        self._window_x, self._window_y = [], []

    def score_instance(self, instance: Instance) -> float:
        """Return the anomaly score of an instance.

        :param instance: The instance to score.
        :return: A score from 0 to 1, where a high score is a likely anomaly. It is
            0.5 until the first window is full.
        """
        return float(self._scores(instance.x[None, :])[0])

    def predict(self, instance: Instance) -> LabelIndex:
        """Not supported. Use :meth:`score_instance`.

        :param instance: The instance to predict.
        :raises NotImplementedError: Always.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement predict. "
            "Use score_instance instead."
        )

    def _scores(self, x: np.ndarray) -> np.ndarray:
        """Return the anomaly score of each row of ``x``."""
        if not self._is_built:
            return np.full(len(x), 0.5)
        leaves = self._find_leaves(x)
        path_length = (self._path_length[leaves] * self._weight[leaves]).mean(axis=0)
        return 2 ** -(path_length / _average_path_length(self.window_size))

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

    def _query_labels(self, x: np.ndarray) -> None:
        """Pick the instances of the window to label, and add them to the buffers."""
        scores = self._scores(x).tolist()
        unqueried = [i for i, y in enumerate(self._window_y) if y != _MISSING]
        queried: set[int] = set()
        while unqueried and len(queried) < self._n_queries:
            drawn = self.rng.sample(
                unqueried, min(self.tournament_size, len(unqueried))
            )
            winner = max(drawn, key=scores.__getitem__)
            queried.add(winner)
            unqueried.remove(winner)
        for i in queried:
            is_anomaly = self._window_y[i] == _ANOMALY
            buffer = self._anomalous if is_anomaly else self._normal
            buffer.append(self._window_x[i])

    def _refresh_weights(self) -> None:
        """Set the weight of each leaf from the labelled instances that reach it.

        The weight is from 0 (only anomalies) to 2 (only normal instances). It
        compares the share of each buffer, not the counts, because there are usually
        many more normal instances. It is 1 if no labelled instance reaches the leaf.
        """
        if not self._normal or not self._anomalous:
            return

        def share(buffer: deque[np.ndarray]) -> np.ndarray:
            leaves = self._find_leaves(np.array(buffer)).ravel()
            return np.bincount(leaves, minlength=len(self._weight)) / len(buffer)

        normal, anomalous = share(self._normal), share(self._anomalous)
        total = normal + anomalous
        balance = np.zeros_like(total)
        np.divide(normal - anomalous, total, out=balance, where=total > 0)
        self._weight = 1 + balance

    def _build_tree(self, tree: int, x: np.ndarray) -> None:
        """Build a tree from a window. The labelled instances guide its splits."""
        guided = self._normal and self._anomalous
        normal, anomalous = (
            np.array(buffer if guided else [], dtype=float).reshape(-1, x.shape[1])
            for buffer in (self._normal, self._anomalous)
        )
        first = tree * self._tree_size
        nodes = iter(range(first, first + self._tree_size))

        def grow(
            x: np.ndarray, normal: np.ndarray, anomalous: np.ndarray, depth: int
        ) -> int:
            node = next(nodes)
            split = None
            if depth <= self.height and len(x) > 1:
                split = self._choose_split(x, normal, anomalous)
            if split is None:
                self._feature[node], self._threshold[node] = 0, np.inf
                self._left[node] = self._right[node] = node
                self._path_length[node] = depth + _average_path_length(len(x))
                return node

            feature, threshold = split
            self._feature[node], self._threshold[node] = feature, threshold
            sides = [data[:, feature] < threshold for data in (x, normal, anomalous)]
            data = list(zip((x, normal, anomalous), sides))
            self._left[node] = grow(*(d[left] for d, left in data), depth + 1)
            self._right[node] = grow(*(d[~left] for d, left in data), depth + 1)
            return node

        grow(x, normal, anomalous, depth=1)

    def _choose_split(
        self, x: np.ndarray, normal: np.ndarray, anomalous: np.ndarray
    ) -> tuple[int, float] | None:
        """Return the best of some random splits, or ``None`` if no feature can split.

        Without labelled instances there is nothing to compare, so one split is drawn.
        """
        has_labels = len(normal) > 0 or len(anomalous) > 0
        n_candidates = self.n_candidates if has_labels else 1

        candidates: list[tuple[int, float]] = []
        features = self._features.copy()
        self.rng.shuffle(features)
        for feature in features:
            column = x[:, feature]
            low, high = float(column.min()), float(column.max())
            if not low < high:  # Also true for a missing value (NaN).
                continue
            threshold = self.rng.uniform(low, high)
            if not threshold > low:  # Rounding, or an infinite value.
                threshold = high
            candidates.append((feature, threshold))
            if len(candidates) == n_candidates:
                break

        def impurity(split: tuple[int, float]) -> float:
            feature, threshold = split
            n = int(np.count_nonzero(normal[:, feature] < threshold))
            a = int(np.count_nonzero(anomalous[:, feature] < threshold))
            return _gini(
                (n * n_weight, a * a_weight),
                ((len(normal) - n) * n_weight, (len(anomalous) - a) * a_weight),
            )

        if len(candidates) > 1:
            # Each class has a total weight of 1 over its whole buffer.
            n_weight, a_weight = 1 / len(self._normal), 1 / len(self._anomalous)
            return min(candidates, key=impurity)
        return candidates[0] if candidates else None
