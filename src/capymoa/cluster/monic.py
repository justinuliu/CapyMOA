"""MONIC: modelling and monitoring cluster transitions.

MONIC [#f0]_ observes clusterings produced at successive timepoints and
classifies what happened to each cluster: whether it survived, was absorbed,
was split or disappeared, which clusters emerged, and how the survivors changed.

:py:class:`MONIC` takes one :py:class:`MONICClustering` per timepoint. The
clusterings can come from clustering the data of each timepoint yourself, as
the paper does, or from a clusterer on a stream that implements
:py:class:`MonitorableClusterer`.

Where the paper is silent, or does not work on a stream, this implementation
departs from it:

* The transition algorithm of Figure 2 is corrected to agree with the text of
  Section 4.1: a cluster with a match survives or is absorbed, and only a
  cluster without one is tested for a split. Table 1 alone allows both.
* Ties between equally good matches go to the cluster that overlaps it most, as
  the paper suggests, then to the first. ``tau`` below 0.5, used in the paper's
  experiments but excluded by Definition 4, is accepted with a warning.
* An instance that is alive but in no cluster still counts against the overlap
  of the cluster it came from. The paper assumes that outliers are removed
  beforehand.
* The thresholds of the internal transitions are relative, and the spread of
  a cluster is the root mean square distance of its instances to its mean
  (see :py:class:`InternalTransition`). Their defaults are not from the paper,
  and the test for a change of skewness is off by default.
* The feature space is fixed by the schema, and internal transitions use only its
  numeric features. The codes of a nominal feature have no mean or spread. If
  the features of the stream change, leave the instances out of the
  clusterings: external and size transitions do not need them.
* Lifetimes are counted forward from emergence, as a stream has no last
  clustering (see :py:class:`Lifetime`).
* Lineage identifiers are not tracked: cluster ids mean something only within
  one clustering.

..  [#f0] Spiliopoulou, M., Ntoutsi, I., Theodoridis, Y., & Schult, R. (2006).
    MONIC: modeling and monitoring cluster transitions. In Proceedings of the
    12th ACM SIGKDD international conference on Knowledge discovery and data
    mining (pp. 706-711).
"""

import math
import warnings
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple

import numpy as np

from capymoa.core import Instance
from capymoa.stream import Schema

__all__ = [
    "MONIC",
    "ExternalTransition",
    "InternalTransition",
    "Lifetime",
    "MONICClustering",
    "MonitorableClusterer",
    "PassforwardRatios",
    "TransitionReport",
    "TransitionType",
]

_ROUNDING = 1e-9
"""Relative tolerance for comparing overlaps. They are ratios of float sums, so
an overlap of exactly ``tau`` can come out just below it."""


@dataclass(frozen=True)
class MONICClustering:
    """A clustering at one timepoint, with instance-level membership.

    The row and column order of an overlap matrix follows the iteration order of
    :py:attr:`clusters`.

    >>> clustering = MONICClustering(
    ...     timepoint=0,
    ...     clusters={0: {1, 2}, 1: {3}},
    ...     weights={1: 1.0, 2: 1.0, 3: 0.5},
    ... )
    >>> clustering.cluster_ids
    (0, 1)

    :raises ValueError: If an instance belongs to more than one cluster, a
        clustered instance is missing from the weights or from the instances, or
        a weight is outside ``[0, 1]``.
    """

    timepoint: float
    """The timepoint at which the clustering was built."""
    clusters: Mapping[int, AbstractSet[int]]
    """Maps a cluster id to the ids of its instances. Cluster ids are only
    meaningful within this clustering. Clusters must be disjoint."""
    weights: Mapping[int, float]
    """Maps an instance id to its ageing weight ``age(instance, timepoint)`` in
    ``[0, 1]``. It covers every instance alive at this timepoint, including
    instances that belong to no cluster. An instance that is absent has weight 0.
    An instance of weight 0 has aged out even if it is in a cluster: it adds
    nothing to any overlap and has no weight in the statistics of its cluster."""
    instances: Mapping[int, Instance] | None = field(default=None, compare=False)
    """Maps an instance id to the :py:class:`~capymoa.core.Instance`. Only
    compactness and location transitions need it. If either of two clusterings has
    no instances, that analysis is skipped for every survived cluster between
    them, so its strict lifetime restarts at 1 (see :py:class:`Lifetime`). The same
    holds for a cluster with a missing (NaN) or infinite value in a numeric feature
    of any of its instances, except those of weight 0."""

    def __post_init__(self) -> None:
        clusters = {
            cluster_id: frozenset(instances)
            for cluster_id, instances in self.clusters.items()
        }
        weights = dict(self.weights)

        n_memberships = sum(len(instances) for instances in clusters.values())
        clustered: frozenset[int] = frozenset().union(*clusters.values())
        if len(clustered) != n_memberships:
            raise ValueError("Clusters must be disjoint.")
        if not clustered <= weights.keys():
            raise ValueError("Every clustered instance must have a weight.")
        if any(not 0.0 <= weight <= 1.0 for weight in weights.values()):
            raise ValueError("Weights must be in [0, 1].")

        object.__setattr__(self, "clusters", clusters)
        object.__setattr__(self, "weights", weights)

        if self.instances is None:
            return
        instances = dict(self.instances)
        if not clustered <= instances.keys():
            raise ValueError("Every clustered instance must be in the instances.")
        object.__setattr__(self, "instances", instances)

    @property
    def cluster_ids(self) -> tuple[int, ...]:
        """Cluster ids in overlap matrix order."""
        return tuple(self.clusters)

    def without_clusters(self, cluster_ids: Iterable[int]) -> "MONICClustering":
        """Turn the instances of some clusters into noise.

        Use it on a garbage cluster: one into which a clusterer puts the instances
        it cannot place. Such a cluster is large, so left in place it becomes
        the match of clusters that merely scattered. Its instances stay alive but
        belong to no cluster, so they still count against the overlap of the
        clusters they came from.

        >>> clustering = MONICClustering(0, {0: {1, 2}, 1: {3}}, {1: 1.0, 2: 1.0, 3: 1.0})
        >>> clustering.without_clusters([0]).clusters
        {1: frozenset({3})}

        :param cluster_ids: The ids of the clusters to dissolve.
        :return: A clustering without those clusters and with the same weights.
        """
        dropped = set(cluster_ids)
        clusters = {
            cluster_id: instances
            for cluster_id, instances in self.clusters.items()
            if cluster_id not in dropped
        }
        return MONICClustering(self.timepoint, clusters, self.weights, self.instances)


class MonitorableClusterer(ABC):
    """A clusterer that can say which instances are in which of its clusters.

    MONIC compares two clusterings instance by instance (Definition 3), so it needs
    the members of every cluster, not only its centre. A clusterer that
    implements this interface can be monitored with :py:class:`~capymoa.cluster.MONIC`:

    .. code-block:: python

        class MyClusterer(Clusterer, MonitorableClusterer):
            ...

            def get_clustering(self) -> MONICClustering:
                return MONICClustering(
                    timepoint=self.instances_seen,
                    clusters=...,  # cluster id -> ids of its instances
                    weights=...,  # instance id -> ageing weight in [0, 1]
                    instances=...,  # instance id -> Instance
                )
    """

    @abstractmethod
    def get_clustering(self) -> MONICClustering:
        """The clustering of the current state of the model.

        For the transitions between two calls to be meaningful:

        * An instance keeps its id from one call to the next.
        * The weights cover every instance the model still holds, including
          those in no cluster, and are their ageing weights now (Definition 2).
          An instance that is left out, or has weight 0, has aged out, even if it
          is in a cluster.
        * The timepoint is later than that of the previous call.

        The instances are optional. Without them the only internal transitions
        reported are those of size, and the strict lifetime of every cluster stays
        at 1.

        :return: The clusters of the model now, with their instances.
        """


class TransitionType(Enum):
    """The transitions of a cluster.

    The external transitions (Table 1) say what became of a cluster: it
    survived, was absorbed, was split or disappeared. A new cluster emerged.

    The internal transitions (Table 2) say how a survived cluster changed. There
    are three groups: size, compactness and location. A cluster undergoes at
    most one transition of each group.
    """

    SURVIVED = "survived"
    """External: the cluster has a match that is the match of no other cluster."""
    ABSORBED = "absorbed"
    """External: the cluster has a match that is also the match of another
    cluster."""
    SPLIT = "split"
    """External: the cluster has no match, but several clusters together form
    one."""
    DISAPPEARED = "disappeared"
    """External: none of the other cases hold for the cluster."""
    EMERGED = "emerged"
    """External: a new cluster that is not the result of another external
    transition."""
    SHRUNK = "shrunk"
    """Internal, size: the cluster lost mass."""
    EXPANDED = "expanded"
    """Internal, size: the cluster gained mass."""
    COMPACTED = "compacted"
    """Internal, compactness: the cluster became more compact."""
    DIFFUSED = "diffused"
    """Internal, compactness: the cluster became more diffuse."""
    SHIFTED = "shifted"
    """Internal, location: the mean or the skewness of the cluster moved."""


@dataclass(frozen=True)
class ExternalTransition:
    """An external transition between two clusterings."""

    kind: TransitionType
    """One of the external transitions: survived, absorbed, split, disappeared
    or emerged."""
    source: int | None
    """The id of the cluster of the earlier clustering that underwent the
    transition, or ``None`` for an emerged cluster."""
    targets: tuple[int, ...]
    """The ids of the resulting clusters of the later clustering: one for a
    survived, absorbed or emerged cluster, several for a split and none for a
    disappeared cluster."""


@dataclass(frozen=True)
class InternalTransition:
    """The internal transitions of one survived cluster (Table 2).

    A cluster is described by its mass (the sum of the ageing weights of its
    instances) and, over the numeric features of the schema, its mean, its spread
    ``sigma`` (the root mean square distance of its instances to the mean) and its
    skewness in each feature. Each cluster uses the weights of its own clustering.
    Unlike in the paper, the thresholds on mass, spread and mean are relative, so
    that they do not depend on the size of the stream or the scale of the features.
    The thresholds are set on :py:class:`MONIC`.

    Nominal features are ignored. If the schema has no numeric feature, only the
    size of a cluster can change.

    >>> schema = Schema.from_custom(["x", "class"], target="class")
    >>> monic = MONIC(schema)
    >>> instances = {
    ...     i: Instance.from_array(schema, np.array([x])) for i, x in [(1, 0.0), (2, 2.0), (3, 1.0)]
    ... }
    >>> weights = dict.fromkeys(instances, 1.0)
    >>> _ = monic.update(MONICClustering(0, {0: {1, 2}}, weights, instances))
    >>> report = monic.update(MONICClustering(1, {7: {1, 2, 3}}, weights, instances))
    >>> (internal,) = report.internal
    >>> sorted(kind.name for kind in internal.kinds)
    ['COMPACTED', 'EXPANDED']
    """

    source: int
    """The id of the cluster in the earlier clustering."""
    target: int
    """The id of the cluster in the later clustering."""
    kinds: frozenset[TransitionType]
    """The internal transitions the cluster underwent: at most one of shrunk
    and expanded, one of compacted and diffused, and shifted. Empty if it did
    not change. If :py:attr:`skipped`, only shrunk and expanded can be here."""
    skipped: bool = False
    """``True`` if compactness and location could not be analysed, because the two
    clusterings do not both carry instances, because the cluster has no mass or
    because one of its instances with a weight above 0 has a missing (NaN) or
    infinite value in a numeric feature. Size needs only the weights, so it is
    always analysed."""


class _Statistics(NamedTuple):
    mean: np.ndarray
    spread: float
    skewness: np.ndarray


@dataclass(frozen=True)
class Lifetime:
    """The lifetimes of a cluster (Definition 5).

    Each is a number of timepoints counted forward from the emergence of the
    cluster, up to and including the timepoint of the clustering it belongs to.
    A new cluster has a lifetime of 1. ``strict <= internal <= absorption``
    always holds.

    The paper computes lifetimes backward from the last clustering. A stream
    has no last clustering, so they are counted forward instead:

    * A cluster that survives passes all three lifetimes on, each extended by
      one. The strict lifetime restarts at 1 if the cluster underwent an
      internal transition, or if it was not shown to be free of one because
      part of its internal analysis was skipped.
    * A cluster that absorbed others continues the absorption lifetime of the
      one sharing the most mass with it, extended by one. Ties go to the
      longer absorption lifetime, then to the order of the earlier clustering.
      Its other lifetimes restart at 1.
    * Every other cluster is new: it emerged, or it is the result of a split.
      A split extends no lifetime.
    """

    strict: int = 1
    """The number of timepoints since the cluster emerged or last underwent an
    internal transition (``lifetimeS``)."""
    internal: int = 1
    """The number of timepoints the cluster has survived, with or without
    internal transitions (``lifetimeI``)."""
    absorption: int = 1
    """Like :py:attr:`internal`, but also counting the timepoints at which the
    cluster absorbed others (``lifetimeA``)."""


@dataclass(frozen=True)
class PassforwardRatios:
    """The survival and absorption ratios of a clustering (Definition 6).

    These are ratios, divided by the number of clusters of the clustering, and
    both are 0 for a clustering with no clusters. Table 3 of the paper is headed
    "passforward ratios" but reports absolute numbers of clusters, so these
    values do not match it directly.
    """

    survival: float
    """The portion of the clusters that survived into the next clustering."""
    absorption: float
    """The portion of the clusters absorbed by a cluster of the next clustering."""

    @property
    def passforward(self) -> float:
        """The sum of the survival and absorption ratios."""
        return self.survival + self.absorption


@dataclass(frozen=True)
class TransitionReport:
    """Everything MONIC found between two successive clusterings."""

    source_timepoint: float | None
    """The timepoint of the earlier clustering, or ``None`` for the report on
    the first clustering, in which every cluster has emerged."""
    target_timepoint: float
    """The timepoint of the later clustering."""
    overlap: np.ndarray = field(compare=False)
    """The overlap of every cluster of the earlier clustering to every cluster
    of the later one (Definition 3). Entry ``[i, j]`` is the part of the mass of
    the ``i``-th earlier cluster that is now in the ``j``-th later cluster, using
    the weights of the later clustering. A row is all zeros if every instance of
    its cluster has aged out."""
    external: tuple[ExternalTransition, ...]
    """The external transitions (Table 1): one for each cluster of the earlier
    clustering, in order, followed by one for each emerged cluster of the later
    clustering, in order."""
    internal: tuple[InternalTransition, ...]
    """The internal transitions (Table 2): one for each survived cluster of the
    earlier clustering, in order."""
    lifetimes: Mapping[int, Lifetime]
    """The lifetime of every cluster of the later clustering, by cluster id."""
    ratios: PassforwardRatios
    """The survival and absorption ratios of the earlier clustering."""


class MONIC:
    """Monitor the transitions of clusters over a sequence of clusterings.

    Give it one :py:class:`~capymoa.cluster.monic.MONICClustering` per timepoint.
    Each is compared with the one before it.

    >>> schema = Schema.from_custom(["x", "class"], target="class")
    >>> monic = MONIC(schema)
    >>> report = monic.update(MONICClustering(0, {0: {1, 2}, 1: {3, 4}}, dict.fromkeys(range(1, 5), 1.0)))
    >>> [transition.kind.name for transition in report.external]
    ['EMERGED', 'EMERGED']
    >>> report = monic.update(MONICClustering(1, {7: {1, 2, 5}}, {1: 1.0, 2: 1.0, 5: 1.0}))
    >>> [(t.kind.name, t.source, t.targets) for t in report.external]
    [('SURVIVED', 0, (7,)), ('DISAPPEARED', 1, ())]
    >>> report.lifetimes[7].internal
    2
    >>> report.ratios
    PassforwardRatios(survival=0.5, absorption=0.0)
    """

    def __init__(
        self,
        schema: Schema,
        tau: float = 0.5,
        tau_split: float = 0.1,
        epsilon: float = 0.1,
        delta: float = 0.1,
        tau_mean: float = 0.5,
        tau_skew: float | None = None,
    ) -> None:
        """Construct a monitor.

        :param schema: Describes the stream that is clustered. The schema of the
            instances must be compatible with it (see
            :py:meth:`~capymoa.stream.Schema.is_compatible_with`). Internal
            transitions use only its numeric features.
        :param tau: The least overlap for one cluster to be the match of another
            (Definition 4). The match is the cluster it overlaps most; ties go to
            the cluster that overlaps it most, then to the first. A cluster with
            a match survives, or is absorbed if another cluster has the same
            match. Definition 4 restricts ``tau`` to ``[0.5, 1]``; a smaller
            value is accepted with a warning.
        :param tau_split: The least overlap for a cluster to take part in a
            split. A cluster without a match is split if the clusters it
            overlaps by at least ``tau_split`` together overlap it by at least
            ``tau``; otherwise it disappears.
        :param epsilon: A survived cluster shrinks or expands if its mass
            (see :py:class:`~capymoa.cluster.monic.InternalTransition`) changes
            by more than this fraction.
        :param delta: A survived cluster becomes more compact or more diffuse if
            its spread changes by more than this fraction.
        :param tau_mean: A survived cluster shifts if its mean moves by more than
            this fraction of its spread.
        :param tau_skew: A survived cluster also shifts if its skewness changes by
            more than this in any feature. ``None`` turns this test off. The
            skewness of a small cluster is noisy, so the test can report a shift
            of a cluster that did not change. This is more likely with fewer
            instances or more features.
        :raises ValueError: Unless ``0 < tau_split < tau <= 1`` and the other
            thresholds are non-negative.
        """
        if not 0.0 < tau_split < tau <= 1.0:
            raise ValueError(
                f"Thresholds must satisfy 0 < tau_split < tau <= 1, but got "
                f"tau_split={tau_split} and tau={tau}."
            )
        if tau < 0.5:
            warnings.warn(
                f"tau={tau} is below 0.5, so a cluster may be matched by less "
                "than half of its mass (the sum of the weights of its instances).",
                stacklevel=2,
            )
        if min(epsilon, delta, tau_mean, tau_skew or 0.0) < 0.0:
            raise ValueError("Thresholds must be non-negative.")
        self.schema = schema
        header = schema.get_moa_header()
        # One entry for each feature, in the order of ``Instance.x``.
        self._is_numeric = np.array(
            [
                bool(header.inputAttribute(i).isNumeric())
                for i in range(schema.get_num_attributes())
            ],
            dtype=bool,
        )
        self.tau = tau
        self.tau_split = tau_split
        self.epsilon = epsilon
        self.delta = delta
        self.tau_mean = tau_mean
        self.tau_skew = tau_skew
        self._clustering: MONICClustering | None = None
        self._lifetimes: dict[int, Lifetime] = {}

    @property
    def clustering(self) -> MONICClustering | None:
        """The latest clustering, or ``None`` before the first update."""
        return self._clustering

    @property
    def lifetimes(self) -> dict[int, Lifetime]:
        """The lifetime of every cluster of the latest clustering."""
        return dict(self._lifetimes)

    def update(self, clustering: MONICClustering) -> TransitionReport:
        """Compare a new clustering with the previous one.

        :param clustering: The clustering at the next timepoint.
        :raises ValueError: If its timepoint is not later than the previous one, or
            the schema of its instances is not compatible with that of the monitor.
        :return: The transitions from the previous clustering to this one. For
            the first clustering, every cluster has emerged.
        """
        previous = self._clustering
        if previous is not None and not clustering.timepoint > previous.timepoint:
            raise ValueError(
                f"Timepoint {clustering.timepoint} is not later than the previous "
                f"timepoint {previous.timepoint}."
            )
        # Instances of one stream share a schema object, so there are few to compare.
        schemas = {
            id(instance.schema): instance.schema
            for instance in (clustering.instances or {}).values()
        }
        for schema in schemas.values():
            if differences := schema.describe_difference(self.schema):
                raise ValueError(
                    "The schema of the instances is not compatible with that of the "
                    f"monitor: {'; '.join(differences)}."
                )
        # The first clustering is compared with an empty one.
        source = previous or MONICClustering(clustering.timepoint, {}, {})
        source_ids, target_ids = source.cluster_ids, clustering.cluster_ids
        shared_mass, source_mass, target_mass = self._cluster_masses(source, clustering)
        overlap = self._overlap_matrix(shared_mass, source_mass)

        # Table 1, by row and column of the overlap matrix. A cluster with a
        # match is never split.
        tau = self.tau * (1 - _ROUNDING)
        tau_split = self.tau_split * (1 - _ROUNDING)
        match_of: dict[int, int] = {}
        split_of: dict[int, list[int]] = {}
        for row in range(len(source_ids)):
            best = overlap[row].max(initial=0.0)
            if best >= tau:
                ties = np.flatnonzero(overlap[row] >= best * (1 - _ROUNDING)).tolist()
                match_of[row] = max(
                    ties,
                    key=lambda column: (
                        shared_mass[row, column] / target_mass[column],
                        -column,
                    ),
                )
                continue
            candidates = np.flatnonzero(overlap[row] >= tau_split).tolist()
            # Clusters are disjoint, so the overlap to their union is the sum of
            # the overlaps.
            if overlap[row, candidates].sum() >= tau:
                split_of[row] = candidates

        # A cluster that is the match of one cluster is its survival, and one
        # that is the match of several has absorbed them.
        n_matched_by = Counter(match_of.values())
        survived = {
            row: column for row, column in match_of.items() if n_matched_by[column] == 1
        }
        external = self._external_transitions(
            source, clustering, match_of, split_of, survived
        )
        internal = self._internal_transitions(source, clustering, survived)

        # Definition 5, counted forward as described on Lifetime.
        lifetimes = {target_id: Lifetime() for target_id in target_ids}
        for (row, column), transition in zip(survived.items(), internal):
            before = self._lifetimes[source_ids[row]]
            unchanged = not transition.skipped and not transition.kinds
            lifetimes[target_ids[column]] = Lifetime(
                strict=before.strict + 1 if unchanged else 1,
                internal=before.internal + 1,
                absorption=before.absorption + 1,
            )
        absorbed_into: dict[int, list[int]] = {}
        for row, column in match_of.items():
            if row not in survived:
                absorbed_into.setdefault(column, []).append(row)
        for column, rows in absorbed_into.items():
            dominant = max(
                rows,
                key=lambda row: (
                    shared_mass[row, column],
                    self._lifetimes[source_ids[row]].absorption,
                    -row,
                ),
            )
            lifetimes[target_ids[column]] = Lifetime(
                absorption=self._lifetimes[source_ids[dominant]].absorption + 1
            )

        # Definition 6.
        n_clusters = len(source_ids)
        n_absorbed = len(match_of) - len(survived)
        ratios = (
            PassforwardRatios(len(survived) / n_clusters, n_absorbed / n_clusters)
            if n_clusters
            else PassforwardRatios(0.0, 0.0)
        )

        self._clustering = clustering
        self._lifetimes = lifetimes
        return TransitionReport(
            source_timepoint=None if previous is None else previous.timepoint,
            target_timepoint=clustering.timepoint,
            overlap=overlap,
            external=external,
            internal=internal,
            lifetimes=dict(lifetimes),
            ratios=ratios,
        )

    @staticmethod
    def _cluster_masses(
        source: MONICClustering, target: MONICClustering
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The sums of Definition 3, all using the weights of ``target``.

        The mass of a cluster is the sum of the ageing weights of its instances.
        The paper has no name for this sum.

        It maps each instance to its cluster of ``target``, then passes once over the
        instances of ``source``. Besides allocating ``shared_mass``, the cost is linear
        in the number of instances, not in the number of cluster pairs.

        :return: ``shared_mass``, where ``shared_mass[i, j]`` is the mass that the
            ``i``-th cluster of ``source`` shares with the ``j``-th cluster of
            ``target``, then the mass of each cluster of ``source`` and of each
            cluster of ``target``.
        """
        column_of: dict[int, int] = {}
        target_mass = np.zeros(len(target.clusters))
        for column, instances in enumerate(target.clusters.values()):
            for instance in instances:
                column_of[instance] = column
                target_mass[column] += target.weights[instance]

        shared_mass = np.zeros((len(source.clusters), len(target.clusters)))
        source_mass = np.zeros(len(source.clusters))
        for row, instances in enumerate(source.clusters.values()):
            for instance in instances:
                weight = target.weights.get(instance, 0.0)
                source_mass[row] += weight
                if instance in column_of:
                    shared_mass[row, column_of[instance]] += weight
        return shared_mass, source_mass, target_mass

    @staticmethod
    def _overlap_matrix(shared_mass: np.ndarray, source_mass: np.ndarray) -> np.ndarray:
        """Divide each row of ``shared_mass`` by the mass of its cluster, giving 0 for
        a cluster that has aged out."""
        mass = source_mass[:, np.newaxis]
        return np.divide(
            shared_mass, mass, out=np.zeros_like(shared_mass), where=mass > 0.0
        )

    def _external_transitions(
        self,
        source: MONICClustering,
        target: MONICClustering,
        match_of: Mapping[int, int],
        split_of: Mapping[int, Sequence[int]],
        survived: Mapping[int, int],
    ) -> tuple[ExternalTransition, ...]:
        """The external transitions between two clusterings (Table 1).

        :param source: The earlier clustering.
        :param target: The later clustering.
        :param match_of: Maps the row of each cluster with a match to the column
            of its match.
        :param split_of: Maps the row of each split cluster to the columns of the
            clusters it was split into.
        :param survived: The part of ``match_of`` whose clusters survived. The
            others were absorbed.
        :return: One transition for each earlier cluster, in order, then one for
            each emerged cluster, in order.
        """
        source_ids, target_ids = source.cluster_ids, target.cluster_ids
        external = []
        for row, source_id in enumerate(source_ids):
            if row in match_of:
                absorbed = row not in survived
                kind = TransitionType.ABSORBED if absorbed else TransitionType.SURVIVED
                columns = [match_of[row]]
            elif row in split_of:
                kind, columns = TransitionType.SPLIT, split_of[row]
            else:
                kind, columns = TransitionType.DISAPPEARED, []
            targets = tuple(target_ids[column] for column in columns)
            external.append(ExternalTransition(kind, source_id, targets))
        produced = {target for transition in external for target in transition.targets}
        external.extend(
            ExternalTransition(TransitionType.EMERGED, None, (target_id,))
            for target_id in target_ids
            if target_id not in produced
        )
        return tuple(external)

    def _statistics(
        self, clustering: MONICClustering, cluster_id: int
    ) -> _Statistics | None:
        """Weighted statistics of a cluster over the numeric features, using the
        weights of its own clustering.

        .. note::

            A skewness of 0 does not always mean symmetry. It has three causes:

            1. The feature is symmetric around its mean.
            2. The feature is not symmetric, but its two sides cancel out. For
               example, one point at -3, five at -1 and four at 2.
            3. The feature is constant, or nearly so. Its skewness is undefined
               (0 / 0) and set to 0. This includes a cluster of one instance.

        :param clustering: A clustering that carries instances.
        :return: The mean of the cluster, the root mean square distance of its
            instances to the mean and its skewness in each numeric feature, or
            ``None`` if the cluster has no mass or one of these features has a
            value that is not finite. Instances of weight 0 are ignored.
        """
        instances = clustering.instances
        assert instances is not None, "Statistics need a clustering with instances."
        members = sorted(
            member
            for member in clustering.clusters[cluster_id]
            if clustering.weights[member] > 0.0
        )
        if not members:
            return None

        weights = np.array([clustering.weights[member] for member in members])
        mass = weights.sum()
        points = np.array([instances[member].x for member in members])
        points = points[:, self._is_numeric]
        if not np.isfinite(points).all():
            return None
        mean = weights @ points / mass
        centred = points - mean
        variance = weights @ centred**2 / mass
        third_moment = weights @ centred**3 / mass
        # A constant feature can have a variance of rounding error, which would
        # count as spread and turn its skewness into noise.
        has_variance = np.sqrt(variance) > 1e-12 * np.abs(points).max(axis=0)
        variance = np.where(has_variance, variance, 0.0)
        skewness = np.divide(
            third_moment,
            variance**1.5,
            out=np.zeros_like(variance),
            where=has_variance,
        )
        return _Statistics(mean, float(np.sqrt(variance.sum())), skewness)

    @staticmethod
    def _mass(clustering: MONICClustering, cluster_id: int) -> float:
        """The mass of a cluster, using the weights of its own clustering. The sum is
        exact, so it does not depend on the order of the instances."""
        members = clustering.clusters[cluster_id]
        return math.fsum(clustering.weights[member] for member in members)

    def _internal_transitions(
        self,
        source: MONICClustering,
        target: MONICClustering,
        survived: Mapping[int, int],
    ) -> tuple[InternalTransition, ...]:
        """The internal transitions of every survived cluster (Table 2).

        :param source: The earlier clustering.
        :param target: The later clustering.
        :param survived: Maps the row of each survived cluster to the column of
            its match.
        :return: One entry for each survived cluster, in the order of ``survived``.
        """
        source_ids, target_ids = source.cluster_ids, target.cluster_ids
        comparable = source.instances is not None and target.instances is not None
        internal = []
        for row, column in survived.items():
            source_id = source_ids[row]
            target_id = target_ids[column]
            kinds = set()
            mass_before = self._mass(source, source_id)
            mass_after = self._mass(target, target_id)
            if mass_after < (1 - self.epsilon) * mass_before:
                kinds.add(TransitionType.SHRUNK)
            elif mass_after > (1 + self.epsilon) * mass_before:
                kinds.add(TransitionType.EXPANDED)

            before = self._statistics(source, source_id) if comparable else None
            after = self._statistics(target, target_id) if comparable else None
            if before is None or after is None:
                internal.append(
                    InternalTransition(
                        source_id, target_id, frozenset(kinds), skipped=True
                    )
                )
                continue

            if after.spread < (1 - self.delta) * before.spread:
                kinds.add(TransitionType.COMPACTED)
            elif after.spread > (1 + self.delta) * before.spread:
                kinds.add(TransitionType.DIFFUSED)

            # If the spread is 0, a rounding error in the mean would be a shift.
            moved = ~np.isclose(after.mean, before.mean, rtol=1e-12, atol=0.0)
            mean_shift = np.linalg.norm((after.mean - before.mean) * moved)
            if mean_shift > self.tau_mean * before.spread:
                kinds.add(TransitionType.SHIFTED)
            if self.tau_skew is not None:
                skew_shift = np.abs(after.skewness - before.skewness).max(initial=0.0)
                if skew_shift > self.tau_skew:
                    kinds.add(TransitionType.SHIFTED)
            internal.append(InternalTransition(source_id, target_id, frozenset(kinds)))
        return tuple(internal)
