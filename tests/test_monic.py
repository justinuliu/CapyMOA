import numpy as np
import pytest

from capymoa.cluster.monic import (
    MONIC,
    ExternalTransition,
    InternalTransition,
    Lifetime,
    MONICClustering,
    PassforwardRatios,
    TransitionReport,
    TransitionType,
)
from capymoa.core import Instance
from capymoa.stream import Schema

SURVIVED = TransitionType.SURVIVED
ABSORBED = TransitionType.ABSORBED
SPLIT = TransitionType.SPLIT
DISAPPEARED = TransitionType.DISAPPEARED
EMERGED = TransitionType.EMERGED
SHRUNK = TransitionType.SHRUNK
EXPANDED = TransitionType.EXPANDED
COMPACTED = TransitionType.COMPACTED
DIFFUSED = TransitionType.DIFFUSED
SHIFTED = TransitionType.SHIFTED

Points = dict[int, list[float]]


def _schema(n_features: int = 1) -> Schema:
    """Schema of a stream with only numeric features."""
    features = [f"x{i}" for i in range(n_features)]
    return Schema.from_custom([*features, "target"], target="target")


def _instances(points: Points, schema: Schema | None = None) -> dict[int, Instance]:
    """Instances with the given features.

    :param schema: Defaults to numeric features, as many as the points have.
    """
    schema = schema or _schema(len(next(iter(points.values()))))
    return {i: Instance.from_array(schema, np.array(x)) for i, x in points.items()}


def _clustering(timepoint: float, clusters: dict[int, set[int]]) -> MONICClustering:
    """Clustering whose alive instances are the clustered ones, all of weight 1 and
    all at the same point, so that only a change of size is an internal
    transition."""
    instances = set().union(*clusters.values())
    return MONICClustering(
        timepoint,
        clusters,
        dict.fromkeys(instances, 1.0),
        _instances({instance: [0.0] for instance in instances}),
    )


def _report(
    source: MONICClustering,
    target: MONICClustering,
    lifetimes: dict[int, Lifetime] | None = None,
    /,
    **thresholds: float,
) -> TransitionReport:
    """Report of a MONIC with the given thresholds that sees ``source`` and then
    ``target``.

    :param lifetimes: The lifetimes of the clusters of ``source``. Defaults to
        those of a first clustering.
    """
    schemas = [instance.schema for instance in (source.instances or {}).values()]
    monic = MONIC(schemas[0] if schemas else _schema(), **thresholds)
    monic.update(source)
    if lifetimes is not None:
        monic._lifetimes = dict(lifetimes)
    with np.errstate(all="raise"):
        return monic.update(target)


# Input checks.


@pytest.mark.parametrize(
    ("clusters", "weights", "instances", "message"),
    [
        ({0: {1}, 1: {1}}, {1: 1.0}, None, "disjoint"),
        ({0: {1}}, {}, None, "must have a weight"),
        ({0: {1}}, {1: 1.5}, None, r"in \[0, 1\]"),
        ({0: {1}}, {1: -0.1}, None, r"in \[0, 1\]"),
        ({0: {1}}, {1: 1.0}, {}, "must be in the instances"),
    ],
)
def test_clustering_rejects_invalid_input(clusters, weights, instances, message):
    with pytest.raises(ValueError, match=message):
        MONICClustering(0, clusters, weights, instances)


@pytest.mark.parametrize(
    ("thresholds", "message"),
    [
        ({"tau": 0.5, "tau_split": 0.5}, "0 < tau_split < tau <= 1"),
        ({"tau": 0.5, "tau_split": 0.6}, "0 < tau_split < tau <= 1"),
        ({"tau_split": 0.0}, "0 < tau_split < tau <= 1"),
        ({"tau": 1.1}, "0 < tau_split < tau <= 1"),
        ({"epsilon": -0.1}, "non-negative"),
        ({"delta": -0.1}, "non-negative"),
        ({"tau_mean": -0.1}, "non-negative"),
        ({"tau_skew": -0.1}, "non-negative"),
    ],
)
def test_monic_rejects_invalid_thresholds(thresholds: dict[str, float], message: str):
    with pytest.raises(ValueError, match=message):
        MONIC(_schema(), **thresholds)


def test_tau_below_one_half_warns():
    with pytest.warns(UserWarning, match="below 0.5"):
        MONIC(_schema(), tau=0.45)


@pytest.mark.parametrize("timepoint", [1, float("nan")])
def test_monic_rejects_timepoint_that_is_not_later(timepoint: float):
    monic = MONIC(_schema())
    monic.update(_clustering(1, {0: {1}}))

    with pytest.raises(ValueError, match="not later"):
        monic.update(_clustering(timepoint, {0: {1}}))


@pytest.mark.parametrize(
    ("schema", "message"),
    [
        (_schema(3), "number of attributes: 3 != 2"),
        (
            Schema.from_custom(["x0", "x1", "target"], "target", {"x1": ["a", "b"]}),
            "nominal attributes or their values differ",
        ),
    ],
    ids=["other number of features", "other type of feature"],
)
def test_monic_rejects_instances_of_another_schema(schema: Schema, message: str):
    monic = MONIC(_schema(2))
    # An equal schema is accepted. It need not be the same object.
    first = MONICClustering(0, {0: {1}}, {1: 1.0}, _instances({1: [0.0, 0.0]}))
    monic.update(first)

    # Instance 2 is in no cluster, but its schema must fit too.
    points = {1: [0.0, 0.0], 2: [0.0] * schema.get_num_attributes()}
    instances = _instances({1: points[1]}) | _instances({2: points[2]}, schema)
    with pytest.raises(ValueError, match=message):
        monic.update(MONICClustering(1, {0: {1}}, {1: 1.0, 2: 1.0}, instances))
    # The rejected clustering leaves the monitor as it was.
    assert monic.clustering is first


# Overlap (Definition 3) and external transitions (Table 1).


def test_overlap_uses_target_weights():
    # Of cluster 0, instance 7 is alive but in no cluster, and 8 has aged out. All of
    # cluster 1 has aged out.
    source = _clustering(0, {0: {1, 2, 3, 4, 5, 6, 7, 8}, 1: {9}})
    weights = {1: 1.0, 2: 0.5, 3: 0.25, 4: 1.0, 5: 0.5, 6: 0.125, 7: 1.0, 20: 1.0}
    target = MONICClustering(1, {0: {1, 2, 20}, 1: {3}, 2: {4, 5, 6}}, weights)

    overlap = _report(source, target).overlap

    # The shared masses over the surviving mass of cluster 0, 4.375.
    expected = [[1.5 / 4.375, 0.25 / 4.375, 1.625 / 4.375], [0.0, 0.0, 0.0]]
    np.testing.assert_allclose(overlap, expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    ("source", "target", "thresholds", "expected"),
    [
        pytest.param(
            {0: {1, 2, 3}, 1: {4, 5, 6, 7, 8}},
            {5: {1, 2, 3, 4, 5}},
            {},
            [(SURVIVED, 0, (5,)), (DISAPPEARED, 1, ())],
            id="survived, other cluster below tau",
        ),
        pytest.param(
            {0: {1, 2, 3}, 1: {4, 5}},
            {5: {1, 2, 3, 4, 5}},
            {},
            [(ABSORBED, 0, (5,)), (ABSORBED, 1, (5,))],
            id="absorbed",
        ),
        pytest.param(
            {0: set(range(10))},
            {5: {0, 1, 2, 3}, 6: {4, 5, 6, 7}, 7: {8}},
            {"tau": 0.6, "tau_split": 0.2},
            [(SPLIT, 0, (5, 6)), (EMERGED, None, (7,))],
            id="split without cluster below tau_split",
        ),
        pytest.param(
            {0: set(range(10))},
            {5: {0, 1, 2}, 6: {3}, 7: {4}, 8: {5}},
            {"tau": 0.5, "tau_split": 0.2},
            [(DISAPPEARED, 0, ())]
            + [(EMERGED, None, (target,)) for target in (5, 6, 7, 8)],
            id="disappeared, split candidates below tau",
        ),
        pytest.param(
            {0: {1, 2, 3, 4}, 1: {10, 11, 12, 13, 14, 15}},
            {5: {1, 2, 3, 4, 10, 11, 12}, 6: {13, 14, 15}},
            {"tau": 0.7},
            [(SURVIVED, 0, (5,)), (SPLIT, 1, (5, 6))],
            id="cluster is a match and part of a split",
        ),
        pytest.param(
            {0: {1, 2}},
            {},
            {},
            [(DISAPPEARED, 0, ())],
            id="empty target",
        ),
        pytest.param(
            {0: {1, 2, 3, 4}},
            {5: {1, 2, 50}, 6: {3, 4}},
            {},
            [(SURVIVED, 0, (6,)), (EMERGED, None, (5,))],
            id="tie goes to higher reverse overlap",
        ),
        pytest.param(
            {0: {1, 2, 3, 4}},
            {5: {1, 2}, 6: {3, 4}},
            {},
            [(SURVIVED, 0, (5,)), (EMERGED, None, (6,))],
            id="full tie goes to first",
        ),
        pytest.param(
            {0: set(range(6))},
            {5: {0, 1, 2}},
            {"tau": 0.5},
            [(SURVIVED, 0, (5,))],
            id="overlap of exactly tau",
        ),
        pytest.param(
            {0: set(range(7))},
            {5: {0, 1, 2}, 6: {3, 4, 5, 6}},
            {"tau": 1.0},
            [(SPLIT, 0, (5, 6))],
            id="split of exactly tau",
        ),
        pytest.param(
            {0: set(range(20))},
            {5: set(range(6)), 6: set(range(6, 13)), 7: set(range(13, 20))},
            {"tau": 0.5, "tau_split": 0.3},
            [(SPLIT, 0, (5, 6, 7))],
            id="overlap of exactly tau_split",
        ),
    ],
)
def test_external_transitions(source, target, thresholds, expected):
    # Every instance stays alive, with a weight whose sums are not exact in floating
    # point: an overlap of exactly a threshold must still reach it.
    instances = set().union(*source.values(), *target.values())
    target_clustering = MONICClustering(1, target, dict.fromkeys(instances, 0.81))

    report = _report(_clustering(0, source), target_clustering, **thresholds)

    assert report.external == tuple(ExternalTransition(*row) for row in expected)


def test_tie_is_not_broken_by_rounding():
    # Both targets hold half of the source, but 0.1 + 0.2 > 0.3 in floating
    # point. The second lies wholly in the source, so it wins the tie.
    source = _clustering(0, {0: {1, 2, 3}})
    target = MONICClustering(
        1, {0: {1, 2, 4}, 1: {3}}, {1: 0.1, 2: 0.2, 3: 0.3, 4: 1.0}
    )

    assert _report(source, target).external == (
        ExternalTransition(SURVIVED, 0, (1,)),
        ExternalTransition(EMERGED, None, (0,)),
    )


def test_garbage_cluster_wins_matches_unless_dissolved():
    # All instances of cluster 0 scatter into the garbage cluster 9.
    source = _clustering(0, {0: {1, 2}})
    target = _clustering(1, {9: {1, 2, 20, 21, 22}})

    assert _report(source, target).external == (ExternalTransition(SURVIVED, 0, (9,)),)

    dissolved = target.without_clusters([9])
    assert _report(source, dissolved).external == (
        ExternalTransition(DISAPPEARED, 0, ()),
    )
    # The dissolved instances are still alive, so they keep their weights.
    assert dissolved.weights == target.weights


# Internal transitions (Table 2) of survived clusters.


def _cross(n_instances: int, radius: float = 1.0, centre: float = 0.0) -> Points:
    """Points at ``radius`` from ``(centre, 0)`` along both axes: mean
    ``(centre, 0)``, sigma ``radius`` and no skewness, for an even number of
    instances."""
    arms = [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)]
    return {
        i: [centre + radius * arms[i % 4][0], radius * arms[i % 4][1]]
        for i in range(n_instances)
    }


def _internal_kinds(
    source_points: Points,
    target_points: Points,
    target_weights: dict[int, float] | None = None,
    **thresholds: float,
) -> frozenset[TransitionType]:
    """The internal transitions of a cluster that survives with new points. All
    weights are 1 by default."""
    source_weights = dict.fromkeys(source_points, 1.0)
    target_weights = target_weights or dict.fromkeys(target_points, 1.0)
    report = _report(
        MONICClustering(
            0, {0: set(source_points)}, source_weights, _instances(source_points)
        ),
        MONICClustering(
            1, {5: set(target_points)}, target_weights, _instances(target_points)
        ),
        **thresholds,
    )

    (internal,) = report.internal
    assert not internal.skipped
    return internal.kinds


@pytest.mark.parametrize(
    ("source_points", "target_points", "expected"),
    [
        pytest.param(_cross(4), _cross(4), set(), id="no change"),
        pytest.param(_cross(8), _cross(4), {SHRUNK}, id="shrunk"),
        pytest.param(_cross(4), _cross(8), {EXPANDED}, id="expanded"),
        pytest.param(_cross(4), _cross(4, radius=0.5), {COMPACTED}, id="compacted"),
        pytest.param(_cross(4), _cross(4, radius=2.0), {DIFFUSED}, id="diffused"),
        pytest.param(_cross(4), _cross(4, centre=0.6), {SHIFTED}, id="shifted"),
        pytest.param(
            _cross(4, radius=1e-6),
            _cross(4, radius=1e-6, centre=6e-7),
            {SHIFTED},
            id="shifted at a small scale",
        ),
        # Below the thresholds, which are relative to the mass and sigma of the source.
        pytest.param(_cross(40), _cross(42), set(), id="5% larger"),
        pytest.param(_cross(42), _cross(40), set(), id="5% smaller"),
        pytest.param(
            _cross(4, radius=4.0), _cross(4, radius=4.2), set(), id="5% wider"
        ),
        pytest.param(
            _cross(4, radius=4.0), _cross(4, radius=3.8), set(), id="5% narrower"
        ),
        pytest.param(
            _cross(4, radius=2.0),
            _cross(4, radius=2.0, centre=0.6),
            set(),
            id="moved by 0.3 sigma",
        ),
        pytest.param(
            _cross(4),
            _cross(8, radius=0.5, centre=3.0),
            {EXPANDED, COMPACTED, SHIFTED},
            id="one of each group",
        ),
    ],
)
def test_internal_transitions(source_points, target_points, expected):
    assert _internal_kinds(source_points, target_points) == expected


def test_internal_skewness_shift():
    # Both clusters have mean 0 and sigma 1. The skewness goes from 0 to
    # 2 / sqrt(3), about 1.15. The test is off by default.
    root = 3**0.5
    source_points = {0: [-1.0], 1: [-1.0], 2: [1.0], 3: [1.0]}
    target_points = {0: [root], 1: [-1 / root], 2: [-1 / root], 3: [-1 / root]}

    assert _internal_kinds(source_points, target_points) == set()
    assert _internal_kinds(source_points, target_points, tau_skew=1.1) == {SHIFTED}
    assert _internal_kinds(source_points, target_points, tau_skew=1.2) == set()


def test_internal_statistics_are_weighted():
    # At t_j the instance at (1, 0) weighs 1 and the other three weigh 0.25. The mass
    # goes from 4 to 1.75, sigma from 1 to sqrt(40) / 7, about 0.90, and the mean
    # moves to (3 / 7, 0), about 0.43.
    points = _cross(4)
    weights = {0: 1.0, 1: 0.25, 2: 0.25, 3: 0.25}

    kinds = _internal_kinds(points, points, weights, tau_mean=0.4, delta=0.05)
    assert kinds == {SHRUNK, COMPACTED, SHIFTED}
    kinds = _internal_kinds(points, points, weights, tau_mean=0.45, delta=0.05)
    assert kinds == {SHRUNK, COMPACTED}


@pytest.mark.parametrize(
    ("point", "weights"),
    [
        ([0.8338203945503118, 4.081128851953352], [0.7523434279086951]),
        (
            [-3.6352004267484372, -4.924009017993502],
            [0.9775893590150485, 0.7221486839866258, 0.8306447295678099],
        ),
    ],
    ids=["one instance", "identical instances"],
)
def test_internal_zero_spread_cluster_ignores_rounding(
    point: list[float], weights: list[float]
):
    # Only the weights change, but the weighted mean picks up a rounding error.
    points = dict.fromkeys(range(len(weights)), point)

    kinds = _internal_kinds(points, points, dict(enumerate(weights)), epsilon=1.0)

    assert kinds == set()


@pytest.mark.parametrize(
    "target_points",
    [
        None,
        {0: [9.0, 0.0], 1: [9.0, np.nan]},
        {0: [9.0, 0.0], 1: [9.0, np.inf]},
    ],
    ids=["no instances", "nan", "inf"],
)
def test_internal_analysis_is_skipped(target_points: Points | None):
    weights = {0: 1.0, 1: 1.0}
    source_points = {0: [0.0, 0.0], 1: [1.0, 0.0]}
    source = MONICClustering(0, {0: {0, 1}}, weights, _instances(source_points))
    target_instances = None if target_points is None else _instances(target_points)
    target = MONICClustering(1, {5: {0, 1}}, weights, target_instances)

    report = _report(source, target, {0: Lifetime(3, 3, 3)})

    assert report.internal == (InternalTransition(0, 5, frozenset(), skipped=True),)
    # The cluster was not shown to be unchanged, so its strict lifetime restarts.
    assert report.lifetimes == {5: Lifetime(1, 4, 4)}


@pytest.mark.parametrize("has_instances", [False, True], ids=["no instances", "nan"])
@pytest.mark.parametrize(
    ("source_ids", "target_ids", "kind"),
    [({0, 1}, {0, 1, 2, 3}, EXPANDED), ({0, 1, 2, 3}, {0, 1}, SHRUNK)],
    ids=["expanded", "shrunk"],
)
def test_size_transition_needs_only_weights(
    has_instances: bool,
    source_ids: set[int],
    target_ids: set[int],
    kind: TransitionType,
):
    # Instance 0 is in both clusters, so with instances neither has a mean.
    points = {0: [np.nan], 1: [0.0], 2: [0.0], 3: [0.0]}
    instances = _instances(points) if has_instances else None
    # Instances 2 and 3 are not alive at the timepoint that lacks them.
    source, target = (
        MONICClustering(t, {0: ids}, dict.fromkeys(ids, 1.0), instances)
        for t, ids in enumerate([source_ids, target_ids])
    )

    report = _report(source, target, {0: Lifetime(3, 3, 3)})

    assert report.internal == (
        InternalTransition(0, 0, frozenset({kind}), skipped=True),
    )
    assert report.lifetimes == {0: Lifetime(1, 4, 4)}


def test_internal_analysis_ignores_instances_of_weight_zero():
    instances = _instances({0: [0.0], 1: [2.0], 2: [np.nan]})
    weights = {0: 1.0, 1: 1.0, 2: 0.0}
    source = MONICClustering(0, {0: {0, 1}}, weights, instances)
    target = MONICClustering(1, {0: {0, 1, 2}}, weights, instances)

    report = _report(source, target)

    assert report.internal == (InternalTransition(0, 0, frozenset()),)


@pytest.mark.parametrize("colour", [2.0, np.nan], ids=["other category", "missing"])
def test_internal_analysis_ignores_nominal_features(colour: float):
    # The target is not last, so a column of the points is not at the same position
    # in the schema.
    schema = Schema.from_custom(
        ["target", "colour", "x"],
        target="target",
        categories={"colour": ["red", "green", "blue"]},
    )
    weights = {0: 1.0, 1: 1.0}
    source_instances = _instances({0: [0.0, 0.0], 1: [0.0, 2.0]}, schema)
    source = MONICClustering(0, {0: {0, 1}}, weights, source_instances)
    recoloured = {0: [colour, 0.0], 1: [colour, 2.0]}
    moved = {0: [colour, 5.0], 1: [colour, 7.0]}

    for points, kinds in [(recoloured, set()), (moved, {SHIFTED})]:
        target = MONICClustering(1, {0: {0, 1}}, weights, _instances(points, schema))
        report = _report(source, target)
        assert report.internal == (InternalTransition(0, 0, frozenset(kinds)),)


def test_internal_analysis_without_numeric_features_sees_only_size():
    schema = Schema.from_custom(
        ["colour", "target"], target="target", categories={"colour": ["red", "green"]}
    )
    instances = _instances({0: [0.0], 1: [1.0]}, schema)
    source = MONICClustering(0, {0: {0}}, {0: 1.0}, instances)
    target = MONICClustering(1, {0: {0, 1}}, {0: 1.0, 1: 1.0}, instances)

    report = _report(source, target)

    assert report.internal == (InternalTransition(0, 0, frozenset({EXPANDED})),)


def test_monic_is_not_affected_by_later_changes_to_the_instances():
    # A clusterer may pass the mapping that it goes on to update.
    held = _instances({0: [0.0, 0.0], 1: [2.0, 0.0], 2: [0.0, 2.0], 3: [2.0, 2.0]})
    weights = dict.fromkeys(held, 1.0)
    monic = MONIC(_schema(2))
    monic.update(MONICClustering(0, {0: set(held)}, weights, held))

    held.update(_instances({i: list(held[i].x + 100.0) for i in held}))
    report = monic.update(MONICClustering(1, {0: set(held)}, weights, held))

    assert report.internal == (InternalTransition(0, 0, frozenset({SHIFTED})),)


# Lifetimes (Definition 5) and ratios (Definition 6).


def test_reports_over_five_timepoints():
    # Cluster ids are 10 * timepoint + position.
    #
    # t0 -> t1: 0 survives unchanged as 10; 1 survives as 11 and expands;
    #           2 and 3 are absorbed by 12, 2 being the larger.
    # t1 -> t2: 10, 11 and 12 survive unchanged as 20, 21 and 22; 23 emerges.
    # t2 -> t3: 20 survives as 30 and expands; 21 is split into 31 and 32;
    #           22 and 23 are absorbed by 33, 22 being the larger.
    # t3 -> t4: 30, 31 and 33 survive unchanged as 40, 41 and 43; 32 disappears.
    a, b, c, d = {1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11}, {12, 13}
    history = [
        {0: a, 1: b, 2: c, 3: d},
        {10: a, 11: b | {20, 21}, 12: c | d},
        {20: a, 21: b | {20, 21}, 22: c | d, 23: {30, 31, 32}},
        {30: a | {40, 41}, 31: {5, 6, 7}, 32: {8, 20, 21}, 33: c | d | {30, 31, 32}},
        {40: a | {40, 41}, 41: {5, 6, 7}, 43: c | d | {30, 31, 32}},
    ]
    monic = MONIC(_schema(), tau=0.6)

    reports = [
        monic.update(_clustering(t, clusters)) for t, clusters in enumerate(history)
    ]

    assert [report.source_timepoint for report in reports] == [None, 0, 1, 2, 3]
    assert [[t.kind for t in report.external] for report in reports] == [
        [EMERGED, EMERGED, EMERGED, EMERGED],
        [SURVIVED, SURVIVED, ABSORBED, ABSORBED],
        [SURVIVED, SURVIVED, SURVIVED, EMERGED],
        [SURVIVED, SPLIT, ABSORBED, ABSORBED],
        [SURVIVED, SURVIVED, DISAPPEARED, SURVIVED],
    ]
    # Only the survivors have internal transitions, not the absorbed 2 and 3.
    assert reports[1].internal == (
        InternalTransition(0, 10, frozenset()),
        InternalTransition(1, 11, frozenset({EXPANDED})),
    )
    # Lifetime(strict, internal, absorption)
    new = Lifetime(1, 1, 1)
    assert [report.lifetimes for report in reports] == [
        {0: new, 1: new, 2: new, 3: new},
        {10: Lifetime(2, 2, 2), 11: Lifetime(1, 2, 2), 12: Lifetime(1, 1, 2)},
        {
            20: Lifetime(3, 3, 3),
            21: Lifetime(2, 3, 3),
            22: Lifetime(2, 2, 3),
            23: new,
        },
        {30: Lifetime(1, 4, 4), 31: new, 32: new, 33: Lifetime(1, 1, 4)},
        {40: Lifetime(2, 5, 5), 41: Lifetime(2, 2, 2), 43: Lifetime(2, 2, 5)},
    ]
    assert monic.lifetimes == reports[-1].lifetimes
    # The first clustering has no predecessor. At t2 -> t3 one of four clusters
    # survives, one is split and two are absorbed.
    assert reports[0].ratios == PassforwardRatios(survival=0.0, absorption=0.0)
    assert reports[3].ratios == PassforwardRatios(survival=0.25, absorption=0.5)
    assert reports[3].ratios.passforward == 0.75


@pytest.mark.parametrize(
    ("clusters", "expected"),
    [
        # Cluster 0 is older, but cluster 1 contributes more instances.
        ({0: {1, 2}, 1: {3, 4, 5}}, Lifetime(1, 1, 3)),
        # Both contribute the same, so the older cluster 0 wins.
        ({1: {3, 4}, 0: {1, 2}}, Lifetime(1, 1, 8)),
    ],
    ids=["heavier", "older on a tie"],
)
def test_absorption_continues_one_lifetime(
    clusters: dict[int, set[int]], expected: Lifetime
):
    target = _clustering(1, {5: set().union(*clusters.values())})
    lifetimes = {0: Lifetime(4, 6, 7), 1: Lifetime(1, 2, 2)}

    report = _report(_clustering(0, clusters), target, lifetimes)

    assert report.lifetimes == {5: expected}
