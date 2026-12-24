# ---
# jupyter:
#   jupytext:
#     default_lexer: ipython3
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: .venv
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Monitoring cluster transitions with MONIC
#
# A clusterer tells you what the clusters are now. MONIC tells you what happened to
# them since last time. A cluster can:
#
# - **survive**: it is still there,
# - be **absorbed**: it is now part of a larger cluster,
# - **split** into several clusters,
# - **disappear**, or
# - **emerge**: it is new.
#
# References:
#
# * Spiliopoulou, M., Ntoutsi, I., Theodoridis, Y., & Schult, R. (2006).
#   MONIC: modeling and monitoring cluster transitions. KDD '06.
# * Hartigan, J. A. (1975). Clustering Algorithms. John Wiley & Sons.
#
# <span style="color:red">This is an experimental API might change significantly in the near future.</span>
#
# ---
#
# *More information about CapyMOA can be found at* https://www.capymoa.org.
#
# **last update on 29/12/2026**

# %% [markdown]
# ## A stream with known changes
#
# We make a stream of two-dimensional clusters that changes every 2000 instances, so
# we know what MONIC should find.
#
# | Instance | Change |
# |---|---|
# | 2000 | A cluster emerges at the bottom |
# | 4000 | The two clusters on the right merge |
# | 6000 | The cluster at the top disappears |
# | 8000 | The cluster on the left splits in three |

# %%
import numpy as np

from capymoa.stream import NumpyStream


def centres_at(i: int) -> list[tuple[float, float]]:
    """The centres of the clusters that instance ``i`` can come from."""
    centres = [(0, 0)]
    centres += [(12, 4), (12, -4)] if i < 4000 else [(12, 0)]
    centres += [(-12, 0)] if i < 8000 else [(-12, 4), (-15.5, -2), (-8.5, -2)]
    if i >= 2000:
        centres += [(0, -12)]
    if i < 6000:
        centres += [(0, 12)]
    return centres


def make_stream(n_instances: int = 10_000) -> NumpyStream:
    rng = np.random.default_rng(1)
    X = np.array(
        [rng.normal(rng.choice(centres_at(i)), 0.5) for i in range(n_instances)]
    )
    y = np.zeros(n_instances, dtype=int)  # The stream needs a target. It is not used.
    return NumpyStream(X, y, target_type="categorical")


schema = make_stream().get_schema()

# %% [markdown]
# ## A clusterer that MONIC can monitor
#
# MONIC compares the instances of two clusterings, so a clusterer must say which
# instances are in which cluster. It does so with one method, `get_clustering()`. Some
# clusterers of CapyMOA already have it. Here we write a small one to show how.
#
# It is called `WindowedLeader` because it runs the leader algorithm (Hartigan, 1975)
# on a sliding window: an instance that is far from every centre starts (leads) a new
# cluster.

# %%
from collections import deque

from capymoa.cluster.monic import MONICClustering, MonitorableClusterer


class WindowedLeader(MonitorableClusterer):
    def __init__(self, window: int = 2000, recent: int = 1000, radius: float = 5.5):
        self.window = deque(maxlen=window)  # Pairs of an instance id and an instance.
        self.recent = recent
        self.radius = radius
        self.instances_seen = 0

    def train(self, instance):
        self.window.append((self.instances_seen, instance))
        self.instances_seen += 1

    def get_clustering(self) -> MONICClustering:
        # Find the centres in the most recent instances.
        centres = []
        for _, instance in list(self.window)[-self.recent :]:
            if all(np.linalg.norm(instance.x - c) > self.radius for c in centres):
                centres.append(instance.x)

        # Put each instance in the window in the cluster of its nearest centre.
        clusters = {}
        for instance_id, instance in self.window:
            distances = np.linalg.norm(instance.x - np.array(centres), axis=1)
            if distances.min() <= self.radius:
                clusters.setdefault(int(distances.argmin()), set()).add(instance_id)

        return MONICClustering(
            timepoint=self.instances_seen,
            clusters=clusters,  # Cluster id -> ids of its instances
            weights={i: 1.0 for i, _ in self.window},  # Instance id -> weight
            instances=dict(self.window),  # Instance id -> instance
        )


# %% [markdown]
# The window must be longer than the time between two clusterings. Otherwise they share
# no instances, and MONIC cannot compare them.
#
# ## Running MONIC
#
# Every 1000 instances is a *timepoint*. At each one, we give MONIC the current
# clustering, and it returns a report of what changed since the last one.

# %%
from capymoa.cluster import MONIC


def monitor(clusterer):
    """Train a clusterer on the stream and monitor it at every timepoint."""
    monic = MONIC(schema)
    clusterings, reports = [], []
    for n_seen, instance in enumerate(make_stream(), start=1):
        clusterer.train(instance)
        if n_seen % 1000 == 0:
            clusterings.append(clusterer.get_clustering())
            reports.append(monic.update(clusterings[-1]))
    return clusterings, reports


clusterings, reports = monitor(WindowedLeader())

# %% [markdown]
# This is the report at timepoint 8, just after the cluster on the left split. The
# numbers are cluster ids.

# %%
for transition in reports[8].external:
    print(transition.kind.name, transition.source, "->", transition.targets)

# %% [markdown]
# `reports[8].internal` tells how each surviving cluster changed: in size, in
# compactness or in location.
#
# ### The history of the clusters
#
# Each line is a cluster, and time runs from left to right. Labels give the location of
# a cluster.

# %% tags=["hide-input"] jupyter={"source_hidden": true}
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

STYLE = {
    "SURVIVED": ("#b5b5b5", "o"),
    "EMERGED": ("#2a78d6", "o"),
    "SPLIT": ("#4a3aa7", "D"),
    "ABSORBED": ("#1baf7a", "s"),
    "DISAPPEARED": ("#eb6834", "X"),
    "NOISE": ("#666666", "x"),
}


def add_legend(fig, names):
    handles = [
        Line2D([], [], color=color, marker=marker, ms=8, lw=0, label=name.lower())
        for name, (color, marker) in STYLE.items()
        if name in names
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=6, frameon=False)


def plot_history(clusterings, reports, title):
    """Draw each cluster as a lane, and each transition as a line between lanes."""
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    last = len(reports) - 1
    lanes = {}  # The lane of each cluster of the last timepoint.
    for t, (clustering, report) in enumerate(zip(clusterings, reports)):
        new_lanes = {}
        for e in report.external:
            for target in e.targets:
                if target not in new_lanes:
                    # Continue the lane of the old cluster, or take a free one.
                    lane = lanes.get(e.source)
                    if lane is None or lane in new_lanes.values():
                        used = {*lanes.values(), *new_lanes.values()}
                        lane = min(set(range(len(used) + 1)) - used)
                    new_lanes[target] = lane
        labelled = set(new_lanes) if t == last else set()
        for e in report.external:
            color, marker = STYLE[e.kind.name]
            changed = e.kind.name != "SURVIVED"
            start = lanes.get(e.source)
            for end in [new_lanes[target] for target in e.targets] or [start]:
                if start is not None:
                    ax.plot([t - 1, t], [start, end], color=color, lw=2, zorder=1)
                ax.scatter(
                    t,
                    end,
                    s=90 if changed else 40,
                    color=color,
                    marker=marker,
                    edgecolors="white",
                    linewidths=1.5,
                    zorder=3 if changed else 2,
                )
            if changed:
                labelled.update(e.targets)
        for target in labelled:
            members = clustering.clusters[target]
            x, y = np.mean([clustering.instances[i].x for i in members], axis=0)
            ax.annotate(
                f"({round(x)}, {round(y)})",
                (t, new_lanes[target]),
                (8, 0) if t == last else (0, 8),
                textcoords="offset points",
                fontsize=8,
                zorder=2,
                ha="left" if t == last else "center",
                va="center" if t == last else "bottom",
                bbox={"fc": "white", "ec": "none", "pad": 0.5},
            )
        lanes = new_lanes
    ax.set(title=title, xlabel="timepoint", xticks=range(len(reports)), yticks=[])
    ax.margins(y=0.12)
    ax.invert_yaxis()
    ax.spines[["left", "right", "top"]].set_visible(False)
    add_legend(fig, {e.kind.name for report in reports for e in report.external})
    plt.show()


plot_history(clusterings, reports, "WindowedLeader")

# %% [markdown]
# MONIC finds all four changes, at timepoints 2, 4, 6 and 8.
#
# ### The instances behind a transition
#
# These are the instances in the window before and after each change. Each cluster has
# the colour of its transition.


# %% tags=["hide-input"] jupyter={"source_hidden": true}
def plot_before_after(clusterings, reports, timepoints):
    """Draw the instances before and after a transition, coloured by the transition."""
    fig, axes = plt.subplots(
        2,
        len(timepoints),
        figsize=(10, 5.5),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    names = set()
    for column, t in zip(axes.T, timepoints):
        before = {e.source: e.kind.name for e in reports[t].external}
        after = {i: e.kind.name for e in reports[t].external for i in e.targets}
        for ax, when, kinds in zip(column, (t - 1, t), (before, after)):
            clustering = clusterings[when]
            clustered = set().union(*clustering.clusters.values())
            groups = [(kinds[c], ids) for c, ids in clustering.clusters.items()]
            groups.append(("NOISE", clustering.weights.keys() - clustered))
            for name, ids in groups:
                if ids:
                    names.add(name)
                    points = np.array([clustering.instances[i].x for i in ids])
                    ax.scatter(*points.T, s=5, color=STYLE[name][0], lw=0)
            ax.set(title=f"timepoint {when}", aspect="equal")
            ax.spines[["right", "top"]].set_visible(False)
    axes[0, 0].set_ylabel("before")
    axes[1, 0].set_ylabel("after")
    add_legend(fig, names)
    plt.show()


plot_before_after(clusterings, reports, timepoints=[2, 4, 6, 8])

# %% [markdown]
# The window still holds instances from before the change. MONIC looks at where they are
# now. At timepoint 8, for example, the old instances on the left are shared among three
# new clusters, so it reports a split.
#
# Two thresholds of `MONIC` control this:
#
# - `tau` (default 0.5): the share of a cluster that must end up in one new cluster for
#   the two to match.
# - `tau_split` (default 0.1): the share that a new cluster must get to count as a piece
#   of a split.
#
# ## Monitoring the clusterers of CapyMOA
#
# A clusterer that already has `get_clustering()` needs no extra code. We start with
# DenStream, which finds the number of clusters itself. Its window is set by `horizon`.

# %%
from capymoa.cluster import Denstream_with_dbscan

denstream = monitor(Denstream_with_dbscan(schema, horizon=2000, epsilon=1.0))
plot_history(*denstream, "DenStream")

# %% [markdown]
# DenStream sees the same changes in another way, because it forgets old clusters slowly.
# When the cluster on the left splits, the old cluster is still there at timepoint 8, so
# MONIC reports three new clusters. The old one disappears at timepoint 9.
#
# Clustream with k-means works the same way, but its window is set by `time_window`. Here
# we count the transitions of all three clusterers.

# %%
from collections import Counter

import pandas as pd

from capymoa.cluster import Clustream_with_kmeans

runs = {
    "WindowedLeader": (clusterings, reports),
    "DenStream": denstream,
    "Clustream with k-means": monitor(
        Clustream_with_kmeans(schema, time_window=2000, k_option=5)
    ),
}
counts = {
    # Skip the first report, in which every cluster is new.
    name: Counter(e.kind.name.lower() for report in run[1:] for e in report.external)
    for name, (_, run) in runs.items()
}
pd.DataFrame(counts).T.fillna(0).astype(int)

# %% [markdown]
# MONIC describes the clusters it is given, so the results depend on the clusterer.
# K-means always finds `k_option` clusters. When the stream has more or fewer, it merges
# or cuts real clusters, and MONIC reports that too.
#
# A clusterer that gives only micro-clusters is not a good fit for MONIC. They are small
# parts of the real clusters and change even when the stream does not.
#
# To find changes in the data, use a clusterer that finds the number of clusters itself,
# such as DenStream.
