from collections import deque

from moa.cluster import SphereCluster
from moa.clusterers.denstream import WithDBSCAN as _MOA_denstream_with_dbscan
from moa.core import InstanceExample

from capymoa._utils import build_cli_str_from_mapping_and_locals
from capymoa.base import MOAClusterer
from capymoa.cluster.monic import MONICClustering, MonitorableClusterer
from capymoa.core import Instance
from capymoa.stream import Schema


class Denstream_with_dbscan(MOAClusterer, MonitorableClusterer):
    """
    Denstream clustering algorithm with DBSCAN Macro-clustering.
    """

    def __init__(
        self,
        schema: Schema,
        horizon: int = 1000,
        epsilon: float = 0.02,
        beta: float = 0.2,
        mu: int = 1,
        init_points: int = 1000,
        offline_option: float = 2,
        lambda_option: float = 0.25,
        speed: int = 100,
    ) -> None:
        """Clustream clusterer.

        :param schema: Describes the stream's structure and types.
        :param horizon: The size of the sliding window
        :param epsilon: The epsilon neighborhood
                :param beta: The beta parameter
                :param mu: The mu parameter
                :param init_points: The number of initial points
                :param offline_option: The offline multiplier for epsilon
                :param lambda_option: The lambda option
                :param speed: Number of incoming data points per time unit
        """

        mapping = {
            "horizon": "-h",
            "epsilon": "-e",
            "beta": "-b",
            "mu": "-m",
            "init_points": "-i",
            "offline_option": "-o",
            "lambda_option": "-l",
            "speed": "-s",
        }

        config_str = build_cli_str_from_mapping_and_locals(mapping, locals())
        self.moa_learner = _MOA_denstream_with_dbscan()
        super().__init__(schema=schema, CLI=config_str, moa_learner=self.moa_learner)
        self._instances_seen = 0
        self._window: deque[Instance] = deque(maxlen=int(horizon))

    def train(self, instance: Instance) -> None:
        super().train(instance)
        self._instances_seen += 1
        self._window.append(instance)

    def get_clustering(self) -> MONICClustering:
        """The macro-clusters now, with the instances of the sliding window.

        MOA does not record which instances a cluster absorbed, so MOA is asked which
        cluster each of the last ``horizon`` instances is in now, with
        ``getInclusionProbability``. It is in a macro-cluster if it is within the radius of
        one of its micro-clusters. An instance in several clusters is put in the first,
        and one in none is noise.

        The label is not used. An instance with a missing feature value is noise. The ids
        of the instances count from 1, in the order of training.

        With many features, most instances are outside the radius of every micro-cluster.
        Then MONIC has few instances to compare.

        All instances have weight 1, as the window has a hard edge. The fading of DenStream
        is not used. MOA ignores ``horizon``. Here it limits how many instances are kept.

        A cluster id is the position of the cluster in
        :py:meth:`get_clustering_result`. A cluster with no
        instance is left out. There are no clusters until ``init_points``
        instances have been seen.

        Take clusterings less than ``horizon`` instances apart. Otherwise two of
        them share no instance, and every cluster disappears.
        """
        if not self._window:
            return MONICClustering(
                self._instances_seen, clusters={}, weights={}, instances={}
            )
        first_id = self._instances_seen - len(self._window) + 1
        ids = range(first_id, self._instances_seen + 1)
        result = self.moa_learner.getClusteringResult()
        # A ``SphereCluster`` gives an inclusion probability of 0 or 1.
        macro_clusters: list[SphereCluster] = list(result.getClustering())
        clusters: dict[int, set[int]] = {}
        for instance_id, held in zip(ids, self._window):
            # MOA expects an instance without the target column, as in ``train``.
            data = held.java_instance.getData().copy()
            data.deleteAttributeAt(data.classIndex())
            for cluster_id, cluster in enumerate(macro_clusters):
                if cluster.getInclusionProbability(data) == 1.0:
                    clusters.setdefault(cluster_id, set()).add(instance_id)
                    break
        return MONICClustering(
            timepoint=self._instances_seen,
            clusters=clusters,
            weights=dict.fromkeys(ids, 1.0),
            instances=dict(zip(ids, self._window)),
        )

    def __getstate__(self) -> dict:
        # Java cannot save the InstanceExample in an Instance, only the data in it.
        state = self.__dict__.copy()
        state["_window"] = deque(
            ((type(held), held.java_instance.getData()) for held in self._window),
            maxlen=self._window.maxlen,
        )
        return state

    def __setstate__(self, state: dict) -> None:
        vars(self).update(state)
        self._window = deque(
            (
                instance_type.from_java_instance(self.schema, InstanceExample(data))
                for instance_type, data in state["_window"]
            ),
            maxlen=state["_window"].maxlen,
        )

    def implements_micro_clusters(self) -> bool:
        return True

    def implements_macro_clusters(self) -> bool:
        return True

    # def predict(self, X):
    #     clusters = self.get_micro_clustering_result()
    #     min_dist = np.inf
    #     closest_center = None
    #     for center in clusters.get_centers():
    #         if np.linalg.norm(center - X) < min_dist:
    #             min_dist = np.linalg.norm(center - X)
    #             closest_center = center
    #     print(closest_center)
    #     return closest_center

    def __str__(self):
        return "Denstream with DBSCAN"
