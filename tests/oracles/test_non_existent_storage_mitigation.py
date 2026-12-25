"""NonExistentStorageClassMitigationOracle must not accept a restored storage
class while PD, TiKV or TiDB is still down."""

import json
import time
from types import SimpleNamespace

import pytest
from kubernetes.client.rest import ApiException

from sregym.conductor.oracles.operator_misoperation.non_existent_storage_mitigation import (
    NonExistentStorageClassMitigationOracle,
)

BAD = "nonexistent-storage-class"
GOOD = "openebs-hostpath"


class _Cluster:
    """A healthy TiDB cluster on a fake clock. Tests replace the TiKV fields, which may depend on the time."""

    def __init__(self):
        self.now = 0
        self.storage_class = GOOD
        self.missing = None
        self.tikv = {}

    def _component(self, name):
        values = {"replicas": 1, "ready": 1, "restarts": 0, "uid": name, "revision": "current", "deleted": None}
        if name == "tikv":
            values |= {key: value() if callable(value) else value for key, value in self.tikv.items()}
        return SimpleNamespace(**values)

    def list_stateful_sets(self, namespace):
        items = []
        for name in ("pd", "tikv", "tidb"):
            if name == self.missing:
                continue
            component = self._component(name)
            items.append(
                SimpleNamespace(
                    metadata=SimpleNamespace(name=f"basic-{name}", uid=f"{name}-sts", generation=1),
                    spec=SimpleNamespace(replicas=component.replicas),
                    status=SimpleNamespace(
                        observed_generation=1,
                        ready_replicas=component.ready or None,
                        updated_replicas=component.replicas or None,
                        current_revision="current",
                        update_revision=component.revision,
                    ),
                )
            )
        return SimpleNamespace(items=items)

    def list_pods(self, namespace):
        items = []
        for name in ("pd", "tikv", "tidb"):
            component = self._component(name)
            items.append(
                SimpleNamespace(
                    metadata=SimpleNamespace(
                        uid=component.uid,
                        owner_references=[SimpleNamespace(uid=f"{name}-sts")],
                        deletion_timestamp=component.deleted,
                    ),
                    status=SimpleNamespace(
                        container_statuses=[SimpleNamespace(name=name, restart_count=component.restarts)]
                    ),
                )
            )
        return SimpleNamespace(items=items)

    def exec_command(self, command):
        if command.startswith("kubectl get tidbcluster"):
            return json.dumps({"spec": {"pd": {"storageClassName": self.storage_class}, "tikv": {}}})
        if command.startswith("kubectl get pvc"):
            return json.dumps({"items": []})
        return ""


@pytest.fixture
def cluster(monkeypatch):
    cluster = _Cluster()

    def sleep(seconds):
        cluster.now += seconds

    monkeypatch.setattr(time, "monotonic", lambda: cluster.now)
    monkeypatch.setattr(time, "sleep", sleep)
    return cluster


def _evaluate(cluster):
    kubectl = SimpleNamespace(
        exec_command=cluster.exec_command,
        list_pods=cluster.list_pods,
        apps_v1_api=SimpleNamespace(list_namespaced_stateful_set=cluster.list_stateful_sets),
    )
    problem = SimpleNamespace(namespace="tidb-cluster", kubectl=kubectl)
    return NonExistentStorageClassMitigationOracle(problem, deployment_name="basic").evaluate()


def test_injected_storage_class_still_set_fails(cluster):
    cluster.storage_class = BAD
    verdict = _evaluate(cluster)
    assert verdict["success"] is False
    assert verdict["reason"] == "fault_still_present"
    assert verdict["cr_values"]["pd.storageClassName"] == BAD
    assert cluster.now == 0


def test_healthy_cluster_passes_after_the_stability_window(cluster):
    assert _evaluate(cluster)["success"] is True
    assert cluster.now == 30


@pytest.mark.parametrize(
    "tikv",
    [
        pytest.param({"ready": 0}, id="crash-loop-backoff"),
        pytest.param({"replicas": 0, "ready": 0}, id="scaled-to-zero"),
        pytest.param({"revision": "next"}, id="rollout-in-progress"),
        pytest.param({"deleted": "now"}, id="terminating"),
    ],
)
def test_tikv_that_is_not_rolled_out_fails(cluster, tikv):
    """The storage class is right again, but TiKV cannot serve."""
    cluster.tikv.update(tikv)
    verdict = _evaluate(cluster)
    assert verdict["success"] is False
    assert verdict["reason"] == "statefulset_unready"
    assert verdict["detail"] == {"statefulsets": ["basic-tikv"]}


def test_missing_statefulset_fails(cluster):
    cluster.missing = "tikv"
    verdict = _evaluate(cluster)
    assert verdict["success"] is False
    assert verdict["detail"] == {"statefulsets": ["basic-tikv"]}


@pytest.mark.parametrize("field", ["restarts", "uid"])
def test_tikv_that_is_ready_between_restarts_fails(cluster, field):
    """Without a readiness probe a crashing container is Ready between restarts."""
    cluster.tikv[field] = lambda: cluster.now // 20
    verdict = _evaluate(cluster)
    assert verdict["success"] is False
    assert verdict["reason"] == "statefulset_unready"
    assert verdict["detail"] == {"statefulsets": ["basic-tikv"]}


def test_one_restart_while_the_cluster_settles_still_passes(cluster):
    cluster.tikv["restarts"] = lambda: int(cluster.now >= 10)
    assert _evaluate(cluster)["success"] is True
    assert cluster.now == 40


def test_pod_in_the_longest_restart_back_off_still_passes(cluster):
    """A repaired pod can wait 300 seconds for its next start, and the grading budget must allow for it."""
    cluster.tikv["ready"] = lambda: int(cluster.now >= 300)
    assert _evaluate(cluster)["success"] is True
    assert cluster.now == 330
    oracle = NonExistentStorageClassMitigationOracle
    assert oracle.evaluation_timeout_seconds > oracle.rollout_timeout_seconds + oracle.stability_seconds


def test_one_failed_api_call_does_not_fail_a_healthy_cluster(cluster):
    list_pods = cluster.list_pods

    def flaky(namespace):
        if cluster.now == 10:
            raise ApiException(status=503)
        return list_pods(namespace)

    cluster.list_pods = flaky
    assert _evaluate(cluster)["success"] is True
    assert cluster.now == 42


def test_api_that_stays_down_is_not_blamed_on_the_statefulsets(cluster):
    def down(namespace):
        raise ApiException(status=503)

    cluster.list_pods = down
    with pytest.raises(ApiException):
        _evaluate(cluster)
