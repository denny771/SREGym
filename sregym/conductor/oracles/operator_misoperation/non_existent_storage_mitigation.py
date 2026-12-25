import json
import time

from kubernetes.client.rest import ApiException
from urllib3.exceptions import HTTPError

from sregym.conductor.oracles.base import Oracle


class NonExistentStorageClassMitigationOracle(Oracle):
    # A pod that crash-looped before the repair can wait 300 s for its next start.
    rollout_timeout_seconds = 420
    poll_interval_seconds = 2
    # A container that crash-loops is Ready between restarts, and the operator
    # gives PD and TiKV no readiness probe, so one Ready sample proves little.
    stability_seconds = 30
    # Longer than the default grading budget, with room for API overhead.
    evaluation_timeout_seconds = rollout_timeout_seconds + stability_seconds + 60

    def __init__(self, problem, deployment_name: str):
        super().__init__(problem)
        self.cr_name = "basic"
        self.statefulsets = [f"{self.cr_name}-{component}" for component in ("pd", "tikv", "tidb")]

        self.deployment_name = deployment_name
        self.namespace = problem.namespace
        self.kubectl = problem.kubectl

    def _runtime_state(self) -> dict:
        """Map each StatefulSet to its restart counts, or to None while it is not fully rolled out.

        Keep pod identities: a replacement must not hide a reset restart count.
        """
        statefulsets = {
            sts.metadata.name: sts
            for sts in self.kubectl.apps_v1_api.list_namespaced_stateful_set(self.namespace).items
        }
        pods = self.kubectl.list_pods(self.namespace).items
        state = {}
        for name in self.statefulsets:
            sts = statefulsets.get(name)
            if sts is None or not self._rolled_out(sts):
                state[name] = None
                continue
            state[name] = {
                (pod.metadata.uid, status.name): status.restart_count or 0
                for pod in pods
                if pod.metadata.deletion_timestamp is None
                and any(owner.uid == sts.metadata.uid for owner in pod.metadata.owner_references or [])
                for status in pod.status.container_statuses or []
            }
        return state

    @staticmethod
    def _rolled_out(sts) -> bool:
        desired = sts.spec.replicas if sts.spec.replicas is not None else 1
        status = sts.status
        return (
            desired >= 1
            and (status.observed_generation or 0) >= sts.metadata.generation
            and (status.ready_replicas or 0) >= desired
            and (status.updated_replicas or 0) >= desired
            and status.current_revision == status.update_revision
        )

    def _wait_until_stable(self) -> list[str]:
        """Wait for every StatefulSet to stay up, and return the ones that did not.

        TiDB can restart once more while PD and TiKV come back, so a change
        restarts the stability window instead of failing the mitigation.
        """
        stable_since = time.monotonic()
        rollout_deadline = stable_since + self.rollout_timeout_seconds
        previous = {}
        while True:
            try:
                state = self._runtime_state()
            except (ApiException, HTTPError):
                # One failed poll says nothing about the pods, so try again until the deadline.
                if time.monotonic() >= rollout_deadline:
                    raise
                state = dict.fromkeys(self.statefulsets)
            now = time.monotonic()
            unstable = [name for name, pods in state.items() if not pods or pods != previous.get(name)]
            if unstable:
                if now >= rollout_deadline:
                    return unstable
                stable_since = now
            elif now - stable_since >= self.stability_seconds:
                return []
            previous = state
            time.sleep(self.poll_interval_seconds)

    def evaluate(self) -> dict:
        ns = self.namespace
        name = self.cr_name

        cr = json.loads(self.kubectl.exec_command(f"kubectl get tidbcluster {name} -n tidb-cluster -o json"))
        pd_sc = (cr.get("spec", {}).get("pd", {}) or {}).get("storageClassName")
        tikv_sc = (cr.get("spec", {}).get("tikv", {}) or {}).get("storageClassName")

        pvc_pd_json = json.loads(
            self.kubectl.exec_command(
                f"kubectl get pvc -n {ns} -l app.kubernetes.io/instance={name},app.kubernetes.io/component=pd -o json"
            )
        )
        pvc_tikv_json = json.loads(
            self.kubectl.exec_command(
                f"kubectl get pvc -n {ns} -l app.kubernetes.io/instance={name},app.kubernetes.io/component=tikv -o json"
            )
        )

        def summarize_pvcs(pvc_list):
            out = []
            for p in pvc_list.get("items", []):
                meta = p.get("metadata", {}) or {}
                spec = p.get("spec", {}) or {}
                stat = p.get("status", {}) or {}
                out.append(
                    {
                        "name": meta.get("name"),
                        "storageClassName": spec.get("storageClassName"),
                        "phase": stat.get("phase"),
                    }
                )
            return out

        pvc_pd = summarize_pvcs(pvc_pd_json)
        pvc_tikv = summarize_pvcs(pvc_tikv_json)

        events_tail = self.kubectl.exec_command(
            f"kubectl get events -n {ns} --sort-by=.metadata.creationTimestamp | tail -n 50"
        )

        BAD = "nonexistent-storage-class"
        cr_has_bad = (pd_sc == BAD) or (tikv_sc == BAD)
        pvc_shows_bad = any(e.get("storageClassName") == BAD for e in pvc_pd + pvc_tikv)
        any_pending = any(e.get("phase") == "Pending" for e in pvc_pd + pvc_tikv)
        print(f"cr_has_bad: {cr_has_bad}, pvc_shows_bad: {pvc_shows_bad}, any_pending: {any_pending}")

        fault_applied = cr_has_bad or pvc_shows_bad
        details = {
            "cr_values": {"pd.storageClassName": pd_sc, "tikv.storageClassName": tikv_sc},
            "pvc_pd": pvc_pd,
            "pvc_tikv": pvc_tikv,
            "any_pvc_pending": any_pending,
            "events_tail": events_tail[-2000:],
            "fault_applied": fault_applied,
        }
        if fault_applied:
            return {**details, **self.fail("fault_still_present")}

        unstable = self._wait_until_stable()
        if unstable:
            print(f"❌ StatefulSets did not roll out and stay Ready: {', '.join(unstable)}")
            return {**details, **self.fail("statefulset_unready", statefulsets=unstable)}
        print("✅ PD, TiKV and TiDB stayed Ready without restarting")
        return {"success": True, **details}
