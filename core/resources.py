from typing import Annotated
from kubernetes import client, config


# WIP: adding more methods

def get_cluster_resources(
    namespace: Annotated[str, "Kubernetes namespace to inspect, e.g. 'default' or 'ml-team-dev'"],
) -> dict:
    """Inspect cluster resources including pods in a namespace and all available nodes.

    Use this to check GPU availability and cluster capacity before submitting training jobs.

    Returns:
        A dict with 'success'=True and 'data' containing pod and node info,
        or 'success'=False with 'error' details.
    """
    try:
        result = {"pods": get_pods(namespace=namespace), "nodes": get_nodes()}
        return {"success": True, "data": result}
    except Exception as e:
        return {"success": False, "error": str(e)}


def get_pods(namespace: str) -> dict:
    """List all the pods in the namespace"""
    try:
        config.load_kube_config()

        v1 = client.CoreV1Api()

        ret = v1.list_namespaced_pod(namespace=namespace)

        results = {"name": namespace, "total_pods": len(ret.items), "pods": []}

        for i in ret.items:
            pod_info = {
                "name": i.metadata.name,
                "ip": i.status.pod_ip,
                "status": i.status.phase,
            }
            results["pods"].append(pod_info)

        return {"success": True, "data": results}
    except Exception as e:
        return {"success": False, "error": str(e)}


def get_nodes() -> dict:
    """List all the nodes in the cluster"""
    try:
        config.load_kube_config()

        api_instance = client.CoreV1Api()

        node_list = api_instance.list_node()

        result = {"nodes": [], "total_nodes": len(node_list.items)}

        for node in node_list.items:
            node_info = {
                "name": node.metadata.name,
                "label": node.metadata.labels,
                "allocatable": node.status.allocatable,
                "capacity": node.status.capacity,
            }
            result["nodes"].append(node_info)

        return {"success": True, "data": result}

    except Exception as e:
        return {"success": False, "error": str(e)}
