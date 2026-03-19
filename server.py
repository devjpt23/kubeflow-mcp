import logging
from fastmcp import FastMCP
from fastmcp.utilities.logging import get_logger
from core.resources import get_cluster_resources
from clients.trainer.training import fine_tune, run_custom_training, run_container_training


mcp = FastMCP(
    "kubeflow-mcp",
    instructions="""Kubeflow MCP Server - AI Model Training on Kubernetes
    
    WORKFLOW: Fine-Tuning LLMs
    1. get_cluster_resources() - Check GPU availability
    2. fine_tune(model, dataset, ..., confirmed=True) - Submit job
    
    WORKFLOW: Custom Training Code
    1. get_cluster_resources() - Check GPU availability
    2. run_custom_training(func_code, ..., confirmed=True) - Submit job
    
    TOOL SELECTION:
    - Fine-tune HuggingFace models: fine_tune()
    - Run custom training function: run_custom_training()
    - Run pre-built container: run_container_training()""",
)


to_client_logger = get_logger(name="kubeflow-mcp.server.context.to_client")
to_client_logger.setLevel(level=logging.DEBUG)

mcp.add_tool(get_cluster_resources)
mcp.add_tool(fine_tune)
mcp.add_tool(run_custom_training)
mcp.add_tool(run_container_training)


if __name__ == "__main__":
    mcp.run()
