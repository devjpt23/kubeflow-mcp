from kubernetes.client.exceptions import ApiException
from typing import Annotated, Literal
from kubeflow.trainer import (
    TrainerClient,
    BuiltinTrainer,
    CustomTrainer,
    CustomTrainerContainer,
    TorchTuneConfig,
    LoraConfig,
    Initializer,
    HuggingFaceModelInitializer,
    HuggingFaceDatasetInitializer,
)

def fine_tune(
    model: Annotated[str, "HuggingFace model ID to fine-tune, e.g. 'meta-llama/Llama-3.2-1B'"],
    dataset: Annotated[str, "HuggingFace dataset ID to train on, e.g. 'tatsu-lab/alpaca'"],
    peft_method: Annotated[Literal["lora", "none"], "Parameter-efficient fine-tuning method. Use 'lora' for LoRA (recommended) or 'none' for full fine-tuning"] = "lora",
    epochs: Annotated[int, "Number of complete passes through the training dataset"] = 3,
    batch_size: Annotated[int, "Number of training samples processed per iteration"] = 4,
    num_nodes: Annotated[int, "Number of Kubernetes nodes to distribute training across"] = 1,
    resources_per_node: Annotated[dict | None, "Resource requests per node, e.g. {'gpu': 2, 'cpu': 8, 'memory': '32Gi'}"] = None,
    runtime: Annotated[str | None, "Kubernetes runtime class to use for the training job"] = None,
    confirmed: Annotated[bool, "Set to True to actually submit the job. When False, returns a preview of the config"] = False,
) -> dict:
    """Fine-tune a HuggingFace large language model without writing any training code.

    Automatically configures and submits a distributed fine-tuning job using TorchTune
    recipes. Supports LoRA and full fine-tuning of pretrained HuggingFace models.

    Returns:
        When confirmed=False: a preview dict with status='preview' and the resolved config.
        When confirmed=True: a result dict with 'success', 'job_id', and 'trainer_type',
        or an error dict with 'success'=False and 'error' details.
    """
    if not confirmed:
        return {
            "status": "preview",
            "message": "Set confirmed=True to submit training job",
            "config": {
                "model": model,
                "dataset": dataset,
                "peft_method": peft_method,
                "epochs": epochs,
                "batch_size": batch_size,
                "num_nodes": num_nodes,
            },
        }

    try:
        client = TrainerClient()
        trainer = BuiltinTrainer(
            config=TorchTuneConfig(
                epochs=epochs,
                batch_size=batch_size,
                num_nodes=num_nodes,
                resources_per_node=resources_per_node,
                peft_config=(
                    LoraConfig(lora_rank=16, lora_alpha=32)
                    if peft_method == "lora"
                    else None
                ),
            )
        )
        initializer = Initializer(
            model=HuggingFaceModelInitializer(storage_uri=f"hf://{model}"),
            dataset=HuggingFaceDatasetInitializer(storage_uri=f"hf://{dataset}"),
        )
        job_name = client.train(
            runtime=runtime, trainer=trainer, initializer=initializer
        )
        return {"success": True, "job_id": job_name, "trainer_type": "BuiltinTrainer"}
    except ApiException as e:
        return {
            "success": False,
            "error": f"Kubernetes API error: {e.reason}",
            "status_code": e.status,
        }
    except Exception as e:
        return {"success": False, "error": str(e)}



def run_custom_training(
    func_code: Annotated[str, "Python source code defining a 'train(**kwargs)' function for distributed training"],
    func_args: Annotated[dict | None, "Keyword arguments passed to the train() function at runtime"] = None,
    packages_to_install: Annotated[list[str] | None, "Python packages to install before training, e.g. ['transformers', 'datasets']"] = None,
    num_nodes: Annotated[int, "Number of Kubernetes nodes to distribute training across"] = 1,
    resources_per_node: Annotated[dict | None, "Resource requests per node, e.g. {'gpu': 2, 'cpu': 8, 'memory': '32Gi'}"] = None,
    runtime: Annotated[str | None, "Kubernetes runtime class to use for the training job"] = None,
    confirmed: Annotated[bool, "Set to True to actually submit the job. When False, returns a preview of the config"] = False,
) -> dict:
    """Run distributed training on Kubernetes using user-provided Python code.

    Validates, packages, and executes custom training code across Kubernetes nodes.
    The func_code must define a 'train(**kwargs)' function. Certain imports (os,
    subprocess, sys) and builtins (eval, exec) are blocked for safety.

    Returns:
        When confirmed=False: a preview dict with status='preview' and the resolved config.
        When confirmed=True: a result dict with 'success', 'job_id', and 'trainer_type',
        or an error dict with 'success'=False and 'error' details.
    """
    if not confirmed:
        return {
            "status": "preview",
            "message": "Set confirmed=True to submit training job",
            "config": {
                "func_args": func_args,
                "num_nodes": num_nodes,
                "packages_to_install": packages_to_install,
            },
        }

    # Step 1: AST validation (fail fast, defense-in-depth)
    import ast

    try:
        tree = ast.parse(func_code)
        func_names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                func_names.add(node.name)
            # Security checks (defense-in-depth, not a sandbox)
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in {
                        "os",
                        "subprocess",
                        "sys",
                        "shutil",
                        "socket",
                        "importlib",
                    }:
                        return {
                            "success": False,
                            "error": f"Import '{alias.name}' not allowed. Use run_container_training() for system access.",
                        }
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in {"eval", "exec", "compile", "__import__", "open"}:
                    return {
                        "success": False,
                        "error": f"'{node.func.id}()' not allowed. Use run_container_training() instead.",
                    }
        if "train" not in func_names:
            return {
                "success": False,
                "error": "Script must define a 'train(**kwargs)' function",
            }
    except SyntaxError as e:
        return {"success": False, "error": f"Invalid Python syntax: {e}"}

    # Step 2: Convert to Callable (file required for SDK's inspect.getsource())
    import tempfile, importlib.util, hashlib, os

    script_hash = hashlib.md5(func_code.encode()).hexdigest()[:8]
    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", prefix=f"mcp_train_{script_hash}_", delete=False
        ) as f:
            f.write(func_code)
            temp_path = f.name

        spec = importlib.util.spec_from_file_location("training_module", temp_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        train_func = module.train

        client = TrainerClient()
        trainer = CustomTrainer(
            func=train_func,
            func_args=func_args,
            packages_to_install=packages_to_install,
            num_nodes=num_nodes,
            resources_per_node=resources_per_node,
        )
        job_name = client.train(runtime=runtime, trainer=trainer)
        return {"success": True, "job_id": job_name, "trainer_type": "CustomTrainer"}
    except ApiException as e:
        return {
            "success": False,
            "error": f"Kubernetes API error: {e.reason}",
            "status_code": e.status,
        }
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


def run_container_training(
    image: Annotated[str, "Docker container image URI for training, e.g. 'docker.io/my-org/my-training:latest'"],
    num_nodes: Annotated[int, "Number of Kubernetes nodes to distribute training across"] = 1,
    resources_per_node: Annotated[dict | None, "Resource requests per node, e.g. {'gpu': 2, 'cpu': 8, 'memory': '32Gi'}"] = None,
    env: Annotated[dict | None, "Environment variables to set in the training container, e.g. {'EPOCHS': '5'}"] = None,
    runtime: Annotated[str | None, "Kubernetes runtime class to use for the training job"] = None,
    confirmed: Annotated[bool, "Set to True to actually submit the job. When False, returns a preview of the config"] = False,
) -> dict:
    """Run distributed training on Kubernetes using a pre-built Docker container image.

    Deploys a user-provided container image as a training job with full control over
    the execution environment. No code restrictions — ideal for workloads requiring
    system-level access or custom dependencies.

    Returns:
        When confirmed=False: a preview dict with status='preview' and the resolved config.
        When confirmed=True: a result dict with 'success', 'job_id', and 'trainer_type',
        or an error dict with 'success'=False and 'error' details.
    """
    if not confirmed:
        return {
            "status": "preview",
            "message": "Set confirmed=True to submit training job",
            "config": {"image": image, "num_nodes": num_nodes, "env": env},
        }

    try:
        client = TrainerClient()
        trainer = CustomTrainerContainer(
            image=image,
            num_nodes=num_nodes,
            resources_per_node=resources_per_node,
            env=env,
        )
        job_name = client.train(runtime=runtime, trainer=trainer)
        return {
            "success": True,
            "job_id": job_name,
            "trainer_type": "CustomTrainerContainer",
        }
    except ApiException as e:
        return {
            "success": False,
            "error": f"Kubernetes API error: {e.reason}",
            "status_code": e.status,
        }
    except Exception as e:
        return {"success": False, "error": str(e)}

