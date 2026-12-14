"""Host identification, automatic port selection and managed GPU preflight."""

from importlib import metadata
import os
import re
import socket


def host():
    return socket.gethostname().split(".", 1)[0].lower()


def detect_system():
    name = host()
    if name.startswith("sdumont2nd") or re.fullmatch(r"sdumont[4-7]", name):
        return "sdumont2nd"
    if name.startswith("sdumont"):
        return "sdumont-v100"
    return name


def login_node():
    return re.fullmatch(r"sdumont(?:1[5-8]|[4-7])", host()) is not None


def available_port(address):
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.bind((address, 0))
        return sock.getsockname()[1]


def gpu_preflight(config, requests):
    if config.engine != "vllm" or config.endpoint:
        return None
    if login_node():
        raise RuntimeError("BLOCKED: SDumont login nodes cannot run inference. Use an authorized GPU compute session.")
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch unavailable in this interpreter. Run bash install.sh.") from exc
    count = torch.cuda.device_count()
    if count != config.gpus:
        raise RuntimeError(
            f"Expected {config.gpus} CUDA-visible GPU(s), found {count}. Set CUDA_VISIBLE_DEVICES "
            "to the authorized devices or request a matching allocation."
        )
    devices = []
    try:
        installed = metadata.version("vllm")
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError("vLLM is unavailable in this interpreter. Run bash install.sh.") from exc
    for index in range(count):
        capability = torch.cuda.get_device_capability(index)
        if capability < (7, 0):
            raise RuntimeError("CUDA compute capability 7.0 or newer is required.")
        if capability < (8, 0) and config.precision == "bf16":
            raise RuntimeError("BF16 requires Ampere or newer. Select FP16 for Volta.")
        if capability == (7, 0) and (
            not re.fullmatch(r"0\.8\.5(?:[+.].*)?", installed)
            or config.precision != "fp16" or not config.enforce_eager or os.environ.get("VLLM_USE_V1") != "0"
        ):
            raise RuntimeError("Volta requires vLLM 0.8.5, FP16, eager execution and VLLM_USE_V1=0.")
        properties = torch.cuda.get_device_properties(index)
        devices.append({"name": properties.name, "memory_bytes": properties.total_memory,
                        "compute_capability": list(capability)})
    if config.max_model_len is not None and any(
        isinstance(request.prompt, tuple) and len(request.prompt) + request.max_tokens > config.max_model_len
        for request in requests
    ):
        raise ValueError("A request's input tokens plus maximum output exceed --max-model-len.")
    return devices
