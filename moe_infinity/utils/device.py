from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Optional

import torch


def is_cuda_available() -> bool:
    return torch.cuda.is_available()


def get_num_devices() -> int:
    if not is_cuda_available():
        return 0
    return torch.cuda.device_count()


def get_default_device() -> str:
    if is_cuda_available() and get_num_devices() > 0:
        return "cuda:0"
    return "cpu"


def get_device(device_id: Optional[int] = None) -> str:
    if device_id is None:
        return get_default_device()
    if is_cuda_available() and 0 <= device_id < get_num_devices():
        return f"cuda:{device_id}"
    return "cpu"


def resolve_model_input_device(model: object) -> torch.device:
    """Resolve the prompt device, including models with offloaded weights."""
    if not torch.cuda.is_available():
        return torch.device("cpu")

    get_embeddings = getattr(model, "get_input_embeddings", None)
    if callable(get_embeddings):
        try:
            embeddings = get_embeddings()
        except (AttributeError, NotImplementedError):
            embeddings = None
        device = getattr(getattr(embeddings, "weight", None), "device", None)
        if isinstance(device, torch.device) and device.type == "cuda":
            return device

    device = getattr(model, "device", None)
    if isinstance(device, torch.device) and device.type == "cuda":
        return device

    parameters = getattr(model, "parameters", None)
    if callable(parameters):
        tensors = parameters()
        if isinstance(tensors, Iterable):
            first_param = next(iter(tensors), None)
            if isinstance(first_param, torch.Tensor) and first_param.is_cuda:
                return first_param.device

    return torch.device(get_default_device())


def get_pinned_memory_device() -> str:
    return "cpu"


def to_device(tensor: torch.Tensor, device: str) -> torch.Tensor:
    return tensor.to(device)


@dataclass
class DeviceConfig:
    default_device: str
    offload_device: str = "cpu"
    num_devices: int = 0
