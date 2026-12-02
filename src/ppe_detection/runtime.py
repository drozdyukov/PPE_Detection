"""Device selection and runtime information for local YOLO jobs."""

import hashlib
import platform
import sys
from pathlib import Path


def default_device() -> str:
    return "mps" if sys.platform == "darwin" else "cpu"


def checked_device(device: str) -> str:
    if device == "cpu":
        return device
    import torch

    if device == "mps":
        if torch.backends.mps.is_available():
            return device
        raise ValueError("MPS unavailable. Check your PyTorch installation or select cpu.")
    if device.startswith("cuda:") and device[5:].isascii() and device[5:].isdigit():
        index = int(device[5:])
        if index < torch.cuda.device_count():
            return str(index)
        raise ValueError(f"{device} unavailable. Check NVIDIA drivers and the PyTorch build.")
    raise ValueError("Device must be cpu, mps or cuda:N (for example cuda:0).")


def synchronize(device: str) -> None:
    import torch

    if device == "mps":
        torch.mps.synchronize()
    elif device.startswith("cuda:"):
        torch.cuda.synchronize(device)


def runtime_info(device: str) -> dict:
    import psutil
    import torch
    import ultralytics

    return {
        "device": device,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "physical_ram_bytes": psutil.virtual_memory().total,
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
    }


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
