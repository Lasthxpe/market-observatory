"""Local environment provenance, conservative resource guards and sampled peaks."""

from contextlib import suppress
import hashlib
import importlib.metadata
import os
from pathlib import Path
import platform
import shutil
import sqlite3
import subprocess
import threading
import time

import psutil

from .storage import GB, LimitReached


def source_digest():
    sha = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        sha.update(path.name.encode())
        sha.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return sha.hexdigest()


def environment(root):
    versions = {name: importlib.metadata.version(name)
                for name in ("torch", "numpy", "psutil", "msgpack", "zstandard", "filelock")}
    info = dict(python=platform.python_version(), system=platform.platform(),
                cpu=platform.processor(), physical_cores=psutil.cpu_count(False),
                threads=psutil.cpu_count(), ram_bytes=psutil.virtual_memory().total,
                available_bytes=psutil.virtual_memory().available,
                disk_free_bytes=shutil.disk_usage(root).free, packages=versions,
                sqlite=sqlite3.sqlite_version, code_sha256=source_digest(),
                cublas_workspace=os.getenv("CUBLAS_WORKSPACE_CONFIG"))
    with suppress(OSError, subprocess.SubprocessError):
        info["gpu"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.total,memory.free",
             "--format=csv"], timeout=5, text=True).strip()
    return info


def prepare(config):
    import torch
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    if config["device"] == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("This environment cannot initialize CUDA. Choose --device cpu for a new run.")
        free, total = torch.cuda.mem_get_info()
        usable = min(config["vram_gb"] * GB, torch.cuda.memory_reserved() + free - GB)
        if usable <= 0:
            raise LimitReached("Less than 1 GB graphics headroom. Close GPU applications.")
        torch.cuda.set_per_process_memory_fraction(min(1.0, usable / total))
    return torch


def tree_rss(process):
    total = process.memory_info().rss
    for child in process.children(recursive=True):
        with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            total += child.memory_info().rss
    return total


class Resources:
    """Simulator RSS guard and free-system reserve. Sampled, not an OS quota."""
    def __init__(self, config):
        self.process = psutil.Process()
        self.limit = min(int(config["ram_gb"] * GB),
                         tree_rss(self.process) + psutil.virtual_memory().available - 3 * GB)
        # Reject infeasible architectures before allocating even the first
        # network. The recurrent matrices alone need 3 * hidden^2 floats.
        h = config["hidden"]
        minimum = 10 * 4 * 3 * h * (h + config["order_cap"])
        if minimum + tree_rss(self.process) >= self.limit:
            raise LimitReached("Model weights alone would exhaust the host memory budget")
        if config["device"] == "cuda" and minimum > config["vram_gb"] * GB:
            raise LimitReached("Model weights alone would exhaust the GPU allocator budget")
        self.check()

    def check(self):
        if tree_rss(self.process) >= self.limit or psutil.virtual_memory().available < 3 * GB:
            raise LimitReached("Host RAM ceiling or 3 GB free-system reserve reached")


class Monitor:
    """Sample NVML device-wide load and process tree RSS during the timed region."""
    def __init__(self, device):
        self.device = device
        self.process = psutil.Process()
        self.stop = threading.Event()
        self.rss = 0
        self.available = psutil.virtual_memory().available
        self.gpu = []
        self.used = []
        self.nvml = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self.nvml = pynvml
        except (ImportError, OSError, RuntimeError):
            pass
        except Exception as error:
            if error.__class__.__module__ != "pynvml":
                raise

    def sample(self):
        self.rss = max(self.rss, tree_rss(self.process))
        self.available = min(self.available, psutil.virtual_memory().available)
        if self.nvml:
            with suppress(self.nvml.NVMLError):
                self.gpu.append(self.nvml.nvmlDeviceGetUtilizationRates(self.handle).gpu)
                self.used.append(self.nvml.nvmlDeviceGetMemoryInfo(self.handle).used)

    def poll(self):
        while not self.stop.wait(0.20):
            self.sample()

    def __enter__(self):
        import torch
        if self.device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self.sample()
        self.process.cpu_percent()
        self.thread = threading.Thread(target=self.poll, daemon=True)
        self.thread.start()
        self.start = time.perf_counter()
        return self

    def __exit__(self, *_):
        import torch
        cuda = self.device == "cuda"
        if cuda:
            torch.cuda.synchronize()
        self.seconds = time.perf_counter() - self.start
        cpu = self.process.cpu_percent()
        self.stop.set()
        self.thread.join()
        self.sample()
        self.result = dict(seconds=self.seconds, cpu_core_percent=cpu,
                           cpu_machine_percent=cpu / psutil.cpu_count(),
                           peak_tree_rss=self.rss, minimum_system_available=self.available,
                           gpu_device_mean_percent=sum(self.gpu) / len(self.gpu) if self.gpu else None,
                           gpu_device_peak_bytes=max(self.used, default=None),
                           gpu_allocated_peak=torch.cuda.max_memory_allocated() if cuda else 0,
                           gpu_reserved_peak=torch.cuda.max_memory_reserved() if cuda else 0,
                           gpu_samples=len(self.gpu))
        if self.nvml:
            self.nvml.nvmlShutdown()
