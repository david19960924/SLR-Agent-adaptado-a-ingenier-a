import json
import platform
import subprocess
import httpx


def _total_memory_bytes() -> int:
    """Total VRAM (NVIDIA/AMD) or unified RAM (Apple Silicon / CPU fallback)."""
    # NVIDIA GPU
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheaders,nounits"],
            text=True, stderr=subprocess.DEVNULL,
        )
        mib = sum(int(x.strip()) for x in out.strip().splitlines())
        return mib * 1024 * 1024
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass

    # AMD ROCm
    try:
        out = subprocess.check_output(
            ["rocm-smi", "--showmeminfo", "vram", "--json"],
            text=True, stderr=subprocess.DEVNULL,
        )
        data = json.loads(out)
        return sum(
            int(v.get("VRAM Total Memory (B)", 0))
            for v in data.values() if isinstance(v, dict)
        )
    except (FileNotFoundError, subprocess.CalledProcessError, Exception):
        pass

    # macOS unified memory
    if platform.system() == "Darwin":
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)
        return int(out.strip())

    # Linux fallback
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024

    raise RuntimeError("Cannot detect total memory on this platform")


def _model_size_bytes(model: str, base_url: str = "http://localhost:11434") -> int:
    resp = httpx.get(f"{base_url}/api/tags", timeout=5)
    resp.raise_for_status()
    for m in resp.json().get("models", []):
        if m["name"] == model or m["name"].split(":")[0] == model.split(":")[0]:
            return m["size"]
    raise ValueError(f"Model '{model}' not found in Ollama — has it been pulled?")


def estimate_num_parallel(
    model: str,
    base_url: str = "http://localhost:11434",
    kv_ratio: float = 0.03,
    headroom: float = 0.85,
    max_parallel: int = 8,
) -> int:
    """Return a safe OLLAMA_NUM_PARALLEL for this model on this machine.

    Weights load once; each extra parallel slot costs only KV cache. kv_ratio=0.03
    (3% of model size) matches empirical KV cache at ~4K-token screening prompts.
    max_parallel=8 is a conservative default — the actual throughput ceiling depends
    on hardware and should be tuned by benchmarking Stage 3 wall time at 4/8/12/16.
    """
    total = _total_memory_bytes()
    model_size = _model_size_bytes(model, base_url)
    usable = total * headroom
    kv_per_slot = max(model_size * kv_ratio, 256 * 1024 * 1024)  # floor: 256 MB
    remaining = usable - model_size
    if remaining <= 0:
        return 1
    return min(max(1, int(remaining / kv_per_slot)), max_parallel)
