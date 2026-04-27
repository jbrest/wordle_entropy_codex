"""
entropy_gpu.py

GPU utility helpers for runtime capability checks and device metadata.
"""

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    torch = None


def check_gpu_available():
    """Check if GPU and PyTorch CUDA are available."""
    if not HAS_TORCH:
        raise RuntimeError(
            "PyTorch is not installed. Install with: pip install torch"
        )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. GPU acceleration requires NVIDIA GPU with CUDA support.")

    try:
        # Test GPU access
        _ = torch.tensor([1, 2, 3], device='cuda')
    except Exception as e:
        raise RuntimeError(f"GPU not accessible: {e}") from e


def get_gpu_info():
    """Get GPU device information."""
    if not HAS_TORCH or not torch.cuda.is_available():
        return None

    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    mem_allocated = torch.cuda.memory_allocated(device)
    mem_total = torch.cuda.get_device_properties(device).total_memory

    return {
        'name': props.name,
        'compute_capability': f"{props.major}.{props.minor}",
        'memory_total_gb': mem_total / 1e9,
        'memory_free_gb': (mem_total - mem_allocated) / 1e9,
    }
