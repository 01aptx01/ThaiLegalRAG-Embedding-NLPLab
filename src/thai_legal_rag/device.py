"""Select an available PyTorch accelerator, with a CPU fallback."""

DEVICES = ("auto", "cpu", "cuda", "xpu", "mps")


def resolve_device(requested: str = "auto") -> str:
    if requested not in DEVICES:
        raise ValueError(f"device must be one of {', '.join(DEVICES)}")
    if requested == "cpu":
        return "cpu"
    try:
        import torch
    except ImportError:
        if requested == "auto":
            return "cpu"
        raise RuntimeError(f"{requested.upper()} was requested but PyTorch is unavailable") from None
    available = {
        "cuda": lambda: torch.cuda.is_available(),
        "xpu": lambda: hasattr(torch, "xpu") and torch.xpu.is_available(),
        "mps": lambda: hasattr(torch.backends, "mps") and torch.backends.mps.is_available(),
    }
    if requested == "auto":
        return next((name for name, check in available.items() if check()), "cpu")
    if not available[requested]():
        raise RuntimeError(f"{requested.upper()} was requested but is not available")
    return requested
