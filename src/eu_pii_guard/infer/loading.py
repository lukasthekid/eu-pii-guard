import platform
from collections.abc import Callable
from importlib.util import find_spec
from pathlib import Path
from typing import Literal

from eu_pii_guard.infer.predict import GenerateFn, mlx_generator, transformers_generator

Backend = Literal["mlx", "transformers"]
BACKENDS: tuple[Backend, ...] = ("mlx", "transformers")

DEFAULT_REPOS: dict[Backend, str] = {
    "mlx": "lukastuwien/eu-pii-guard-salamandra-2b-mlx",
    "transformers": "lukastuwien/eu-pii-guard-salamandra-2b",
}
ADAPTER_SUBDIR = "adapter"


def default_backend(
    system: str | None = None, machine: str | None = None, mlx_available: bool | None = None
) -> Backend:
    system = platform.system() if system is None else system
    machine = platform.machine() if machine is None else machine
    if mlx_available is None:
        mlx_available = find_spec("mlx_lm") is not None
    return "mlx" if system == "Darwin" and machine == "arm64" and mlx_available else "transformers"


def _hub_download(repo_id: str) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id)


def resolve_weights(
    model: str | None,
    adapter: str | None,
    backend: Backend,
    download: Callable[[str], str] = _hub_download,
) -> tuple[str, str | None]:
    """Return local (model_dir, adapter_dir); `adapter=None` auto-detects, `""` disables."""
    if backend == "transformers" and adapter:
        raise ValueError("the transformers backend needs merged weights, not a LoRA adapter")
    model = model or DEFAULT_REPOS[backend]
    model_dir = Path(model) if Path(model).exists() else Path(download(model))
    if adapter is None and backend == "mlx":
        bundled = model_dir / ADAPTER_SUBDIR
        adapter = str(bundled) if (bundled / "adapter_config.json").exists() else None
    return str(model_dir), adapter or None


def load_generator(
    model: str | None = None,
    adapter: str | None = None,
    max_tokens: int = 512,
    backend: Backend | None = None,
) -> GenerateFn:
    backend = backend or default_backend()
    model_dir, adapter_dir = resolve_weights(model, adapter, backend)
    if backend == "mlx":
        return mlx_generator(model_dir, adapter_dir, max_tokens)
    return transformers_generator(model_dir, max_tokens)
