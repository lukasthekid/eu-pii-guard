from pathlib import Path

import pytest

from redaktpii.infer.loading import (
    ADAPTER_SUBDIR,
    DEFAULT_REPOS,
    default_backend,
    resolve_weights,
)


def test_default_backend_is_mlx_only_on_apple_silicon_with_mlx_installed():
    assert default_backend("Darwin", "arm64", mlx_available=True) == "mlx"
    assert default_backend("Darwin", "arm64", mlx_available=False) == "transformers"
    assert default_backend("Darwin", "x86_64", mlx_available=True) == "transformers"
    assert default_backend("Linux", "x86_64", mlx_available=False) == "transformers"
    assert default_backend("Windows", "AMD64", mlx_available=False) == "transformers"


def _no_download(repo_id: str) -> str:
    raise AssertionError(f"unexpected download of {repo_id}")


def test_local_model_path_is_used_without_download(tmp_path: Path):
    model, adapter = resolve_weights(str(tmp_path), None, "transformers", download=_no_download)
    assert (model, adapter) == (str(tmp_path), None)


def test_hub_repo_id_is_downloaded(tmp_path: Path):
    downloaded: list[str] = []

    def download(repo_id: str) -> str:
        downloaded.append(repo_id)
        return str(tmp_path)

    model, adapter = resolve_weights("someone/some-model", None, "transformers", download=download)
    assert downloaded == ["someone/some-model"]
    assert (model, adapter) == (str(tmp_path), None)


@pytest.mark.parametrize("backend", ["mlx", "transformers"])
def test_no_model_uses_the_default_repo_for_the_backend(tmp_path: Path, backend: str):
    downloaded: list[str] = []

    def download(repo_id: str) -> str:
        downloaded.append(repo_id)
        return str(tmp_path)

    resolve_weights(None, None, backend, download=download)
    assert downloaded == [DEFAULT_REPOS[backend]]


def test_mlx_picks_up_a_bundled_adapter(tmp_path: Path):
    (tmp_path / ADAPTER_SUBDIR).mkdir()
    (tmp_path / ADAPTER_SUBDIR / "adapter_config.json").write_text("{}")
    _, adapter = resolve_weights(str(tmp_path), None, "mlx", download=_no_download)
    assert adapter == str(tmp_path / ADAPTER_SUBDIR)


def test_explicit_adapter_wins_and_empty_string_disables(tmp_path: Path):
    (tmp_path / ADAPTER_SUBDIR).mkdir()
    (tmp_path / ADAPTER_SUBDIR / "adapter_config.json").write_text("{}")
    _, explicit = resolve_weights(str(tmp_path), "adapters/x", "mlx", download=_no_download)
    _, disabled = resolve_weights(str(tmp_path), "", "mlx", download=_no_download)
    assert (explicit, disabled) == ("adapters/x", None)


def test_default_repos_use_redaktpii_hub_ids():
    assert DEFAULT_REPOS == {
        "mlx": "lukastuwien/redaktPII-salamandra-2b-mlx",
        "transformers": "lukastuwien/redaktPII-salamandra-2b",
    }


def test_transformers_rejects_an_adapter(tmp_path: Path):
    with pytest.raises(ValueError, match="merged"):
        resolve_weights(str(tmp_path), "adapters/x", "transformers", download=_no_download)
