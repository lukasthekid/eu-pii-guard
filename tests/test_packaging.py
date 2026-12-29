import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MD_LINK_RE = re.compile(r"\]\(([^)]+)\)")


def test_pyproject_has_complete_pypi_metadata():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = data["project"]
    assert project["name"] == "redaktpii"
    assert project["version"]
    assert project["readme"] == "README.md"
    assert project["license"] == "MIT"
    assert project["license-files"] == ["LICENSE"]
    assert project["authors"]
    assert project["keywords"]
    assert project["classifiers"]
    assert project["scripts"] == {"redaktpii": "redaktpii.cli:main"}
    urls = project["urls"]
    for key in ("Homepage", "Repository", "Issues"):
        assert urls[key].startswith("https://github.com/lukasthekid/redaktPII")


def test_readme_uses_absolute_urls_for_pypi_rendering():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    relative = [
        target
        for target in MD_LINK_RE.findall(readme)
        if not target.startswith(("https://", "http://", "#", "mailto:"))
    ]
    assert relative == []


def test_publish_workflow_uses_pypi_trusted_publishing():
    workflow = (ROOT / ".github" / "workflows" / "publish.yml").read_text(encoding="utf-8")
    assert "id-token: write" in workflow
    assert "environment: pypi" in workflow
    assert "pypa/gh-action-pypi-publish@release/v1" in workflow
    assert "twine check" in workflow
