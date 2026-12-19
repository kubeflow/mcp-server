# Copyright The Kubeflow Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Built-artifact content tests for the Agent Skills catalog.

The canonical skill files live in ``plugins/kubeflow-training/skills``,
outside the ``kubeflow_mcp`` package. Hatch's ``force-include`` rule packages
them at ``kubeflow_mcp/skills`` so plugin hosts and MCP clients consume the
same files. These tests inspect the built wheel, not just the source tree:

- the wheel is built in-process with hatchling and contains every source file;
- the Docker build stage copies the force-included source before installing;
- a clean unpacked install discovers the skill and its resources from outside
  the repository.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import textwrap
import zipfile
from pathlib import Path

import pytest
from hatchling import build as hatchling_build

REPO_ROOT = Path(__file__).resolve().parents[2]
PLUGIN_SKILLS_DIR = REPO_ROOT / "plugins" / "kubeflow-training" / "skills"
FORCE_INCLUDE_SOURCE = "plugins/kubeflow-training/skills"
WHEEL_SKILLS_PREFIX = "kubeflow_mcp/skills/"
REQUIRED_SKILL_FILES = (
    "kubeflow-training/SKILL.md",
    "kubeflow-training/references/training-patterns.md",
    "kubeflow-training/references/platform-fixes.md",
    "kubeflow-training/references/troubleshooting.md",
)


def _source_skill_files() -> list[Path]:
    return sorted(path for path in PLUGIN_SKILLS_DIR.rglob("*") if path.is_file())


def _force_include_targets() -> dict[str, str]:
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import tomli as tomllib

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return dict(pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"])


@pytest.fixture(scope="module")
def wheel_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_dir = tmp_path_factory.mktemp("wheel")
    previous_cwd = os.getcwd()
    os.chdir(REPO_ROOT)
    try:
        wheel_name = hatchling_build.build_wheel(str(out_dir))
    finally:
        os.chdir(previous_cwd)
    return out_dir / wheel_name


@pytest.fixture(scope="module")
def wheel_entries(wheel_path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(wheel_path) as wheel:
        return {name: wheel.read(name) for name in wheel.namelist()}


@pytest.fixture(scope="module")
def clean_install(wheel_path: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Unpack the wheel into an empty directory like pip installs it."""
    site = tmp_path_factory.mktemp("site-packages")
    with zipfile.ZipFile(wheel_path) as wheel:
        wheel.extractall(site)
    return site


def test_source_tree_has_skill_files() -> None:
    files = set(_source_skill_files())
    for relative in REQUIRED_SKILL_FILES:
        assert PLUGIN_SKILLS_DIR / relative in files


@pytest.mark.parametrize("relative", REQUIRED_SKILL_FILES)
def test_wheel_contains_required_skill_file(wheel_entries: dict[str, bytes], relative: str) -> None:
    wheel_name = WHEEL_SKILLS_PREFIX + relative
    assert wheel_name in wheel_entries, f"{wheel_name} missing from built wheel"
    assert wheel_entries[wheel_name] == (PLUGIN_SKILLS_DIR / relative).read_bytes()


def test_wheel_ships_every_skill_file(wheel_entries: dict[str, bytes]) -> None:
    for source in _source_skill_files():
        relative = source.relative_to(PLUGIN_SKILLS_DIR).as_posix()
        wheel_name = WHEEL_SKILLS_PREFIX + relative
        assert wheel_name in wheel_entries, f"{wheel_name} missing from built wheel"
        assert wheel_entries[wheel_name] == source.read_bytes(), (
            f"{wheel_name} content differs from {source}"
        )


def test_wheel_does_not_ship_plugin_manifests_as_skills(
    wheel_entries: dict[str, bytes],
) -> None:
    for name in (
        "kubeflow_mcp/skills/kubeflow-training/mcp.json",
        "kubeflow_mcp/skills/kubeflow-training/plugin.json",
    ):
        assert name not in wheel_entries


def test_force_include_maps_plugin_skills_into_package() -> None:
    targets = _force_include_targets()
    assert targets[FORCE_INCLUDE_SOURCE] == "kubeflow_mcp/skills"


def test_container_build_stage_copies_force_included_sources() -> None:
    """The image installs the wheel built from what the Dockerfile copies in."""
    lines = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8").splitlines()
    stage_starts = [i for i, line in enumerate(lines) if line.startswith("FROM ")]
    assert len(stage_starts) >= 2, "expected a multi-stage Dockerfile (builder + runtime)"
    builder = [line.strip() for line in lines[stage_starts[0] : stage_starts[1]]]

    install_steps = [
        i
        for i, line in enumerate(builder)
        if line.startswith("RUN uv sync") and "--no-install-project" not in line
    ]
    assert install_steps, "builder stage no longer installs the project with uv sync"
    before_install = builder[: install_steps[0]]

    copy_sources = [
        match.group(1)
        for line in before_install
        if (match := re.match(r"^COPY\s+(?:--[\w-]+=\S+\s+)*(\S+)", line))
    ]
    for source in _force_include_targets():
        assert any(
            source == copied or source.startswith(copied.rstrip("/") + "/")
            for copied in copy_sources
        ), (
            f"Dockerfile must COPY {source} (or a parent directory of it) into the "
            "builder stage before installing the project, otherwise the image ships "
            "without the skill files"
        )


def test_clean_install_discovers_packaged_skills(clean_install: Path, tmp_path: Path) -> None:
    script = textwrap.dedent(
        """
        import json
        import kubeflow_mcp.core.skills as skills

        loaded, complete = skills.load_skills()
        troubleshooting = skills.resolve_skill_catalog_file(
            "skills/kubeflow-training/references/troubleshooting.md"
        )
        print(
            json.dumps(
                {
                    "module": skills.__file__,
                    "complete": complete,
                    "skills": [
                        {
                            "uri": skill.uri,
                            "frontmatter": skill.frontmatter,
                            "resources": [resource.uri for resource in skill.resources],
                        }
                        for skill in loaded
                    ],
                    "troubleshooting": str(troubleshooting) if troubleshooting else None,
                }
            )
        )
        """
    )
    env = {**os.environ, "PYTHONPATH": str(clean_install)}
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"discovery script failed:\n{result.stderr}"
    payload = json.loads(result.stdout)

    module = Path(payload["module"]).resolve()
    assert clean_install.resolve() in module.parents, (
        f"kubeflow_mcp imported from {module}, not from the clean install"
    )
    assert payload["complete"] is True
    skills = payload["skills"]
    assert len(skills) == 1
    assert skills[0]["uri"] == "skill://kubeflow-training/SKILL.md"
    assert skills[0]["frontmatter"]["name"] == "kubeflow-training"
    assert "skill://kubeflow-training/references/troubleshooting.md" in skills[0]["resources"]
    troubleshooting = Path(payload["troubleshooting"]).resolve()
    assert clean_install.resolve() in troubleshooting.parents
    assert troubleshooting.is_file()
