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

"""Agent Skills catalog and SEP-2640 MCP Skills extension.

Skill packages live in the plugin catalog at ``plugins/<plugin>/skills`` and
are copied into the wheel at ``kubeflow_mcp/skills`` so both the standalone
plugin install path and the MCP server use the same files.

Each skill directory is discovered recursively and every file is exposed as
an MCP resource at ``skill://<skill-path>/<file-path>``. The extension
advertises ``io.modelcontextprotocol/skills`` and implements ``skills/list``
and ``skills/get`` per the final SEP-2640 contract.
"""

from __future__ import annotations

import hashlib
import logging
import mimetypes
import os
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Literal

import mcp_types
import yaml
from fastmcp.server.extensions import MethodBinding, ServerExtension
from mcp.shared.exceptions import MCPError

if TYPE_CHECKING:
    from fastmcp import FastMCP

logger = logging.getLogger(__name__)

SKILLS_EXTENSION_ID = "io.modelcontextprotocol/skills"
SKILL_URI_SCHEME = "skill://"
SKILL_FILENAME = "SKILL.md"

# SEP-2640 per-skill limits.
MAX_SKILL_RESOURCES = 512
MAX_SKILL_TOTAL_BYTES = 16 * 1024 * 1024

# Agent Skills frontmatter constraints.
MAX_SKILL_NAME_LENGTH = 64
MAX_SKILL_DESCRIPTION_LENGTH = 1024
MAX_SKILL_COMPATIBILITY_LENGTH = 500
_SKILL_NAME_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")

_MIME_TYPE_OVERRIDES = {
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".py": "text/x-python",
    ".json": "application/json",
    ".yaml": "application/yaml",
    ".yml": "application/yaml",
    ".toml": "application/toml",
    ".txt": "text/plain",
}


class SkillValidationError(ValueError):
    """Raised when a skill directory does not satisfy the Agent Skills spec."""


@dataclass(frozen=True)
class SkillResource:
    """One file within a skill, with its raw bytes cached for reads."""

    relative_path: str
    uri: str
    content: bytes
    digest: str
    size: int

    @property
    def mime_type(self) -> str:
        """MIME type advertised via the resource metadata."""
        return mime_type_for_path(self.relative_path)


@dataclass(frozen=True)
class Skill:
    """A validated skill directory and its content-complete resource manifest."""

    name: str
    skill_path: str
    uri: str
    frontmatter: dict[str, Any]
    resources: tuple[SkillResource, ...]

    def to_entry(self) -> dict[str, Any]:
        """Render this skill as a SEP-2640 ``skills/list`` / ``skills/get`` entry."""
        return {
            "uri": self.uri,
            "frontmatter": self.frontmatter,
            "resources": [
                {"uri": resource.uri, "digest": resource.digest, "size": resource.size}
                for resource in self.resources
            ],
        }


def mime_type_for_path(relative_path: str) -> str:
    """Return a suitable MIME type for a skill file path."""
    suffix = PurePosixPath(relative_path).suffix.lower()
    if suffix in _MIME_TYPE_OVERRIDES:
        return _MIME_TYPE_OVERRIDES[suffix]
    guessed, _encoding = mimetypes.guess_type(relative_path)
    return guessed or "application/octet-stream"


def _package_root() -> Path:
    return Path(__file__).resolve().parent.parent


def resolve_skill_catalog_file(relative_path: str) -> Path | None:
    """Resolve a catalog-relative file such as ``skills/<plugin>/...``.

    Checks the packaged wheel location first (``kubeflow_mcp/skills/...``) and
    then the source checkout (``plugins/<plugin>/skills/...``).
    """
    if not relative_path.startswith("skills/"):
        return None
    package_candidate = _package_root() / relative_path
    if package_candidate.is_file():
        return package_candidate
    plugins_dir = _package_root().parent / "plugins"
    if not plugins_dir.is_dir():
        return None
    for plugin_dir in sorted(path for path in plugins_dir.iterdir() if path.is_dir()):
        candidate = plugin_dir / relative_path
        if candidate.is_file():
            return candidate
    return None


def discover_skill_roots() -> list[Path]:
    """Locate skill roots in the installed package or source plugin catalog."""
    packaged = _package_root() / "skills"
    if packaged.is_dir() and any(packaged.rglob(SKILL_FILENAME)):
        return [packaged]

    plugins_dir = _package_root().parent / "plugins"
    if not plugins_dir.is_dir():
        return []
    roots: list[Path] = []
    for plugin_dir in sorted(path for path in plugins_dir.iterdir() if path.is_dir()):
        skills_dir = plugin_dir / "skills"
        if skills_dir.is_dir():
            roots.append(skills_dir)
    return roots


def _ensure_json_compatible(value: Any, field_path: str, _seen: set[int] | None = None) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise SkillValidationError(f"{field_path} contains a non-JSON number")
        return
    if _seen is None:
        _seen = set()
    if isinstance(value, list):
        obj_id = id(value)
        if obj_id in _seen:
            raise SkillValidationError(f"{field_path} contains a cyclic reference")
        _seen.add(obj_id)
        try:
            for index, item in enumerate(value):
                _ensure_json_compatible(item, f"{field_path}[{index}]", _seen)
        finally:
            _seen.remove(obj_id)
        return
    if isinstance(value, dict):
        obj_id = id(value)
        if obj_id in _seen:
            raise SkillValidationError(f"{field_path} contains a cyclic reference")
        _seen.add(obj_id)
        try:
            for key, item in value.items():
                if not isinstance(key, str):
                    raise SkillValidationError(f"{field_path} contains a non-string key")
                _ensure_json_compatible(item, f"{field_path}.{key}", _seen)
        finally:
            _seen.remove(obj_id)
        return
    raise SkillValidationError(f"{field_path} contains a non-JSON value: {type(value).__name__}")


def parse_skill_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Parse a ``SKILL.md`` YAML frontmatter block and return it with the body."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise SkillValidationError("SKILL.md must begin with '---' YAML frontmatter")
    closing = next(
        (index for index in range(1, len(lines)) if lines[index].strip() == "---"),
        None,
    )
    if closing is None:
        raise SkillValidationError("SKILL.md frontmatter is missing the closing '---'")
    try:
        parsed = yaml.safe_load("\n".join(lines[1:closing]))
    except yaml.YAMLError as exc:
        raise SkillValidationError(f"invalid YAML frontmatter: {exc}") from exc
    if not isinstance(parsed, dict):
        raise SkillValidationError("SKILL.md frontmatter must be a YAML mapping")
    _ensure_json_compatible(parsed, "frontmatter")
    return parsed, "\n".join(lines[closing + 1 :])


def _validate_required_fields(frontmatter: dict[str, Any], directory_name: str) -> None:
    name = frontmatter.get("name")
    if not isinstance(name, str) or not name:
        raise SkillValidationError("frontmatter 'name' is required and must be a string")
    if len(name) > MAX_SKILL_NAME_LENGTH or not _SKILL_NAME_PATTERN.fullmatch(name):
        raise SkillValidationError(
            f"frontmatter 'name' must be 1-{MAX_SKILL_NAME_LENGTH} lowercase alphanumeric "
            "characters or single hyphens"
        )
    if name != directory_name:
        raise SkillValidationError(
            f"frontmatter 'name' {name!r} must match directory name {directory_name!r}"
        )

    description = frontmatter.get("description")
    if not isinstance(description, str) or not description.strip():
        raise SkillValidationError(
            "frontmatter 'description' is required and must be a non-empty string"
        )
    if len(description) > MAX_SKILL_DESCRIPTION_LENGTH:
        raise SkillValidationError(
            f"frontmatter 'description' must be at most {MAX_SKILL_DESCRIPTION_LENGTH} characters"
        )


def _validate_optional_fields(frontmatter: dict[str, Any]) -> None:
    license_value = frontmatter.get("license")
    if license_value is not None and not isinstance(license_value, str):
        raise SkillValidationError("frontmatter 'license' must be a string")

    compatibility = frontmatter.get("compatibility")
    if compatibility is not None:
        if not isinstance(compatibility, str) or not (
            1 <= len(compatibility) <= MAX_SKILL_COMPATIBILITY_LENGTH
        ):
            raise SkillValidationError(
                f"frontmatter 'compatibility' must be 1-{MAX_SKILL_COMPATIBILITY_LENGTH} characters"
            )

    metadata = frontmatter.get("metadata")
    if metadata is not None:
        if not isinstance(metadata, dict) or not all(
            isinstance(key, str) and isinstance(value, str) for key, value in metadata.items()
        ):
            raise SkillValidationError(
                "frontmatter 'metadata' must map string keys to string values"
            )

    allowed_tools = frontmatter.get("allowed-tools")
    if allowed_tools is not None and not isinstance(allowed_tools, str):
        raise SkillValidationError("frontmatter 'allowed-tools' must be a space-separated string")


def validate_skill_frontmatter(frontmatter: dict[str, Any], directory_name: str) -> None:
    """Validate the required and optional Agent Skills frontmatter fields."""
    _validate_required_fields(frontmatter, directory_name)
    _validate_optional_fields(frontmatter)


def _find_skill_dirs(root: Path) -> list[Path]:
    skill_dirs: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        if SKILL_FILENAME in filenames:
            skill_dirs.append(Path(dirpath))
    return sorted(skill_dirs, key=lambda path: path.relative_to(root).as_posix())


def _collect_skill_files(root: Path, skill_dir: Path, skill_path: str) -> list[SkillResource]:
    resolved_root = root.resolve()
    resources: list[SkillResource] = []
    total_bytes = 0

    for dirpath, dirnames, filenames in os.walk(skill_dir, followlinks=False):
        current = Path(dirpath)
        if any((current / dirname).is_symlink() for dirname in dirnames):
            raise SkillValidationError("symlinked directories are not supported in skills")
        dirnames[:] = sorted(
            dirname for dirname in dirnames if not (current / dirname).is_symlink()
        )
        for filename in sorted(filenames):
            path = current / filename
            if path.is_symlink():
                raise SkillValidationError(f"symlinked files are not supported: {path}")
            resolved = path.resolve()
            if not resolved.is_relative_to(resolved_root):
                raise SkillValidationError(f"skill file escapes the skill root: {path}")
            if not resolved.is_file():
                raise SkillValidationError(f"skill entry is not a regular file: {path}")

            size = path.stat().st_size
            if len(resources) >= MAX_SKILL_RESOURCES:
                raise SkillValidationError(
                    f"skill has more than {MAX_SKILL_RESOURCES} resource entries"
                )
            if total_bytes + size > MAX_SKILL_TOTAL_BYTES:
                raise SkillValidationError(
                    f"skill exceeds the {MAX_SKILL_TOTAL_BYTES}-byte total size limit"
                )

            content = path.read_bytes()
            size = len(content)
            total_bytes += size
            relative_path = path.relative_to(skill_dir).as_posix()
            resources.append(
                SkillResource(
                    relative_path=relative_path,
                    uri=f"{SKILL_URI_SCHEME}{skill_path}/{relative_path}",
                    content=content,
                    digest=f"sha256:{hashlib.sha256(content).hexdigest()}",
                    size=size,
                )
            )

    resources.sort(key=lambda item: (item.relative_path != SKILL_FILENAME, item.relative_path))
    return resources


def _load_skill(root: Path, skill_dir: Path) -> Skill:
    skill_path = skill_dir.relative_to(root).as_posix()
    directory_name = skill_path.rsplit("/", 1)[-1]
    resources = _collect_skill_files(root, skill_dir, skill_path)
    skill_md = next(resource for resource in resources if resource.relative_path == SKILL_FILENAME)
    try:
        skill_text = skill_md.content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SkillValidationError(f"SKILL.md is not valid UTF-8: {exc}") from exc
    frontmatter, _body = parse_skill_frontmatter(skill_text)
    validate_skill_frontmatter(frontmatter, directory_name)
    return Skill(
        name=frontmatter["name"],
        skill_path=skill_path,
        uri=f"{SKILL_URI_SCHEME}{skill_path}/{SKILL_FILENAME}",
        frontmatter=frontmatter,
        resources=tuple(resources),
    )


def load_skills(
    roots: Iterable[Path] | None = None,
) -> tuple[list[Skill], bool]:
    """Discover and validate skills under the given roots.

    Returns the sorted list of valid skills and a completeness flag that is
    ``False`` when a root is missing, a skill is invalid, or a duplicate URI is
    encountered.
    """
    selected_roots = list(roots) if roots is not None else discover_skill_roots()
    if not selected_roots:
        logger.warning("No Agent Skills root found; no skills will be served")
        return [], False

    skills: list[Skill] = []
    seen_uris: set[str] = set()
    complete = True
    for root in selected_roots:
        root_path = Path(root)
        if not root_path.is_dir():
            logger.warning("Agent Skills root not found: %s", root_path)
            complete = False
            continue
        for skill_dir in _find_skill_dirs(root_path):
            try:
                skill = _load_skill(root_path, skill_dir)
            except (SkillValidationError, OSError) as exc:
                logger.warning("Skipping invalid skill at %s: %s", skill_dir, exc)
                complete = False
                continue
            if skill.uri in seen_uris:
                logger.warning("Skipping duplicate skill URI %s at %s", skill.uri, skill_dir)
                complete = False
                continue
            seen_uris.add(skill.uri)
            skills.append(skill)

    skills.sort(key=lambda skill: skill.uri)
    return skills, complete


def _make_resource_handler(
    content: bytes,
    *,
    function_name: str,
    description: str | None,
) -> Callable[[], str | bytes]:
    try:
        text_content: str | None = content.decode("utf-8")
    except UnicodeDecodeError:
        text_content = None

    if text_content is not None:

        def handler() -> str:
            return text_content

    else:

        def handler() -> bytes:
            return content

    handler.__name__ = function_name
    if description:
        handler.__doc__ = description
    return handler


def register_skills(mcp: FastMCP, roots: Iterable[Path] | None = None) -> bool:
    """Register skill resources and the SEP-2640 extension on ``mcp``.

    Resources are always registered regardless of persona, matching the
    existing resource policy. Returns ``False`` when catalog validation found
    problems so the readiness probe can fail closed.
    """
    skills, complete = load_skills(roots)

    for skill in skills:
        for resource in skill.resources:
            is_skill_md = resource.relative_path == SKILL_FILENAME
            name = skill.name if is_skill_md else resource.relative_path
            description = skill.frontmatter["description"] if is_skill_md else None
            handler = _make_resource_handler(
                resource.content,
                function_name=_resource_function_name(resource.uri),
                description=description,
            )
            mcp.resource(
                resource.uri,
                name=name,
                description=description,
                mime_type=resource.mime_type,
            )(handler)
            logger.debug("Registered skill resource: %s", resource.uri)

    mcp.add_extension(SkillsExtension(skills))
    logger.info(
        "Registered %d Agent Skills (%d resources)",
        len(skills),
        sum(len(skill.resources) for skill in skills),
    )
    return complete


def _resource_function_name(uri: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", uri.removeprefix(SKILL_URI_SCHEME)).strip("_") or "skill"


class SkillsListParams(mcp_types.RequestParams):
    """Parameters for ``skills/list``."""

    cursor: str | None = None


class SkillsGetParams(mcp_types.RequestParams):
    """Parameters for ``skills/get``."""

    uri: str


class SkillsListRequest(mcp_types.Request[SkillsListParams, Literal["skills/list"]]):
    """Typed ``skills/list`` request used by tests and typed clients."""

    method: Literal["skills/list"] = "skills/list"
    params: SkillsListParams


class SkillsGetRequest(mcp_types.Request[SkillsGetParams, Literal["skills/get"]]):
    """Typed ``skills/get`` request used by tests and typed clients."""

    method: Literal["skills/get"] = "skills/get"
    params: SkillsGetParams


class SkillsExtension(ServerExtension):
    """SEP-2640 Skills extension exposing ``skills/list`` and ``skills/get``."""

    identifier = SKILLS_EXTENSION_ID

    def __init__(self, skills: Iterable[Skill]) -> None:
        self._skills = tuple(skills)
        self._by_uri = {skill.uri: skill for skill in self._skills}

    def settings(self) -> dict[str, Any]:
        """Advertise the extension with no optional features."""
        return {}

    def methods(self) -> Sequence[MethodBinding]:
        """Bind the two required SEP-2640 request methods."""
        return (
            MethodBinding(
                method="skills/list",
                params_type=SkillsListParams,
                handler=self._list_skills,
            ),
            MethodBinding(
                method="skills/get",
                params_type=SkillsGetParams,
                handler=self._get_skill,
            ),
        )

    async def _list_skills(self, _ctx: Any, _params: SkillsListParams) -> dict[str, Any]:
        return {
            "skills": [skill.to_entry() for skill in self._skills],
            "ttlMs": 0,
            "cacheScope": "private",
        }

    async def _get_skill(self, _ctx: Any, params: SkillsGetParams) -> dict[str, Any]:
        skill = self._by_uri.get(params.uri)
        if skill is None:
            raise MCPError(
                code=mcp_types.INVALID_PARAMS,
                message=f"Unknown skill URI: {params.uri}",
            )
        return {"skill": skill.to_entry(), "ttlMs": 0, "cacheScope": "private"}
