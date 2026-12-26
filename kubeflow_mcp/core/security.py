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

"""Input validation and security checks."""

import ast
import ipaddress
import re
from collections.abc import Callable
from typing import Any

from kubeflow_mcp.common.constants import ErrorCode
from kubeflow_mcp.common.types import ToolError

K8S_NAME_PATTERN = re.compile(r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$")
MAX_NAME_LENGTH = 63
K8S_SUBDOMAIN_PATTERN = re.compile(
    r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?(\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*$"
)
MAX_SUBDOMAIN_LENGTH = 253


def validate_k8s_name(name: str, field: str = "name") -> ToolError | None:
    """Validate Kubernetes resource name.

    Returns ToolError if invalid, None if valid.
    """
    if not name:
        return ToolError(
            error=f"{field} cannot be empty",
            error_code=ErrorCode.VALIDATION_ERROR,
        )

    if len(name) > MAX_NAME_LENGTH:
        return ToolError(
            error=f"{field} too long (max {MAX_NAME_LENGTH})",
            error_code=ErrorCode.VALIDATION_ERROR,
        )

    if not K8S_NAME_PATTERN.fullmatch(name):
        return ToolError(
            error=f"{field} must be lowercase alphanumeric with hyphens",
            error_code=ErrorCode.VALIDATION_ERROR,
            details={"value": name, "pattern": K8S_NAME_PATTERN.pattern},
        )

    return None


def validate_runtime_name(name: str, field: str = "name") -> ToolError | None:
    """Validate a training runtime name.

    Runtime names are Kubernetes object names, so unlike job names they may
    contain dots, as in ``torchtune-llama3.2-1b``.

    Returns ToolError if invalid, None if valid.
    """
    return validate_k8s_subdomain_name(name, field)


def validate_k8s_subdomain_name(name: str, field: str = "name") -> ToolError | None:
    """Validate a name that follows the RFC 1123 DNS-subdomain rules.

    Used for Kubernetes objects such as runtimes and ServiceAccounts, whose names
    may contain dots and be up to 253 characters long.

    Returns ToolError if invalid, None if valid.
    """
    if not name:
        return ToolError(
            error=f"{field} cannot be empty",
            error_code=ErrorCode.VALIDATION_ERROR,
        )

    if len(name) > MAX_SUBDOMAIN_LENGTH:
        return ToolError(
            error=f"{field} too long (max {MAX_SUBDOMAIN_LENGTH})",
            error_code=ErrorCode.VALIDATION_ERROR,
        )

    if not K8S_SUBDOMAIN_PATTERN.fullmatch(name):
        return ToolError(
            error=f"{field} must be lowercase alphanumeric with hyphens or dots",
            error_code=ErrorCode.VALIDATION_ERROR,
            details={"value": name, "pattern": K8S_SUBDOMAIN_PATTERN.pattern},
        )

    # RFC 1123 caps each dot-separated label independently of the total length,
    # so a name under 253 chars can still carry a label the API server rejects.
    oversized = [label for label in name.split(".") if len(label) > MAX_NAME_LENGTH]
    if oversized:
        return ToolError(
            error=f"{field} has a label longer than {MAX_NAME_LENGTH} characters",
            error_code=ErrorCode.VALIDATION_ERROR,
            details={"value": name, "labels": oversized},
        )

    return None


# Every character a valid image reference can contain, digests included.
_IMAGE_REFERENCE_CHARS = re.compile(r"[A-Za-z0-9._:/@+=-]+")
_IMAGE_DIGEST = re.compile(r"[a-z0-9]+(?:[+._-][a-z0-9]+)*:[A-Za-z0-9=_-]+")
# A registry host given as a bracketed IPv6 address, with an optional port,
# e.g. ``[::1]:5000/``. Only valid as the first path component.
_BRACKETED_IPV6_HOST = re.compile(r"\[([0-9A-Fa-f:.]+)\](:[0-9]+)?/")


def _normalize_bracketed_ipv6_host(image: str) -> tuple[str, str | None]:
    """Replace a bracketed IPv6 registry host such as ``[::1]:5000`` with ``localhost``.

    The brackets are only valid around the registry host, so the remaining checks
    run against an equivalent reference with a plain hostname in its place. The
    port is kept. Returns the reference to validate and an error reason, which is
    ``None`` when the host is valid or the image has no bracketed host.
    """
    if not image.startswith("["):
        return image, None
    host = _BRACKETED_IPV6_HOST.match(image)
    if host is None:
        return image, "has an invalid bracketed IPv6 registry host"
    try:
        ipaddress.IPv6Address(host.group(1))
    except ValueError:
        return image, "has an invalid IPv6 address in its registry host"
    return "localhost" + (host.group(2) or "") + image[host.end() - 1 :], None


def _validate_registry_port(host_part: str) -> str | None:
    """Validate port component if present in a registry host part.

    Returns an error message if invalid, or None if valid.
    """
    if ":" not in host_part:
        return None
    _, _, port = host_part.partition(":")
    if not (port.isascii() and port.isdigit() and len(port) <= 5 and 1 <= int(port) <= 65535):
        return "has an invalid registry port (expected 1-65535)"
    return None


def validate_image_reference(image: str | None, field: str = "image") -> ToolError | None:
    """Reject empty, whitespace-only and clearly malformed container image references.

    This deliberately does not enforce the full OCI grammar, which is easy to get
    wrong (e.g. uppercase is legal in a registry host but not in a repository path).
    It only catches references Kubernetes could never pull, and keeps valid forms
    such as ``localhost:5000/a/b:tag``, ``[::1]:5000/a/b:tag`` and
    ``img:tag@sha256:...`` working.
    ``None`` is valid: the tool then uses the runtime's default image.

    Returns ToolError if invalid, None if valid.
    """
    if image is None:
        return None

    def _invalid(reason: str) -> ToolError:
        return ToolError(
            error=f"{field} {reason}",
            error_code=ErrorCode.VALIDATION_ERROR,
            details={"value": image},
        )

    if not isinstance(image, str) or not image.strip():
        return _invalid("cannot be empty")
    if any(ch.isspace() for ch in image):
        return _invalid("must not contain whitespace")

    reference, host_error = _normalize_bracketed_ipv6_host(image)
    if host_error or not _IMAGE_REFERENCE_CHARS.fullmatch(reference):
        return _invalid(host_error or "contains characters not allowed in an image reference")

    name, has_digest, digest = reference.partition("@")
    if has_digest:
        if not _IMAGE_DIGEST.fullmatch(digest):
            return _invalid("has an invalid digest (expected e.g. 'img@sha256:<hex>')")
        algo, _, h = digest.partition(":")
        if algo == "sha256" and not re.fullmatch(r"[a-fA-F0-9]{64}", h):
            return _invalid("has an invalid SHA-256 digest (expected 64 hex characters)")

    if not name:
        return _invalid("is missing the image name before '@'")
    if name[:1] in "-./:" or name[-1:] in "/:":
        return _invalid("must not start with a separator or end with '/' or ':'")
    if "//" in name or name.split("/")[-1].count(":") > 1:
        return _invalid("has an empty path component or tag")

    # Docker/OCI requires the repository path to be lowercase, while registry hosts
    # (domain or port) may contain uppercase. Tags can also contain uppercase.
    first_part, has_slash, rest = name.partition("/")
    if has_slash and ("." in first_part or ":" in first_part or first_part == "localhost"):
        port_err = _validate_registry_port(first_part)
        if port_err:
            return _invalid(port_err)
        repo_path = rest.split(":", 1)[0]
    else:
        repo_path = name.split(":", 1)[0]

    if any(ch.isupper() for ch in repo_path):
        return _invalid("repository path must be lowercase")

    return None


def validate_namespace(namespace: str) -> ToolError | None:
    """Validate namespace name format."""
    return validate_k8s_name(namespace, "namespace")


def check_namespace_allowed(
    namespace: str | None,
    resolver: Callable[[str | None], str] | None = None,
) -> ToolError | None:
    """Check that a namespace is well formed and allowed by policy.

    A caller-supplied namespace is format-checked first. Without an allowlist
    the policy check accepts any string, so a malformed value would otherwise
    reach the Kubernetes API and come back as a misleading "not found".

    When *namespace* is ``None`` the effective default namespace is resolved and
    checked against the allowlist so that implicit-default usage cannot bypass
    namespace restrictions.

    Args:
        namespace: Namespace to check. ``None`` resolves to the effective default.
        resolver: Resolves the effective default namespace for the client the
            caller operates through. Defaults to the trainer client's resolver.
            Callers acting on another client's resources **must** pass that
            client's resolver. Otherwise the namespace validated here is not the
            namespace the operation targets, and the allowlist can be bypassed.

    Returns:
        ToolError if namespace is malformed or restricted, None if allowed
    """
    if namespace is not None:
        format_err = validate_namespace(namespace)
        if format_err is not None:
            return format_err

    # Import here to avoid circular import
    from kubeflow_mcp.core.policy import get_allowed_namespaces

    allowed = get_allowed_namespaces()
    if allowed is None:
        return None

    effective = namespace
    if effective is None:
        try:
            if resolver is None:
                from kubeflow_mcp.common.utils import get_trainer_effective_namespace

                resolver = get_trainer_effective_namespace
            effective = resolver(None)
        except Exception:
            return ToolError(
                error="Cannot resolve effective namespace; refusing request (fail closed)",
                error_code=ErrorCode.PERMISSION_DENIED,
            )

    if effective not in allowed:
        return ToolError(
            error=f"Namespace '{effective}' not allowed by policy",
            error_code=ErrorCode.PERMISSION_DENIED,
            details={"allowed_namespaces": allowed, "effective_namespace": effective},
        )

    return None


_DANGEROUS_CALLS = frozenset(
    {
        "eval",
        "exec",
        "__import__",
        "compile",
        "execfile",
    }
)
_DANGEROUS_ATTR_CALLS = {
    "os": frozenset({"system", "popen", "popen2", "popen3", "popen4"}),
    "subprocess": frozenset({"call", "run", "Popen", "check_call", "check_output"}),
    "shutil": frozenset({"rmtree"}),
}
_DANGEROUS_IMPORTS = frozenset(
    {
        "ctypes",
        "socket",
    }
)
_DANGEROUS_DUNDER = frozenset(
    {
        "__builtins__",
        "__subclasses__",
        "__globals__",
        "__code__",
        "__import__",
        "__loader__",
    }
)


class _ScriptSafetyVisitor(ast.NodeVisitor):
    """AST visitor that collects dangerous patterns from Python scripts."""

    def __init__(self) -> None:
        self.warnings: list[str] = []
        # Stack of (alias_map, is_class_scope) pairs:
        # name -> canonical module, or None when shadowed.
        self._alias_scopes: list[tuple[dict[str, str | None], bool]] = [({}, False)]

    def _resolve_modules(self, name: str) -> tuple[str, ...]:
        resolved: str | None = None
        current_scope, _ = self._alias_scopes[-1]
        if name in current_scope:
            bound = current_scope[name]
            resolved = name if bound is None else bound
        else:
            for scope, is_class_scope in reversed(self._alias_scopes[:-1]):
                if is_class_scope:
                    continue
                if name in scope:
                    bound = scope[name]
                    resolved = name if bound is None else bound
                    break
        if resolved is None:
            resolved = name
        if resolved != name and name in _DANGEROUS_ATTR_CALLS:
            return (resolved, name)
        return (resolved,)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        args = node.args
        all_args = (*args.posonlyargs, *args.args, *args.kwonlyargs)

        # Decorators, defaults, annotations, and return type evaluate in the enclosing scope.
        for decorator in node.decorator_list:
            self.visit(decorator)
        for type_param in getattr(node, "type_params", ()):
            self.visit(type_param)
        for default in args.defaults:
            self.visit(default)
        for kw_default in args.kw_defaults:
            if kw_default is not None:
                self.visit(kw_default)
        for arg in all_args:
            if arg.annotation is not None:
                self.visit(arg.annotation)
        if args.vararg and args.vararg.annotation is not None:
            self.visit(args.vararg.annotation)
        if args.kwarg and args.kwarg.annotation is not None:
            self.visit(args.kwarg.annotation)
        if node.returns is not None:
            self.visit(node.returns)

        param_names = [a.arg for a in all_args]
        if args.vararg:
            param_names.append(args.vararg.arg)
        if args.kwarg:
            param_names.append(args.kwarg.arg)
        self._alias_scopes.append(({name: None for name in param_names}, False))
        try:
            for stmt in node.body:
                self.visit(stmt)
        finally:
            self._alias_scopes.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # noqa: N802
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:  # noqa: N802
        self._visit_function(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:  # noqa: N802
        for decorator in node.decorator_list:
            self.visit(decorator)
        for type_param in getattr(node, "type_params", ()):
            self.visit(type_param)
        for base in node.bases:
            self.visit(base)
        for keyword in node.keywords:
            self.visit(keyword)
        self._alias_scopes.append(({}, True))
        try:
            for stmt in node.body:
                self.visit(stmt)
        finally:
            self._alias_scopes.pop()

    def visit_Call(self, node: ast.Call) -> None:  # noqa: N802
        if isinstance(node.func, ast.Name):
            if node.func.id in _DANGEROUS_CALLS:
                self.warnings.append(f"Dangerous call: {node.func.id}() at line {node.lineno}")
            elif node.func.id in {"getattr", "setattr", "delattr"}:
                if len(node.args) >= 2:
                    attr_arg = node.args[1]
                    if isinstance(attr_arg, ast.Constant) and isinstance(attr_arg.value, str):
                        if attr_arg.value in _DANGEROUS_DUNDER:
                            self.warnings.append(
                                f"Dangerous call: {node.func.id}() at line {node.lineno}"
                            )
        elif isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name):
                attr = node.func.attr
                for module in self._resolve_modules(node.func.value.id):
                    blocked = _DANGEROUS_ATTR_CALLS.get(module, frozenset())
                    if attr in blocked:
                        self.warnings.append(
                            f"Dangerous call: {module}.{attr}() at line {node.lineno}"
                        )
                        break
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:  # noqa: N802
        current_scope = self._alias_scopes[-1][0]
        for alias in node.names:
            top = alias.name.split(".")[0]
            local_name = alias.asname or top
            if alias.asname and alias.name in _DANGEROUS_ATTR_CALLS:
                current_scope[local_name] = alias.name
            else:
                current_scope[local_name] = None
            if top in _DANGEROUS_IMPORTS:
                self.warnings.append(f"Dangerous import: {alias.name} at line {node.lineno}")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:  # noqa: N802
        current_scope = self._alias_scopes[-1][0]
        for alias in node.names:
            if alias.name != "*":
                current_scope[alias.asname or alias.name] = None
        if node.level == 0 and node.module:
            top = node.module.split(".")[0]
            if top in _DANGEROUS_IMPORTS:
                self.warnings.append(f"Dangerous import: from {node.module} at line {node.lineno}")
            blocked_attrs = _DANGEROUS_ATTR_CALLS.get(node.module, frozenset())
            if blocked_attrs:
                for alias in node.names:
                    if alias.name == "*" or alias.name in blocked_attrs:
                        self.warnings.append(
                            f"Dangerous import: from {node.module} import {alias.name} "
                            f"at line {node.lineno}"
                        )
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:  # noqa: N802
        if node.attr in _DANGEROUS_DUNDER:
            self.warnings.append(f"Dangerous attribute access: {node.attr} at line {node.lineno}")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:  # noqa: N802
        if node.id in _DANGEROUS_DUNDER:
            self.warnings.append(f"Dangerous name access: {node.id} at line {node.lineno}")
        self.generic_visit(node)


def is_safe_python_code(code: str) -> tuple[bool, str]:
    """AST-based scan for dangerous patterns in training scripts.

    .. warning::

        This is a **best-effort** filter. It catches common dangerous patterns
        via AST walking but is bypassable (e.g. ``getattr`` indirection) and
        must **not** be relied upon as a security boundary. The script runs
        with full privileges inside the training pod.

    **Flagged patterns** (via AST, not substring matching):

    - Calls: ``eval``, ``exec``, ``compile``, ``__import__``; ``getattr``/``setattr``/``delattr``
      only when the attribute name is a literal dangerous dunder (e.g. ``"__globals__"``)
    - Module calls: ``os.system``, ``os.popen``, ``subprocess.*``, ``shutil.rmtree``
    - Imports: ``ctypes``, ``socket``
    - Dunder access: ``__builtins__``, ``__subclasses__``, ``__globals__``, ``__code__``

    Standard ML imports (``os``, ``torch``, ``transformers``) are allowed.

    Returns:
        ``(is_safe, reason)`` — reason lists the first flagged pattern or ``"OK"``.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"Syntax error: {e}"

    visitor = _ScriptSafetyVisitor()
    visitor.visit(tree)

    if visitor.warnings:
        return False, "; ".join(visitor.warnings)

    return True, "OK"


def truncate_log_output(output: str, max_length: int = 10000) -> str:
    """Truncate log output to a safe length for MCP responses.

    Keeps the tail. Callers pass the most recent slice of a workload's log,
    where a failure lands, so cutting from the front drops the part worth
    reading.
    """
    # A zero limit would slice as output[-0:], which is the whole log.
    if max_length < 1:
        raise ValueError(f"max_length must be >= 1, got {max_length}")
    if len(output) > max_length:
        output = f"... (truncated, {len(output)} total chars)\n" + output[-max_length:]
    return output


def validate_resource_limits(
    cpu: str | None,
    memory: str | None,
    gpu: int | None,
) -> ToolError | None:
    """Validate resource limit specifications."""
    if cpu:
        if not re.match(r"^\d+(\.\d+)?m?$", cpu):
            return ToolError(
                error="Invalid CPU format (use '100m', '1', or '0.5')",
                error_code=ErrorCode.VALIDATION_ERROR,
            )

    if memory:
        if not re.match(r"^\d+(Ki|Mi|Gi|Ti)?$", memory):
            return ToolError(
                error="Invalid memory format (use '256Mi' or '1Gi')",
                error_code=ErrorCode.VALIDATION_ERROR,
            )

    if gpu is not None and gpu < 0:
        return ToolError(
            error="GPU count cannot be negative",
            error_code=ErrorCode.VALIDATION_ERROR,
        )

    return None


MAX_SCRIPT_SIZE = 1_000_000  # 1 MB
MAX_PACKAGES = 50
MAX_NODES = 100
MAX_GPU_PER_NODE = 16
MAX_BATCH_SIZE = 1024
MAX_EPOCHS = 1_000
MAX_LORA_RANK = 256


def validate_training_bounds(
    *,
    batch_size: int | None = None,
    epochs: int | None = None,
    num_nodes: int | None = None,
    gpu_per_node: int | None = None,
    lora_rank: int | None = None,
    lora_alpha: int | None = None,
    lora_dropout: float | None = None,
    script: str | None = None,
    packages: list[str] | None = None,
) -> ToolError | None:
    """Validate training parameter bounds. Returns ToolError on violation, None if OK."""
    checks: list[tuple[str, int | None, int, int]] = [
        ("batch_size", batch_size, 1, MAX_BATCH_SIZE),
        ("epochs", epochs, 1, MAX_EPOCHS),
        ("num_nodes", num_nodes, 1, MAX_NODES),
        ("gpu_per_node", gpu_per_node, 0, MAX_GPU_PER_NODE),
        ("lora_rank", lora_rank, 1, MAX_LORA_RANK),
        ("lora_alpha", lora_alpha, 1, MAX_LORA_RANK * 4),
    ]
    for name, value, lo, hi in checks:
        if value is not None and not (lo <= value <= hi):
            return ToolError(
                error=f"{name} must be between {lo} and {hi}, got {value}",
                error_code=ErrorCode.VALIDATION_ERROR,
            )

    if lora_dropout is not None and not (0.0 <= lora_dropout <= 1.0):
        return ToolError(
            error=f"lora_dropout must be between 0.0 and 1.0, got {lora_dropout}",
            error_code=ErrorCode.VALIDATION_ERROR,
        )

    if script is not None and not script.strip():
        return ToolError(
            error="Script cannot be empty",
            error_code=ErrorCode.VALIDATION_ERROR,
        )

    if script is not None and len(script) > MAX_SCRIPT_SIZE:
        return ToolError(
            error=f"Script too large ({len(script)} bytes, max {MAX_SCRIPT_SIZE})",
            error_code=ErrorCode.VALIDATION_ERROR,
        )

    if packages is not None and len(packages) > MAX_PACKAGES:
        return ToolError(
            error=f"Too many packages ({len(packages)}, max {MAX_PACKAGES})",
            error_code=ErrorCode.VALIDATION_ERROR,
        )

    return None


_SENSITIVE_EXACT = {
    "token",
    "hf_token",
    "access_token",
    "secret_access_key",
    "s3_secret_access_key",
}
_SENSITIVE_SUBSTRINGS = {
    "password",
    "secret",
    "credential",
    "authorization",
    "bearer",
    "kubeconfig",
    "sa_token",
    "private_key",
    "certificate",
    "client_cert",
    "tls_cert",
    "tls_key",
}
_SAFE_KEYS = {"public_key", "keyword", "key_format", "key_name"}


def is_sensitive_key(key: str) -> bool:
    """Return True when a key names a credential, e.g. ``api_key`` or ``accessToken``.

    Shared with free-text log redaction so both paths agree on what is sensitive.
    """
    k = key.lower()
    if k in _SAFE_KEYS:
        return False
    return (
        k in _SENSITIVE_EXACT
        or any(s in k for s in _SENSITIVE_SUBSTRINGS)
        or k.endswith("_key")
        or k.endswith("token")
    )


def mask_sensitive_data(data: dict[str, Any]) -> dict[str, Any]:
    """Mask sensitive fields in data for logging."""
    result: dict[str, Any] = {}

    for k, v in data.items():
        if k.lower() in _SAFE_KEYS:
            result[k] = v
        elif is_sensitive_key(k):
            result[k] = "***"
        elif isinstance(v, dict):
            result[k] = mask_sensitive_data(v)
        elif isinstance(v, list):
            result[k] = [mask_sensitive_data(i) if isinstance(i, dict) else i for i in v]
        else:
            result[k] = v

    return result
