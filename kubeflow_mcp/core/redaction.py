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

"""Redact secret-shaped strings in tool results before they reach the model.

Tool inputs and the audit log are already masked. Results are not: a training
pod that prints ``HF_TOKEN=...`` or a DB URL with a password would otherwise be
returned to the model verbatim by ``get_training_logs``.

Matching is best-effort defense in depth, not a guarantee. Unknown token formats
pass through, and it cannot replace keeping secrets out of workload output.
"""

from __future__ import annotations

import re
from typing import Any

from kubeflow_mcp.core.logging import _redact_text

# shortcut: fixed token shapes, not a scanner rule set; extend when a provider is missed.
# Runs before _redact_text, which would otherwise eat the "-----BEGIN" of a labelled key.
# The body may not contain another BEGIN, so an unclosed marker scans only up to the next one.
_PEM = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----(?:(?!-----BEGIN ).)*?-----END [A-Z ]*PRIVATE KEY-----",
    re.S,
)

_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # Password inside a URL: scheme://user:password@host -> scheme://user:***@host.
    # User may be empty (redis://:pw@host); the password may hold "@" and runs to the last
    # "@" before a / ? # or space, so a later "@" in a query is not read as credentials.
    (re.compile(r"(?<=://)([^/\s:@?#]*):[^/\s?#]+@"), r"\1:***@"),
    (re.compile(r"\b(?:hf|gh[pousr])_[A-Za-z0-9]{16,}"), "***"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"), "***"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"), "***"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "***"),
    (re.compile(r"\beyJ[\w-]+\.[\w-]+\.[\w-]+"), "***"),  # JWT
]


def redact_text(text: str) -> str:
    """Mask ``KEY=value`` pairs with sensitive keys, then known secret shapes."""
    text = _redact_text(_PEM.sub("***", text))
    for pattern, repl in _PATTERNS:
        text = pattern.sub(repl, text)
    return text


def redact_result(value: Any) -> Any:
    """Return ``value`` with every string redacted, recursing into dicts and lists.

    Only strings change; keys, numbers and structure are left alone so tool
    result shapes stay valid.
    """
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {k: redact_result(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_result(v) for v in value]
    if isinstance(value, tuple):
        return tuple(redact_result(v) for v in value)
    return value
