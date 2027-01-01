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

"""Tests for common/failures.py — workload log failure-pattern classification."""

import pytest

from kubeflow_mcp.common.failures import FAILURE_PATTERNS, extract_failure_hint


class TestExtractFailureHint:
    """Verify every failure category, ordering rule, and no-match path."""

    @pytest.mark.parametrize(
        ("log_line", "expected_category"),
        [
            ("RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB", "OOM"),
            ("torch.OutOfMemoryError: Allocation on device 0 failed", "OOM"),
            ("RuntimeError: CUDA error: device-side assert triggered", "CUDA_ERROR"),
            ("ModuleNotFoundError: No module named 'peft'", "MISSING_MODULE"),
            ("ImportError: cannot import name 'Foo' from 'bar'", "IMPORT_ERROR"),
            (
                "FileNotFoundError: [Errno 2] No such file or directory: '/data/train.csv'",
                "FILE_NOT_FOUND",
            ),
            (
                "PermissionError: [Errno 13] Permission denied: '/.cache/huggingface/hub'",
                "HF_CACHE_WRITE_ERROR",
            ),
            ("HF_HOME is not writable: Permission denied", "HF_CACHE_WRITE_ERROR"),
            (
                "PermissionError: [Errno 13] Permission denied: '/.local/lib/python3.11'",
                "OPENSHIFT_PIP_ERROR",
            ),
            ("PermissionError: [Errno 13] Permission denied: '/mnt/secret'", "PERMISSION_ERROR"),
            ("botocore.exceptions.ClientError: Access Denied", "PERMISSION_ERROR"),
            ("ConnectionError: Failed to establish a new connection", "NETWORK_ERROR"),
            ("ConnectionRefusedError: [Errno 111] Connection refused", "NETWORK_ERROR"),
            ("ConnectionResetError: [Errno 104] Connection reset by peer", "NETWORK_ERROR"),
            ("Traceback (most recent call last):\n  File 'train.py', line 1", "PYTHON_EXCEPTION"),
        ],
    )
    def test_classifies_each_failure_category(self, log_line: str, expected_category: str) -> None:
        hint = extract_failure_hint(log_line)
        assert hint is not None
        assert hint["category"] == expected_category
        assert hint["suggestion"]

    def test_case_insensitive_matching(self) -> None:
        hint = extract_failure_hint("cuda out of memory")
        assert hint is not None
        assert hint["category"] == "OOM"

    def test_specific_patterns_precede_generic_catch_alls(self) -> None:
        # HF_CACHE_WRITE_ERROR must win over PERMISSION_ERROR.
        hf_hint = extract_failure_hint(
            "PermissionError: Permission denied accessing /.cache/huggingface"
        )
        assert hf_hint is not None
        assert hf_hint["category"] == "HF_CACHE_WRITE_ERROR"

        # OPENSHIFT_PIP_ERROR must win over PERMISSION_ERROR.
        openshift_hint = extract_failure_hint(
            "PermissionError: [Errno 13] Permission denied: '/.local/bin'"
        )
        assert openshift_hint is not None
        assert openshift_hint["category"] == "OPENSHIFT_PIP_ERROR"

        # MISSING_MODULE must win over PYTHON_EXCEPTION when both appear.
        mod_hint = extract_failure_hint(
            "Traceback (most recent call last):\nModuleNotFoundError: No module named 'datasets'"
        )
        assert mod_hint is not None
        assert mod_hint["category"] == "MISSING_MODULE"

    @pytest.mark.parametrize(
        "clean_log",
        [
            "",
            "Epoch 1/3 - loss: 0.4123 - acc: 0.8912",
            "Training completed successfully in 42.1s",
        ],
    )
    def test_returns_none_for_empty_or_clean_logs(self, clean_log: str) -> None:
        assert extract_failure_hint(clean_log) is None

    def test_all_registered_categories_have_non_empty_suggestions(self) -> None:
        assert len(FAILURE_PATTERNS) > 0
        for pattern, category, suggestion in FAILURE_PATTERNS:
            assert pattern.pattern
            assert category
            assert suggestion.strip()
