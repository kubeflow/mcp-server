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

"""Tests for core/security.py — validation, AST safety, masking."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from tests.common import FAILED, SUCCESS, TestCase, assert_test_case

from kubeflow_mcp.core.security import (
    _SAFE_KEYS,
    _SENSITIVE_EXACT,
    _SENSITIVE_SUBSTRINGS,
    is_safe_python_code,
    is_sensitive_key,
    mask_sensitive_data,
    truncate_log_output,
    validate_image_reference,
    validate_k8s_name,
    validate_k8s_subdomain_name,
    validate_namespace,
    validate_resource_limits,
    validate_runtime_name,
    validate_training_bounds,
)

# ─── K8s name validation ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid lowercase name",
            expected_status=SUCCESS,
            config={"name": "train-gemma-abc"},
        ),
        TestCase(
            name="empty name rejected",
            expected_status=FAILED,
            config={"name": ""},
        ),
        TestCase(
            name="too long name rejected",
            expected_status=FAILED,
            config={"name": "a" * 64},
        ),
        TestCase(
            name="uppercase rejected",
            expected_status=FAILED,
            config={"name": "TrainJob"},
        ),
        TestCase(
            name="starts with hyphen rejected",
            expected_status=FAILED,
            config={"name": "-bad-name"},
        ),
        TestCase(
            name="path traversal attempt rejected",
            expected_status=FAILED,
            config={"name": "../../etc"},
        ),
        TestCase(
            name="single character name",
            expected_status=SUCCESS,
            config={"name": "a"},
        ),
        TestCase(
            name="max length name",
            expected_status=SUCCESS,
            config={"name": "a" * 63},
        ),
        TestCase(
            name="ends with hyphen rejected",
            expected_status=FAILED,
            config={"name": "test-name-"},
        ),
    ],
)
def test_validate_k8s_name(test_case):
    assert_test_case(test_case, validate_k8s_name)


def test_validate_k8s_name_custom_field():
    err = validate_k8s_name("", field="runtime")
    assert "runtime" in err.error


def test_validate_namespace_delegates():
    assert validate_namespace("default") is None
    err = validate_namespace("Bad_NS")
    assert err is not None


@patch("kubeflow_mcp.core.policy.get_allowed_namespaces", return_value={"default", "kube-system"})
def test_check_namespace_allowed_with_policy_allowing(mock_get_allowed):
    from kubeflow_mcp.core.security import check_namespace_allowed

    assert check_namespace_allowed("default") is None


@patch("kubeflow_mcp.core.policy.get_allowed_namespaces", return_value={"default"})
def test_check_namespace_allowed_with_policy_denying(mock_get_allowed):
    from kubeflow_mcp.core.security import check_namespace_allowed

    err = check_namespace_allowed("kube-system")
    assert err is not None
    assert "not allowed by policy" in err.error


@pytest.mark.parametrize("namespace", ["Bad_NS!", "has space", "UPPER", "", "a" * 64])
@patch("kubeflow_mcp.core.policy.get_allowed_namespaces", return_value=None)
def test_check_namespace_allowed_rejects_malformed_namespace_without_policy(
    mock_get_allowed, namespace
):
    """With no allowlist the policy check passes anything, so the format check must not."""
    from kubeflow_mcp.core.security import check_namespace_allowed

    err = check_namespace_allowed(namespace)
    assert err is not None
    assert err.error_code == "VALIDATION_ERROR"
    assert "namespace" in err.error


@patch("kubeflow_mcp.core.policy.get_allowed_namespaces", return_value=None)
def test_check_namespace_allowed_accepts_valid_namespace_without_policy(mock_get_allowed):
    from kubeflow_mcp.core.security import check_namespace_allowed

    assert check_namespace_allowed("team-a") is None
    assert check_namespace_allowed(None) is None


@patch("kubeflow_mcp.common.utils.get_trainer_effective_namespace", return_value="kubeflow")
@patch("kubeflow_mcp.core.policy.get_allowed_namespaces", return_value={"kubeflow"})
def test_check_namespace_allowed_with_none_resolving_to_default(mock_get_allowed, mock_get_eff):
    from kubeflow_mcp.core.security import check_namespace_allowed

    assert check_namespace_allowed(None) is None


@patch(
    "kubeflow_mcp.common.utils.get_trainer_effective_namespace",
    side_effect=Exception("Failed to load kubeconfig"),
)
@patch("kubeflow_mcp.core.policy.get_allowed_namespaces", return_value={"kubeflow"})
def test_check_namespace_allowed_fail_closed_on_resolution_error(mock_get_allowed, mock_get_eff):
    from kubeflow_mcp.core.security import check_namespace_allowed

    err = check_namespace_allowed(None)
    assert err is not None
    assert "Cannot resolve effective namespace" in err.error


# ─── Resource limits validation ─────────────────────────────────────────────


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid cpu millis",
            expected_status=SUCCESS,
            config={"cpu": "100m", "memory": None, "gpu": None},
        ),
        TestCase(
            name="valid cpu cores",
            expected_status=SUCCESS,
            config={"cpu": "4", "memory": None, "gpu": None},
        ),
        TestCase(
            name="valid memory",
            expected_status=SUCCESS,
            config={"cpu": None, "memory": "256Mi", "gpu": None},
        ),
        TestCase(
            name="all None is valid",
            expected_status=SUCCESS,
            config={"cpu": None, "memory": None, "gpu": None},
        ),
        TestCase(
            name="invalid cpu format",
            expected_status=FAILED,
            config={"cpu": "4cores", "memory": None, "gpu": None},
        ),
        TestCase(
            name="invalid memory format",
            expected_status=FAILED,
            config={"cpu": None, "memory": "256MB", "gpu": None},
        ),
        TestCase(
            name="negative gpu rejected",
            expected_status=FAILED,
            config={"cpu": None, "memory": None, "gpu": -1},
        ),
    ],
)
def test_validate_resource_limits(test_case):
    assert_test_case(test_case, validate_resource_limits)


# ─── Training bounds validation ──────────────────────────────────────────────


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="valid bounds",
            expected_status=SUCCESS,
            config={"batch_size": 32, "epochs": 10},
        ),
        TestCase(
            name="batch_size too large",
            expected_status=FAILED,
            config={"batch_size": 2048},
        ),
        TestCase(
            name="batch_size zero",
            expected_status=FAILED,
            config={"batch_size": 0},
        ),
        TestCase(
            name="epochs too large",
            expected_status=FAILED,
            config={"epochs": 5000},
        ),
        TestCase(
            name="lora_dropout out of range",
            expected_status=FAILED,
            config={"lora_dropout": 1.5},
        ),
        TestCase(
            name="empty script rejected",
            expected_status=FAILED,
            config={"script": "   "},
        ),
        TestCase(
            name="too many packages",
            expected_status=FAILED,
            config={"packages": ["pkg"] * 51},
        ),
        TestCase(
            name="script too large",
            expected_status=FAILED,
            config={"script": "x" * 1_000_001},
        ),
        TestCase(
            name="batch_size exact lower boundary",
            expected_status=SUCCESS,
            config={"batch_size": 1},
        ),
        TestCase(
            name="batch_size exact upper boundary",
            expected_status=SUCCESS,
            config={"batch_size": 1024},
        ),
        TestCase(
            name="lora_rank lower boundary",
            expected_status=SUCCESS,
            config={"lora_rank": 1},
        ),
        TestCase(
            name="lora_rank upper boundary",
            expected_status=SUCCESS,
            config={"lora_rank": 256},
        ),
        TestCase(
            name="num_nodes lower boundary",
            expected_status=SUCCESS,
            config={"num_nodes": 1},
        ),
        TestCase(
            name="num_nodes upper boundary",
            expected_status=SUCCESS,
            config={"num_nodes": 100},
        ),
        TestCase(
            name="gpu_per_node lower boundary",
            expected_status=SUCCESS,
            config={"gpu_per_node": 0},
        ),
        TestCase(
            name="gpu_per_node upper boundary",
            expected_status=SUCCESS,
            config={"gpu_per_node": 16},
        ),
    ],
)
def test_validate_training_bounds(test_case):
    result = validate_training_bounds(**test_case.config)
    if test_case.expected_status == SUCCESS:
        assert result is None
    else:
        assert result is not None


# ─── Script safety (AST) ────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="safe ML script",
            expected_status=SUCCESS,
            config={
                "code": (
                    "import torch\n"
                    "from transformers import AutoModelForCausalLM\n"
                    'model = AutoModelForCausalLM.from_pretrained("bert-base")\n'
                )
            },
        ),
        TestCase(
            name="detects eval",
            expected_status=FAILED,
            config={"code": "eval('1+1')"},
            expected_output="eval",
        ),
        TestCase(
            name="detects exec",
            expected_status=FAILED,
            config={"code": "exec('import os')"},
            expected_output="exec",
        ),
        TestCase(
            name="detects os.system",
            expected_status=FAILED,
            config={"code": "import os\nos.system('rm -rf /')"},
            expected_output="os.system",
        ),
        TestCase(
            name="detects subprocess",
            expected_status=FAILED,
            config={"code": "import subprocess\nsubprocess.run(['ls'])"},
            expected_output="subprocess",
        ),
        TestCase(
            name="detects ctypes import",
            expected_status=FAILED,
            config={"code": "import ctypes"},
            expected_output="ctypes",
        ),
        TestCase(
            name="detects dunder access",
            expected_status=FAILED,
            config={"code": "x.__builtins__"},
            expected_output="__builtins__",
        ),
        TestCase(
            name="syntax error caught",
            expected_status=FAILED,
            config={"code": "def (invalid"},
            expected_output="Syntax error",
        ),
        TestCase(
            name="detects __import__ direct call",
            expected_status=FAILED,
            config={"code": "__import__('os')"},
            expected_output="__import__",
        ),
        TestCase(
            name="detects compile() call",
            expected_status=FAILED,
            config={"code": "compile('print(\"Hello\")', '', 'exec')"},
            expected_output="compile",
        ),
        TestCase(
            name="detects shutil.rmtree",
            expected_status=FAILED,
            config={"code": "import shutil\nshutil.rmtree('/')"},
            expected_output="shutil.rmtree",
        ),
        TestCase(
            name="detects socket import",
            expected_status=FAILED,
            config={"code": "import socket"},
            expected_output="socket",
        ),
        TestCase(
            name="detects from ctypes import",
            expected_status=FAILED,
            config={"code": "from ctypes import cdll"},
            expected_output="ctypes",
        ),
        TestCase(
            name="detects __subclasses__ dunder access",
            expected_status=FAILED,
            config={"code": "object.__subclasses__()"},
            expected_output="__subclasses__",
        ),
        TestCase(
            name="__builtins__ name access is caught",
            expected_status=FAILED,
            config={"code": "getattr(__builtins__, 'ev' + 'al')('1+1')"},
            expected_output="__builtins__",
        ),
        TestCase(
            name="known limitation: getattr with a computed dunder name is not caught",
            expected_status=SUCCESS,
            config={"code": "getattr(().__class__.__base__, '__subcl' + 'asses__')()"},
        ),
        TestCase(
            name="getattr with dangerous dunder literal string is caught",
            expected_status=FAILED,
            config={"code": "getattr(obj, '__subclasses__')"},
            expected_output="getattr",
        ),
        TestCase(
            name="setattr with dangerous dunder literal string is caught",
            expected_status=FAILED,
            config={"code": "setattr(obj, '__builtins__', None)"},
            expected_output="setattr",
        ),
        TestCase(
            name="detects aliased subprocess.run call",
            expected_status=FAILED,
            config={"code": "import subprocess as sp\nsp.run(['id'])"},
            expected_output="subprocess.run",
        ),
        TestCase(
            name="detects aliased os.system call",
            expected_status=FAILED,
            config={"code": "import os as o\no.system('id')"},
            expected_output="os.system",
        ),
        TestCase(
            name="detects aliased shutil.rmtree call",
            expected_status=FAILED,
            config={"code": "import shutil as sh\nsh.rmtree('/')"},
            expected_output="shutil.rmtree",
        ),
        TestCase(
            name="allows safe call on aliased os module",
            expected_status=SUCCESS,
            config={"code": "import os as o\no.getenv('HOME')"},
        ),
        TestCase(
            name="detects from os import system",
            expected_status=FAILED,
            config={"code": "from os import system\nsystem('id')"},
            expected_output="from os import system",
        ),
        TestCase(
            name="detects from subprocess import Popen with alias",
            expected_status=FAILED,
            config={"code": "from subprocess import Popen as P\nP(['id'])"},
            expected_output="from subprocess import Popen",
        ),
        TestCase(
            name="detects from shutil import rmtree",
            expected_status=FAILED,
            config={"code": "from shutil import rmtree\nrmtree('/')"},
            expected_output="from shutil import rmtree",
        ),
        TestCase(
            name="allows safe from os import path",
            expected_status=SUCCESS,
            config={"code": "from os import path\npath.join('a', 'b')"},
        ),
        TestCase(
            name="ignores relative from-import matching stdlib name",
            expected_status=SUCCESS,
            config={"code": "from .os import system\nsystem()"},
        ),
        TestCase(
            name="function parameter shadows outer module alias",
            expected_status=SUCCESS,
            config={
                "code": "import subprocess as runner\ndef train(runner):\n    return runner.run()"
            },
        ),
        TestCase(
            name="function-local alias does not leak to outer scope",
            expected_status=SUCCESS,
            config={"code": "def helper():\n    import subprocess as sp\nsp.run()"},
        ),
        TestCase(
            name="later plain import overrides earlier alias on same name",
            expected_status=FAILED,
            config={"code": "import subprocess as os\nimport os\nos.system('id')"},
            expected_output="os.system",
        ),
        TestCase(
            name="detects wildcard from os import *",
            expected_status=FAILED,
            config={"code": "from os import *\nsystem('id')"},
            expected_output="from os import *",
        ),
        TestCase(
            name="detects wildcard from subprocess import *",
            expected_status=FAILED,
            config={"code": "from subprocess import *\nPopen(['id'])"},
            expected_output="from subprocess import *",
        ),
        TestCase(
            name="from-import shadows earlier module alias on same local name",
            expected_status=SUCCESS,
            config={
                "code": (
                    "import subprocess as runner\n"
                    "from asyncio import runners as runner\n"
                    "runner.run()"
                )
            },
        ),
        TestCase(
            name="class-body import does not overwrite enclosing alias",
            expected_status=FAILED,
            config={
                "code": ("import os\nclass Settings:\n    import subprocess as os\nos.system('id')")
            },
            expected_output="os.system",
        ),
        TestCase(
            name="class-body alias is not inherited by method scope",
            expected_status=SUCCESS,
            config={
                "code": (
                    "class Settings:\n"
                    "    import subprocess as runner\n"
                    "    def start(self, obj):\n"
                    "        return runner.run()"
                )
            },
        ),
        TestCase(
            name="function default expression evaluates in enclosing scope",
            expected_status=FAILED,
            config={
                "code": ("import os as runner\ndef train(runner=runner.system('id')):\n    pass")
            },
            expected_output="os.system",
        ),
        TestCase(
            name="conditional alias rebinding preserves canonical module check",
            expected_status=FAILED,
            config={"code": ("import os\nif False:\n    import subprocess as os\nos.system('id')")},
            expected_output="os.system",
        ),
    ],
)
def test_is_safe_python_code(test_case):
    safe, reason = is_safe_python_code(test_case.config["code"])
    if test_case.expected_status == SUCCESS:
        assert safe is True
        assert reason == "OK"
    else:
        assert safe is False
        if test_case.expected_output:
            assert test_case.expected_output in reason


# ─── Sensitive data masking ──────────────────────────────────────────────────


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="masks hf_token",
            config={"data": {"hf_token": "hf_abc123"}, "key": "hf_token", "expected": "***"},
        ),
        TestCase(
            name="masks password substring",
            config={"data": {"db_password": "secret123"}, "key": "db_password", "expected": "***"},
        ),
        TestCase(
            name="preserves public_key (safe key)",
            config={
                "data": {"public_key": "ssh-rsa ..."},
                "key": "public_key",
                "expected": "ssh-rsa ...",
            },
        ),
        TestCase(
            name="preserves keyword (safe key)",
            config={"data": {"keyword": "train"}, "key": "keyword", "expected": "train"},
        ),
        TestCase(
            name="preserves normal keys",
            config={"data": {"model": "gemma"}, "key": "model", "expected": "gemma"},
        ),
        TestCase(
            name="masks _token suffix",
            config={"data": {"auth_token": "tok123"}, "key": "auth_token", "expected": "***"},
        ),
        TestCase(
            name="masks _key suffix",
            config={"data": {"api_key": "key123"}, "key": "api_key", "expected": "***"},
        ),
    ],
)
def test_mask_sensitive_data(test_case):
    result = mask_sensitive_data(test_case.config["data"])
    assert result[test_case.config["key"]] == test_case.config["expected"]


@pytest.mark.parametrize("key", sorted(_SENSITIVE_EXACT))
def test_mask_all_sensitive_exact_keys(key):
    assert mask_sensitive_data({key: "x"})[key] == "***"


@pytest.mark.parametrize("substring", sorted(_SENSITIVE_SUBSTRINGS))
def test_mask_all_sensitive_substrings(substring):
    key = f"my_{substring}_field"
    assert mask_sensitive_data({key: "x"})[key] == "***"


@pytest.mark.parametrize("key", sorted(_SAFE_KEYS))
def test_preserve_all_safe_keys(key):
    assert mask_sensitive_data({key: "x"})[key] == "x"


def test_mask_sensitive_data_recurses_into_nested_dicts():
    result = mask_sensitive_data({"config": {"secret_key": "x"}})
    assert result["config"]["secret_key"] == "***"


def test_mask_sensitive_data_recurses_into_lists():
    result = mask_sensitive_data({"items": [{"hf_token": "x"}, {"model": "y"}]})
    assert result["items"][0]["hf_token"] == "***"
    assert result["items"][1]["model"] == "y"


def test_mask_sensitive_data_masks_sensitive_exact_fields() -> None:
    """Regression from main: bare token / api_token / S3 secret keys must mask."""
    data = {
        "model": "llama",
        "token": "ghp_xxxxxxxxxxxx",
        "hf_token": "hf_secret",
        "access_token": "at_secret",
        "secret_access_key": "sak_secret",
        "s3_secret_access_key": "s3_secret",
        "api_token": "api_secret",
    }
    assert mask_sensitive_data(data) == {
        "model": "llama",
        "token": "***",
        "hf_token": "***",
        "access_token": "***",
        "secret_access_key": "***",
        "s3_secret_access_key": "***",
        "api_token": "***",
    }


# ─── Log truncation ──────────────────────────────────────────────────────────


def test_truncate_short_output_unchanged():
    assert truncate_log_output("hello") == "hello"


def test_truncate_keeps_tail():
    output = "start-of-log\n" + "filler\n" * 500 + "fatal error at the end"
    result = truncate_log_output(output, max_length=100)
    assert result.endswith("fatal error at the end")
    assert "start-of-log" not in result


def test_truncate_one_over_limit_drops_first_char():
    assert truncate_log_output("axxxxx", max_length=5) == "... (truncated, 6 total chars)\nxxxxx"


def test_truncate_smallest_max_length_keeps_last_char():
    assert truncate_log_output("abc", max_length=1) == "... (truncated, 3 total chars)\nc"


@pytest.mark.parametrize("max_length", [0, -1])
def test_truncate_rejects_non_positive_max_length(max_length):
    with pytest.raises(ValueError, match="max_length must be >= 1"):
        truncate_log_output("some log line", max_length=max_length)


def test_truncate_long_output():
    result = truncate_log_output("x" * 20000, max_length=100)
    assert len(result) < 20000
    assert "truncated" in result


def test_truncate_exact_boundary():
    assert truncate_log_output("x" * 100, max_length=100) == "x" * 100


def test_is_sensitive_key_safe_keys():
    assert is_sensitive_key("keyword") is False
    assert is_sensitive_key("public_key") is False
    assert is_sensitive_key("secret") is True


class TestValidateK8sNameTrailingNewline:
    """`re.match` with `$` accepts a trailing newline; names must be rejected."""

    @pytest.mark.parametrize("name", ["job\n", "my-job\n", "job\r\n"])
    def test_rejects_trailing_newline(self, name):
        err = validate_k8s_name(name)
        assert err is not None
        assert err.error_code == "VALIDATION_ERROR"


class TestValidateRuntimeName:
    """Runtime names are K8s object names, so dots are legal."""

    @pytest.mark.parametrize(
        "name",
        ["torchtune-llama3.2-1b", "torchtune-qwen2.5-1.5b", "torch-distributed", "r1", "a.b.c"],
    )
    def test_accepts_valid_runtime_names(self, name):
        assert validate_runtime_name(name) is None

    @pytest.mark.parametrize(
        "name",
        [
            "",
            "   ",
            "UPPER",
            "under_score",
            "has space",
            "../escape",
            "a/b",
            "-lead",
            "trail-",
            ".dotfirst",
            "dotlast.",
            "a..b",
        ],
    )
    def test_rejects_invalid_runtime_names(self, name):
        err = validate_runtime_name(name)
        assert err is not None
        assert err.error_code == "VALIDATION_ERROR"

    def test_rejects_name_over_253_chars(self):
        assert validate_runtime_name("a" * 254) is not None

    def test_accepts_name_at_253_chars(self):
        name = ".".join(["a" * 63, "a" * 63, "a" * 62, "a" * 62])
        assert len(name) == 253
        assert validate_runtime_name(name) is None

    @pytest.mark.parametrize(
        "name",
        [
            "a" * 64,
            "a" * 64 + ".b",
            "b." + "a" * 64,
            ".".join(["a" * 64] * 2),
        ],
    )
    def test_rejects_label_over_63_chars(self, name):
        """RFC 1123 caps each label at 63, independently of the 253 total."""
        err = validate_runtime_name(name)
        assert err is not None
        assert err.error_code == "VALIDATION_ERROR"

    @pytest.mark.parametrize(
        "name",
        ["runtime\n", "torchtune-llama3.2-1b\n", "runtime\r\n", "runtime\n\n"],
    )
    def test_rejects_trailing_newline(self, name):
        """`$` matches before a trailing newline, so the pattern needs fullmatch."""
        err = validate_runtime_name(name)
        assert err is not None
        assert err.error_code == "VALIDATION_ERROR"

    def test_accepts_label_at_63_chars(self):
        assert validate_runtime_name("a" * 63) is None
        assert validate_runtime_name(".".join(["a" * 63] * 3)) is None


class TestValidateK8sSubdomainName:
    """Shared DNS-subdomain check, used for runtime and ServiceAccount names."""

    @pytest.mark.parametrize("name", ["default", "trainer.sa-1", "a" * 63, "a.b." + "c" * 63])
    def test_accepts_valid_names(self, name):
        assert validate_k8s_subdomain_name(name, "service_account_name") is None

    @pytest.mark.parametrize(
        "name",
        ["", "INVALID_NAME", "bad service account", "sa/name", "a" * 254, "a" * 64 + ".b"],
    )
    def test_rejects_invalid_names(self, name):
        err = validate_k8s_subdomain_name(name, "service_account_name")
        assert err is not None
        assert err.error_code == "VALIDATION_ERROR"
        assert "service_account_name" in err.error


_SHA256 = "sha256:" + "a" * 64


class TestValidateImageReference:
    """Only clearly malformed references are rejected, so real images keep working."""

    @pytest.mark.parametrize(
        "image",
        [
            "nginx",
            "ghcr.io/kubeflow/mcp-server:latest",
            "localhost:5000/img:tag",
            "registry.example.com:5000/a/b/c:tag",
            f"img@{_SHA256}",
            f"img:tag@{_SHA256}",
            "a/b_c.d-e:tag",
            "MyRegistry.io/app:1",
            "pytorch/pytorch:2.0",
        ],
    )
    def test_accepts_valid_references(self, image):
        assert validate_image_reference(image) is None

    def test_none_is_valid(self):
        assert validate_image_reference(None) is None

    @pytest.mark.parametrize(
        "image",
        [
            "",
            "   ",
            "not a valid image!!",
            "img!!",
            "img:",
            "img::double",
            "-leading/x",
            "/img",
            "a//b",
            "img/",
            "img@",
            "img@sha256",
            f"@{_SHA256}",
            ":tag",
        ],
    )
    def test_rejects_malformed_references(self, image):
        err = validate_image_reference(image)
        assert err is not None
        assert err.error_code == "VALIDATION_ERROR"

    @pytest.mark.parametrize(
        "image",
        [
            "img@sha256:x",
            "img@sha256:" + "a" * 63,
            "img@sha256:" + "a" * 65,
            "img@sha256:" + "g" * 64,
        ],
    )
    def test_rejects_malformed_sha256_digest(self, image):
        err = validate_image_reference(image)
        assert err is not None
        assert err.error_code == "VALIDATION_ERROR"
        assert "SHA-256 digest" in err.error

    @pytest.mark.parametrize(
        "image",
        [
            "UPPER/image:tag",
            "Ubuntu:latest",
            "myregistry.com:5000/MyOrg/app:tag",
        ],
    )
    def test_rejects_uppercase_repository_path(self, image):
        err = validate_image_reference(image)
        assert err is not None
        assert err.error_code == "VALIDATION_ERROR"
        assert "repository path must be lowercase" in err.error

    @pytest.mark.parametrize(
        "image",
        [
            "[::1]:5000/team/image:tag",
            "[::1]/image",
            "[2001:db8::1]:5000/team/image:tag",
            "[2001:DB8::1]:5000/image:tag",
            "[::ffff:192.0.2.1]:5000/image",
            f"[::1]:5000/image@{_SHA256}",
        ],
    )
    def test_accepts_bracketed_ipv6_registry_host(self, image):
        assert validate_image_reference(image) is None

    @pytest.mark.parametrize(
        "image",
        [
            "[::1]",
            "[::1]:5000",
            "[::1]:5000:tag",
            "[]:5000/image",
            "[::1/image",
            "[::1]:port/image",
            "[not-an-ip]:5000/image",
            "[1.2.3.4]:5000/image",
            "[::1%eth0]:5000/image",
            "team/[::1]:5000/image",
            "[::1]:5000/team/[::2]/image",
        ],
    )
    def test_rejects_malformed_bracketed_registry_host(self, image):
        err = validate_image_reference(image)
        assert err is not None
        assert err.error_code == "VALIDATION_ERROR"

    def test_bracketed_ipv6_host_still_requires_lowercase_repository_path(self):
        err = validate_image_reference("[::1]:5000/Team/image:tag")
        assert err is not None
        assert "repository path must be lowercase" in err.error

    @pytest.mark.parametrize(
        "image",
        [
            "localhost:1/img",
            "localhost:80/img",
            "localhost:5000/img",
            "localhost:65535/img",
            "registry.example.com:443/img:latest",
            "10.0.0.1:8080/img:v1",
            "[::1]:5000/img",
            "[::1]:65535/img",
        ],
    )
    def test_accepts_valid_registry_port(self, image):
        assert validate_image_reference(image) is None

    @pytest.mark.parametrize(
        "image",
        [
            "localhost:0/img",
            "localhost:65536/img",
            "localhost:99999/img",
            "registry.io:abc/img",
            "registry.io:/img",
            "registry.io:123:456/img",
            "[::1]:0/img",
            "[::1]:65536/img",
            "[::1]:99999/img",
            "registry.io:" + "9" * 5000 + "/img",
        ],
    )
    def test_rejects_invalid_registry_port(self, image):
        err = validate_image_reference(image)
        assert err is not None
        assert err.error_code == "VALIDATION_ERROR"
        assert "has an invalid registry port (expected 1-65535)" in err.error
