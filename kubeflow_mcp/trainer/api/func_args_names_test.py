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

"""func_args keys must be valid Python parameter names (run_custom_training)."""

from typing import Any
from unittest.mock import patch

import pytest
from tests.common import VALIDATION_ERROR

from kubeflow_mcp.common.types import ToolError
from kubeflow_mcp.trainer.api import training

PATCH_CLIENT = "kubeflow_mcp.trainer.api.training._get_client"
PATCH_NS_CHECK = "kubeflow_mcp.trainer.api.training.check_namespace_allowed"


@pytest.mark.parametrize(
    "key",
    [
        "1bad",
        "has-dash",
        "has space",
        "def",
        "import",
        "",
        "a.b",
        "name!",
        "__debug__",
        "__ｄｅｂｕｇ__",
        # NFKC changes these, so they would not name the parameter they spell.
        "ⓐ",
        "ｌｒ",
        "ﬁle",
    ],
)
def test_validate_func_args_rejects_non_identifier_keys(key: str) -> None:
    err = training._validate_func_args({key: 1})
    assert isinstance(err, ToolError)
    assert "parameter name" in err.error


@pytest.mark.parametrize(
    ("args", "rejected"),
    [({"a": 1, "ａ": 2}, "'ａ'"), ({"ﬁle": 1, "file": 2}, "'ﬁle'")],
)
def test_validate_func_args_rejects_keys_that_normalize_to_another_key(
    args: dict[str, int], rejected: str
) -> None:
    err = training._validate_func_args(args)
    assert isinstance(err, ToolError)
    assert rejected in err.error


@pytest.mark.parametrize(
    "args", [None, {}, {"lr": 0.1}, {"epochs": 3, "warmup_steps": 100}, {"café": 1}]
)
def test_validate_func_args_accepts_valid(args: dict[str, Any] | None) -> None:
    assert training._validate_func_args(args) is None


def test_validate_func_args_rejects_non_dict() -> None:
    assert isinstance(training._validate_func_args([("lr", 1)]), ToolError)


@pytest.mark.parametrize("key", ["has space", "__debug__", "__ｄｅｂｕｇ__", "ｌｒ"])
def test_make_train_func_refuses_non_identifier_key(key: str) -> None:
    with pytest.raises(ValueError, match="parameter name"):
        training._make_train_func("pass", func_args={key: 1})


def test_make_train_func_still_builds_for_valid_keys() -> None:
    fn = training._make_train_func("return lr", func_args={"lr": 0.1})
    assert callable(fn)


@pytest.mark.parametrize("confirmed", [False, True], ids=["preview", "submit"])
@pytest.mark.parametrize(
    "func_args",
    [{"a=1); #": 1}, {"ｌｒ": 0.1}, {"ﬁle": 1, "file": 2}],
    ids=["not-an-identifier", "fullwidth", "nfkc-collision"],
)
def test_run_custom_training_rejects_bad_keys(func_args: dict[str, Any], confirmed: bool) -> None:
    """The tool rejects bad keys on preview and submit, before any cluster call."""
    with (
        patch(PATCH_NS_CHECK, return_value=None) as mock_ns_check,
        patch(PATCH_CLIENT) as mock_client,
    ):
        result = training.run_custom_training(
            script="def train(lr=None, file=None):\n    print(lr, file)\n",
            runtime="torch-distributed",
            func_args=func_args,
            confirmed=confirmed,
        )

    assert result["success"] is False
    assert result["error_code"] == VALIDATION_ERROR
    assert "parameter name" in result["error"]
    mock_ns_check.assert_not_called()
    mock_client.assert_not_called()
