"""func_args keys must be valid Python parameter names (run_custom_training)."""

import pytest

from kubeflow_mcp.common.types import ToolError
from kubeflow_mcp.trainer.api import training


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
    ],
)
def test_validate_func_args_rejects_non_identifier_keys(key):
    err = training._validate_func_args({key: 1})
    assert isinstance(err, ToolError)
    assert "parameter name" in err.error


@pytest.mark.parametrize("args", [None, {}, {"lr": 0.1}, {"epochs": 3, "warmup_steps": 100}])
def test_validate_func_args_accepts_valid(args):
    assert training._validate_func_args(args) is None


def test_validate_func_args_rejects_non_dict():
    assert isinstance(training._validate_func_args([("lr", 1)]), ToolError)


@pytest.mark.parametrize("key", ["has space", "__debug__", "__ｄｅｂｕｇ__"])
def test_make_train_func_refuses_non_identifier_key(key):
    with pytest.raises(ValueError, match="parameter name"):
        training._make_train_func("pass", func_args={key: 1})


def test_make_train_func_still_builds_for_valid_keys():
    fn = training._make_train_func("return lr", func_args={"lr": 0.1})
    assert callable(fn)
