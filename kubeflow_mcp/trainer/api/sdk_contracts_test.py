"""SDK Contract Tests - Validate MCP tools against actual Kubeflow SDK APIs.

These tests ensure our MCP tool parameters and logic are compatible with
the actual Kubeflow SDK without requiring a cluster connection.

Tests validate:
- Verify SDK type instantiation (LoraConfig, TorchTuneConfig, etc.)
- Validate API signatures haven't changed
- Test MCP-to-SDK parameter conversions
- Ensure dataclass fields match our usage
"""

import builtins
import inspect
import textwrap
from dataclasses import fields
from types import SimpleNamespace
from typing import get_type_hints

import pytest
from kubeflow.trainer import TrainerClient
from kubeflow.trainer.constants import constants as trainer_constants
from kubeflow.trainer.types import types as sdk_types


class TestSDKTypeInstantiation:
    """Test that SDK types can be instantiated with MCP-provided parameters."""

    def test_lora_config_defaults(self):
        """Test LoraConfig instantiation with default values."""
        config = sdk_types.LoraConfig()

        assert config.lora_rank is None
        assert config.lora_alpha is None
        assert config.lora_dropout is None
        assert config.quantize_base is None
        assert config.use_dora is None
        assert config.apply_lora_to_mlp is None
        assert config.apply_lora_to_output is None
        assert config.lora_attn_modules == ["q_proj", "v_proj", "output_proj"]

    def test_lora_config_with_mcp_params(self):
        """Test LoraConfig with parameters our MCP tools provide."""
        config = sdk_types.LoraConfig(
            lora_rank=16,
            lora_alpha=32,
            lora_dropout=0.1,
            quantize_base=True,
            use_dora=False,
            apply_lora_to_mlp=True,
            apply_lora_to_output=False,
            lora_attn_modules=["q_proj", "k_proj", "v_proj"],
        )

        assert config.lora_rank == 16
        assert config.lora_alpha == 32
        assert config.lora_dropout == 0.1
        assert config.quantize_base is True
        assert config.use_dora is False
        assert config.apply_lora_to_mlp is True

    def test_torchtune_config_with_mcp_params(self):
        """Test TorchTuneConfig with parameters our fine_tune() provides."""
        lora = sdk_types.LoraConfig(lora_rank=8, lora_alpha=16)

        config = sdk_types.TorchTuneConfig(
            dtype=sdk_types.DataType.BF16,
            batch_size=4,
            epochs=3,
            num_nodes=2,
            peft_config=lora,
            resources_per_node={"gpu": 1, "cpu": 4, "memory": "16Gi"},
        )

        assert config.batch_size == 4
        assert config.epochs == 3
        assert config.num_nodes == 2
        assert config.dtype == sdk_types.DataType.BF16
        assert config.peft_config.lora_rank == 8

    def test_builtin_trainer_with_torchtune_config(self):
        """Test BuiltinTrainer instantiation as used by fine_tune()."""
        config = sdk_types.TorchTuneConfig(
            batch_size=4,
            epochs=2,
            peft_config=sdk_types.LoraConfig(lora_rank=8),
        )
        trainer = sdk_types.BuiltinTrainer(config=config)

        assert trainer.config.batch_size == 4
        assert trainer.config.peft_config.lora_rank == 8

    def test_custom_trainer_with_callable(self):
        """Test CustomTrainer with a callable as used by run_custom_training()."""

        def train_func():
            print("training")

        trainer = sdk_types.CustomTrainer(
            func=train_func,
            func_args={"lr": 0.001},
            num_nodes=2,
            resources_per_node={"gpu": 1},
            packages_to_install=["torch", "transformers"],
            env={"DEBUG": "1"},
        )

        assert trainer.func == train_func
        assert trainer.num_nodes == 2
        assert trainer.packages_to_install == ["torch", "transformers"]
        assert trainer.env == {"DEBUG": "1"}

    def test_custom_trainer_container(self):
        """Test CustomTrainerContainer as used by run_container_training()."""
        trainer = sdk_types.CustomTrainerContainer(
            image="pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime",
            num_nodes=2,
            resources_per_node={"gpu": 2, "cpu": 8, "memory": "32Gi"},
            env={"LEARNING_RATE": "0.001"},
        )

        assert trainer.image == "pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime"
        assert trainer.num_nodes == 2
        assert trainer.env == {"LEARNING_RATE": "0.001"}

    def test_torchtune_config_with_loss_and_dataset_preprocess(self):
        """Test TorchTuneConfig with loss and dataset preprocessing."""
        ds_config = sdk_types.TorchTuneInstructDataset(
            source=sdk_types.DataFormat.JSON,
            split="train",
            train_on_input=False,
            new_system_prompt="You are a helpful assistant.",
            column_map={"input": "question", "output": "answer"},
        )

        config = sdk_types.TorchTuneConfig(
            batch_size=4,
            epochs=1,
            loss=sdk_types.Loss.CEWithChunkedOutputLoss,
            dataset_preprocess_config=ds_config,
            resources_per_node={"gpu": 1},
        )

        assert config.loss == sdk_types.Loss.CEWithChunkedOutputLoss
        assert config.dataset_preprocess_config.source == sdk_types.DataFormat.JSON
        assert config.dataset_preprocess_config.split == "train"
        assert config.resources_per_node == {"gpu": 1}

    def test_lora_config_with_advanced_targeting(self):
        """Test LoraConfig with apply_lora_to_mlp/output and custom attn modules."""
        config = sdk_types.LoraConfig(
            lora_rank=16,
            apply_lora_to_mlp=True,
            apply_lora_to_output=False,
            lora_attn_modules=["q_proj", "k_proj", "v_proj"],
        )

        assert config.apply_lora_to_mlp is True
        assert config.apply_lora_to_output is False
        assert config.lora_attn_modules == ["q_proj", "k_proj", "v_proj"]

    def test_hf_model_initializer_with_ignore_patterns(self):
        """Test HuggingFaceModelInitializer with ignore_patterns."""
        init = sdk_types.HuggingFaceModelInitializer(
            storage_uri="hf://meta-llama/Llama-3.2-1B",
            ignore_patterns=["*.bin", "*.h5"],
            access_token="hf_token123",
        )

        assert init.ignore_patterns == ["*.bin", "*.h5"]

    def test_custom_trainer_with_func_args(self):
        """Test CustomTrainer with func_args."""
        trainer = sdk_types.CustomTrainer(
            func=lambda lr=None, epochs=None: None,
            func_args={"lr": 0.001, "epochs": 5},
        )

        assert trainer.func_args == {"lr": 0.001, "epochs": 5}

    def test_huggingface_model_initializer(self):
        """Test HuggingFaceModelInitializer with hf:// prefix."""
        init = sdk_types.HuggingFaceModelInitializer(
            storage_uri="hf://meta-llama/Llama-3.2-1B",
            access_token="hf_token123",
        )

        assert init.storage_uri == "hf://meta-llama/Llama-3.2-1B"
        assert init.access_token == "hf_token123"

    def test_huggingface_model_initializer_accepts_any_uri(self):
        """Test that HuggingFaceModelInitializer accepts arbitrary URIs (SDK 0.5.0)."""
        init = sdk_types.HuggingFaceModelInitializer(storage_uri="https://huggingface.co/model")
        assert init.storage_uri == "https://huggingface.co/model"

    def test_huggingface_dataset_initializer(self):
        """Test HuggingFaceDatasetInitializer with hf:// prefix."""
        init = sdk_types.HuggingFaceDatasetInitializer(
            storage_uri="hf://tatsu-lab/alpaca",
            access_token="hf_token123",
        )

        assert init.storage_uri == "hf://tatsu-lab/alpaca"

    def test_s3_model_initializer(self):
        """Test S3ModelInitializer for S3 data sources."""
        init = sdk_types.S3ModelInitializer(
            storage_uri="s3://my-bucket/models/llama",
            endpoint="https://s3.amazonaws.com",
            access_key_id="AKIAIOSFODNN7EXAMPLE",
            secret_access_key="secret",
            region="us-east-1",
        )

        assert init.storage_uri == "s3://my-bucket/models/llama"
        assert init.region == "us-east-1"

    def test_s3_initializer_validates_prefix(self):
        """Test that S3ModelInitializer validates s3:// prefix."""
        with pytest.raises(ValueError, match="must start with 's3://'"):
            sdk_types.S3ModelInitializer(storage_uri="gs://bucket/path")

    def test_initializer_with_hf_sources(self):
        """Test Initializer combining model and dataset sources."""
        init = sdk_types.Initializer(
            model=sdk_types.HuggingFaceModelInitializer(
                storage_uri="hf://google/gemma-2b",
                access_token="token",
            ),
            dataset=sdk_types.HuggingFaceDatasetInitializer(storage_uri="hf://tatsu-lab/alpaca"),
        )

        assert init.model.storage_uri == "hf://google/gemma-2b"
        assert init.dataset.storage_uri == "hf://tatsu-lab/alpaca"


class TestSDKAPISignatures:
    """Verify SDK API signatures match what our MCP tools expect."""

    def test_trainer_client_train_signature(self):
        """Verify TrainerClient.train() accepts our expected parameters."""
        sig = inspect.signature(TrainerClient.train)
        params = list(sig.parameters.keys())

        assert "runtime" in params
        assert "initializer" in params
        assert "trainer" in params
        assert "options" in params

    def test_trainer_client_train_accepts_string_runtime(self):
        """Verify train() accepts runtime as string (not just Runtime object)."""
        hints = get_type_hints(TrainerClient.train)
        runtime_hint = str(hints.get("runtime", ""))

        assert "str" in runtime_hint or "Runtime" in runtime_hint

    def test_trainer_client_list_jobs_signature(self):
        """Verify list_jobs() takes optional Runtime (not a runtime name string)."""
        sig = inspect.signature(TrainerClient.list_jobs)
        params = list(sig.parameters.keys())

        assert "runtime" in params
        hints = get_type_hints(TrainerClient.list_jobs)
        assert hints.get("runtime") == sdk_types.Runtime | None

    def test_trainer_client_get_job_signature(self):
        """Verify get_job() accepts name parameter."""
        sig = inspect.signature(TrainerClient.get_job)
        params = list(sig.parameters.keys())

        assert "name" in params

    def test_trainer_client_get_job_logs_signature(self):
        """Verify get_job_logs() signature matches our usage."""
        sig = inspect.signature(TrainerClient.get_job_logs)
        params = list(sig.parameters.keys())

        assert "name" in params
        assert "step" in params
        assert "follow" in params

    def test_trainer_client_get_job_events_signature(self):
        """Verify get_job_events() signature."""
        sig = inspect.signature(TrainerClient.get_job_events)
        params = list(sig.parameters.keys())

        assert "name" in params

    def test_trainer_client_wait_for_job_status_signature(self):
        """Verify wait_for_job_status() signature."""
        sig = inspect.signature(TrainerClient.wait_for_job_status)
        params = list(sig.parameters.keys())

        assert "name" in params
        assert "status" in params
        assert "timeout" in params
        assert "polling_interval" in params
        assert "callbacks" in params

    def test_wait_callback_updates_status_before_the_sdk_checks_the_target(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Monitoring reconciles resumed jobs through this SDK callback ordering."""
        from kubeflow.trainer.backends.kubernetes import backend as sdk_backend

        job = SimpleNamespace(status="Created")
        calls: list[str] = []

        def get_job(name: str) -> SimpleNamespace:
            calls.append(name)
            return job

        def reconcile(observed: SimpleNamespace) -> None:
            observed.status = "Running"

        def unexpected_sleep(_seconds: int) -> None:
            pytest.fail("SDK did not recognize the callback's status on the first poll")

        monkeypatch.setattr(sdk_backend.time, "sleep", unexpected_sleep)
        result = sdk_backend.KubernetesBackend.wait_for_job_status(
            SimpleNamespace(get_job=get_job),
            name="resumed-job",
            status={"Running"},
            timeout=2,
            polling_interval=1,
            callbacks=[reconcile],
        )
        assert result is job
        assert calls == ["resumed-job"]

    def test_trainer_client_delete_job_signature(self):
        """Verify delete_job() signature."""
        sig = inspect.signature(TrainerClient.delete_job)
        params = list(sig.parameters.keys())

        assert "name" in params

    def test_trainer_client_list_runtimes_signature(self):
        """Verify list_runtimes() exists and takes no required args beyond self."""
        sig = inspect.signature(TrainerClient.list_runtimes)
        required = [
            p
            for p in sig.parameters.values()
            if p.name != "self" and p.default is inspect.Parameter.empty
        ]
        assert len(required) == 0

    def test_trainer_client_get_runtime_signature(self):
        """Verify get_runtime() accepts name parameter."""
        sig = inspect.signature(TrainerClient.get_runtime)
        params = list(sig.parameters.keys())

        assert "name" in params

    def test_trainer_client_get_runtime_packages_signature(self):
        """Verify get_runtime_packages() expects Runtime object, not string."""
        sig = inspect.signature(TrainerClient.get_runtime_packages)
        params = list(sig.parameters.keys())

        assert "runtime" in params

        hints = get_type_hints(TrainerClient.get_runtime_packages)
        runtime_hint = str(hints.get("runtime", ""))
        assert "Runtime" in runtime_hint


class TestSDKDataclassFields:
    """Verify SDK dataclass fields match our expectations."""

    def test_lora_config_has_expected_fields(self):
        """Verify LoraConfig has all fields our MCP tools reference."""
        field_names = {f.name for f in fields(sdk_types.LoraConfig)}

        expected = {
            "lora_rank",
            "lora_alpha",
            "lora_dropout",
            "quantize_base",
            "use_dora",
            "apply_lora_to_mlp",
            "apply_lora_to_output",
            "lora_attn_modules",
        }

        assert expected.issubset(field_names), f"Missing: {expected - field_names}"

    def test_torchtune_config_has_expected_fields(self):
        """Verify TorchTuneConfig has all fields we use."""
        field_names = {f.name for f in fields(sdk_types.TorchTuneConfig)}

        expected = {
            "dtype",
            "batch_size",
            "epochs",
            "loss",
            "num_nodes",
            "peft_config",
            "dataset_preprocess_config",
            "resources_per_node",
        }

        assert expected.issubset(field_names), f"Missing: {expected - field_names}"

    def test_torchtune_instruct_dataset_has_expected_fields(self):
        """Verify TorchTuneInstructDataset has all fields we use."""
        field_names = {f.name for f in fields(sdk_types.TorchTuneInstructDataset)}

        expected = {
            "source",
            "split",
            "train_on_input",
            "new_system_prompt",
            "column_map",
        }

        assert expected.issubset(field_names), f"Missing: {expected - field_names}"

    def test_hf_model_initializer_has_ignore_patterns(self):
        """Verify HuggingFaceModelInitializer has ignore_patterns field."""
        field_names = {f.name for f in fields(sdk_types.HuggingFaceModelInitializer)}
        assert "ignore_patterns" in field_names

    def test_hf_dataset_initializer_has_ignore_patterns(self):
        """Verify HuggingFaceDatasetInitializer has ignore_patterns field."""
        field_names = {f.name for f in fields(sdk_types.HuggingFaceDatasetInitializer)}
        assert "ignore_patterns" in field_names

    def test_custom_trainer_has_expected_fields(self):
        """Verify CustomTrainer has all fields we use."""
        field_names = {f.name for f in fields(sdk_types.CustomTrainer)}

        expected = {
            "func",
            "func_args",
            "num_nodes",
            "resources_per_node",
            "packages_to_install",
            "pip_index_urls",
            "env",
            "image",
        }

        assert expected.issubset(field_names), f"Missing: {expected - field_names}"

    def test_custom_trainer_container_has_expected_fields(self):
        """Verify CustomTrainerContainer has all fields we use."""
        field_names = {f.name for f in fields(sdk_types.CustomTrainerContainer)}

        expected = {"image", "num_nodes", "resources_per_node", "env"}

        assert expected.issubset(field_names), f"Missing: {expected - field_names}"

    def test_trainjob_has_expected_fields(self):
        """Verify TrainJob response type has fields we extract."""
        field_names = {f.name for f in fields(sdk_types.TrainJob)}

        expected = {"name", "status", "runtime", "steps", "creation_timestamp"}

        assert expected.issubset(field_names), f"Missing: {expected - field_names}"

    def test_runtime_has_expected_fields(self):
        """Verify Runtime type has fields we extract."""
        field_names = {f.name for f in fields(sdk_types.Runtime)}

        expected = {"name", "trainer", "kind"}

        assert expected.issubset(field_names), f"Missing: {expected - field_names}"

    def test_event_has_expected_fields(self):
        """Verify Event type has fields we extract."""
        field_names = {f.name for f in fields(sdk_types.Event)}

        expected = {
            "involved_object_kind",
            "involved_object_name",
            "message",
            "reason",
            "event_time",
        }

        assert expected.issubset(field_names), f"Missing: {expected - field_names}"

    def test_s3_dataset_initializer_has_expected_fields(self):
        """Verify S3DatasetInitializer has fields MCP tools reference."""
        field_names = {f.name for f in fields(sdk_types.S3DatasetInitializer)}

        expected = {
            "storage_uri",
            "endpoint",
            "access_key_id",
            "secret_access_key",
            "region",
        }

        assert expected.issubset(field_names), f"Missing: {expected - field_names}"

    def test_step_has_expected_fields(self):
        """Verify Step type (returned in TrainJob.steps) has fields we extract."""
        field_names = {f.name for f in fields(sdk_types.Step)}

        expected = {"name", "status", "pod_name"}

        assert expected.issubset(field_names), f"Missing: {expected - field_names}"

    def test_trainjob_has_num_nodes(self):
        """Verify TrainJob includes num_nodes (used in monitoring summary)."""
        field_names = {f.name for f in fields(sdk_types.TrainJob)}
        assert "num_nodes" in field_names


class TestSDKEnums:
    """Verify SDK enums are available and have expected values."""

    def test_data_type_enum(self):
        """Verify DataType enum has bf16 and fp32."""
        assert hasattr(sdk_types.DataType, "BF16")
        assert hasattr(sdk_types.DataType, "FP32")
        assert sdk_types.DataType.BF16.value == "bf16"
        assert sdk_types.DataType.FP32.value == "fp32"

    def test_loss_enum(self):
        """Verify Loss enum exists."""
        assert hasattr(sdk_types.Loss, "CEWithChunkedOutputLoss")

    def test_data_format_enum(self):
        """Verify DataFormat enum has values MCP fine_tune uses for dataset_source."""
        assert hasattr(sdk_types.DataFormat, "JSON")
        assert hasattr(sdk_types.DataFormat, "CSV")
        assert hasattr(sdk_types.DataFormat, "PARQUET")
        assert sdk_types.DataFormat.JSON.value == "json"


class TestMCPToSDKConversions:
    """Test conversions from MCP tool parameters to SDK types."""

    def test_fine_tune_params_to_builtin_trainer(self):
        """Test converting fine_tune() params to BuiltinTrainer."""
        mcp_params = {
            "batch_size": 4,
            "epochs": 3,
            "lora_rank": 16,
            "lora_alpha": 32,
            "num_nodes": 2,
        }

        lora_config = sdk_types.LoraConfig(
            lora_rank=mcp_params["lora_rank"],
            lora_alpha=mcp_params["lora_alpha"],
        )

        tune_config = sdk_types.TorchTuneConfig(
            batch_size=mcp_params["batch_size"],
            epochs=mcp_params["epochs"],
            num_nodes=mcp_params["num_nodes"],
            peft_config=lora_config,
        )

        trainer = sdk_types.BuiltinTrainer(config=tune_config)

        assert trainer.config.batch_size == 4
        assert trainer.config.peft_config.lora_rank == 16

    def test_fine_tune_hf_sources_to_initializer(self):
        """Test converting hf:// model/dataset to Initializer."""
        model_uri = "hf://google/gemma-2b"
        dataset_uri = "hf://tatsu-lab/alpaca"
        hf_token = "hf_secret"

        initializer = sdk_types.Initializer(
            model=sdk_types.HuggingFaceModelInitializer(
                storage_uri=model_uri,
                access_token=hf_token,
            ),
            dataset=sdk_types.HuggingFaceDatasetInitializer(
                storage_uri=dataset_uri,
                access_token=hf_token,
            ),
        )

        assert initializer.model.storage_uri == model_uri
        assert initializer.model.access_token == hf_token
        assert initializer.dataset.storage_uri == dataset_uri

    def test_custom_training_script_to_callable(self):
        """Test that script string can become a callable for CustomTrainer."""
        script = textwrap.dedent("""
                def train_func():
                    import torch
                    print("Training...")
                """)
        local_vars = {}
        exec(script, {}, local_vars)
        train_func = local_vars["train_func"]

        trainer = sdk_types.CustomTrainer(
            func=train_func,
            num_nodes=1,
            resources_per_node={"gpu": 1},
        )

        assert callable(trainer.func)

    def _run_wrapped_train(
        self,
        script: str,
        func_args: dict | None = None,
        **kwargs,
    ):
        from kubeflow_mcp.trainer.api.training import _make_train_func

        builtins._kubeflow_mcp_train_marker = []
        try:
            train_func = _make_train_func(script, func_args=func_args)
            train_func(**kwargs)
            return builtins._kubeflow_mcp_train_marker
        finally:
            del builtins._kubeflow_mcp_train_marker

    def test_make_train_func_calls_user_defined_train(self):
        """A script-defined train() should run when the generated wrapper runs."""
        marker = self._run_wrapped_train(
            """
                import builtins
                def train():
                    builtins._kubeflow_mcp_train_marker.append("ran")
            """
        )

        assert marker == ["ran"]

    def test_make_train_func_does_not_double_call_user_defined_train(self):
        """A script that already calls train() should not run twice."""
        marker = self._run_wrapped_train(
            """
                import builtins
                def train():
                    builtins._kubeflow_mcp_train_marker.append("ran")
                train()
            """
        )

        assert marker == ["ran"]

    @pytest.mark.parametrize(
        "train_call",
        [
            "result = train()",
            "if True:\n    train()",
            "print(train())",
        ],
    )
    def test_make_train_func_detects_existing_train_calls(self, train_call):
        """Existing train() calls in module-level code should not be duplicated."""
        script = (
            textwrap.dedent("""
                import builtins
                def train():
                    builtins._kubeflow_mcp_train_marker.append("ran")
        """)
            + train_call
            + "\n"
        )
        marker = self._run_wrapped_train(script)

        assert marker == ["ran"]

    def test_make_train_func_forwards_func_args_to_user_defined_train(self):
        """Generated train() should forward matching func_args to a user-defined train()."""
        marker = self._run_wrapped_train(
            """
                import builtins
                def train(lr=None, epochs=None):
                    builtins._kubeflow_mcp_train_marker.append((lr, epochs))
            """,
            func_args={"lr": 0.01, "epochs": 3},
            lr=0.01,
            epochs=3,
        )

        assert marker == [(0.01, 3)]

    def test_make_train_func_raises_value_error_for_required_params(self):
        """train(required_param) with no func_args must raise a ValueError."""
        with pytest.raises(
            ValueError,
            match=r"User-defined train\(\) requires parameters but no func_args were provided",
        ):
            self._run_wrapped_train(
                """
                    import builtins
                    def train(required_param):
                        builtins._kubeflow_mcp_train_marker.append("ran")
                """
            )

    def test_make_train_func_raises_syntax_error_for_invalid_script(self):
        """SyntaxError in the user script should be surfaced."""
        from kubeflow_mcp.trainer.api.training import _make_train_func

        with pytest.raises(SyntaxError, match="Invalid Python script"):
            _make_train_func("def train():\n    pass\n  invalid syntax")

    def test_make_train_func_raises_value_error_for_mismatched_func_args(self):
        """train() with no args but func_args provided should raise ValueError."""
        with pytest.raises(ValueError, match=r"User-defined train\(\) signature does not accept"):
            self._run_wrapped_train(
                """
                    def train():
                        pass
                """,
                func_args={"lr": 0.01},
            )

    def test_make_train_func_adds_pass_for_empty_script(self):
        """An empty or whitespace-only script should generate a valid def train(): pass."""
        from kubeflow_mcp.trainer.api.training import _make_train_func

        train_func = _make_train_func("   \n  \t  \n")
        assert callable(train_func)
        train_func()  # Should run without Error

    def test_make_train_func_async_train_executes(self):
        """async def train() should be invoked via asyncio.run()."""
        marker = self._run_wrapped_train(
            """
                import builtins
                async def train():
                    builtins._kubeflow_mcp_train_marker.append("async_ran")
            """
        )
        assert marker == ["async_ran"]

    def test_resources_dict_format(self):
        """Test resources_per_node dict format is valid for SDK."""
        resources = {"gpu": 2, "cpu": 8, "memory": "32Gi"}

        trainer = sdk_types.CustomTrainerContainer(
            image="test:latest",
            resources_per_node=resources,
        )

        assert trainer.resources_per_node == resources

    def test_env_dict_format(self):
        """Test env dict format for CustomTrainer."""
        env = {"LEARNING_RATE": "0.001", "BATCH_SIZE": "32"}

        trainer = sdk_types.CustomTrainer(
            func=lambda: None,
            env=env,
        )

        assert trainer.env == env


class TestSDKOptionsImport:
    """Test that SDK options module is available for runtime patches."""

    def test_options_module_available(self):
        """Verify options module can be imported."""
        from kubeflow.trainer import options

        assert hasattr(options, "kubernetes")

    def test_runtime_patch_available(self):
        """Verify RuntimePatch and PodSpecPatch classes exist for node_selector, tolerations, etc."""
        from kubeflow.trainer.options import kubernetes

        assert hasattr(kubernetes, "RuntimePatch")
        assert hasattr(kubernetes, "PodSpecPatch")
        assert hasattr(kubernetes, "ContainerPatch")

    def test_pod_spec_patch_has_scheduling_fields(self):
        """Verify PodSpecPatch has fields MCP tools use for node scheduling."""
        from kubeflow.trainer.options.kubernetes import PodSpecPatch

        field_names = {f.name for f in fields(PodSpecPatch)}
        expected = {
            "service_account_name",
            "volumes",
            "image_pull_secrets",
            "node_selector",
            "tolerations",
        }
        assert expected.issubset(field_names), f"Missing: {expected - field_names}"

    def test_container_patch_has_expected_fields(self):
        """Verify ContainerPatch has fields MCP tools use."""
        from kubeflow.trainer.options.kubernetes import ContainerPatch

        field_names = {f.name for f in fields(ContainerPatch)}
        expected = {"name", "env", "volume_mounts"}
        assert expected.issubset(field_names), f"Missing: {expected - field_names}"

    def test_trainer_command_and_args_available(self):
        """Verify TrainerCommand and TrainerArgs options exist."""
        from kubeflow.trainer.options import kubernetes

        assert hasattr(kubernetes, "TrainerCommand")
        assert hasattr(kubernetes, "TrainerArgs")


class TestK8sClientContracts:
    """Validate kubernetes client APIs used by utils.py and lifecycle.py.

    These catch signature changes when the ``kubernetes`` package is upgraded.
    """

    def test_core_v1_api_list_node(self):
        """list_node() must be callable (used by get_cluster_resources)."""
        from kubernetes.client import CoreV1Api

        assert callable(getattr(CoreV1Api, "list_node", None))
        sig = inspect.signature(CoreV1Api.list_node)
        # _request_timeout is passed via **kwargs in newer client versions
        assert "kwargs" in sig.parameters or "_request_timeout" in sig.parameters

    def test_core_v1_api_list_namespace(self):
        """list_namespace() must be callable (used by health_check)."""
        from kubernetes.client import CoreV1Api

        assert callable(getattr(CoreV1Api, "list_namespace", None))
        sig = inspect.signature(CoreV1Api.list_namespace)
        assert "kwargs" in sig.parameters or "_request_timeout" in sig.parameters

    def test_custom_objects_api_patch(self):
        """patch_namespaced_custom_object() must accept our positional kwargs."""
        from kubernetes.client import CustomObjectsApi

        sig = inspect.signature(CustomObjectsApi.patch_namespaced_custom_object)
        for param in ["group", "version", "namespace", "plural", "name", "body"]:
            assert param in sig.parameters, f"Missing param: {param}"
        # _request_timeout passed via **kwargs
        assert "kwargs" in sig.parameters or "_request_timeout" in sig.parameters

    def test_api_client_instantiation(self):
        """ApiClient can be instantiated with a Configuration object."""
        from kubernetes.client import ApiClient, Configuration

        config = Configuration()
        client = ApiClient(configuration=config)
        assert client is not None
        client.close()

    def test_load_config_exists(self):
        """kubernetes.config.load_config is importable."""
        from kubernetes.config import load_config

        assert callable(load_config)

    def test_custom_objects_api_cluster_operations(self):
        """Cluster-scoped CR operations used by platform.py."""
        from kubernetes.client import CustomObjectsApi

        for method_name in [
            "list_cluster_custom_object",
            "get_cluster_custom_object",
            "create_cluster_custom_object",
            "patch_cluster_custom_object",
            "delete_cluster_custom_object",
        ]:
            assert callable(getattr(CustomObjectsApi, method_name, None)), f"Missing: {method_name}"


class TestSDKConstants:
    """Verify SDK constants used by MCP server match expected values."""

    def test_trainer_group_and_version(self):
        """Verify API group/version used in platform.py CRD operations."""
        from kubeflow.trainer.constants import constants

        assert constants.GROUP == "trainer.kubeflow.org"
        assert constants.VERSION == "v1alpha1"

    def test_trainjob_status_strings(self):
        """Verify status constants used in monitoring/discovery status mapping."""
        from kubeflow.trainer.constants import constants

        assert constants.TRAINJOB_COMPLETE == "Complete"
        assert constants.TRAINJOB_FAILED == "Failed"
        assert constants.TRAINJOB_RUNNING == "Running"
        assert constants.TRAINJOB_CREATED == "Created"

    def test_resource_plurals(self):
        """Verify CRD plural names used by platform.py and utils.py."""
        from kubeflow.trainer.constants import constants

        assert constants.TRAINJOB_PLURAL == "trainjobs"
        assert constants.CLUSTER_TRAINING_RUNTIME_PLURAL == "clustertrainingruntimes"

    def test_default_log_step(self):
        """Verify NODE constant used as default log step prefix."""
        from kubeflow.trainer.constants import constants

        assert constants.NODE == "node"

    def test_kubernetes_backend_config_fields(self):
        """Verify KubernetesBackendConfig has namespace field used by utils.py."""
        from kubeflow.common.types import KubernetesBackendConfig

        config = KubernetesBackendConfig(namespace="test-ns")
        assert config.namespace == "test-ns"


class TestMCPToolSignatures:
    """Verify MCP tool function signatures include expected SDK-aligned parameters."""

    FINE_TUNE_EXPECTED_PARAMS = {
        "model",
        "dataset",
        "runtime",
        "namespace",
        "hf_token",
        "batch_size",
        "epochs",
        "num_nodes",
        "dtype",
        "loss",
        "resources_per_node",
        "lora_rank",
        "lora_alpha",
        "lora_dropout",
        "use_dora",
        "quantize_base",
        "apply_lora_to_mlp",
        "apply_lora_to_output",
        "lora_attn_modules",
        "dataset_source",
        "dataset_split",
        "dataset_train_on_input",
        "dataset_system_prompt",
        "dataset_column_map",
        "model_ignore_patterns",
        "dataset_ignore_patterns",
        "confirmed",
    }

    CUSTOM_TRAINING_EXPECTED_PARAMS = {
        "script",
        "name",
        "namespace",
        "num_nodes",
        "gpu_per_node",
        "func_args",
        "packages",
        "pip_index_urls",
        "image",
        "runtime",
        "resources_per_node",
        "env",
        "confirmed",
    }

    CONTAINER_TRAINING_EXPECTED_PARAMS = {
        "image",
        "command",
        "args",
        "name",
        "namespace",
        "num_nodes",
        "gpu_per_node",
        "resources_per_node",
        "env",
        "confirmed",
    }

    def test_fine_tune_signature(self):
        """fine_tune() has all expected SDK-aligned parameters."""
        from kubeflow_mcp.trainer.api.training import fine_tune

        sig = inspect.signature(fine_tune)
        params = set(sig.parameters.keys())
        missing = self.FINE_TUNE_EXPECTED_PARAMS - params
        assert not missing, f"fine_tune missing params: {missing}"

    def test_run_custom_training_signature(self):
        """run_custom_training() has all expected SDK-aligned parameters."""
        from kubeflow_mcp.trainer.api.training import run_custom_training

        sig = inspect.signature(run_custom_training)
        params = set(sig.parameters.keys())
        missing = self.CUSTOM_TRAINING_EXPECTED_PARAMS - params
        assert not missing, f"run_custom_training missing params: {missing}"

    def test_run_container_training_signature(self):
        """run_container_training() has all expected SDK-aligned parameters."""
        from kubeflow_mcp.trainer.api.training import run_container_training

        sig = inspect.signature(run_container_training)
        params = set(sig.parameters.keys())
        missing = self.CONTAINER_TRAINING_EXPECTED_PARAMS - params
        assert not missing, f"run_container_training missing params: {missing}"

    def test_fine_tune_sdk_type_params_match(self):
        """fine_tune LoRA params align with SDK LoraConfig fields."""
        from kubeflow_mcp.trainer.api.training import fine_tune

        sig = inspect.signature(fine_tune)
        lora_fields = {f.name for f in fields(sdk_types.LoraConfig)}
        mcp_lora_params = {
            "lora_rank",
            "lora_alpha",
            "lora_dropout",
            "use_dora",
            "quantize_base",
            "apply_lora_to_mlp",
            "apply_lora_to_output",
            "lora_attn_modules",
        }
        for p in mcp_lora_params:
            assert p in sig.parameters, f"MCP fine_tune missing LoRA param: {p}"
            assert p in lora_fields, f"SDK LoraConfig missing field: {p}"

    def test_should_apply_hf_dataset_workaround(self):
        """Workaround helper correctly detects top-level HuggingFace dataset URIs."""
        from kubeflow_mcp.trainer.api.training import _should_apply_hf_dataset_workaround

        assert _should_apply_hf_dataset_workaround("hf://org/ds") is True
        assert _should_apply_hf_dataset_workaround("hf://org/ds/") is True
        assert _should_apply_hf_dataset_workaround("hf://ds") is False
        assert _should_apply_hf_dataset_workaround("hf://") is False
        assert _should_apply_hf_dataset_workaround("hf://org/ds/subpath") is False
        assert _should_apply_hf_dataset_workaround("s3://bucket/dataset") is False

    def test_fine_tune_preview_includes_workaround_hint(self):
        """confirmed=False preview path returns config without submitting the job."""
        from unittest.mock import MagicMock, patch

        from kubeflow_mcp.trainer.api.training import fine_tune

        mock_client = MagicMock()

        with (
            patch("kubeflow_mcp.trainer.api.training._get_client", return_value=mock_client),
            patch("kubeflow_mcp.trainer.api.training.check_namespace_allowed", return_value=None),
            patch("kubeflow_mcp.trainer.api.training._check_gpu_available", return_value=None),
            patch("kubeflow_mcp.trainer.api.planning.get_cluster_resources", return_value={}),
            patch("kubeflow_mcp.trainer.api.training._fine_tune_resource_preview", return_value={}),
        ):
            resp = fine_tune(
                model="hf://google/gemma-2b",
                dataset="hf://tatsu-lab/alpaca",
                confirmed=False,
            )

        # Preview should return config without actually creating a job.
        assert "config" in resp
        assert resp["config"]["mode"] == "builtin_trainer"
        mock_client.create_job.assert_not_called()

    def test_hf_home_reaches_trainer_and_initializers(self):
        """HF_HOME must land on spec.trainer.env and spec.initializer.{model,dataset}.env."""

        from kubeflow.trainer.backends.kubernetes import utils as k8s_utils

        from kubeflow_mcp.trainer.api.training import (
            HF_HOME_PATH,
            _HFDatasetInitializer,
            _HFModelInitializer,
            _inject_trainer_hf_home,
        )

        # --- Initializer subclasses produce HF_HOME via get_optional_initializer_envs ---
        model_init = _HFModelInitializer(storage_uri="hf://google/gemma-2b", hf_home=HF_HOME_PATH)
        dataset_init = _HFDatasetInitializer(
            storage_uri="hf://tatsu-lab/alpaca", hf_home=HF_HOME_PATH
        )

        assert isinstance(model_init, sdk_types.HuggingFaceModelInitializer)
        assert isinstance(dataset_init, sdk_types.HuggingFaceDatasetInitializer)

        model_envs = k8s_utils.get_optional_initializer_envs(
            model_init, required_fields={"storage_uri"}
        )
        dataset_envs = k8s_utils.get_optional_initializer_envs(
            dataset_init, required_fields={"storage_uri"}
        )

        model_env_names = {e.name for e in model_envs}
        dataset_env_names = {e.name for e in dataset_envs}
        assert "HF_HOME" in model_env_names, "HF_HOME missing from model initializer env"
        assert "HF_HOME" in dataset_env_names, "HF_HOME missing from dataset initializer env"

        model_hf = next(e for e in model_envs if e.name == "HF_HOME")
        assert model_hf.value == HF_HOME_PATH

        # --- Context manager injects HF_HOME on the BuiltinTrainer CR ---
        runtime_trainer = sdk_types.RuntimeTrainer(
            trainer_type=sdk_types.TrainerType.BUILTIN_TRAINER,
            framework="torchtune",
            image="test:latest",
        )
        runtime_trainer.set_command(("torchrun",))
        runtime = sdk_types.Runtime(
            name="torchtune-llama",
            trainer=runtime_trainer,
            kind=sdk_types.RuntimeKind.CLUSTER_TRAINING_RUNTIME,
        )
        tune_config = sdk_types.TorchTuneConfig(batch_size=4, epochs=1)
        builtin = sdk_types.BuiltinTrainer(config=tune_config)

        with _inject_trainer_hf_home(HF_HOME_PATH):
            cr = k8s_utils.get_trainer_cr_from_builtin_trainer(runtime, builtin)

        assert cr.env is not None, "trainer CR env should not be None"
        trainer_env_names = {e.name for e in cr.env}
        assert "HF_HOME" in trainer_env_names, "HF_HOME missing from trainer env"
        trainer_hf = next(e for e in cr.env if e.name == "HF_HOME")
        assert trainer_hf.value == HF_HOME_PATH

        # --- After exiting the context manager, the original is restored ---
        cr_after = k8s_utils.get_trainer_cr_from_builtin_trainer(runtime, builtin)
        assert cr_after.env is None, "monkey-patch should be reverted"

    def test_extract_failure_hint_hf_cache_patterns(self):
        """Verify extract_failure_hint detects HF cache errors before generic PermissionError."""
        from kubeflow_mcp.common.failures import extract_failure_hint

        # "Permission denied" followed by "huggingface"
        hint1 = extract_failure_hint("Permission denied when writing huggingface cache")
        assert hint1 is not None and hint1["category"] == "HF_CACHE_WRITE_ERROR"

        # "Permission denied" followed by "HF_HOME"
        hint2 = extract_failure_hint("Permission denied: cannot write to HF_HOME directory")
        assert hint2 is not None and hint2["category"] == "HF_CACHE_WRITE_ERROR"

        # "HF_HOME" before "Permission denied" (reverse order)
        hint3 = extract_failure_hint("HF_HOME=/cache: Permission denied")
        assert hint3 is not None and hint3["category"] == "HF_CACHE_WRITE_ERROR"

        # /.cache/huggingface path must NOT fall through to generic PERMISSION_ERROR
        hint4 = extract_failure_hint(
            "PermissionError: [Errno 13] Permission denied: '/.cache/huggingface/hub'"
        )
        assert hint4 is not None and hint4["category"] == "HF_CACHE_WRITE_ERROR"

        # Generic permission error without HF keywords → PERMISSION_ERROR
        hint5 = extract_failure_hint(
            "PermissionError: [Errno 13] Permission denied: '/data/output'"
        )
        assert hint5 is not None and hint5["category"] == "PERMISSION_ERROR"

    def test_get_training_logs_fallback_to_previous_logs(self) -> None:
        """Verify get_training_logs queries bounded previous=True pod logs when active container logs are empty."""
        from io import BytesIO
        from unittest.mock import MagicMock, patch

        from urllib3.response import HTTPResponse

        from kubeflow_mcp.common.utils import K8S_TIMEOUT
        from kubeflow_mcp.trainer.api.monitoring import MAX_TAIL_LOG_BYTES, get_training_logs

        mock_client = MagicMock()
        mock_client.get_job.return_value = SimpleNamespace(
            steps=[SimpleNamespace(name="node-0", pod_name="crashed-node-0", status="Failed")]
        )

        mock_pod = MagicMock()
        mock_pod.metadata.name = "crashed-node-0"
        mock_pod.metadata.labels = {
            trainer_constants.JOBSET_NAME_LABEL: "crashed-job",
            trainer_constants.JOBSET_RJOB_NAME_LABEL: trainer_constants.NODE,
            trainer_constants.JOB_INDEX_LABEL: "0",
        }

        mock_v1 = MagicMock()
        mock_v1.list_namespaced_pod.return_value = MagicMock(items=[mock_pod])
        mock_v1.read_namespaced_pod_log.side_effect = [
            HTTPResponse(body=BytesIO(b""), preload_content=False),
            HTTPResponse(body=BytesIO(b"CUDA out of memory\nCrash details"), preload_content=False),
        ]

        with (
            patch(
                "kubeflow_mcp.trainer.api.monitoring.get_trainer_client_for_namespace",
                return_value=mock_client,
            ),
            patch("kubeflow_mcp.trainer.api.monitoring.get_core_v1_api", return_value=mock_v1),
            patch(
                "kubeflow_mcp.trainer.api.monitoring.get_trainer_effective_namespace",
                return_value="test-ns",
            ),
            patch("kubeflow_mcp.trainer.api.monitoring.check_namespace_allowed", return_value=None),
        ):
            resp = get_training_logs(name="crashed-job")

        # Explicitly verify the fallback trigger condition (empty active logs) without SDK eager read
        mock_client.get_job.assert_called_once_with(name="crashed-job")
        mock_client.get_job_logs.assert_not_called()
        assert "CUDA out of memory" in resp["data"]["logs"]
        assert resp["data"]["failure_hint"]["category"] == "OOM"
        # Pods are found with the same selector the SDK uses to build TrainJob steps.
        mock_v1.list_namespaced_pod.assert_called_once_with(
            namespace="test-ns",
            label_selector=trainer_constants.POD_LABEL_SELECTOR.format(trainjob_name="crashed-job"),
        )
        assert mock_v1.read_namespaced_pod_log.call_args_list[-1].kwargs == {
            "name": "crashed-node-0",
            "namespace": "test-ns",
            "container": trainer_constants.NODE,
            "previous": True,
            "tail_lines": 1000,
            "limit_bytes": MAX_TAIL_LOG_BYTES,
            "_preload_content": False,
            "_request_timeout": K8S_TIMEOUT,
        }

    def test_get_training_logs_fallback_scopes_to_requested_step(self) -> None:
        """Verify previous-log fallback does not mix logs from other TrainJob steps."""
        from io import BytesIO
        from unittest.mock import MagicMock, call, patch

        from urllib3.response import HTTPResponse

        from kubeflow_mcp.common.utils import K8S_TIMEOUT
        from kubeflow_mcp.trainer.api.monitoring import MAX_TAIL_LOG_BYTES, get_training_logs

        mock_client = MagicMock()
        mock_client.get_job.return_value = SimpleNamespace(steps=[])

        node_0 = MagicMock()
        node_0.metadata.name = "crashed-node-0"
        # All nodes share one ReplicatedJob: the node number is the completion index.
        node_0.metadata.labels = {
            trainer_constants.JOBSET_RJOB_NAME_LABEL: trainer_constants.NODE,
            "jobset.sigs.k8s.io/job-index": "0",
            trainer_constants.JOB_INDEX_LABEL: "0",
        }
        node_1 = MagicMock()
        node_1.metadata.name = "crashed-node-1"
        node_1.metadata.labels = {
            trainer_constants.JOBSET_RJOB_NAME_LABEL: trainer_constants.NODE,
            "jobset.sigs.k8s.io/job-index": "0",
            trainer_constants.JOB_INDEX_LABEL: "1",
        }

        mock_v1 = MagicMock()
        mock_v1.list_namespaced_pod.return_value = MagicMock(items=[node_0, node_1])
        mock_v1.read_namespaced_pod_log.side_effect = [
            HTTPResponse(body=BytesIO(b"node-0 crash"), preload_content=False),
            HTTPResponse(body=BytesIO(b"node-1 crash"), preload_content=False),
        ]

        with (
            patch(
                "kubeflow_mcp.trainer.api.monitoring.get_trainer_client_for_namespace",
                return_value=mock_client,
            ),
            patch("kubeflow_mcp.trainer.api.monitoring.get_core_v1_api", return_value=mock_v1),
            patch(
                "kubeflow_mcp.trainer.api.monitoring.get_trainer_effective_namespace",
                return_value="test-ns",
            ),
            patch("kubeflow_mcp.trainer.api.monitoring.check_namespace_allowed", return_value=None),
        ):
            resp = get_training_logs(name="crashed-job", step="node-0")

        assert resp["data"]["logs"] == "node-0 crash"
        mock_v1.read_namespaced_pod_log.assert_has_calls(
            [
                call(
                    name="crashed-node-0",
                    namespace="test-ns",
                    container=trainer_constants.NODE,
                    previous=True,
                    tail_lines=1000,
                    limit_bytes=MAX_TAIL_LOG_BYTES,
                    _preload_content=False,
                    _request_timeout=K8S_TIMEOUT,
                )
            ]
        )
        assert mock_v1.read_namespaced_pod_log.call_count == 1

    def test_get_training_logs_no_fallback_when_logs_exist(self) -> None:
        """Verify get_training_logs does not fallback to previous=True when active container logs exist."""
        from io import BytesIO
        from unittest.mock import MagicMock, patch

        from urllib3.response import HTTPResponse

        from kubeflow_mcp.common.utils import K8S_TIMEOUT
        from kubeflow_mcp.trainer.api.monitoring import MAX_TAIL_LOG_BYTES, get_training_logs

        mock_client = MagicMock()
        mock_client.get_job.return_value = SimpleNamespace(
            steps=[SimpleNamespace(name="node-0", pod_name="active-node-0", status="Running")]
        )

        mock_v1 = MagicMock()
        mock_v1.read_namespaced_pod_log.return_value = HTTPResponse(
            body=BytesIO(b"Active log line 1\nActive log line 2\n"), preload_content=False
        )

        with (
            patch(
                "kubeflow_mcp.trainer.api.monitoring.get_trainer_client_for_namespace",
                return_value=mock_client,
            ),
            patch("kubeflow_mcp.trainer.api.monitoring.get_core_v1_api", return_value=mock_v1),
            patch(
                "kubeflow_mcp.trainer.api.monitoring.get_trainer_effective_namespace",
                return_value="test-ns",
            ),
            patch("kubeflow_mcp.trainer.api.monitoring.check_namespace_allowed", return_value=None),
        ):
            resp = get_training_logs(name="active-job")

        # Verify fallback logic was NOT triggered and SDK eager path was bypassed
        mock_client.get_job_logs.assert_not_called()
        mock_v1.list_namespaced_pod.assert_not_called()
        mock_v1.read_namespaced_pod_log.assert_called_once_with(
            name="active-node-0",
            namespace="test-ns",
            container=trainer_constants.NODE,
            follow=False,
            tail_lines=1000,
            limit_bytes=MAX_TAIL_LOG_BYTES,
            _preload_content=False,
            _request_timeout=K8S_TIMEOUT,
        )

        # Verify normal behavior
        assert "Active log line 1\nActive log line 2" in resp["data"]["logs"]
