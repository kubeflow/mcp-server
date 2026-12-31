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

"""Unit tests for structured logging redaction."""

import io
import json
import logging
import re
import sys
import uuid

import pytest

from kubeflow_mcp.core.logging import (
    BufferingHandler,
    ConsoleFormatter,
    StructuredFormatter,
    _redact_dict,
    _redact_text,
    correlation_id,
    get_log_buffer,
    get_logger,
    request_context,
    setup_logging,
    with_correlation_id,
)

_JWT = "eyJhbGciOiJIUzI1NiJ9.SECRETPAYLOAD.sig"


class TestRedactDict:
    """Tests for the _redact_dict helper."""

    def test_redacts_top_level_sensitive_key(self):
        result = _redact_dict({"password": "hunter2"})
        assert result == {"password": "***"}

    def test_redacts_nested_dict(self):
        result = _redact_dict({"user": {"token": "abc123"}})
        assert result == {"user": {"token": "***"}}

    def test_redacts_dict_inside_list(self):
        result = _redact_dict({"steps": [{"password": "hunter2"}, {"name": "ok"}]})
        assert result == {"steps": [{"password": "***"}, {"name": "ok"}]}

    def test_redacts_non_string_sensitive_values(self):
        # Sensitive keys should be redacted regardless of value type.
        result = _redact_dict({"token": 12345, "secret": None})
        assert result == {"token": "***", "secret": "***"}

    def test_redacts_pattern_inside_non_sensitive_key_value(self):
        # A sensitive-looking substring embedded in an otherwise ordinary
        # string value should still be caught by the regex pass. Only the
        # matched portion is replaced; surrounding text is preserved.
        result = _redact_dict({"note": "password=hunter2 was used"})
        assert result["note"] == "password=*** was used"
        assert "hunter2" not in result["note"]

    def test_leaves_non_sensitive_values_untouched(self):
        result = _redact_dict({"user_id": "abc-123", "count": 5, "ok": True})
        assert result == {"user_id": "abc-123", "count": 5, "ok": True}

    def test_case_insensitive_key_match(self):
        result = _redact_dict({"Password": "hunter2", "API_KEY": "xyz"})
        assert result == {"Password": "***", "API_KEY": "***"}

    def test_substring_key_match(self):
        # auth_token matches via the "_token" suffix rule; client_secret
        # matches via the "secret" substring rule in mask_sensitive_data.
        result = _redact_dict({"auth_token": "abc", "client_secret": "xyz"})
        assert result == {"auth_token": "***", "client_secret": "***"}

    def test_tokenizer_key_not_falsely_redacted(self):
        # mask_sensitive_data deliberately does not treat "tokenizer" as
        # sensitive despite containing "token" as a substring — this was
        # the false positive with the old local key-matching logic.
        result = _redact_dict({"tokenizer": "bert-base-uncased"})
        assert result == {"tokenizer": "bert-base-uncased"}

    def test_glued_token_key_redacted(self):
        # No underscore before "token", but the suffix still marks these as credentials.
        result = _redact_dict({"accessToken": "abc", "authtoken": "xyz"})
        assert result == {"accessToken": "***", "authtoken": "***"}

    def test_safe_keys_not_redacted(self):
        result = _redact_dict({"public_key": "ssh-rsa AAAA...", "key_name": "prod"})
        assert result["public_key"] == "ssh-rsa AAAA..."
        assert result["key_name"] == "prod"

    def test_exact_sensitive_key_redacted(self):
        result = _redact_dict({"access_token": "abc", "secret_access_key": "xyz"})
        assert result == {"access_token": "***", "secret_access_key": "***"}

    def test_non_dict_non_list_input_returned_unchanged(self):
        assert _redact_dict("just a string") == "just a string"
        assert _redact_dict(42) == 42
        assert _redact_dict(None) is None

    def test_empty_dict_and_list(self):
        assert _redact_dict({}) == {}
        assert _redact_dict([]) == []

    def test_deeply_nested_mixed_structure(self):
        payload = {
            "request": {
                "headers": {"authorization": "Bearer abc.def.ghi"},
                "items": [
                    {"credential": "xyz"},
                    {"safe": "value"},
                ],
            }
        }
        result = _redact_dict(payload)
        assert result["request"]["headers"]["authorization"] == "***"
        assert result["request"]["items"][0]["credential"] == "***"
        assert result["request"]["items"][1]["safe"] == "value"


class TestStructuredFormatterRedaction:
    """Integration-style tests: redaction applied via the actual formatter."""

    @pytest.fixture(autouse=True)
    def _reset_context(self):
        token = request_context.set(None)
        yield
        request_context.reset(token)

    def _make_record(self, **extra):
        record = logging.LogRecord(
            name="kubeflow_mcp.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="test message",
            args=(),
            exc_info=None,
        )
        for key, value in extra.items():
            setattr(record, key, value)
        return record

    def test_context_is_redacted_in_output(self):
        request_context.set({"password": "hunter2", "user": "alice"})
        formatter = StructuredFormatter()
        record = self._make_record()

        output = json.loads(formatter.format(record))

        assert output["context"]["password"] == "***"
        assert output["context"]["user"] == "alice"

    def test_parameters_extra_is_redacted_in_output(self):
        formatter = StructuredFormatter()
        record = self._make_record(parameters={"api_key": "sk-abc123", "limit": 10})

        output = json.loads(formatter.format(record))

        assert output["parameters"]["api_key"] == "***"
        assert output["parameters"]["limit"] == 10

    def test_non_dict_extra_passes_through_unmodified(self):
        formatter = StructuredFormatter()
        record = self._make_record(success=True, duration_ms=42)

        output = json.loads(formatter.format(record))

        assert output["success"] is True
        assert output["duration_ms"] == 42

    def test_no_context_omits_context_key(self):
        formatter = StructuredFormatter()
        record = self._make_record()

        output = json.loads(formatter.format(record))

        assert "context" not in output


class TestRedactText:
    """The one helper every log path shares."""

    @pytest.mark.parametrize(
        ("text", "leaked"),
        [
            (f"calling API with Authorization: Bearer {_JWT}", _JWT),
            (f"header was authorization: Basic {_JWT}", _JWT),
            ("kubeconfig has token: abc123def", "abc123def"),
            ("auth failed for credential=hunter2", "hunter2"),
            ("password=hunter2 was used", "hunter2"),
            ("upload with secret_access_key=AKIA123", "AKIA123"),
            ("loaded private_key=pk-live-123", "pk-live-123"),
            ("client api_key=sk-abc123", "sk-abc123"),
            ("retry s3_secret_access_key: s3-abc999", "s3-abc999"),
            ("refresh with accessToken=at-abc999", "at-abc999"),
            ("login failed user: password=hunter2", "hunter2"),
        ],
    )
    def test_credential_is_removed(self, text, leaked):
        result = _redact_text(text)
        assert leaked not in result
        assert "***" in result

    def test_plain_message_untouched(self):
        assert _redact_text("tool_call completed in 12ms") == "tool_call completed in 12ms"

    def test_word_ending_in_keyword_not_matched(self):
        # image_pull_secrets is a parameter name, not a credential assignment.
        assert _redact_text("image_pull_secrets not set") == "image_pull_secrets not set"

    def test_prose_keyword_not_matched(self):
        # The cli.py auth warning names flags and env vars, not credential values.
        warning = (
            "Set --auth-token or KUBEFLOW_MCP_AUTH_TOKEN for bearer auth, "
            "or KUBEFLOW_MCP_JWKS_URI with KUBEFLOW_MCP_JWT_ISSUER and "
            "KUBEFLOW_MCP_JWT_AUDIENCE for JWT verification."
        )
        assert _redact_text(warning) == warning

    @pytest.mark.parametrize(
        "text",
        [
            "public_key=ssh-rsa AAAA",
            "key_name=prod",
            "keyword=llama",
            "key_format=pem",
            "tokenizer: bert-base-uncased",
        ],
    )
    def test_safe_key_not_redacted(self, text):
        assert _redact_text(text) == text

    def test_redacts_multiline_pem_private_key_with_key(self):
        pem = "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBg\nabc123\n-----END PRIVATE KEY-----"
        assert _redact_text("private_key=" + pem) == "private_key=***"
        assert _redact_text("private_key: " + pem) == "private_key: ***"
        assert _redact_text(f"prefix private_key={pem} suffix") == "prefix private_key=*** suffix"

    def test_redacts_standalone_pem_private_key_without_key(self):
        pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEogIBAAKCAQEA...\n-----END RSA PRIVATE KEY-----"
        raw_log = f"Failed to load certificate: {pem} from secret"
        assert _redact_text(raw_log) == "Failed to load certificate: *** from secret"

        ec_pem = "-----BEGIN EC PRIVATE KEY-----\nMHcCAQEEI...\n-----END EC PRIVATE KEY-----"
        assert _redact_text(ec_pem) == "***"

    def test_redacts_quoted_sensitive_values_with_spaces(self):
        assert _redact_text('password="hunter two" was used') == "password=*** was used"
        assert _redact_text("api_key='secret token with spaces'") == "api_key=***"
        assert _redact_text(r'secret="quoted \"escaped\" value"') == "secret=***"

    def test_unquoted_single_token_preserves_trailing_prose(self):
        assert _redact_text("password=hunter2 was used") == "password=*** was used"
        assert _redact_text("token=xyz123 (temporary)") == "token=*** (temporary)"

    def test_adjacent_quoted_and_unquoted_segments_fully_redacted(self):
        # password="hunter"two: quoted "hunter" then unquoted suffix "two" — the whole value
        # must be redacted so the suffix "two" does not leak into the log.
        assert _redact_text('password="hunter"two was used') == "password=*** was used"
        assert _redact_text("password='hunter'two was used") == "password=*** was used"
        # Mixed: unquoted prefix + quoted suffix
        assert _redact_text('password=part1"part2" was used') == "password=*** was used"
        # Authorization with Bearer + quoted token + suffix
        assert _redact_text('Authorization: Bearer "xyz"suffix rest') == "Authorization: *** rest"

    def test_redacts_unmatched_quotes_and_apostrophes(self):
        # Apostrophe / unclosed single quote in unquoted value must not leak suffix
        assert _redact_text("password=can'tguess") == "password=***"
        # Unclosed quote redacts through end of line while preserving subsequent lines
        assert _redact_text('password="unterminated') == "password=***"
        assert _redact_text('password="unterminated\nuser=alice') == "password=***\nuser=alice"
        assert _redact_text("api_key='unterminated rest") == "api_key=***"

    def test_redacts_oversized_pem_blocks(self):
        long_body = ("A" * 64 + "\n") * 200  # >12,800 chars, exceeding old 10k bound
        standalone = f"-----BEGIN RSA PRIVATE KEY-----\n{long_body}-----END RSA PRIVATE KEY-----"
        assert _redact_text(f"err: {standalone} tail") == "err: *** tail"

        assigned_cert = (
            f"private_key=-----BEGIN CERTIFICATE-----\n{long_body}-----END CERTIFICATE-----"
        )
        assert _redact_text(f"{assigned_cert} after") == "private_key=*** after"


class TestLogPathsRedactConsistently:
    """Buffer, stderr JSON, and console must agree on the same line."""

    _LINE = f"calling API with Authorization: Bearer {_JWT}"

    def _record(self, msg, exc_info=None):
        return logging.LogRecord(
            name="kubeflow_mcp.test",
            level=logging.WARNING,
            pathname=__file__,
            lineno=1,
            msg=msg,
            args=(),
            exc_info=exc_info,
        )

    def test_buffer_redacts_bearer_credential(self):
        BufferingHandler().emit(self._record(self._LINE))
        assert _JWT not in get_log_buffer()[-1]["message"]

    def test_structured_formatter_redacts_message(self):
        output = json.loads(StructuredFormatter().format(self._record(self._LINE)))
        assert _JWT not in output["message"]

    def test_console_formatter_redacts_message(self):
        assert _JWT not in ConsoleFormatter().format(self._record(self._LINE))

    def test_structured_formatter_redacts_exception_text(self):
        try:
            raise RuntimeError(f"boom: token={_JWT}")
        except RuntimeError:
            record = self._record("tool_call_failed", exc_info=sys.exc_info())

        output = json.loads(StructuredFormatter().format(record))
        assert _JWT not in output["exception"]

    def test_all_paths_produce_the_same_message(self):
        record = self._record(self._LINE)
        BufferingHandler().emit(record)

        buffered = get_log_buffer()[-1]["message"]
        structured = json.loads(StructuredFormatter().format(record))["message"]

        assert buffered == "calling API with Authorization: ***"
        assert buffered == structured
        assert buffered in ConsoleFormatter().format(record)


class TestCorrelationId:
    @pytest.fixture(autouse=True)
    def _reset_correlation_id(self):
        token = correlation_id.set("")
        try:
            yield
        finally:
            correlation_id.reset(token)

    def test_with_correlation_id_sets_and_returns_uuid(self):
        cid = with_correlation_id()
        assert isinstance(cid, str)
        assert uuid.UUID(cid).version == 4
        assert correlation_id.get() == cid

    def test_structured_formatter_includes_correlation_id(self):
        cid = with_correlation_id()
        record = logging.LogRecord("test", logging.INFO, __file__, 1, "hello", (), None)
        output = json.loads(StructuredFormatter().format(record))
        assert output["correlation_id"] == cid

    def test_structured_formatter_correlation_id_none_when_empty(self):
        record = logging.LogRecord("test", logging.INFO, __file__, 1, "hello", (), None)
        output = json.loads(StructuredFormatter().format(record))
        assert output["correlation_id"] is None

    def test_console_formatter_includes_correlation_id_prefix(self):
        cid = with_correlation_id()
        record = logging.LogRecord("test", logging.INFO, __file__, 1, "hello", (), None)
        formatted = ConsoleFormatter().format(record)
        assert f"[{cid[:8]}]" in formatted

    def test_console_formatter_omits_correlation_id_when_empty(self):
        record = logging.LogRecord("test", logging.INFO, __file__, 1, "hello", (), None)
        formatted = ConsoleFormatter().format(record)
        assert not re.search(r"\[[0-9a-f]{8}\]", formatted)
        assert f"{ConsoleFormatter.RESET} test: hello" in formatted


class TestRedactTextEdgeCases:
    def test_sensitive_key_with_trailing_empty_value(self):
        assert _redact_text("password=") == "password="
        assert _redact_text("secret: ") == "secret: "

    def test_many_unclosed_standalone_pem_begins_do_not_stall(self):
        import time

        payload = "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0\n" * 10_000
        start = time.monotonic()
        result = _redact_text(payload)
        elapsed = time.monotonic() - start
        assert elapsed < 1.0
        assert result == "***"

    def test_many_unclosed_assigned_pem_begins_do_not_stall(self):
        import time

        payload = "private_key=-----BEGIN PRIVATE KEY-----\nsecret_body\n" * 10_000
        start = time.monotonic()
        result = _redact_text(payload)
        elapsed = time.monotonic() - start
        assert elapsed < 1.0
        assert result == "private_key=***"

    def test_many_unclosed_quoted_values_do_not_stall(self):
        import time

        payload = 'password="foo\n' * 10_000
        start = time.monotonic()
        result = _redact_text(payload)
        elapsed = time.monotonic() - start
        assert elapsed < 1.0
        assert "foo" not in result

    def test_oversized_complete_pem_block_still_redacted(self):
        body = "A" * 25_000
        pem = f"-----BEGIN RSA PRIVATE KEY-----\n{body}\n-----END RSA PRIVATE KEY-----"
        result = _redact_text(f"prefix {pem} suffix")
        assert body not in result
        assert result == "prefix *** suffix"


class TestGetLogger:
    def test_get_logger_prefixes_name(self):
        logger = get_logger("my_component")
        assert logger.name == "kubeflow_mcp.my_component"


class TestConsoleFormatterColors:
    @pytest.mark.parametrize(
        ("level", "color"),
        [
            (logging.DEBUG, ConsoleFormatter.COLORS["DEBUG"]),
            (logging.INFO, ConsoleFormatter.COLORS["INFO"]),
            (logging.WARNING, ConsoleFormatter.COLORS["WARNING"]),
            (logging.ERROR, ConsoleFormatter.COLORS["ERROR"]),
            (logging.CRITICAL, ConsoleFormatter.COLORS["CRITICAL"]),
        ],
    )
    def test_console_formatter_colors(self, level, color):
        record = logging.LogRecord("test", level, __file__, 1, "test message", (), None)
        formatted = ConsoleFormatter().format(record)
        assert color in formatted
        assert ConsoleFormatter.RESET in formatted

    def test_console_formatter_unknown_level(self):
        record = logging.LogRecord("test", 99, __file__, 1, "custom level", (), None)
        record.levelname = "CUSTOM"
        formatted = ConsoleFormatter().format(record)
        assert formatted.startswith(ConsoleFormatter.RESET)


class TestSetupLogging:
    """Tests for setup_logging handler and level configuration."""

    @pytest.fixture(autouse=True)
    def _restore_logger(self):
        root = logging.getLogger("kubeflow_mcp")
        handlers, level = root.handlers[:], root.level
        yield
        root.handlers[:] = handlers
        root.setLevel(level)

    @staticmethod
    def _stream_formatter(root: logging.Logger) -> logging.Formatter:
        stream = [h for h in root.handlers if not isinstance(h, BufferingHandler)]
        assert len(stream) == 1
        return stream[0].formatter

    @pytest.mark.parametrize(
        ("fmt", "formatter_cls"),
        [("json", StructuredFormatter), ("console", ConsoleFormatter)],
    )
    def test_uses_requested_format(self, fmt, formatter_cls):
        root = setup_logging(format=fmt)
        assert isinstance(self._stream_formatter(root), formatter_cls)

    @pytest.mark.parametrize(
        ("is_tty", "formatter_cls"),
        [(True, ConsoleFormatter), (False, StructuredFormatter)],
    )
    def test_auto_detects_format_from_terminal(self, monkeypatch, is_tty, formatter_cls):
        class _Stream(io.StringIO):
            def isatty(self) -> bool:
                return is_tty

        monkeypatch.setattr(sys, "stderr", _Stream())
        root = setup_logging()
        assert isinstance(self._stream_formatter(root), formatter_cls)

    def test_sets_log_level(self):
        root = setup_logging(level="debug", format="json")
        assert root.level == logging.DEBUG

    @pytest.mark.parametrize(
        ("level", "expected_level"),
        [
            ("WARN", logging.WARNING),
            ("warn", logging.WARNING),
            ("FATAL", logging.CRITICAL),
            ("fatal", logging.CRITICAL),
        ],
    )
    def test_normalizes_legacy_log_level_aliases(self, level, expected_level):
        root = setup_logging(level=level, format="json")
        assert root.level == expected_level

    @pytest.mark.parametrize("level", ["TRACE", "NOT_A_LEVEL", ""])
    def test_rejects_invalid_log_level(self, level):
        with pytest.raises(ValueError, match="Invalid log level"):
            setup_logging(level=level, format="json")

    def test_calling_twice_does_not_duplicate_handlers(self):
        setup_logging(format="json")
        root = setup_logging(format="json")

        assert len(root.handlers) == 2
        assert sum(isinstance(h, BufferingHandler) for h in root.handlers) == 1
