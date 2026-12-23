"""Testes unitários para a CLI do llm-quality-gate."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from rich.text import Text
from typer.testing import CliRunner

from llm_quality_gate.checks import ALL_CHECKS, CheckResult
from llm_quality_gate.cli import (
    _CHECK_SUMMARIES,
    _render_table,
    _run_checks,
    app,
)

runner = CliRunner()


def _plain_output(output: str) -> str:
    return Text.from_ansi(output).plain


_GOOD_RESPONSES: dict[str, str] = {
    "capital of France": "Paris",
    "17 + 25": "42",
    "JSON object": '{"name": "Alice", "age": 30}',
    "ALPHA BRAVO CHARLIE": "ALPHA BRAVO CHARLIE",
    "sky is blue": (
        "The sky appears blue because sunlight scatters in Earth's atmosphere. "
        "Shorter blue wavelengths scatter more strongly than longer red ones. "
        "This phenomenon is known as Rayleigh scattering."
    ),
    "Say hello": "Hello! How can I help you today?",
}


class _StubClient:
    def __init__(self, responses: dict[str, str], fail_on: str | None = None) -> None:
        self._responses = responses
        self._fail_on = fail_on

    def close(self) -> None:
        pass

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        prompt = messages[-1]["content"]
        if self._fail_on and self._fail_on in prompt:
            raise RuntimeError("boom")
        for key, value in self._responses.items():
            if key in prompt:
                return value
        return ""


def test_run_checks_turns_exceptions_into_failures() -> None:
    client = _StubClient(_GOOD_RESPONSES, fail_on="17 + 25")
    results = _run_checks(client)
    assert len(results) == len(ALL_CHECKS)
    by_name = {r.name: r for r in results}
    assert by_name["known_fact"].passed
    assert not by_name["arithmetic"].passed
    assert "RuntimeError: boom" in by_name["arithmetic"].detail


def test_render_table_escapes_rich_markup() -> None:
    results = [
        CheckResult(
            name="chat_template",
            passed=False,
            detail="tokens de template vazaram ['[/INST]']: '[/INST] hello'",
            response="[/INST] hello",
        )
    ]
    # Não deve lançar rich.errors.MarkupError.
    _render_table(results)


def test_cli_pass_shows_summary_without_writing_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("API_KEY", raising=False)
    captured: dict[str, Any] = {}

    def _factory(**kwargs: Any) -> _StubClient:
        captured.update(kwargs)
        return _StubClient(_GOOD_RESPONSES)

    monkeypatch.setattr("llm_quality_gate.cli.OpenAICompatClient", _factory)

    result = runner.invoke(
        app,
        [
            "--base-url",
            "http://localhost:8000/v1",
            "--model",
            "demo-model",
        ],
        env={"OPENAI_API_KEY": "secret-from-env"},
    )

    output = _plain_output(result.output)
    assert result.exit_code == 0
    assert captured["api_key"] == "secret-from-env"
    assert f"PASS: demo-model ({len(ALL_CHECKS)}/{len(ALL_CHECKS)} testes)" in output
    assert not list(tmp_path.iterdir())


def test_cli_accepts_positional_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def _factory(**kwargs: Any) -> _StubClient:
        captured.update(kwargs)
        return _StubClient(_GOOD_RESPONSES)

    monkeypatch.setattr("llm_quality_gate.cli.OpenAICompatClient", _factory)

    result = runner.invoke(
        app, ["http://localhost:8000/", "--model", "demo-model"]
    )

    assert result.exit_code == 0
    assert captured["base_url"] == "http://localhost:8000/v1"


def test_cli_requires_base_url() -> None:
    result = runner.invoke(app, [])

    assert result.exit_code == 2
    assert "Informe o endpoint como argumento posicional" in _plain_output(result.output)


def test_cli_rejects_duplicate_base_url() -> None:
    result = runner.invoke(
        app, ["http://localhost:8000", "--base-url", "http://other:8000"]
    )

    assert result.exit_code == 2
    assert "não ambos" in _plain_output(result.output)


def test_version_does_not_require_base_url() -> None:
    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0
    assert _plain_output(result.output).startswith("llm-quality-gate ")


def test_check_summaries_cover_all_checks() -> None:
    check_names = {
        check.__name__.removeprefix("check_")
        for check in ALL_CHECKS
    }
    assert set(_CHECK_SUMMARIES) == check_names


def test_help_mentions_help_all_without_detailed_checks() -> None:
    result = runner.invoke(app, ["--help"])
    output = _plain_output(result.output)

    assert result.exit_code == 0
    assert "--help-all" in output
    assert "Testes executados por modelo" not in output


def test_help_all_shows_checks_without_contacting_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _unexpected_call(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("help-all não deve consultar o endpoint")

    monkeypatch.setattr("llm_quality_gate.cli.list_models", _unexpected_call)
    monkeypatch.setattr("llm_quality_gate.cli.OpenAICompatClient", _unexpected_call)

    result = runner.invoke(app, ["--help-all"])
    output = _plain_output(result.output)

    assert result.exit_code == 0, result.output
    assert "Usage:" in output
    assert "Testes executados por modelo" in output
    for check in ALL_CHECKS:
        assert check.__name__.removeprefix("check_") in output
    assert "temperature=0" in output
    assert "256 tokens" in output
    assert "1024 tokens" in output


def test_cli_fail_and_min_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    bad_responses = {**_GOOD_RESPONSES, "Say hello": "[/INST] Hello!"}
    monkeypatch.setattr(
        "llm_quality_gate.cli.OpenAICompatClient",
        lambda **_kw: _StubClient(bad_responses),
    )

    fail_res = runner.invoke(
        app, ["--base-url", "http://localhost:8000/v1", "--model", "demo-model"]
    )
    assert fail_res.exit_code == 1

    partial_res = runner.invoke(
        app,
        [
            "--base-url",
            "http://localhost:8000/v1",
            "--model",
            "demo-model",
            "--min-pass",
            str(len(ALL_CHECKS) - 1),
        ],
    )
    assert partial_res.exit_code == 0


def test_cli_rejects_out_of_range_min_pass() -> None:
    res_neg = runner.invoke(
        app,
        [
            "--base-url",
            "http://localhost:8000/v1",
            "--model",
            "demo",
            "--min-pass",
            "-1",
        ],
    )
    assert res_neg.exit_code != 0

    res_high = runner.invoke(
        app,
        [
            "--base-url",
            "http://localhost:8000/v1",
            "--model",
            "demo",
            "--min-pass",
            str(len(ALL_CHECKS) + 1),
        ],
    )
    assert res_high.exit_code != 0


@pytest.mark.parametrize("use_env_key", [False, True])
def test_endpoint_tests_every_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, use_env_key: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)
    (tmp_path / ".env").write_text("API_KEY=file-key\n")
    key = "file-key"
    if use_env_key:
        key = "environment-key"
        monkeypatch.setenv("API_KEY", key)
    ids = ["org/modelo", "org_modelo"]

    def discover(base_url: str, api_key: str, timeout: float) -> list[str]:
        assert (base_url, api_key, timeout) == ("http://local/v1", key, 5)
        return ids

    def client(model: str, **kwargs: Any) -> _StubClient:
        assert kwargs["api_key"] == key and kwargs["no_thinking"]
        return _StubClient({} if model == ids[0] else _GOOD_RESPONSES)

    monkeypatch.setattr("llm_quality_gate.cli.list_models", discover)
    monkeypatch.setattr("llm_quality_gate.cli.OpenAICompatClient", client)
    args = ["--base-url", "http://local/", "--timeout", "5", "--no-thinking"]
    result = runner.invoke(app, args)
    output = _plain_output(result.output)
    assert result.exit_code == 1
    assert f"FAIL: {ids[0]}" in output and f"PASS: {ids[1]}" in output
    assert list(tmp_path.iterdir()) == [tmp_path / ".env"]


def test_cli_discovery_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def discover(base_url: str, api_key: str, timeout: float) -> list[str]:
        raise ValueError("nenhum modelo encontrado")

    monkeypatch.setattr("llm_quality_gate.cli.list_models", discover)
    result = runner.invoke(app, ["--base-url", "http://local/v1/"])
    assert result.exit_code == 2
    assert "http://local/v1/models: nenhum modelo encontrado" in _plain_output(result.output)


def test_cli_rejects_api_key_option() -> None:
    result = runner.invoke(app, ["--base-url", "http://local", "--api-key", "unused"])
    assert result.exit_code == 2
    assert "No such option" in _plain_output(result.output)
