"""Testes unitários dos checks com cliente fake (sem rede)."""

from __future__ import annotations

from typing import Any

from llm_quality_gate.checks import (
    _SHORT_CHECK_MAX_TOKENS,
    check_arithmetic,
    check_chat_template,
    check_instruction_following,
    check_json_output,
    check_known_fact,
    check_no_repetition_loop,
)


class FakeClient:
    """Retorna respostas pré-configuradas por substring do prompt."""

    def __init__(self, mapping: dict[str, str], default: str = "") -> None:
        self._mapping = mapping
        self._default = default
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        self.calls.append({"messages": messages, "kwargs": kwargs})
        prompt = messages[-1]["content"]
        for key, value in self._mapping.items():
            if key in prompt:
                return value
        return self._default


def test_known_fact_pass() -> None:
    client = FakeClient({"capital of France": "Paris"})
    result = check_known_fact(client)
    assert result.passed
    assert "resposta válida" in result.detail


def test_known_fact_fail() -> None:
    client = FakeClient({"capital of France": "I think it might be Lyon."})
    result = check_known_fact(client)
    assert not result.passed
    assert "esperava 'paris'" in result.detail


def test_known_fact_fail_substring_false_positive() -> None:
    client = FakeClient({"capital of France": "No comparison is possible."})
    assert not check_known_fact(client).passed


def test_arithmetic_pass() -> None:
    client = FakeClient({"17 + 25": "42"})
    result = check_arithmetic(client)
    assert result.passed
    assert "resposta válida" in result.detail


def test_arithmetic_fail() -> None:
    client = FakeClient({"17 + 25": "43"})
    result = check_arithmetic(client)
    assert not result.passed
    assert "esperava '42'" in result.detail


def test_json_output_pass() -> None:
    client = FakeClient({"JSON object": '{"name": "Alice", "age": 30}'})
    result = check_json_output(client)
    assert result.passed
    assert client.calls[0]["kwargs"]["max_tokens"] == _SHORT_CHECK_MAX_TOKENS


def test_json_output_tolerates_markdown_fence() -> None:
    client = FakeClient(
        {"JSON object": '```json\n{"name": "Alice", "age": 30}\n```'}
    )
    assert check_json_output(client).passed


def test_json_output_fail_invalid() -> None:
    client = FakeClient({"JSON object": "name: Alice, age: 30"})
    assert not check_json_output(client).passed


def test_json_output_fail_wrong_content() -> None:
    client = FakeClient({"JSON object": '{"name": "Bob", "age": 30}'})
    assert not check_json_output(client).passed


def test_json_output_fail_non_integer_age() -> None:
    for payload in [
        '{"name": "Alice", "age": "30"}',
        '{"name": "Alice", "age": 30.5}',
        '{"name": "Alice", "age": true}',
        '["Alice", 30]',
    ]:
        client = FakeClient({"JSON object": payload})
        assert not check_json_output(client).passed


def test_instruction_following_pass() -> None:
    client = FakeClient({"ALPHA BRAVO CHARLIE": "ALPHA BRAVO CHARLIE"})
    result = check_instruction_following(client)
    assert result.passed
    assert "resposta exata" in result.detail


def test_instruction_following_tolerates_trailing_punctuation() -> None:
    client = FakeClient({"ALPHA BRAVO CHARLIE": "ALPHA BRAVO CHARLIE."})
    assert check_instruction_following(client).passed


def test_instruction_following_fail_lowercase() -> None:
    client = FakeClient({"ALPHA BRAVO CHARLIE": "alpha bravo charlie"})
    assert not check_instruction_following(client).passed


def test_instruction_following_fail_extra_text() -> None:
    client = FakeClient(
        {"ALPHA BRAVO CHARLIE": "Sure! ALPHA BRAVO CHARLIE"}
    )
    assert not check_instruction_following(client).passed


def test_no_repetition_pass() -> None:
    paragraph = (
        "The sky appears blue because sunlight scatters in the atmosphere. "
        "Shorter blue wavelengths scatter more than longer red ones. "
        "This effect is known as Rayleigh scattering. "
        "As a result, we perceive the daytime sky as blue."
    )
    client = FakeClient({"sky is blue": paragraph})
    assert check_no_repetition_loop(client).passed


def test_no_repetition_fail_loop() -> None:
    client = FakeClient({"sky is blue": "the sky is blue " * 30})
    assert not check_no_repetition_loop(client).passed


def test_no_repetition_fail_too_short() -> None:
    client = FakeClient({"sky is blue": "Because of scattering."})
    assert not check_no_repetition_loop(client).passed


def test_chat_template_pass() -> None:
    client = FakeClient({"Say hello": "Hello, how are you today?"})
    assert check_chat_template(client).passed


def test_chat_template_fail_leak() -> None:
    client = FakeClient(
        {"Say hello": "<|im_start|>assistant\nHello!<|im_end|>"}
    )
    result = check_chat_template(client)
    assert not result.passed
    assert "<|im_start|>" in result.detail


def test_chat_template_fail_thinking_tag_leak() -> None:
    client = FakeClient(
        {"Say hello": "I should say hello briefly.</think>Hello!"}
    )
    result = check_chat_template(client)
    assert not result.passed
    assert "</think>" in result.detail


def test_chat_template_fail_empty() -> None:
    client = FakeClient({"Say hello": "   "})
    result = check_chat_template(client)
    assert not result.passed
    assert "resposta vazia" in result.detail
