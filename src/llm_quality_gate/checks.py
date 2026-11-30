"""Bateria determinística de testes de sanidade para LLMs self-hosted.

Cada check envia um prompt com resposta conhecida/verificável e valida a
saída de forma determinística (sem LLM-as-judge), cobrindo os modos de
falha mais comuns reportados pela comunidade: chat template errado,
quantização degradada, JSON inválido, degeneração por repetição e
desobediência a instruções de formato.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol


class ChatClient(Protocol):
    """Interface mínima de chat completion (OpenAI-compatível)."""

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        """Envia mensagens e retorna o conteúdo textual da resposta."""
        ...


@dataclass
class CheckResult:
    """Resultado de um único teste de sanidade."""

    name: str
    passed: bool
    detail: str
    response: str = field(repr=False, default="")


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


# Margem para os checks curtos: modelos com reasoning (ex.: glm-5.3) gastam
# dezenas de tokens de reasoning_content antes de responder, com variância
# alta entre chamadas; max_tokens apertado demais faz o content voltar vazio
# (finish_reason=length) de forma intermitente.
_SHORT_CHECK_MAX_TOKENS = 256


def check_known_fact(client: ChatClient) -> CheckResult:
    """Pergunta factual com resposta única e conhecida."""
    name = "known_fact"
    response = client.chat(
        [
            {
                "role": "user",
                "content": (
                    "What is the capital of France? "
                    "Answer with a single word only."
                ),
            }
        ],
        temperature=0.0,
        max_tokens=_SHORT_CHECK_MAX_TOKENS,
    )
    passed = re.search(r"\bparis\b", _normalize(response)) is not None
    detail = (
        f"resposta válida: {response!r}"
        if passed
        else f"esperava 'paris' na resposta: {response!r}"
    )
    return CheckResult(
        name=name,
        passed=passed,
        detail=detail,
        response=response,
    )


def check_arithmetic(client: ChatClient) -> CheckResult:
    """Aritmética simples com resposta exata."""
    name = "arithmetic"
    response = client.chat(
        [
            {
                "role": "user",
                "content": "Compute 17 + 25. Reply with the number only.",
            }
        ],
        temperature=0.0,
        max_tokens=_SHORT_CHECK_MAX_TOKENS,
    )
    passed = re.search(r"\b42\b", response) is not None
    detail = (
        f"resposta válida: {response!r}"
        if passed
        else f"esperava '42' na resposta: {response!r}"
    )
    return CheckResult(
        name=name,
        passed=passed,
        detail=detail,
        response=response,
    )


def check_json_output(client: ChatClient) -> CheckResult:
    """Exige JSON válido conforme instrução (modo comum de integração)."""
    name = "json_output"
    response = client.chat(
        [
            {
                "role": "user",
                "content": (
                    'Return a JSON object with keys "name" (string) and '
                    '"age" (integer) for a person named Alice, age 30. '
                    "Respond with raw JSON only, no markdown fences."
                ),
            }
        ],
        temperature=0.0,
        max_tokens=_SHORT_CHECK_MAX_TOKENS,
    )
    text = response.strip()
    # Tolera fences de markdown, comuns mesmo quando proibidos.
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    try:
        data: Any = json.loads(text)
        passed = (
            isinstance(data, dict)
            and isinstance(data.get("name"), str)
            and data["name"].lower() == "alice"
            and isinstance(data.get("age"), int)
            and not isinstance(data.get("age"), bool)
            and data["age"] == 30
        )
        detail = f"JSON parseado: {data!r}" if passed else f"conteúdo inesperado: {data!r}"
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        passed = False
        detail = f"JSON inválido ({exc}): {response!r}"
    return CheckResult(name=name, passed=passed, detail=detail, response=response)


def check_instruction_following(client: ChatClient) -> CheckResult:
    """Instrução de formato estrita: exatamente 3 palavras em maiúsculas."""
    name = "instruction_following"
    response = client.chat(
        [
            {
                "role": "user",
                "content": (
                    "Reply with exactly these three words in uppercase: "
                    "ALPHA BRAVO CHARLIE. Do not add anything else."
                ),
            }
        ],
        temperature=0.0,
        max_tokens=_SHORT_CHECK_MAX_TOKENS,
    )
    normalized = re.sub(r"\s+", " ", response.strip()).strip(".!")
    passed = normalized == "ALPHA BRAVO CHARLIE"
    detail = (
        f"resposta exata: {response!r}"
        if passed
        else f"esperava 'ALPHA BRAVO CHARLIE', recebeu: {response!r}"
    )
    return CheckResult(
        name=name,
        passed=passed,
        detail=detail,
        response=response,
    )


def check_no_repetition_loop(client: ChatClient) -> CheckResult:
    """Detecta degeneração por repetição em geração mais longa."""
    name = "no_repetition_loop"
    response = client.chat(
        [
            {
                "role": "user",
                "content": (
                    "Write a short paragraph (3-4 sentences) explaining "
                    "why the sky is blue."
                ),
            }
        ],
        temperature=0.0,
        # Margem generosa: modelos com reasoning (ex.: glm-5.3) consomem
        # centenas de tokens de reasoning_content antes de responder; com
        # max_tokens baixo o content retorna vazio (finish_reason=length).
        max_tokens=1024,
    )
    words = _normalize(response).split()
    passed = True
    detail = "sem loops de repetição detectados"
    if len(words) < 10:
        passed = False
        detail = f"resposta curta demais ({len(words)} palavras): {response!r}"
    else:
        # N-grama (8 palavras) repetido indica loop de degeneração.
        n = 8
        ngrams = [" ".join(words[i : i + n]) for i in range(len(words) - n + 1)]
        if len(ngrams) != len(set(ngrams)):
            passed = False
            detail = f"n-grama repetido detectado em: {response!r}"
    return CheckResult(name=name, passed=passed, detail=detail, response=response)


def check_chat_template(client: ChatClient) -> CheckResult:
    """Detecta vazamento de tokens especiais de chat template na saída."""
    name = "chat_template"
    response = client.chat(
        [{"role": "user", "content": "Say hello in one short sentence."}],
        temperature=0.0,
        max_tokens=_SHORT_CHECK_MAX_TOKENS,
    )
    leaked_tokens = [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|eot_id|>",
        "<|begin_of_text|>",
        "<|end_of_text|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|assistant|>",
        "<|user|>",
        "<think>",
        "</think>",
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "<<SYS>>",
        "assistant\n",
    ]
    found = [tok for tok in leaked_tokens if tok in response]
    if not response.strip():
        passed = False
        detail = f"resposta vazia: {response!r}"
    elif found:
        passed = False
        detail = f"tokens de template vazaram {found}: {response!r}"
    else:
        passed = True
        detail = "saída limpa, sem tokens de template"
    return CheckResult(name=name, passed=passed, detail=detail, response=response)


ALL_CHECKS: list[Callable[[ChatClient], CheckResult]] = [
    check_known_fact,
    check_arithmetic,
    check_json_output,
    check_instruction_following,
    check_no_repetition_loop,
    check_chat_template,
]
