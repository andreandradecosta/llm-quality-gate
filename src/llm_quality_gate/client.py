"""Cliente OpenAI-compatível para endpoints de LLM self-hosted."""

from __future__ import annotations

from typing import Any

from openai import BadRequestError, OpenAI, UnprocessableEntityError


def list_models(base_url: str, api_key: str, timeout: float) -> list[str]:
    """Retorna os IDs distintos, na ordem anunciada pelo endpoint."""
    with OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0) as client:
        page = client.models.list()
        if not isinstance(page.data, list):
            raise ValueError("listagem inválida: 'data' deve ser uma lista")
        ids: dict[str, None] = {}
        for model in page:
            model_id = getattr(model, "id", None)
            if not isinstance(model_id, str) or not model_id.strip():
                raise ValueError("listagem inválida: modelo sem ID válido")
            ids[model_id] = None
        if not ids:
            raise ValueError("nenhum modelo encontrado")
        return list(ids)


class OpenAICompatClient:
    """Adapta um endpoint OpenAI-compatível à interface ChatClient."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "not-needed",
        timeout: float = 60.0,
        no_thinking: bool = False,
        max_retries: int = 0,
    ) -> None:
        self._model = model
        self._no_thinking = no_thinking
        self._use_chat_template_kwargs = False
        self._client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            max_retries=max_retries,
        )

    def close(self) -> None:
        self._client.close()

    def _create_with_chat_template_kwargs(
        self,
        messages: list[dict[str, str]],
        extra_body: dict[str, Any],
        kwargs: dict[str, Any],
    ) -> Any:
        return self._client.chat.completions.create(
            model=self._model,
            messages=messages,  # type: ignore[arg-type]
            extra_body={
                **extra_body,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            **kwargs,
        )

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        """Envia mensagens e retorna o conteúdo textual da resposta."""
        if self._no_thinking:
            # Desliga o modo reasoning/thinking para que max_tokens baixos não
            # sejam consumidos pelo reasoning_content. Tenta primeiro o
            # parâmetro padrão OpenAI `reasoning_effort` (aceito por vLLM e
            # servidores kimi-k3); se o servidor rejeitar o parâmetro (400/422),
            # cai para `chat_template_kwargs.enable_thinking` (estilo Qwen3) e
            # memoriza a escolha para chamadas seguintes.
            extra_body: dict[str, Any] = kwargs.pop("extra_body", None) or {}
            if self._use_chat_template_kwargs:
                completion = self._create_with_chat_template_kwargs(
                    messages, extra_body, kwargs
                )
            else:
                try:
                    completion = self._client.chat.completions.create(
                        model=self._model,
                        messages=messages,  # type: ignore[arg-type]
                        extra_body={**extra_body, "reasoning_effort": "none"},
                        **kwargs,
                    )
                except (BadRequestError, UnprocessableEntityError):
                    self._use_chat_template_kwargs = True
                    completion = self._create_with_chat_template_kwargs(
                        messages, extra_body, kwargs
                    )
        else:
            completion = self._client.chat.completions.create(
                model=self._model,
                messages=messages,  # type: ignore[arg-type]
                **kwargs,
            )
        if not completion.choices:
            raise ValueError("resposta do servidor não contém 'choices'")
        content = completion.choices[0].message.content
        return content or ""
