"""CLI do llm-quality-gate.

Uso:
    llm-quality-gate http://localhost:8000/v1

Autenticação (se o endpoint exigir):
    API_KEY=segredo llm-quality-gate https://exemplo.com/v1
    # ou defina API_KEY (ou OPENAI_API_KEY) no ambiente ou no .env atual

Exit code 0 se todos os modelos passarem, 1 se houver reprovação, 2 em erro de descoberta.
"""

from __future__ import annotations

import os
from contextlib import closing
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Optional

import typer
from dotenv import dotenv_values
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from llm_quality_gate.checks import ALL_CHECKS, ChatClient, CheckResult
from llm_quality_gate.client import OpenAICompatClient, list_models

app = typer.Typer(
    help=(
        "Smoke test semântico para endpoints de LLM OpenAI-compatíveis. "
        "Autenticação: variável de ambiente API_KEY (ou OPENAI_API_KEY) "
        "ou arquivo .env no diretório atual."
    ),
    pretty_exceptions_show_locals=False,
)
console = Console()
err_console = Console(stderr=True)

_CHECK_SUMMARIES: dict[str, tuple[str, str]] = {
    "known_fact": (
        "Pergunta a capital da França; resposta em uma palavra.",
        "A resposta contém 'paris' como palavra.",
    ),
    "arithmetic": (
        "Solicita o cálculo de 17 + 25.",
        "A resposta contém 42 como número isolado.",
    ),
    "json_output": (
        "Solicita um JSON com name/age de Alice, 30.",
        "Objeto com name Alice e age inteiro 30; tolera blocos Markdown.",
    ),
    "instruction_following": (
        "Solicita exatamente ALPHA BRAVO CHARLIE.",
        "Normaliza espaços e aceita '.' ou '!' ao final; rejeita texto adicional.",
    ),
    "no_repetition_loop": (
        "Solicita um parágrafo de 3–4 frases sobre o céu azul.",
        "Exige ao menos 10 palavras e nenhum 8-grama repetido.",
    ),
    "chat_template": (
        "Solicita uma saudação em uma frase curta.",
        "Exige resposta não vazia e sem tokens especiais conhecidos.",
    ),
}


@dataclass
class ModelSummary:
    model: str
    passed: int
    total: int
    gate_ok: bool


def _api_key() -> str:
    env_key = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
    if env_key:
        return env_key
    config = dotenv_values(Path.cwd() / ".env")
    return config.get("API_KEY") or config.get("OPENAI_API_KEY") or "not-needed"


def _run_checks(client: ChatClient) -> list[CheckResult]:
    results: list[CheckResult] = []
    for check in ALL_CHECKS:
        try:
            results.append(check(client))
        except Exception as exc:  # noqa: BLE001 - falha de rede vira FAIL
            results.append(
                CheckResult(
                    name=check.__name__.removeprefix("check_"),
                    passed=False,
                    detail=f"erro ao executar: {type(exc).__name__}: {exc}",
                )
            )
    return results


def _render_table(results: list[CheckResult]) -> None:
    table = Table(title="LLM Quality Gate")
    table.add_column("Teste", style="bold")
    table.add_column("Status")
    table.add_column("Detalhe", overflow="fold", max_width=80)
    for r in results:
        status = "[green]PASS[/green]" if r.passed else "[red]FAIL[/red]"
        table.add_row(r.name, status, escape(r.detail))
    console.print(table)


def _render_check_summaries() -> None:
    table = Table(title="Testes executados por modelo")
    table.add_column("Teste", style="bold")
    table.add_column("Prompt (resumo)", overflow="fold")
    table.add_column("Validação", overflow="fold")
    for check in ALL_CHECKS:
        name = check.__name__.removeprefix("check_")
        prompt, validation = _CHECK_SUMMARIES[name]
        table.add_row(name, prompt, validation)
    console.print()
    console.print(table)
    console.print(
        "Todos usam temperature=0 e validação determinística, sem outro LLM como juiz."
    )
    console.print(
        "Limite de geração: 256 tokens; no_repetition_loop: 1024 tokens."
    )


def _show_version(value: bool) -> None:
    if value:
        typer.echo(f"llm-quality-gate {version('llm-quality-gate')}")
        raise typer.Exit()


def _show_help_all(ctx: typer.Context, value: bool) -> None:
    if not value or ctx.resilient_parsing:
        return
    formatter = ctx.make_formatter()
    ctx.command.format_help(ctx, formatter)
    # Com Rich, format_help escreve diretamente no console; sem Rich, usa o buffer.
    typer.echo(formatter.getvalue(), nl=False)
    _render_check_summaries()
    raise typer.Exit()


@app.command()
def run(
    base_url: Annotated[
        Optional[str],
        typer.Argument(help="URL base do endpoint (ex.: http://localhost:8000/v1)"),
    ] = None,
    base_url_option: Annotated[
        Optional[str],
        typer.Option(
            "--base-url",
            help="URL base do endpoint (alternativa ao argumento BASE_URL)",
        ),
    ] = None,
    model: Annotated[Optional[str], typer.Option(help="Testa somente este modelo")] = None,
    timeout: Annotated[float, typer.Option(help="Timeout por requisição (s)")] = 60.0,
    min_pass: Annotated[
        int,
        typer.Option(
            min=0,
            max=len(ALL_CHECKS),
            help="Mínimo de testes que devem passar (0 = todos)",
        ),
    ] = 0,
    no_thinking: Annotated[
        bool,
        typer.Option(
            "--no-thinking",
            help="Desliga o modo reasoning/thinking (ex.: modelos Qwen3)",
        ),
    ] = False,
    show_help_all: Annotated[
        bool,
        typer.Option(
            "--help-all",
            callback=_show_help_all,
            is_eager=True,
            help="Exibe a ajuda completa, incluindo o resumo dos testes, e sai.",
        ),
    ] = False,
    show_version: Annotated[
        bool, typer.Option("--version", callback=_show_version, is_eager=True,
                           help="Exibe a versão instalada e sai.")
    ] = False,
) -> None:
    """Executa a bateria de testes contra o endpoint informado.

    Se o endpoint exigir autenticação, informe a chave pela variável de
    ambiente API_KEY (ou o alias OPENAI_API_KEY) ou pelo arquivo .env no
    diretório atual. O ambiente tem precedência sobre o arquivo, e em cada
    fonte API_KEY tem precedência sobre OPENAI_API_KEY. Sem chave
    configurada, as requisições usam "not-needed".
    """
    if base_url is not None and base_url_option is not None:
        raise typer.BadParameter(
            "Informe o endpoint como argumento posicional ou com --base-url, não ambos.",
            param_hint="--base-url",
        )
    if base_url is None:
        base_url = base_url_option
    if base_url is None:
        raise typer.BadParameter(
            "Informe o endpoint como argumento posicional ou com --base-url.",
            param_hint="BASE_URL",
        )
    base_url = base_url.rstrip("/")
    if not base_url.endswith("/v1"):
        base_url += "/v1"
    api_key = _api_key()
    if model is None:
        try:
            models = list_models(base_url, api_key, timeout)
        except Exception as exc:
            err_console.print(f"Erro ao consultar {base_url}/models: {exc}", markup=False)
            raise typer.Exit(code=2) from exc
    else:
        models = [model]

    summaries: list[ModelSummary] = []
    for model_id in models:
        console.print(f"Modelo: {model_id}", markup=False)
        with closing(OpenAICompatClient(
            base_url=base_url, model=model_id, api_key=api_key,
            timeout=timeout, no_thinking=no_thinking,
        )) as client:
            results = _run_checks(client)
        _render_table(results)
        passed = sum(r.passed for r in results)
        total = len(results)
        summaries.append(ModelSummary(model_id, passed, total, passed >= (min_pass or total)))

    console.print("\nResumo:")
    for r in summaries:
        status = "[green]PASS[/green]" if r.gate_ok else "[red]FAIL[/red]"
        console.print(f"{status}: {escape(r.model)} ({r.passed}/{r.total} testes)")
    raise typer.Exit(code=0 if all(r.gate_ok for r in summaries) else 1)


if __name__ == "__main__":
    app()
