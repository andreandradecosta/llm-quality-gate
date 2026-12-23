# llm-quality-gate

Smoke test semântico para LLMs self-hosted. Verifica se um endpoint
OpenAI-compatível (vLLM, Ollama, llama.cpp, TGI, LM Studio) está
**respondendo corretamente** — não é um benchmark de performance.

## Uso

```bash
uv run llm-quality-gate http://localhost:8000
```

```bash
# A partir de outro diretório, substitua o caminho pelo do seu clone local:
uv run --project /caminho/para/llm-quality-gate llm-quality-gate http://localhost:8000/v1
```

O CLI consulta `/v1/models`, testa cada modelo em sequência e exibe os resultados e o resumo somente no terminal.
A URL pode ser informada com ou sem `/v1`. A opção `--base-url URL` continua
disponível como alternativa ao argumento posicional. Para repetir a bateria em
apenas um modelo, acrescente `--model meu-modelo`.

- Exit code `0`: todos os modelos atingiram o mínimo exigido.
- Exit code `1`: pelo menos um modelo ficou abaixo do mínimo.
- Exit code `2`: erro de uso ou de descoberta (inclui listagem vazia ou inválida).
- `--version`: exibe a versão instalada e sai, sem exigir o endpoint.
- `--help-all`: exibe a ajuda completa e o resumo dos testes, sem exigir o endpoint ou fazer requisições.
- `--timeout SEGUNDOS`: timeout por requisição (padrão: `60.0`).
- `--no-thinking`: desliga o modo reasoning/thinking (tenta `reasoning_effort="none"` e faz fallback para `chat_template_kwargs.enable_thinking=False`).
- `--min-pass N`: define o mínimo de testes aprovados por modelo (de 1 a 6). Com `0` ou sem a opção, os seis testes devem passar.

Se o endpoint exigir autenticação, defina `API_KEY` no ambiente ou no `.env`
do diretório em que o comando é executado. O ambiente tem precedência sobre
o arquivo; em cada fonte, `API_KEY` tem precedência sobre o alias `OPENAI_API_KEY`.
Para configurar o arquivo a partir da raiz do projeto:

```bash
cp .env.example .env   # preencha API_KEY no arquivo
```

## O que é testado

Esse resumo também está disponível no terminal com `llm-quality-gate --help-all`.

| Teste | Prompt (resumo) | Validação | O que detecta |
|---|---|---|---|
| `known_fact` | "What is the capital of France?" | Resposta contém `paris` | Resposta factual errada (quantização degradada, modelo errado) |
| `arithmetic` | "Compute 17 + 25" | Resposta contém o número `42` | Falha em raciocínio trivial |
| `json_output` | JSON com `name`/`age` de Alice, 30 | JSON parseável com `name == "alice"` e `age == 30` (tolera fences de markdown) | JSON inválido — quebra integrações que dependem de saída estruturada |
| `instruction_following` | "Reply with exactly these three words: ALPHA BRAVO CHARLIE" | Saída normalizada é exatamente `ALPHA BRAVO CHARLIE` | Desobediência a instrução de formato estrita |
| `no_repetition_loop` | Parágrafo de 3-4 frases sobre o céu azul | ≥10 palavras e nenhum n-grama de 8 palavras repetido | Degeneração por repetição em geração longa |
| `chat_template` | "Say hello in one short sentence." | Nenhum token especial na saída (`<\|im_start\|>`, `[INST]`, `<s>`, `</think>` etc.) e resposta não vazia | Chat template ou parser de reasoning mal configurado (vazamento de tokens especiais) |

A **validação é determinística**: regras fixas avaliam cada resposta, sem usar
outro LLM como juiz. Mesmo com `temperature=0`, as respostas podem variar. Os checks
curtos usam `max_tokens=256` e o de geração longa `max_tokens=1024`,
margem necessária para modelos com reasoning (ex.: GLM) que consomem
tokens de `reasoning_content` antes de responder.

## Comparativo com ferramentas existentes

| Ferramenta | Abordagem | Por que não atende |
|---|---|---|
| [promptfoo](https://github.com/promptfoo/promptfoo) (~25k★) | Framework de evals com YAML e assertions | Pesado (Node); foco em eval de aplicação, não em health check de endpoint |
| [DeepEval](https://github.com/confident-ai/deepeval) (~18k★) | Eval estilo pytest, métricas com LLM-juiz | Setup pesado; LLM-juiz é caro e não-determinístico |
| [LiteLLM](https://github.com/BerriAI/litellm) (~59k★) | Gateway com health check | Health check só verifica disponibilidade, sem validação semântica |
| [llmprobe](https://github.com/Jwrede/llmprobe) | Binário Go de monitoramento sintético | Foco em latência/TTFT; validação limitada a "é JSON válido" |
| [tiny_qa_benchmark_pp](https://github.com/vincentkoc/tiny_qa_benchmark_pp) | 52 perguntas gold + harness CI | Dataset + harness, não CLI "aponte e rode" |

**Lacuna identificada:** as ferramentas simples não validam semântica; as
que validam semântica não são simples. Este projeto preenche o meio-termo:
um "curl semântico" — CLI única que recebe a URL do endpoint, descobre os
modelos e avalia as respostas de cada um por regras fixas.

## Desenvolvimento

```bash
uv sync          # instala dependências no .venv
uv run pytest    # testes unitários (sem rede, cliente fake)
```

## Publicação no PyPI

O workflow `.github/workflows/publish-pypi.yml` usa **Trusted Publishing**:
o PyPI autentica o job do GitHub Actions sem exigir um token nos secrets.

### Configuração manual (uma vez)

1. Envie o workflow para a branch principal do repositório no GitHub.
2. No GitHub, em **Settings → Environments → New environment**, crie o ambiente `pypi`.
3. Entre no PyPI. Se esta for a primeira publicação do projeto, abra
   [Publishing](https://pypi.org/manage/account/publishing/) e adicione um *pending publisher*.
   Se o projeto já existir na sua conta, abra **Manage → Publishing** na página do projeto.
   Cadastre o publisher **GitHub** com os valores abaixo:

   | Campo | Valor |
   |---|---|
   | PyPI Project Name (primeira publicação) | `llm-quality-gate` |
   | Owner | `andreandradecosta` |
   | Repository name | `llm-quality-gate` |
   | Workflow name (nome do arquivo) | `publish-pypi.yml` |
   | Environment name | `pypi` |

### A cada versão

1. Escolha uma versão ainda não publicada no PyPI. Para a primeira release,
   a versão atual é `0.1.0`. Para alterá-la, execute `uv version NOVA_VERSAO`
   e envie as alterações de `pyproject.toml` e `uv.lock` ao GitHub.
2. No GitHub, em **Releases → Draft a new release**, selecione ou crie a tag
   `v<VERSÃO>` (por exemplo, `v0.1.0`) no commit que contém essa versão e o
   workflow. Clique em **Publish release**. Apenas criar a tag não dispara a publicação.
3. Acompanhe **Actions → Publicar no PyPI**. O workflow confere a tag, executa
   os testes, gera o wheel e o sdist e publica ambos no
   [PyPI](https://pypi.org/project/llm-quality-gate/). Se o ambiente `pypi`
   exigir aprovação, aprove o job de publicação no GitHub.
