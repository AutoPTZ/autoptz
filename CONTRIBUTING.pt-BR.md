# Contribuindo com o AutoPTZ

> Tradução em português de [CONTRIBUTING.md](CONTRIBUTING.md). Em caso de
> divergência, vale a versão em inglês.

Obrigado por ajudar! Este guia cobre a configuração local e as verificações que o
CI exige.

## Configuração

Requer **Python 3.12+**.

```bash
git clone https://github.com/AutoPTZ/autoptz
cd autoptz
python3.12 -m venv .venv            # at the repo root
source .venv/bin/activate           # Windows: .venv\Scripts\activate
python tools/install.py --dev --editable
pre-commit install                  # optional but recommended
```

## Verificações de qualidade (o que o CI executa)

As cinco precisam passar no macOS, no Windows e no Linux:

```bash
ruff check autoptz/ tests/ tools/          # lint
ruff format --check autoptz/ tests/ tools/ # formatting
mypy autoptz/engine/runtime/ autoptz/config/   # strict types on the typed core
pytest tests/ -v --timeout=60              # unit tests
python -m autoptz --selftest               # smoke test
```

O `pre-commit` executa ruff + ruff-format (e verificações básicas de higiene) a cada
commit, para que a formatação nunca se desvie. Execute
`pre-commit run --all-files` para aplicá-lo em tudo.

### Tipagem

O `mypy` roda com `--strict` no núcleo tipado (`engine/runtime/`, `config/`). A
interface e o pipeline estão no meio da migração de tipagem e ficam excluídos no
`pyproject.toml`; se você tipar completamente um desses módulos, retire-o da lista
de exclusão. Os testes não precisam de anotações estritas (veja a substituição
`tests.*` do mypy).

## Convenções

- **O formato e a largura da linha são responsabilidade do `ruff format`** (100
  colunas). Não quebre linhas à mão para brigar com ele; execute o formatador.
- **Siga o código ao redor** — densidade de comentários, nomes e idiomas.
- **Nunca falhe de forma fatal por falta de modelo/dependência** — degrade para
  somente visualização ao vivo e registre uma única mensagem acionável (veja os
  auxiliares `_log_*_once` existentes).
- **As câmeras são endereçadas por UUID**, nunca pelo índice da lista.
- Módulos grandes estão sendo divididos em submódulos coesos (por exemplo,
  `engine/worker/`) — prefira colocar código novo e coeso em um módulo próprio, em
  vez de engordar os gigantes.

## Textos visíveis ao usuário e traduções

Envolva os textos da interface em `QCoreApplication.translate("Context", "English
text")` (veja [docs/translations.md](docs/translations.md)), depois execute
`python tools/i18n.py update`, traduza as novas entradas em
`autoptz/ui/translations/*.ts` e execute `python tools/i18n.py release`. O
`tests/test_i18n.py` verifica isso.

## Ramificação

A `main` é o tronco. Crie o seu branch a partir da `main`, mantenha a suíte verde e
abra um PR de volta para a `main`. Os releases saem ao enviar uma tag `vX.Y.Z`, que
deve corresponder a `autoptz.__version__` (o CI verifica). Veja
[docs/pt-BR/architecture.md](docs/pt-BR/architecture.md) para a organização do
código e [docs/pt-BR/building.md](docs/pt-BR/building.md) para os builds de
release/instaladores.
