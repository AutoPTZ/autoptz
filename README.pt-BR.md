<div align="center">

<img src="autoptz/assets/AutoPTZLogo.png" alt="AutoPTZ" width="140" />

# AutoPTZ

**Rastreamento de câmeras PTZ com IA — detecta pessoas, trava em um alvo e move a câmera para acompanhá-lo automaticamente.**

[English](README.md) · **Português (Brasil)**

[Instalação](docs/pt-BR/installation.md) · [Configuração](docs/pt-BR/configuration.md) · [Desempenho](docs/pt-BR/performance.md) · [Compilação](docs/pt-BR/building.md) · [Arquitetura](docs/pt-BR/architecture.md) · [Solução de problemas](docs/pt-BR/troubleshooting.md)

</div>

---

> Esta é a tradução em português do [README original](README.md). Em caso de
> divergência, vale a versão em inglês.

O AutoPTZ é um aplicativo de desktop multiplataforma (Qt Widgets nativo / PySide6)
que executa, para cada câmera, um pipeline de visão em tempo real — **detectar →
rastrear → reidentificar → pose → mirar → comandar o PTZ** — e envia comandos
suaves de pan/tilt/zoom para que a câmera mantenha a pessoa escolhida enquadrada.
Ele foi feito para produção ao vivo: várias câmeras, identidade estável do alvo
mesmo com oclusões e degradação graciosa quando falta um modelo ou dispositivo (a
visualização ao vivo sempre continua funcionando).

## Novidades da versão 2.3

- **PTZ** move a câmera. **Recorte automático** acompanha a pessoa dentro da imagem. **Híbrido** combina os dois em uma única saída. Use a prévia limpa para conferir o enquadramento.
- Em **Conexão PTZ**, escolha **VISCA IP · Direto** para reduzir comandos repetidos ou **Tradicional** para consultar a posição e usar limites de movimento. Se o PTZ via NDI responder bem, mantenha-o. Para VISCA, comece com TCP. Use UDP se a câmera exigir ou se os testes mostrarem menor atraso e paradas confiáveis. Use a porta indicada pelo fabricante e teste a parada antes de rastrear. A conexão USB serial é independente.
- O OBS é opcional. Ative um link local por câmera ou configure [webcams por plataforma](docs/mac-webcams.md). No Mac, o RC1 não inclui a extensão. A partir do RC2, use a versão assinada e aprove a extensão no próprio AutoPTZ.
- Para testar com vídeos locais, execute `python -m tools.bench.live_wall --guides`. Veja o [guia de operação](docs/live-cameras.md) em inglês para as medições mais recentes.

## Destaques

- **Várias câmeras** — cada câmera roda no seu próprio worker; as identidades
  ficam estáveis por câmera, sem bugs de estado compartilhado entre câmeras.
- **Rastreamento condicionado à identidade** — clique em uma pessoa para
  escolhê-la como alvo; o reconhecimento facial e a ReID de aparência
  (opcionais) reassociam a pessoa certa após oclusões.
- **Controle PTZ suave** — predição de movimento, suavização one-euro, PD com
  feed-forward de velocidade, uma zona de silêncio interna de enquadramento, zoom
  fixo por padrão e comportamento de manter a posição quando o alvo é perdido.
- **Roda em qualquer lugar, com rapidez** — o ONNX Runtime escolhe o melhor
  acelerador de cada plataforma (Apple CoreML, NVIDIA TensorRT/CUDA, DirectML no
  Windows, Intel OpenVINO, CPU) com ajustes por EP (FP16, cache persistente de
  engines do TensorRT, otimização completa do grafo). Veja [Desempenho](docs/pt-BR/performance.md).
- **Backends PTZ** — VISCA via USB, VISCA via IP, ONVIF e NDI.
- **Interface multilíngue** — inglês e português do Brasil; escolha em
  **Exibir → Idioma** (veja [Traduções](docs/translations.md)).
- **Atualizações no app** — consulta os Releases do GitHub e baixa o arquivo
  correspondente ao seu sistema para abrir o instalador/novo AppImage. Por padrão
  só versões estáveis; para receber pré-lançamentos, ative em
  **Ajuda → Atualizações**.

## Início rápido (a partir do código-fonte)

Requer **Python 3.12+**.

```bash
git clone https://github.com/AutoPTZ/autoptz
cd autoptz

# Crie o venv na RAIZ DO PROJETO (não dentro de autoptz/)
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Pilha completa (detecção + rastreamento + interface), código-fonte editável:
python tools/install.py --editable

python -m autoptz                # abre o app
python -m autoptz --selftest     # verifica as bases e sai
```

Use **Motor → Modelos...** para colocar em cache os níveis de detector e o modelo
de pose no diretório de dados do aplicativo da plataforma. Sem os modelos
necessários, o AutoPTZ desativa os controles dos recursos afetados e, sempre que
possível, mantém a visualização ao vivo. Níveis de detector ausentes não são
baixados ao trocar de nível, a menos que o download automático de modelos esteja
ativado nessa janela.

### Escolhendo o acelerador

O `tools/install.py` detecta o sistema e a GPU e mostra cada comando pip antes de
executá-lo. Use `--dry-run` para revisar o plano. Arquivos de requisitos estáticos
não conseguem inspecionar CUDA/TensorRT, então você ainda pode forçar o wheel do
ONNX Runtime explicitamente:

```bash
python tools/install.py --dry-run
python tools/install.py --accelerator nvidia --editable
python tools/install.py --accelerator openvino --editable
python tools/install.py --accelerator cpu --editable
```

Só é possível ter um wheel `onnxruntime*` instalado por vez — veja
[Desempenho](docs/pt-BR/performance.md).

## Instaladores

Os instaladores prontos são publicados na
[página de Releases](https://github.com/AutoPTZ/autoptz/releases): um `.dmg` para
macOS, um instalador (`.exe`) para Windows e um `AppImage` para Linux. Para
compilá-los você mesmo, veja [docs/pt-BR/building.md](docs/pt-BR/building.md).

Depois de instalar, **Ajuda → Atualizações → Verificar agora…** baixa o arquivo
correspondente ao seu sistema, abre-o e fecha o AutoPTZ para que a atualização
termine. Se uma versão não tiver o arquivo para o seu sistema, o AutoPTZ abre a
página do release.

## Documentação

| Documento | O que contém |
| --- | --- |
| [Instalação](docs/pt-BR/installation.md)   | A partir do código-fonte e instaladores prontos, por plataforma. |
| [Configuração](docs/pt-BR/configuration.md) | Todos os ajustes: nível do detector, intervalo de detecção, enquadramento, suavização, ganhos do PTZ. |
| [Desempenho](docs/pt-BR/performance.md)     | Matriz de dispositivos/precisão multiplataforma e o benchmark `ep_compare`. |
| [Compilação](docs/pt-BR/building.md)        | Pacotes PyInstaller → DMG / instalador do Windows / AppImage. |
| [Arquitetura](docs/pt-BR/architecture.md)   | Mapa de módulos e fluxo de dados por quadro. |
| [Solução de problemas](docs/pt-BR/troubleshooting.md) | Problemas comuns (sem caixas, câmera errada, rastreamento lento). |
| [Traduções](docs/translations.md)           | Idiomas da interface (inglês, português do Brasil) e como adicionar ou atualizar um. |
| [Contribuindo](CONTRIBUTING.pt-BR.md)       | Ambiente de desenvolvimento, verificações de lint/tipos/testes, política de branches. |
| [Flags de ambiente](docs/pt-BR/flags.md)    | Todas as variáveis `AUTOPTZ_*` lidas pelo app. |

## Licença e modelos

O AutoPTZ é licenciado sob a GNU Affero General Public License v3.0. Veja
[LICENSE.md](LICENSE.md) e [NOTICE.md](NOTICE.md) para os avisos sobre modelos de
terceiros e dependências opcionais.
