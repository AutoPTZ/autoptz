# Instalação

> Tradução em português de [installation.md](../installation.md). Em caso de
> divergência, vale a versão em inglês.

## Instaladores prontos (recomendado)

Baixe a versão mais recente para o seu sistema na
[página de Releases](https://github.com/AutoPTZ/autoptz/releases):

- **macOS** — `AutoPTZ-<versão>-macos-arm64.dmg` (Apple Silicon) ou
  `…-macos-x86_64.dmg` (Intel). Abra o arquivo e arraste o **AutoPTZ** para
  Aplicativos. Releases assinados e notarizados abrem normalmente. Se você compilar
  sem assinatura, na primeira abertura é preciso: clicar com o botão direito no
  app → **Abrir** → **Abrir** (ou Ajustes do Sistema → Privacidade e Segurança →
  *Abrir Mesmo Assim*).
- **Windows** — `AutoPTZ-<versão>-windows-x64-setup.exe`. Execute-o; ele cria
  atalhos no menu Iniciar e na área de trabalho e um desinstalador. O SmartScreen
  pode avisar sobre o instalador sem assinatura — **Mais informações → Executar
  assim mesmo**.
- **Linux** — `AutoPTZ-<versão>-linux-x86_64.AppImage`. Dê permissão com `chmod +x`
  e execute.

O app consulta os Releases do GitHub ao iniciar e em **Ajuda → Atualizações →
Verificar agora…**. Quando há uma versão mais nova, o AutoPTZ baixa o arquivo
correspondente ao seu sistema, abre-o e fecha para que o instalador/novo AppImage
possa terminar. Se esse release não incluir o arquivo para o seu sistema, o
AutoPTZ abre a página do release.

## A partir do código-fonte

Requer **Python 3.12+**.

```bash
git clone https://github.com/AutoPTZ/autoptz
cd autoptz
python3.12 -m venv .venv            # na raiz do repositório, NÃO dentro de autoptz/
source .venv/bin/activate           # Windows: .venv\Scripts\activate
python tools/install.py --editable
python -m autoptz
```

O `python tools/install.py` padrão é **sem torch** (de 2 a 3 GB mais leve): a
detecção roda no ONNX Runtime, o rastreamento de vários objetos usa o rastreador
IoU leve embutido, e os pesos de detector/pose são obtidos pelo download dos ONNX
já prontos. Os dois recursos de contingência que dependem do PyTorch são extras
opcionais:

```bash
python tools/install.py --editable                 # padrão enxuto, sem torch
python tools/install.py --full --editable          # + extras de rastreamento e exportação
python tools/install.py --with-tracking --editable # somente boxmot
python tools/install.py --with-export --editable   # somente ultralytics
```

- **tracking** (`requirements/tracking.txt`, `boxmot`) — rastreadores
  BoT-SORT/DeepOCSORT/ByteTrack robustos a oclusão e o backend de ReID OSNet usado
  para recuperar a pessoa pela aparência do corpo após uma oclusão.
- **export** (`requirements/export.txt`, `ultralytics`) — contingência para
  exportar o YOLO11 `.pt` → ONNX, usada somente quando o download do ONNX pronto
  não está acessível.

- `requirements/base.txt` — núcleo sem torch: ONNX Runtime, OpenCV, PySide6, PyAV,
  insightface, bibliotecas PTZ, além de auxiliares de câmera específicos de cada
  sistema por meio de marcadores do pip.
- `requirements/tracking.txt` / `requirements/export.txt` — extras opcionais com
  torch (acima); `--dev` e o CI instalam os dois automaticamente (a suíte de
  testes precisa deles).
- `requirements/ui.txt` — somente interface (sem a pilha de ML), para trabalhos
  rápidos na UI.
- `requirements/dev.txt` — pytest, ruff, mypy (mais os extras de rastreamento e
  exportação).
- `tools/install.py` — um ponto de entrada de instalação legível que escolhe o
  perfil certo e impede que vários wheels `onnxruntime*` coexistam.

### Aceleradores

O instalador usa por padrão escolhas locais seguras: CoreML pelo wheel base no
macOS, DirectML no Windows, NVIDIA no Linux quando há `nvidia-smi` e CPU nos
demais casos. Para revisar ou substituir:

```bash
python tools/install.py --dry-run
python tools/install.py --accelerator cpu --editable
python tools/install.py --accelerator directml --editable   # Windows
python tools/install.py --accelerator nvidia --editable     # Windows/Linux
python tools/install.py --accelerator openvino --editable
```

A instalação manual do acelerador continua possível: instale
`requirements/base.txt`, desinstale todos os pacotes `onnxruntime*` e instale
exatamente um entre `requirements/gpu-nvidia.txt`, `requirements/gpu-directml.txt`
ou `requirements/openvino.txt`.

### Observações por plataforma

- **macOS** — o `requirements/base.txt` instala os pacotes PyObjC AVFoundation por
  meio de marcadores, de modo que a captura nativa consiga associar câmeras pelo
  `uniqueID` estável. O suporte a NDI vem do pacote `cyndilib` do
  `requirements/base.txt`.
- **Windows** — o DirectML é o caminho de GPU padrão porque funciona sem CUDA. Use
  `--accelerator nvidia` somente em máquinas com CUDA 12.x + cuDNN 9.x (e
  TensorRT 10.x, se quiser usar o TensorRT).
- **Linux** — instale as bibliotecas de sistema do Qt: `libegl1 libgl1
  libxkbcommon0 libdbus-1-3` e o conjunto `libxcb-*` (veja [building.md](building.md)).

### Configuração dos modelos

Os builds de release podem iniciar sem os pesos dos modelos embutidos. Use
**Motor → Modelos...** ou execute `python -m tools.fetch_models` para colocar em
cache os níveis de detector, o modelo de pose e o pacote facial do InsightFace
antes de ficar offline. Nessa janela você pode baixar ou remover os modelos de
detector/pose **e o pacote de reconhecimento facial** (o pacote facial tem uma
linha própria com Baixar / Remover); os pesos de ReID continuam sendo gerenciados
pelo pacote de origem. `python -m tools.fetch_models` continua sendo a forma de
preparar os mesmos pacotes sem interface, para instaladores offline.
O AutoPTZ não baixa silenciosamente um nível de detector ausente quando você troca
de modelo, a menos que **Baixar automaticamente um nível de detector ausente
quando eu o selecionar** esteja ativado nessa janela.

O painel Serviços mostra por que cada modelo é necessário e desativa os controles
dos recursos cujo modelo/dependência está ausente. O pacote facial pode ser
baixado/removido no Gerenciador de Modelos quando está no cache de dados do
AutoPTZ; um pacote embutido no app, definido por `INSIGHTFACE_HOME` ou em
`~/.insightface` é carregado, mas nunca apagado. Revise as licenças dos modelos de
origem antes de redistribuí-los. Veja [`NOTICE.md`](../../NOTICE.md).

## Verificação

```bash
python -m autoptz --selftest --log-level INFO
```

Mostra o provedor de execução selecionado e exercita a infraestrutura de memória
compartilhada e de mensagens.
