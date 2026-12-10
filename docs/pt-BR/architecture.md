# Arquitetura

> Tradução em português de [architecture.md](../architecture.md). Em caso de
> divergência, vale a versão em inglês. Nomes de módulos, classes, funções e
> variáveis ficam em inglês.

O AutoPTZ 2.2 tem um único runtime de produção: a interface Qt Widgets mais
workers de câmera supervisionados, com propriedade compartilhada dos modelos,
quadros "o mais recente vence" independentes da fonte e rastreamento com zoom fixo
por padrão. A interface nunca bloqueia na captura, na inferência nem na E/S do PTZ,
e os workers nunca tocam no Qt.

O experimento independente de processo por câmera / modelo por processo filho foi
aposentado: a variável de ambiente `AUTOPTZ_PROCESS_PER_CAMERA` é ignorada e o
supervisor não cria processos filhos de câmera, a menos que as filas do servidor de
modelos compartilhado estejam ativas. `AUTOPTZ_MODEL_SERVER` continua sendo um
candidato arquitetural explícito, condicionado a critérios de release, e não um modo
normal do produto. Veja `docs/engineering/retired-experiments.md` e
`docs/release/2.2.0-reliability-gates.md` antes de promovê-lo ou removê-lo.

```
┌────────────────────────── UI process (PySide6, GUI thread) ──────────────────────────┐
│  app.run()  →  MainWindow  ──┬── EngineClient (typed command/telemetry bridge)         │
│                              ├── ShmFrameSource (reads preview frames from SHM)         │
│                              ├── UpdateManager (GitHub Releases check, off-thread)      │
│                              └── ConfigStore (SQLite settings + cameras)                │
│        ▲ telemetry / preview                              │ commands                    │
└────────┼─────────────────────────────────────────────────┼─────────────────────────────┘
         │                                                  ▼
┌────────┴───────────────────── Supervisor (owns + supervises workers) ──────────────────┐
│  start() → applies hardware prefs to env → starts one CameraWorker per camera           │
└────────┬───────────────────────────────────────────────────────────────────────────────┘
         ▼  (capture + inference/control threads per camera; shared model ownership)
┌────────────────────────────── CameraWorker ─────────────────────────────────────────────┐
│  capture thread:  FrameSource.read() → SHM preview → hand newest frame to inference       │
│  inference thread: detect → track → reID recover → pose → aim → PTZ controller → backend  │
└──────────────────────────────────────────────────────────────────────────────────────────┘
```

(Diagrama mantido em inglês, pois usa os nomes reais dos módulos e classes. Em
resumo: o processo da interface fala com o `Supervisor` por comandos tipados e
recebe telemetria e quadros de visualização; o `Supervisor` inicia um
`CameraWorker` por câmera, com uma thread de captura e uma de inferência/controle.)

## Fluxo de dados por quadro

```
BGR frame
  └─ PersonDetector.detect()      detect.py     YOLO11 ONNX via ONNX Runtime (best EP)
     └─ Tracker.update()          track.py      BoT-SORT/ByteTrack (boxmot) or IoU fallback
        └─ BodyReID.recover()     reid.py       OSNet appearance re-bind of the target
        └─ PoseEstimator + framing pose.py/framing.py   torso/upper-body aim anchor
           └─ aim fusion + smoothing  (camera_worker)   pose anchor ⊕ bbox, EMA smoothing
              └─ PTZController.step()  ptz/controller.py  predict → deadzone → one-euro →
                                                          PD + velocity FF → response curve
                 └─ backend.move_velocity()  ptz/*.py     VISCA-USB / VISCA-IP / ONVIF / NDI
```

Em resumo: o quadro BGR passa pelo detector de pessoas (YOLO11 em ONNX), pelo
rastreador (BoT-SORT/ByteTrack ou o IoU embutido), pela ReID de corpo (recupera o
alvo pela aparência), pela estimativa de pose e enquadramento (âncora de mira no
tronco/parte superior do corpo), pela fusão e suavização da mira (âncora de pose ⊕
caixa, suavização EMA) e pelo `PTZController` (predição → zona morta → one-euro →
PD + feed-forward de velocidade → curva de resposta), até o backend PTZ
(VISCA-USB / VISCA-IP / ONVIF / NDI).

## Mapa de pacotes

| Caminho | Responsabilidade |
| --- | --- |
| `autoptz/config/` | Modelos pydantic imutáveis (`models.py`) + `ConfigStore` com SQLite (`store.py`). |
| `autoptz/engine/runtime/` | `inference.py` (seleção de EP + sessões ORT ajustadas), `models.py` (obtenção/exportação de modelos), `messages.py` (comandos/telemetria tipados), `shm.py` (anel de quadros em memória compartilhada). |
| `autoptz/engine/pipeline/` | `detect.py`, `track.py`, `reid.py`, `pose.py`, `framing.py`, `identify.py`, `ingest.py`, `avf_capture.py`, `pool.py`. |
| `autoptz/engine/ptz/` | `controller.py` (suavização/PD/máquina de estados do zoom) + backends `visca_usb.py`, `visca_ip.py`, `onvif_ptz.py`, `ndi_ptz.py`, `factory.py`. |
| `autoptz/engine/discovery/` | Descoberta de câmeras USB/rede/NDI. |
| `autoptz/engine/identity/` | Serviço de galeria de identidades (embeddings de rosto/ReID). |
| `autoptz/engine/worker/` | Módulos de apoio do worker extraídos de `camera_worker`: `frame_source.py` (FrameSource + ritmo de fps + construção da fonte) e `stacks.py` (verificações de capacidade de ML + construtores das pilhas de detector/rosto). |
| `autoptz/engine/camera_worker.py` | O próprio `CameraWorker` — threads de captura e inferência, tratamento de comandos, telemetria. |
| `autoptz/engine/supervisor.py` | Inicia/supervisiona um worker (threads) por câmera; publica as preferências de hardware no ambiente antes de iniciar. |
| `autoptz/ui/` | `app.py` (entrada), `engine_client.py` (ponte Qt) + `list_models.py` (modelos de câmera/identidade/layout), `branding.py`, `update_manager.py`, `theme.py`, `frames.py`, `log_bridge.py`, `widgets/` (janela principal, parede de câmeras/blocos, painéis, diálogos; auxiliares puros separados em `tile_helpers.py` / `properties_helpers.py`). |
| `autoptz/update/` | `checker.py` interpreta os Releases do GitHub; `installer.py` baixa e abre o arquivo correspondente ao sistema. |

## Convenções principais

- **As câmeras são endereçadas por UUID estável** em todo lugar — nunca pela
  posição na lista.
- **Os objetos de configuração são modelos pydantic congelados**, seguros para
  passar entre processos.
- **Nada falha de forma fatal por falta de modelo/dependência** — o pipeline
  degrada para somente visualização ao vivo e registra uma única mensagem
  acionável.
- **As preferências de hardware chegam aos workers pelo ambiente**
  (`AUTOPTZ_FORCE_EP`, `AUTOPTZ_PRECISION`, `AUTOPTZ_ORT_INTRA_THREADS`), definidas
  pelo supervisor e lidas por `inference.prefs_from_env()` — as threads de worker
  de produção as leem no mesmo processo, e os modos de processo explícitos do Labs
  as herdam.
- **A seleção de EP é centralizada** em `engine/runtime/inference.py`; veja
  [Desempenho](performance.md).
