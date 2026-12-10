# Desempenho e aceleração multiplataforma

> Tradução em português de [performance.md](../performance.md). Em caso de
> divergência, vale a versão em inglês.

O produto inteiro é em tempo real, então velocidade e estabilidade da inferência
importam. O AutoPTZ executa detecção/pose pelo **ONNX Runtime**, que escolhe o
melhor **provedor de execução (EP)** para o seu hardware e ajusta a sessão para
cada EP.

## O que é automático

`engine/runtime/inference.py:make_session()` cria todas as sessões com:

- **Otimização completa do grafo** (`ORT_ENABLE_ALL`).
- **Opções de aceleração por EP:**
  - **CoreML** → `MLProgram` + `MLComputeUnits=ALL`. No Apple Silicon, o Neural
    Engine / GPU cuida da maior parte das operações em FP16. Nos Macs Intel não há
    ANE; o caminho realista é a CPU (a GPU AMD pode cuidar de algumas operações via
    Metal, mas a precisão efetiva é FP32 — não FP16).
  - **TensorRT** → FP16 + um **cache persistente de engines**, para que a
    construção do engine (que leva vários minutos) aconteça uma vez, e não a cada
    abertura, além de um cache de tempos.
  - **CUDA** → busca heurística do algoritmo de convolução do cuDNN.
  - **DirectML** → seleção do dispositivo. O modelo ONNX FP32 é passado como está;
    o DirectML não converte automaticamente para FP16, então a precisão efetiva é
    FP32.
  - **OpenVINO** → dispositivo `AUTO`, com dica de FP16. O dispositivo resolvido
    depende do ambiente de execução; em máquinas sem GPU dedicada ou NPU, o
    dispositivo recai na CPU e a precisão efetiva é FP32.
- **Limite de threads** — as threads intra-op padrão são `núcleos ÷ câmeras`, para
  que vários workers de câmera não sobrecarreguem a CPU.
- **Contingência segura** — um provedor que rejeita suas opções é tentado de novo
  sem elas, e qualquer falha de GPU rebaixa para a CPU. Cada etapa é registrada no
  log com o EP e a precisão efetivos, exibidos no painel **Info da câmera** e na
  janela **Sobre o AutoPTZ**.

## Escolhendo um acelerador

Use `python tools/install.py --dry-run` para ver o que será instalado. A
ferramenta mantém a troca do ONNX Runtime explícita porque só deve haver um wheel
`onnxruntime*` instalado por vez:

| Alvo | Instalação | Ordem dos EPs | Precisão efetiva |
| --- | --- | --- | --- |
| Apple Silicon | `python tools/install.py` | CoreML → CPU | FP16 (ANE/GPU via MLProgram) |
| Mac Intel | `python tools/install.py` | CoreML → CPU | FP32 (sem ANE; a CPU é o caminho realista; a GPU AMD pode cuidar de algumas operações) |
| Windows (padrão) | `python tools/install.py` | DirectML → CPU | FP32 (modelo FP32 passado como está, sem conversão automática) |
| Windows / Linux + NVIDIA | `python tools/install.py --accelerator nvidia` | TensorRT → CUDA → CPU | FP16 + cache de engines |
| CPU/iGPU Intel (qualquer sistema) | `python tools/install.py --accelerator openvino` | OpenVINO → CPU | FP32 (o dispositivo CPU é o mais comum; dispositivo GPU/NPU = dica de FP16) |
| Somente CPU (qualquer sistema) | `python tools/install.py --accelerator cpu` | CPU | FP32 |

Substituições (pela ligação supervisor → ambiente): `AUTOPTZ_FORCE_EP`,
`AUTOPTZ_PRECISION` (`auto`/`fp32`/`fp16`/`int8`), `AUTOPTZ_ORT_INTRA_THREADS`.
Elas também aparecem como `HardwarePrefs` (`force_ep`, `precision`,
`intra_op_threads`).

### INT8 (opcional)

Definir `precision = "int8"` executa um detector **quantizado dinamicamente**
(`ModelManager.ensure_detector_int8` coloca em cache um `*.int8.onnx` com cerca de
¼ do tamanho do FP32). Pode acelerar a inferência na CPU mas, para o grafo do YOLO,
cheio de convoluções, o ganho é modesto e pode custar um pouco de precisão — por
isso é **opcional**, não padrão. Meça com as suas imagens antes:
`python tools/bench/ep_compare.py --precision int8`. Se a quantização falhar, volta
automaticamente para FP32.

### RT-DETR (substituição direta)

O parser pré-NMS do detector já entende a saída COCO do RT-DETR (sem NMS). O nível
de detector do app só oferece os tamanhos do YOLO11; então, para testar o RT-DETR,
exporte você mesmo um ONNX `rtdetr-l`/`rtdetr-x` (por exemplo, via Ultralytics) e
aponte `AUTOPTZ_MODEL_PATH` para ele. Compare com o YOLO11 usando
`ep_compare`/`track_clip` no seu hardware antes de trocar.

## Ajustes para estabilidade

Para o rastreamento mais suave em máquinas limitadas (veja
[Configuração](configuration.md) para todos os ajustes):

- Reduza o **nível do detector** (Rápido/YOLO11n é o mais leve; o Auto o escolhe)
  e/ou o tamanho de entrada.
- Aumente o **intervalo de detecção** (detecta a cada N quadros; o rastreador de
  Kalman interpola entre eles) ou deixe a **qualidade mínima = auto** adaptá-lo ao
  orçamento de quadros.
- Limite o **fps da fonte** ao que a câmera e o acelerador conseguem sustentar.

## Medindo a sua máquina

O `tools/bench/ep_compare.py` mede o tempo de cada EP disponível passando pela
fábrica `make_session` *real*, de modo que você mede exatamente o que o app usa:

```bash
python tools/bench/ep_compare.py --runs 50           # resolve sozinho o modelo em cache
python tools/bench/ep_compare.py --model path.onnx --precision fp16
```

Ele mostra EP solicitado versus real, latência média/mediana e FPS. Na NVIDIA,
execute duas vezes para confirmar que o cache de engines do TensorRT torna a
segunda abertura rápida.

O `tools/bench/track_clip.py` mede o pipeline completo de detecção + rastreamento
(e métricas de estabilidade de IDs) em um clipe gravado.

## Vazão com várias câmeras e o roteiro de batching

Hoje o pool de inferência cria **um** modelo de detector/pose/rosto para o app todo
e o compartilha entre as câmeras; o `run()` do ONNX Runtime é thread-safe, então
cada thread de câmera chama a mesma sessão de forma concorrente. Isso já elimina a
duplicação de modelos por câmera e mantém o acelerador ocupado.

A **inferência em lote de verdade** (reunir quadros de N câmeras em um único
`run()` com batch=N) é o próximo passo, mas foi deliberadamente adiada — exige:

1. Reexportar o modelo com um **eixo de batch dinâmico** (as exportações atuais são
   fixas em `[1,3,640,640]`, de que o letterbox e o parser dependem).
2. Um **agendador de lotes** central que troca um pouco de latência (esperar para
   encher o lote) por vazão, substituindo o modelo simples de chamadas concorrentes.
3. Validação de latência de ponta a ponta em uma frota real de várias câmeras com
   GPU.

É uma otimização de vazão sobre um modelo já compartilhado, não uma capacidade que
falta — avalie-a contra o orçamento de latência da sua frota antes de adotá-la.
