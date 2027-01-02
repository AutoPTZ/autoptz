# Flags de ambiente AUTOPTZ_*

> Tradução em português de [flags.md](../flags.md). Em caso de divergência, vale a
> versão em inglês. Nomes de variáveis e valores ficam em inglês.

Todas as variáveis de ambiente ``AUTOPTZ_*`` que o app lê, em um só lugar.
Verificado com grep na árvore de código-fonte — se uma flag não está listada aqui,
ela não é lida em nenhum ponto de `autoptz/`.

Categorias:

- **Diálogo de Recursos experimentais** — gerenciadas em **Ajuda → Recursos
  experimentais…**. As seleções persistidas são aplicadas a `os.environ` pelo
  supervisor na próxima inicialização do motor
  (`Supervisor._apply_experimental_env`; o registro fica em
  `autoptz/engine/runtime/experimental_flags.py`). O diálogo as agrupa em seções
  (Experimentos / Dispositivos e ajustes / Substituições de modelo / Diagnóstico).
  Defini-las diretamente no shell também funciona — o diálogo só sobrescreve uma
  chave que ele mesmo persistiu, nunca uma variável exportada pelo operador que ele
  nunca tocou, e remove as chaves que não reconhece mais.
- **Substituição operacional** — para implantação avançada/offline/CI, mantidas
  deliberadamente fora do diálogo. Podem ser definidas com segurança pelo operador;
  o app funciona bem sem elas.
- **Internas/dev** — definidas PELO próprio app (derivadas da configuração, não
  feitas para serem definidas à mão) ou destinadas apenas a CI/desenvolvimento
  local e depuração.

## Diálogo de Recursos experimentais (Ajuda → Recursos experimentais…)

**Experimentos**

| Nome | Significado | Padrão |
| --- | --- | --- |
| `AUTOPTZ_UNIFIED_POSE` | Usa um único backbone YOLO11-pose para caixas + pontos-chave, em vez de um detector e uma passada de pose separados. | `0` (desligado) |
| `AUTOPTZ_ASYNC_APPEARANCE` | Executa o reconhecimento facial e a ReID de aparência em uma thread própria, sobrepondo-se à inferência. | `1` (ligado) |
| `AUTOPTZ_PTZ_PUMP` | Envia os comandos PTZ a partir de um laço dedicado em segundo plano, em vez de dentro da thread de inferência. | `0` (desligado) |
| `AUTOPTZ_PTZ_SERIAL_AUTOPROBE` | Procura nas portas seriais uma porta de controle VISCA complementar quando uma câmera PTZ USB é aberta. | `1` (ligado) |
| `AUTOPTZ_TRUE_LATENCY_LEAD` | Antecipa a mira do PTZ pelo tempo morto medido de todo o pipeline, e não apenas pela latência de captura + inferência. | `0` (desligado) |
| `AUTOPTZ_MODEL_SERVER` | Executa um único processo servidor de detecção compartilhado, ao qual todas as câmeras delegam (modo que melhor escala com muitas câmeras; autorrecuperável — respawn automático, falha rápida, contingência com detector local). Ainda experimental. | `0` (desligado) |

**Dispositivos e ajustes**

| Nome | Significado | Padrão |
| --- | --- | --- |
| `AUTOPTZ_REID_DEVICE` | Força o modelo de aparência (ReID) OSNet em um dispositivo específico (`cpu`/`mps`/`cuda`). | `""` (auto) |
| `AUTOPTZ_COREML_UNITS` | Alvo do provedor de execução CoreML em builds Apple/Mac Intel. | `""` (ALL) |
| `AUTOPTZ_NDI_COLOR_FORMAT` | Formato de cor solicitado às fontes NDI (`fastest`/`bgra`). | `fastest` |

**Substituições de modelo**

| Nome | Significado | Padrão |
| --- | --- | --- |
| `AUTOPTZ_MODEL_PATH` | Usa este arquivo ONNX de detector como está; ignora download/exportação. | não definido (gerenciado automaticamente) |
| `AUTOPTZ_POSE_MODEL_PATH` | Usa este arquivo ONNX de pose como está. | não definido (gerenciado automaticamente) |
| `AUTOPTZ_MODEL_URL` | URL de espelho/base de onde baixar um ONNX de detector pronto (instalações isoladas/offline); aceita um marcador `{stem}`/`{model}`. | URL de exportação do release embutida |

**Diagnóstico**

| Nome | Significado | Padrão |
| --- | --- | --- |
| `AUTOPTZ_MS_DIAG` | Log de diagnóstico detalhado do servidor de detecção compartilhado. | `0` (desligado) |
| `AUTOPTZ_SYNTH_DEBUG` | Log detalhado do caminho de captura da câmera sintética (ferramentas de benchmark/Mark). | `0` (desligado) |

## Substituição operacional

Mantidas deliberadamente fora do diálogo — alteram pools de threads de bibliotecas,
o local do perfil, o comportamento de inicialização ou a origem das atualizações,
que são preocupações do operador/CI, e não ajustes por execução.

| Nome | Significado | Padrão |
| --- | --- | --- |
| `AUTOPTZ_MODEL_URL_<STEM>` | Substituição, por modelo, de `AUTOPTZ_MODEL_URL` para um peso específico (por exemplo `AUTOPTZ_MODEL_URL_YOLO11M`). | não definido |
| `AUTOPTZ_FACE_MODEL` | Nome do pacote de modelos InsightFace usado no reconhecimento facial (também o pacote que o Gerenciador de Modelos baixa/remove). | `buffalo_l` |
| `AUTOPTZ_DB_PATH` | Substitui o caminho do SQLite do ConfigStore. | diretório de dados do usuário da plataforma |
| `AUTOPTZ_UPDATE_REPO` | Substitui o repositório do GitHub que o atualizador do app consulta em busca de releases. | o repositório do AutoPTZ |
| `AUTOPTZ_NO_MODEL_EXPORT` | Desativa a contingência de exportação ONNX via Ultralytics/Torch; usada em CI e instalações restritas em que o `torch` não está disponível. | não definido (exportação permitida) |
| `AUTOPTZ_SKIP_CAMERA_PREFLIGHT` | Ignora a verificação prévia de disponibilidade de câmeras na inicialização (execuções só com NDI/RTSP ou sem interface). | não definido (a verificação roda) |

## Internas/dev

Definidas pelo próprio app, ou usadas apenas por CI / pelo harness do Mark / pelo
log.

| Nome | Significado | Padrão |
| --- | --- | --- |
| `AUTOPTZ_FORCE_EP` | Força um provedor de execução específico do ONNX Runtime. **Definida PELO supervisor** ao iniciar o motor, a partir da seleção de hardware/configuração; defina à mão apenas para substituir em uma execução. | não definido (auto) |
| `AUTOPTZ_PRECISION` | Força a precisão da inferência (`auto`/`fp32`/`fp16`/`int8`). **Definida PELO supervisor** a partir da configuração; defina à mão apenas para substituir. | `auto` |
| `AUTOPTZ_ORT_INTRA_THREADS` | Limite de threads intra-op do ONNX Runtime. **Definida PELO supervisor** ao iniciar o motor, a partir da contagem de núcleos detectada; defina à mão apenas para benchmarks. | não definido (auto) |
| `AUTOPTZ_CV2_THREADS` | Limite de threads do OpenCV. **Definida PELO supervisor** junto com `AUTOPTZ_ORT_INTRA_THREADS`, para evitar o excesso de threads nos pools. | não definido (auto) |
| `AUTOPTZ_MARK_GT` | Ativa o caminho de pontuação com a verdade de referência da câmera sintética do AutoPTZ Mark. | não definido (desligado) |
| `AUTOPTZ_MARK_NO_AUTOSTART` | Ignora a partida automática do motor no Mark (conveniência do harness de dev/teste). | não definido (desligado) |
| `AUTOPTZ_START_MARK` | Na inicialização, abre direto o AutoPTZ Mark em vez do app normal. | não definido (desligado) |
| `AUTOPTZ_NO_COLOR` / `NO_COLOR` | Desativa as cores ANSI na saída de log. | não definido (cores ligadas em um TTY) |
| `AUTOPTZ_FORCE_COLOR` | Força cores ANSI na saída de log mesmo sem TTY (por exemplo, logs de CI redirecionados). | não definido (desligado) |

> **Por que as quatro variáveis `FORCE_EP` / `PRECISION` / `ORT_INTRA_THREADS` /
> `CV2_THREADS` não estão no diálogo de Recursos experimentais:** o supervisor já as
> escreve ao iniciar o motor, a partir da seleção de hardware/desempenho. Expô-las
> no diálogo criaria um segundo escritor para a mesma variável e deixaria as duas
> divergirem; por isso permanecem restritas ao operador.

`AUTOPTZ_PROCESS_PER_CAMERA` não existe mais como caminho de código: o experimento
independente de modelo por processo filho que ela controlava foi aposentado
(substituído pelo servidor de detecção compartilhado, `AUTOPTZ_MODEL_SERVER`) e seu
alias de compatibilidade foi removido. Veja
`docs/engineering/retired-experiments.md`.
