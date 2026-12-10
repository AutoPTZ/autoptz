# Configuração

> Tradução em português de [configuration.md](../configuration.md). Em caso de
> divergência, vale a versão em inglês. Os nomes dos ajustes (`tracker`,
> `detect_interval` etc.), valores e variáveis de ambiente são identificadores
> técnicos e ficam em inglês.

Os ajustes ficam em um banco SQLite por usuário, no diretório de dados do
aplicativo da plataforma (`~/Library/Application Support/AutoPTZ` no macOS,
`%APPDATA%\AutoPTZ` no Windows, `~/.config/AutoPTZ` no Linux). Os ajustes por
câmera (fonte, rastreamento, PTZ) são editados no painel **Propriedades**; os
ajustes do app inteiro (hardware/EP e o modelo de detector compartilhado) ficam no
painel **Serviços**. Esta página descreve o que cada ajuste faz. Os padrões são o
ponto de partida validado e adequado para transmissões; um conceito = um controle.

## Fonte

| Ajuste | Padrão | Observações |
| --- | --- | --- |
| `type` | `usb` | `usb`, `rtsp`, `onvif` ou `ndi`. |
| `address` | — | Índice USB, URL RTSP/ONVIF ou nome NDI. |
| `fps` | `30` | Taxa de captura desejada; limite ao que a câmera e o acelerador sustentam. |

## Rastreamento e detecção

| Ajuste | Padrão | Observações |
| --- | --- | --- |
| `tracker` | `botsort` | `botsort`, `deepocsort` ou `bytetrack` (usa um rastreador IoU embutido se o boxmot não estiver instalado). |
| `tracking_mode` | `stable` | `stable` mantém o alvo durante oclusões usando a ReID de aparência; `responsive` segue a trilha mais recente com menos atraso. |
| `detect_interval` | `1` | Executa a detecção a cada N quadros; o rastreador interpola nos intermediários. Maior = mais leve. |
| `quality_floor` | `auto` | `auto` adapta o intervalo de detecção ao orçamento de quadros; `high`/`balanced`/`low` fixam o valor. |
| `reid_threshold_hi` / `lo` | `0.60` / `0.35` | Histerese da reaquisição por aparência (para travar / para manter a trava). |
| `coast_window_ms` | `300` | Por quanto tempo uma trilha perdida é extrapolada antes de ser descartada. |
| `framing` | `upper_body` | O único controle de "composição do plano". Define o ponto de mira vertical e (espelhado em `zoom_framing`) o quanto o zoom automático fecha: `face`, `head_shoulders`, `upper_body`, `full_body`. |
| `aim_body_mode` | `torso` | `torso` ignora braços/membros (mira mais estável); `full_silhouette` usa a caixa inteira. |
| `min_detection_size_frac` | `0.05` | Descarta pessoas menores que essa fração da altura do quadro (ignora pontinhos distantes). |
| `face_confirm` | `false` | Exige uma correspondência de rosto antes de associar um alvo. |

## Controle PTZ

| Ajuste | Padrão | Observações |
| --- | --- | --- |
| `max_pan_speed` / `max_tilt_speed` / `max_zoom_speed` | `0.7` / `0.7` / `0.3` | Tetos internos por eixo (0–1). Usuários comuns não ajustam a velocidade de rastreamento; o controlador adapta a velocidade a partir do erro do alvo, da velocidade e da latência medida. |
| `kp` / `kd` / `kv` | `0.6` / `0.05` / `0.1` | Ganhos proporcional, derivativo e de feed-forward de velocidade. |
| `lead_time_s` | `0.15` | Predição de movimento: projeta o ponto de mira adiante por esse tempo, usando a velocidade medida. |
| `aim_smoothing` | `0.5` | 0 = mais rápido, 1 = mais suave (corresponde à frequência de corte do filtro one-euro). |
| `safe_zone_enabled` | `true` | Zona de silêncio/banda morta interna. Enquanto o alvo fica dentro dela, o PTZ permanece parado para evitar oscilações causadas por jitter. |
| `safe_zone_x/y/w/h` | centralizada, `0.15`×`0.22` | Deslocamento do centro e meias-extensões internos, persistidos (fração do meio quadro). A interface normal não os expõe como ajustes. |
| `safe_zone_roundness` | `1.0` | Formato interno da zona de silêncio. A interface normal não a desenha; remover a banda morta exigiria novos testes de histerese. |
| `deadzone_x` / `deadzone_y` | `0.05` | Zona morta circular por eixo (usada quando a zona segura está desligada). |
| `auto_zoom` | `false` | Somente em Labs durante a estabilização da versão 2.2. O zoom fixo é o padrão do release porque é mais fácil estabilizar pan/tilt quando o zoom não altera a escala da imagem. |
| `zoom_framing` | `upper_body` | Altura-alvo do zoom automático: `face`, `head_shoulders`, `upper_body`, `full_body` ou `wide`. Espelha `framing`; `wide` é a única opção extra (mais aberta). |
| `group_framing` | `false` | Caixa de seleção por câmera em **Propriedades → PTZ** (ao lado do Center Stage): com várias pessoas em cena e nenhum alvo travado, enquadra o grupo inteiro em vez de um só assunto. Vale tanto para o Center Stage quanto para o PTZ físico (eles compartilham o mesmo seletor de alvo de enquadramento). Travar uma pessoa sempre tem prioridade. |
| `ndi_out` | `false` | Publica a imagem enquadrada como uma **fonte NDI na rede** (Propriedades → PTZ), para que qualquer computador da rede local a receba com um receptor NDI gratuito (OBS, vMix, NDI Tools). Aparece como `<host> (AutoPTZ <nome da câmera>)`; altere o nome com `ndi_output_name`. Reaproveita o SDK NDI já incluído para a entrada — sem dependência extra. Recomendado para usar a imagem em OUTROS computadores. |
| `ndi_output_name` | `""` | Substituição opcional do nome da fonte NDI (vazio → `AutoPTZ <nome da câmera>`). |
| `vcam_out` | `false` | Publica a imagem enquadrada como uma **câmera virtual neste computador** (Zoom/Teams/OBS), em Propriedades → PTZ. Requer um driver de câmera virtual instalado no sistema; só é visível nesta máquina. |
| `loss_zoom_out` / `reacquire_window_s` | `0.0` / `4.0` | Ao perder o alvo, o padrão é manter/parar. A busca com zoom out fica somente em Labs até o rastreamento estar estável. |
| `soft_limits` | nenhum | Limites opcionais de curso de pan/tilt/zoom. |

## Hardware

| Ajuste | Padrão | Observações |
| --- | --- | --- |
| `force_ep` | auto | Fixa um provedor de execução (por exemplo `CoreMLExecutionProvider`); volta ao automático se não estiver disponível. |
| `precision` | `auto` | `auto`/`fp32`/`fp16`/`int8`. Os EPs aceleradores usam FP16, a menos que se force fp32; a CPU é sempre fp32; `int8` executa um detector quantizado (veja [Desempenho](../performance.md)). |
| `detector_model_tier` | `auto` | Modelo de detector compartilhado por todas as câmeras (painel Serviços). `auto` escolhe Rápido (YOLO11n); `fast`/`balanced`/`medium` correspondem a YOLO11n/s/m — maior detecta melhor, mas custa mais. Na interface aparece como Auto / Rápido / Equilibrado / Preciso. |
| `max_workers` | `4` | Workers de câmera em paralelo (também influencia o limite de threads por worker). |
| `intra_op_threads` | auto | Substitui as threads intra-op do ORT por worker (auto = núcleos ÷ câmeras). |

Veja [Desempenho](../performance.md) para saber como esses ajustes interagem com o
seu acelerador.

## Substituições por variáveis de ambiente

| Variável | Efeito |
| --- | --- |
| `AUTOPTZ_MODEL_PATH` | Usa este ONNX de detector como está (ignora download/exportação). |
| `AUTOPTZ_MODEL_URL` / `AUTOPTZ_MODEL_URL_<STEM>` | Espelho de onde baixar um ONNX pronto (ambientes isolados/offline). |
| `AUTOPTZ_NO_MODEL_EXPORT` | Desativa a contingência de exportação ONNX via Ultralytics/Torch; útil para CI e instalações restritas. |
| `AUTOPTZ_POSE_MODEL_PATH` | Usa este ONNX de pose como está. |
| `AUTOPTZ_FORCE_EP` / `AUTOPTZ_PRECISION` / `AUTOPTZ_ORT_INTRA_THREADS` | Preferências de hardware (definidas automaticamente a partir da configuração pelo supervisor). |
| `AUTOPTZ_UPDATE_REPO` | Substitui o repositório do GitHub que o atualizador consulta. |

Toda a superfície de flags `AUTOPTZ_*` — incluindo as flags experimentais
gerenciadas em **Ajuda → Recursos experimentais…** — está documentada em
[flags.md](../flags.md) (em inglês).

## Início automático do motor

O estado ligado/desligado do motor é lembrado entre as execuções (padrão:
**ligado**), de modo que o app volte do jeito que você o deixou. Se você clicar em
**Parar** e fechar o app, o motor continua desligado na próxima abertura; se o
deixar em execução, ele continua ligado. Executar **Ajuda → Executar o AutoPTZ
Mark…** suspende o motor durante o benchmark e restaura o estado anterior ao Mark
na volta — e fechar o app de dentro do Mark também preserva esse estado anterior,
então uma execução do Mark nunca deixa o motor desligado na próxima abertura.
