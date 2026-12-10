# Solução de problemas

> Tradução em português de [troubleshooting.md](../troubleshooting.md). Em caso de
> divergência, vale a versão em inglês.

Execute com logs para ver o que está acontecendo:

```bash
python -m autoptz --log-level INFO
```

O painel **Logs** do app mostra o mesmo fluxo; **Info da câmera** mostra o
provedor de execução e a precisão em uso. (As mensagens de log em si continuam em
inglês.)

## Sem caixas de detecção / "somente visualização ao vivo"

O modelo de detector não pôde ser carregado. O log diz o motivo. Causas comuns:

- **Primeira execução, sem rede** — o ONNX do YOLO11 é baixado no primeiro uso.
  Para baixar antes, offline: `python -m tools.fetch_models`, ou defina
  `AUTOPTZ_MODEL_PATH` apontando para um ONNX existente, ou `AUTOPTZ_MODEL_URL`
  para um espelho.
- **`onnxruntime`/`cv2` ausentes** — você instalou apenas o `requirements/ui.txt`.
  Execute `python tools/install.py --editable`.

O rastreamento continua funcionando quando há um modelo disponível; o boxmot é
opcional (o rastreador usa um IoU embutido como alternativa).

## Sem caixas de rosto / o cadastro facial não faz nada

O reconhecimento facial é opcional, mas, quando ativado, o painel Serviços deve
mostrar de onde o pacote `buffalo_l` do InsightFace está sendo carregado. Se
informar um caminho de modelo ausente, abra **Motor → Modelos…** e clique em
**Baixar** na linha "Pacote de reconhecimento facial" (ou, sem interface / para
instaladores offline, execute `python -m tools.fetch_models`).

Os builds empacotados incluem o pacote em `autoptz/models/insightface`. Execuções a
partir do código-fonte também podem definir `INSIGHTFACE_HOME` com um diretório que
contenha `models/buffalo_l/*.onnx`. O Gerenciador de Modelos só **remove** o pacote
quando ele está no cache de dados do AutoPTZ — uma cópia embutida ou em
`~/.insightface` nunca é apagada. O rastreamento por clique continua funcionando
sem reconhecimento facial.

## Rodando na CPU mesmo com GPU presente

O `make_session` registra o EP solicitado versus o real e qualquer rebaixamento.
Correções usuais:

- Você tem o wheel `onnxruntime` errado. Só pode haver um instalado — veja
  [Instalação](installation.md) e reinstale o wheel do acelerador correto.
- **NVIDIA** — o EP CUDA exige CUDA 12.x + cuDNN 9.x; o EP TensorRT exige o
  TensorRT 10.x na máquina.
- Force/inspecione com `AUTOPTZ_FORCE_EP=...` e confirme em **Info da câmera**.

## A primeira abertura com TensorRT é lenta

O TensorRT gera um engine na primeira execução (pode levar minutos). Depois ele fica
em cache de forma persistente — a segunda abertura é rápida. Execute
`python tools/bench/ep_compare.py` duas vezes para confirmar.

## Abre a câmera errada / os nomes das câmeras são genéricos (macOS)

Execute `python tools/install.py --editable` para que os pacotes PyObjC AVFoundation
do `requirements/base.txt` estejam presentes. Isso permite abrir as câmeras pelo
`uniqueID` estável, em vez da ordem de índices divergente do OpenCV.

## Rastreamento lento ou instável

Veja [Configuração](configuration.md). Ajustes rápidos enquanto o controlador 2.2
está sendo validado:

- **Seguimento lento** — reduza `aim_smoothing`, aumente `lead_time_s` ou `kp`.
- **Instável** — aumente `aim_smoothing` e verifique a telemetria de alvo
  obsoleto/perdido; a zona de silêncio do enquadramento é interna e não deve virar
  um ajuste comum.
- **Limitado pela CPU** — reduza o nível do detector, aumente `detect_interval` (ou
  deixe `quality_floor=auto`) e limite o `fps` da fonte.

## O menu do app mostra "Python" (macOS, execução a partir do código-fonte)

É apenas cosmético — só o `.app` empacotado (com `CFBundleName=AutoPTZ`) corrige o
título do menu. Compile-o com `bash packaging/build_macos.sh`.

## Restaurar tudo

Apague o diretório de dados do app (`~/Library/Application Support/AutoPTZ`,
`%APPDATA%\AutoPTZ` ou `~/.config/AutoPTZ`) para limpar câmeras, ajustes e o cache de
modelos. A versão 2.0.0 usa um esquema de configuração novo, sem migração de builds
de desenvolvimento antigos; por isso, se aparecerem erros ao carregar, remova o
banco antigo incompatível.
