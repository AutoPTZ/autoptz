# Compilando os instaladores

> Tradução em português de [building.md](../building.md). Em caso de divergência,
> vale a versão em inglês. Comandos, nomes de variáveis, segredos e saídas das
> ferramentas ficam em inglês.

O AutoPTZ é distribuído como um pacote PyInstaller por sistema operacional,
empacotado em um `.dmg` (macOS), um instalador `.exe` do Inno Setup (Windows) e um
`AppImage` (Linux). O [workflow de release](../../.github/workflows/release.yml)
faz os três em uma tag `v*`; os scripts abaixo os compilam localmente.

O ícone do app é gerado a partir de `autoptz/assets/AutoPTZLogo.png` em
`packaging/AutoPTZ.icns` / `AutoPTZ.ico` / `AutoPTZ-256.png` por
`python packaging/make_icons.py` (execute de novo se o logo mudar).

## macOS → `.app` + `.dmg`

```bash
bash packaging/build_macos.sh                 # dist/AutoPTZ.app
MAKE_DMG=1 bash packaging/build_macos.sh      # + dist/AutoPTZ-<ver>-macos-<arch>.dmg
```

Gera um pacote com o nome correto (`CFBundleName=AutoPTZ`). Por padrão ele fica
**sem assinatura**, e o script imprime no final os comandos manuais `codesign` /
`notarytool` / `stapler`.

### Assinatura + notarização (opcional)

Defina `MACOS_SIGN_IDENTITY` com o seu Developer ID e o script assina o `.app` (e,
com `MAKE_DMG=1`, o `.dmg`). Adicione as credenciais de notarização e ele também
notariza e faz o staple:

```bash
export MACOS_SIGN_IDENTITY="Developer ID Application: Your Name (TEAMID)"
# notarize too (either a stored profile, or Apple-ID creds):
export MACOS_NOTARY_KEYCHAIN_PROFILE="AUTOPTZ_NOTARY"     # from `notarytool store-credentials`
#   …or…
export MACOS_NOTARY_APPLE_ID="you@example.com"
export MACOS_NOTARY_TEAM_ID="TEAMID"
export MACOS_NOTARY_PASSWORD="app-specific-password"
MAKE_DMG=1 bash packaging/build_macos.sh                 # signed + notarized + stapled .dmg
```

`security find-identity -v -p codesigning` lista a sua identidade e o Team ID. Os
entitlements vêm de `packaging/entitlements.plist` (hardened runtime, exigido para a
notarização).

> **Você precisa de um certificado "Developer ID Application".** Um certificado
> **"Apple Development"** (o padrão do Xcode) assina localmente, mas **não pode ser
> notarizado** — a Apple devolve `status: Invalid`. Crie um certificado Developer ID
> (exige o Apple Developer Program pago): Xcode → Settings → Accounts → sua equipe
> → Manage Certificates → **+** → *Developer ID Application* (ou em
> developer.apple.com → Certificates). Depois exporte-o do Acesso às Chaves como um
> `.p12`.

Se a assinatura funcionar mas a notarização não, por padrão o script entrega um
build local **assinado, porém não notarizado**. Defina
**`MACOS_SIGN_REQUIRED=1`** para validar releases; o CI define isso, então um
certificado inválido, uma credencial de notarização ausente ou uma notarização
rejeitada fazem o job de release do macOS falhar, em vez de publicar um `.dmg`
bloqueado pelo Gatekeeper.

### Releases assinados no CI

O [workflow de release](../../.github/workflows/release.yml) assina e notariza o
`.dmg` publicado automaticamente assim que estes segredos do repositório são
definidos (Settings → Secrets and variables → Actions). O CI de release exige todos
eles:

| Segredo | O que é |
| --- | --- |
| `MACOS_CERTIFICATE_P12_BASE64` | O seu certificado "Developer ID Application" exportado como `.p12`, codificado em base64 (`base64 -i cert.p12 \| pbcopy`). |
| `MACOS_CERTIFICATE_PASSWORD` | A senha definida ao exportar o `.p12`. |
| `MACOS_SIGN_IDENTITY` | Prefira o hash SHA-1 de `security find-identity -v -p codesigning`; a string completa `Developer ID Application: Your Name (TEAMID)` também funciona. |
| `MACOS_NOTARY_APPLE_ID` | E-mail do Apple ID usado na notarização. |
| `MACOS_NOTARY_TEAM_ID` | Seu Team ID de 10 caracteres. |
| `MACOS_NOTARY_PASSWORD` | Uma senha específica de app para esse Apple ID, não a senha de login do Apple ID. |

#### Configuração exata da assinatura no macOS

1. Entre no Apple Developer Program pago para o Team ID com o qual você vai
   distribuir.
2. Crie um certificado **Developer ID Application**. Não use **Apple
   Development**; ele assina localmente, mas a notarização da Apple o rejeita.
3. No Acesso às Chaves, encontre o certificado `Developer ID Application: ...
   (TEAMID)`, expanda-o, confirme que tem uma chave privada e exporte o certificado
   **e a chave privada** como `cert.p12`. Defina uma senha de exportação forte.
4. Verifique localmente o certificado exportado:

   ```bash
   security import cert.p12 -k ~/Library/Keychains/login.keychain-db -P '<p12 export password>' -T /usr/bin/codesign
   security find-identity -v -p codesigning | grep "Developer ID Application"
   ```

   Copie o hash SHA-1 no início da linha correspondente; esse é o valor mais seguro
   para `MACOS_SIGN_IDENTITY`.

5. Crie uma senha específica de app da Apple para a notarização e depois defina os
   segredos do repositório:

   ```bash
   gh secret set MACOS_CERTIFICATE_P12_BASE64 --body "$(base64 -i cert.p12)"
   gh secret set MACOS_CERTIFICATE_PASSWORD --body '<p12 export password>'
   gh secret set MACOS_SIGN_IDENTITY --body '<SHA-1 from security find-identity>'
   gh secret set MACOS_NOTARY_APPLE_ID --body 'you@example.com'
   gh secret set MACOS_NOTARY_TEAM_ID --body '<TEAMID>'
   gh secret set MACOS_NOTARY_PASSWORD --body '<app-specific password>'
   ```

6. Teste antes de criar a tag:

   ```bash
   export MACOS_SIGN_IDENTITY='<SHA-1 from security find-identity>'
   export MACOS_NOTARY_APPLE_ID='you@example.com'
   export MACOS_NOTARY_TEAM_ID='<TEAMID>'
   export MACOS_NOTARY_PASSWORD='<app-specific password>'
   MACOS_SIGN_REQUIRED=1 MAKE_DMG=1 bash packaging/build_macos.sh
   spctl -a -vvv -t open --context context:primary-signature dist/AutoPTZ-*-macos-*.dmg
   ```

   Um build de release válido imprime `status: Accepted`, faz o staple do `.dmg` e
   termina com sucesso. Se a Apple informar `not signed with a valid Developer ID
   certificate`, o `.p12` ou o `MACOS_SIGN_IDENTITY` está errado.

#### Arquiteturas do macOS no CI

O workflow de release compila arm64 no `macos-14` e x86_64 no `macos-26-intel`. Eles
ficam separados de propósito, porque um pacote PyInstaller universal2 exigiria que
todas as dependências nativas embutidas (`onnxruntime`, OpenCV, PySide/Qt,
extensões Python etc.) também fossem universais. Os dois artefatos do macOS
condicionam o release principal. A publicação espera arm64, x86_64, Windows e Linux
terminarem com sucesso antes de gerar o `SHA256SUMS`, de modo que todo instalador
enviado tenha uma entrada de checksum no mesmo manifesto.

## Windows → `.exe` + instalador

Precisa do [Inno Setup 6](https://jrsoftware.org/isdl.php) no `PATH` (`iscc.exe`).

```powershell
# onedir bundle + installer:
$env:MAKE_INSTALLER = "1"
powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1
# -> dist\AutoPTZ\AutoPTZ.exe and dist\AutoPTZ-<ver>-windows-x64-setup.exe
```

O DirectML é o EP padrão no Windows; não passe nada extra. Para NVIDIA, instale com
`-Accelerator nvidia` antes de compilar. A assinatura usa o `signtool.exe` (veja as
observações impressas pelo script).

## Linux → AppImage

Instale primeiro as bibliotecas de sistema do Qt (Debian/Ubuntu):

```bash
sudo apt-get install -y libegl1 libgl1 libxkbcommon0 libdbus-1-3 libfuse2 \
  libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 \
  libxcb-randr0 libxcb-render-util0 libxcb-shape0 libxcb-xinerama0
MAKE_APPIMAGE=1 bash packaging/build_linux.sh
# -> dist/AutoPTZ/AutoPTZ and dist/AutoPTZ-<ver>-linux-x86_64.AppImage
```

O `appimagetool` é baixado automaticamente se não estiver no `PATH`.

Os scripts de empacotamento instalam as dependências por meio do
`tools/install.py`. Defina `ACCELERATOR=nvidia` ou `ACCELERATOR=openvino` para um
build de Linux específico de hardware; o build de release padrão fica em CPU, por
portabilidade.

## Release no CI

Para testar, execute **Actions → Release → Run workflow** no branch desejado. A execução manual gera quatro instaladores sem publicar. Para publicar, envie uma tag com o prefixo `v` e o valor exato de `autoptz.__version__`. Uma tag como `v2.3.0-rc1` publica uma prévia. O pacote assinado inclui a extensão de câmera. Configure MACOS_CAMERA_PROFILE_BASE64 com o perfil Developer ID de com.autoptz.app.

O workflow compila nos runners de macOS/Windows/Linux e anexa os artefatos a um
GitHub Release (com notas geradas automaticamente). Mantenha estáveis os sufixos dos
arquivos (`.dmg`, `windows-x64-setup.exe`, `.AppImage`): o atualizador do app os usa
para escolher o download certo para o sistema atual, abri-lo e fechar o AutoPTZ.

## O spec

O `packaging/autoptz.spec` é o spec compartilhado do PyInstaller: ele inclui o
pacote, os recursos (logo), modelos opcionais já baixados e os plugins do PySide6;
define o ícone do app/exe/pacote; e executa `multiprocessing.freeze_support()` para
que o multiprocessing baseado em spawn usado pelo app (por exemplo, a sonda de
memória compartilhada do selftest) funcione em um build congelado. Defina
`ONEFILE=1` para um exe do Windows em arquivo único (não usado pelo instalador, que
empacota a árvore onedir).
