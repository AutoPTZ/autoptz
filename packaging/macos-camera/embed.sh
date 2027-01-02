#!/bin/bash
# Run after signing the app's other nested binaries, before signing AutoPTZ.app.
set -euo pipefail
app="${1:?Path to AutoPTZ.app}"
identity="${MACOS_SIGN_IDENTITY:?Missing Developer ID}"
team="${MACOS_NOTARY_TEAM_ID:?Missing signing team}"
out="$PWD/build/native-camera"
src=packaging/macos-camera
mkdir -p "$out"
profile="$app/Contents/embedded.provisionprofile"
printf '%s' "${MACOS_CAMERA_PROFILE_BASE64:?Missing AutoPTZ Developer ID profile}" | base64 -D > "$profile"
security cms -D -i "$profile" > "$out/profile.plist"
"${PYTHON:-python3}" - "$out" "$team" "$src" <<'PY'
import datetime, pathlib, plistlib, sys
out, team, src = pathlib.Path(sys.argv[1]), sys.argv[2], pathlib.Path(sys.argv[3])
profile = plistlib.loads((out / "profile.plist").read_bytes())
ent = profile["Entitlements"]
app_id = team + ".com.autoptz.app"
if (ent.get("com.apple.application-identifier") != app_id
    or not ent.get("com.apple.developer.system-extension.install")
    or profile.get("ProvisionedDevices") or not profile.get("ProvisionsAllDevices")
    or profile["ExpirationDate"] <= datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)):
    raise SystemExit("Expected a valid Developer ID profile for AutoPTZ with System Extension installation")
host = plistlib.loads((src.parent / "entitlements.plist").read_bytes())
host.update({"com.apple.application-identifier": app_id,
             "com.apple.developer.team-identifier": team,
             "com.apple.developer.system-extension.install": True})
(out / "host.plist").write_bytes(plistlib.dumps(host))
(out / "extension.plist").write_text((src / "Extension.entitlements").read_text().replace("$(TeamIdentifierPrefix)", team + "."))
PY
xcodebuild -quiet -project "$src/Cameras.xcodeproj" -target CameraExtension \
  -configuration Release "ARCHS=arm64 x86_64" ONLY_ACTIVE_ARCH=NO CODE_SIGNING_ALLOWED=NO \
  SYMROOT="$out/embedded" OBJROOT="$out/embedded/obj" build
id=com.autoptz.cameras.extension
dest="$app/Contents/Library/SystemExtensions/$id.systemextension"
mkdir -p "$(dirname "$dest")"
ditto "$out/embedded/Release/$id.systemextension" "$dest"
plutil -replace CMIOExtension.CMIOExtensionMachServiceName -string "$team.$id" "$dest/Contents/Info.plist"
"$dest/Contents/MacOS/$id" --check
codesign --force --options runtime --timestamp --entitlements "$out/extension.plist" --sign "$identity" "$dest"
codesign --verify --strict "$dest"
