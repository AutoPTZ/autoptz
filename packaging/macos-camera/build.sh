#!/bin/bash
# Build the producer for the Python app. Full checks also build the companion.
set -euo pipefail
cd "$(dirname "$0")/../.."
src=packaging/macos-camera
out="$PWD/build/native-camera"
mkdir -p "$out"
compile() {
    xcrun clang -Wall -Werror -O2 -fobjc-arc -mmacosx-version-min=13.0 \
        -framework CoreMediaIO -framework CoreMedia -framework CoreVideo \
        -framework SystemExtensions -framework Accelerate -framework Foundation "$src/Activation.m" "$src/Producer.m" "$@"
}
compile -arch arm64 -arch x86_64 -dynamiclib -install_name @rpath/libAutoPTZCamera.dylib -o "$out/libAutoPTZCamera.dylib"
[[ "${1:-}" == --producer ]] && exit 0
compile -DCHECK_PRODUCER -o "$out/check-producer"
"$out/check-producer"
args=(CODE_SIGNING_ALLOWED=NO)
target=(-target "AutoPTZ Cameras")
if [[ -n "${CAMERA_TEAM:-}" ]]; then
    args=("DEVELOPMENT_TEAM=$CAMERA_TEAM")
    if [[ "${CAMERA_PROVISION:-0}" == 1 ]]; then
        args+=(-allowProvisioningUpdates "CODE_SIGN_IDENTITY=Apple Development")
        if [[ "${CAMERA_REGISTER_MAC:-0}" == 1 ]]; then
            target=(-scheme "AutoPTZ Cameras" -destination "platform=macOS,arch=$(uname -m)")
            args+=(-allowProvisioningDeviceRegistration)
        fi
    fi
    out="$out/signed"
fi
xcodebuild -quiet -project "$src/Cameras.xcodeproj" "${target[@]}" \
    -parallelizeTargets -configuration Release "ARCHS=arm64 x86_64" ONLY_ACTIVE_ARCH=NO SYMROOT="$out" OBJROOT="$out/obj" "${args[@]}" build
host="$out/Release/AutoPTZ Cameras.app"
ext="$host/Contents/Library/SystemExtensions/com.autoptz.cameras.extension.systemextension"
"$ext/Contents/MacOS/com.autoptz.cameras.extension" --check
if [[ -n "${CAMERA_TEAM:-}" ]]; then
    codesign --verify --deep --strict "$host"
    test -f "$host/Contents/embedded.provisionprofile"
    echo "Provisioned companion: $host"
else
    echo "Compile check only. The companion needs an Apple team and provisioning for installation."
fi
