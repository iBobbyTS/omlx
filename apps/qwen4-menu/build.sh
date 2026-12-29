#!/bin/bash
set -euo pipefail

source_dir="$(cd "$(dirname "$0")" && pwd -P)"
repository="$(cd "$source_dir/../.." && pwd -P)"
scratch="$repository/build/qwen4-menu"
output="${1:-$repository/build}"
app="$output/Qwen4 Menu.app"
if [[ -L "$app" ]] || { [[ -e "$app" ]] && [[ "$(plutil -extract CFBundleIdentifier raw "$app/Contents/Info.plist")" != com.ibobbyts.Qwen4Menu ]]; }; then
    echo "Refusing to overwrite unrelated bundle: $app" >&2
    exit 1
fi

options=(--package-path "$source_dir" --scratch-path "$scratch" -c release)
xcrun swift build "${options[@]}" --product Qwen4Menu
bin="$(xcrun swift build "${options[@]}" --show-bin-path)"

icons="$scratch/AppIcon.iconset"
mkdir -p "$icons"
xcrun swift -module-cache-path "$scratch/ModuleCache" "$source_dir/AppIcon.swift" "$icons"
iconutil -c icns "$icons" -o "$scratch/AppIcon.icns"

contents="$app/Contents"
mkdir -p "$contents/MacOS" "$contents/Resources"
install -m 755 "$bin/Qwen4Menu" "$contents/MacOS/Qwen4Menu"
install -m 644 "$source_dir/Info.plist" "$contents/Info.plist"
plutil -replace Qwen4RepositoryPath -string "$repository" "$contents/Info.plist"
install -m 644 "$scratch/AppIcon.icns" "$contents/Resources/AppIcon.icns"
codesign --force --sign - "$app"
codesign --verify --strict "$app"
printf '%s\n' "$app"
