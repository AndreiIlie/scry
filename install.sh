#!/bin/sh
# Install the latest scry release:
#   curl -fsSL https://raw.githubusercontent.com/AndreiIlie/scry/main/install.sh | sh
# Set SCRY_INSTALL_DIR to install somewhere other than ~/.local/bin.
set -eu

repo=AndreiIlie/scry
dir=${SCRY_INSTALL_DIR:-$HOME/.local/bin}

case "$(uname -s) $(uname -m)" in
"Linux x86_64") target=x86_64-unknown-linux-gnu ;;
"Linux aarch64" | "Linux arm64") target=aarch64-unknown-linux-gnu ;;
"Darwin arm64") target=aarch64-apple-darwin ;;
*)
	echo "scry: no prebuilt binary for $(uname -s) $(uname -m)." >&2
	echo "Build it with: cargo install --git https://github.com/$repo (needs ONNX Runtime 1.23.x)" >&2
	exit 1
	;;
esac

archive=scry-$target.tar.gz
url=https://github.com/$repo/releases/latest/download/$archive
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

curl -fsSL -o "$tmp/$archive" "$url"
curl -fsSL -o "$tmp/$archive.sha256" "$url.sha256"
if command -v sha256sum >/dev/null 2>&1; then
	(cd "$tmp" && sha256sum -c "$archive.sha256" >/dev/null)
else
	(cd "$tmp" && shasum -a 256 -c "$archive.sha256" >/dev/null)
fi
tar -xzf "$tmp/$archive" -C "$tmp"

mkdir -p "$dir"
if [ -d "$dir/scry" ]; then
	echo "scry: $dir/scry is a folder; remove it or set SCRY_INSTALL_DIR." >&2
	exit 1
fi
cp "$tmp/scry-$target/scry" "$dir/.scry.$$"
chmod 755 "$dir/.scry.$$"
mv -f "$dir/.scry.$$" "$dir/scry"
echo "Installed scry to $dir/scry"
case ":$PATH:" in
*":$dir:"*) ;;
*) echo "$dir is not on your PATH; add it to run scry." >&2 ;;
esac
