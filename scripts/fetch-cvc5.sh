#!/usr/bin/env bash
# Download a prebuilt static cvc5 release into .solvers/, for the `cvc5`
# cargo feature (see .cargo/config.toml, which points cvc5-sys at it).
#
# Usage: scripts/fetch-cvc5.sh [version]
#
# The default is the release the `cvc5` crate's bindings are written for
# (cvc5-sys's `[package.metadata.cvc5]`); the C API changes between releases,
# so a newer one may not compile until the crate catches up.
set -euo pipefail

version="${1:-1.4.0}"
root="$(cd "$(dirname "$0")/.." && pwd)"
dest="$root/.solvers/cvc5"

# Use the architecture Rust builds for, which can differ from the machine's
# (for example, an x86_64 toolchain under Rosetta on Apple silicon).
host="$(rustc -vV | sed -n 's/^host: //p')"
case "$host" in
  x86_64-apple-darwin) asset=macOS-x86_64 ;;
  aarch64-apple-darwin) asset=macOS-arm64 ;;
  x86_64-unknown-linux-gnu) asset=Linux-x86_64 ;;
  aarch64-unknown-linux-gnu) asset=Linux-arm64 ;;
  *) echo "no prebuilt cvc5 for $host" >&2; exit 1 ;;
esac

url="https://github.com/cvc5/cvc5/releases/download/cvc5-$version/cvc5-$asset-static.zip"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

echo "Downloading $url"
curl -fsSL -o "$tmp/cvc5.zip" "$url"
unzip -q "$tmp/cvc5.zip" -d "$tmp"
rm -rf "$dest"
mkdir -p "$root/.solvers"
mv "$tmp/cvc5-$asset-static" "$dest"
echo "$version" > "$dest/VERSION"
echo "Installed cvc5 $version in $dest"
