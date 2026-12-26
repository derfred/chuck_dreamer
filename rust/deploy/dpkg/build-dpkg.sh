#!/usr/bin/env bash
# Build chuckd and package it: dist/chuckd_<version>_<architecture>.deb, for the
# architecture this runs on.
#
#   build-dpkg.sh              # the version of fessel, src/fessel/schemas/pyproject.toml
#   build-dpkg.sh 0.5.4~rc1    # another, as fessel's release workflow does for prereleases
#
# The package runs on systems at least as new as the one it is built on. CI uses
# Ubuntu 22.04, for a Jetson with JetPack 6 and all of Debian from 12 on.
# Needs cargo, a C compiler, libclang and dpkg-dev.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
FESSEL="$REPO/src/fessel/schemas/pyproject.toml"

VERSION="${1:-$(sed -n 's/^version = "\([^"]*\)".*/\1/p' "$FESSEL" | head -n1)}"
[ -n "$VERSION" ] || { echo "no version in $FESSEL" >&2; exit 1; }
ARCH="$(dpkg --print-architecture)"
TARGET="$(realpath -m "${CARGO_TARGET_DIR:-$REPO/rust/target}")"

# From there, since that is where rustup looks for rust-toolchain.toml.
(cd "$REPO/rust" && CHUCKD_VERSION="$VERSION" CARGO_TARGET_DIR="$TARGET" \
  cargo build --release --locked --bin chuckd)

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
STAGE="$WORK/debian/chuckd"
install -d -m 755 "$STAGE"

install -D -m 755 "$TARGET/release/chuckd" "$STAGE/usr/bin/chuckd"
strip --strip-unneeded "$STAGE/usr/bin/chuckd"
install -D -m 644 "$HERE/chuckd@.service" "$STAGE/usr/lib/systemd/system/chuckd@.service"
install -D -m 644 "$HERE/needrestart.conf" "$STAGE/etc/needrestart/conf.d/chuckd.conf"
install -D -m 644 "$REPO/assets/urdf/SO101/so101_new_calib.urdf" "$STAGE/usr/share/chuckd/so101.urdf"

# The template for a real arm, with the paths of an installed system.
CONFIG="$STAGE/etc/chuckd/chuckd.toml"
install -d -m 755 "$(dirname "$CONFIG")"
sed -e '1,/^$/{s|^# Template for a real SO-101. Copy it, then set|# Set|;/cargo run/d;}' \
    -e 's|^urdf .*|urdf  = "/usr/share/chuckd/so101.urdf"|' \
    -e 's|^dir = "\.\./[^"]*"|dir = "/var/lib/chuckd"|' \
    "$REPO/configs/daemon/so101.toml" > "$CONFIG"
chmod 644 "$CONFIG"
for wanted in '^urdf  = "/usr/share' '^dir = "/var/lib/chuckd"'; do
  grep -q "$wanted" "$CONFIG" || { echo "configs/daemon/so101.toml has changed: no $wanted" >&2; exit 1; }
done
if grep -nE '"\.\./|cargo' "$CONFIG"; then
  echo "that part of configs/daemon/so101.toml makes no sense in a package" >&2; exit 1
fi

# The libraries it needs, in the versions it was linked with.
printf 'Source: chuckd\n\nPackage: chuckd\nArchitecture: any\n' > "$WORK/debian/control"
DEPENDS="$(cd "$WORK" && dpkg-shlibdeps -O debian/chuckd/usr/bin/chuckd | sed -n 's/^shlibs:Depends=//p')"
[ -n "$DEPENDS" ] || { echo "dpkg-shlibdeps found nothing" >&2; exit 1; }

install -d -m 755 "$STAGE/DEBIAN"
sed -e "s|@VERSION@|$VERSION|" -e "s|@ARCH@|$ARCH|" -e "s|@DEPENDS@|$DEPENDS|" \
  "$HERE/control.in" > "$STAGE/DEBIAN/control"
install -m 644 "$HERE/conffiles" "$STAGE/DEBIAN/conffiles"
install -m 755 "$HERE/postinst" "$HERE/prerm" "$HERE/postrm" "$STAGE/DEBIAN/"

mkdir -p "$REPO/rust/dist"
# xz: Ubuntu would use zstd, which not every dpkg reads.
dpkg-deb -Zxz --build --root-owner-group "$STAGE" "$REPO/rust/dist/chuckd_${VERSION}_${ARCH}.deb"
