#!/usr/bin/env bash
# Install a chuckd package, run the daemon, and upgrade it while it runs.
# Changes the system: for a container, as root, with curl and systemd (only its
# systemd-analyze).
#
#   test-install.sh dist/chuckd_0.5.3_amd64.deb
set -euo pipefail

DEB="$(realpath "${1:?which package}")"
VERSION="$(dpkg-deb -f "$DEB" Version)"
CONFIG=/etc/chuckd/chuckd.toml
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

ok()   { echo "  [ok] $*"; }
fail() { echo "FAILED: $*" >&2; cat "$WORK/log" >&2 2>/dev/null || true; exit 1; }

# The same package with a lower version, to upgrade from.
dpkg-deb -R "$DEB" "$WORK/old"
sed -i 's/^Version: .*/Version: 0.0.1/' "$WORK/old/DEBIAN/control"
dpkg-deb -b "$WORK/old" "$WORK/old.deb" > /dev/null

dpkg -i "$WORK/old.deb"
[ "$(chuckd --version)" = "chuckd $VERSION" ] || fail "it says it is $(chuckd --version), not $VERSION"
ok "chuckd is installed, and knows its version, $VERSION"

systemd-analyze verify /usr/lib/systemd/system/chuckd@.service || fail "systemd does not like the unit"
ok "systemd can read the unit"

# As it is, the config is for an arm that is not here: without the arm it has to do.
chuckd "$CONFIG" 2> "$WORK/log" && fail "it runs without an arm"
grep -q "/dev/video0" "$WORK/log" || fail "not the camera is what it misses"
ok "the packaged config is complete, up to the hardware"

{
  sed -e '/^\[arm.feetech\]/,/^$/d' -e '/^\[cameras.front\]/,/^$/d' \
      -e 's/^driver = "feetech"/driver = "fake"/' -e 's/^default = "careful"/default = "unboxed"/' "$CONFIG"
  printf '[http]\nlisten = "127.0.0.1:18081"\n'
} > "$WORK/fake.toml"
chuckd "$WORK/fake.toml" 2> "$WORK/log" &
DAEMON=$!
for _ in $(seq 100); do grep -q "ready on" "$WORK/log" && break; sleep 0.1; done
healthz="$(curl -sSf http://127.0.0.1:18081/healthz)" || fail "it does not answer"
[[ "$healthz" == *"\"version\":\"$VERSION\""* ]] || fail "/healthz: $healthz"
ok "it runs, and tells its version: $healthz"

echo "# mine" >> "$CONFIG"
dpkg -i "$DEB"
[ "$(dpkg-query -W -f '${Version}' chuckd)" = "$VERSION" ] || fail "not upgraded"
[ "$(tail -n1 "$CONFIG")" = "# mine" ] || fail "the upgrade has replaced the config"
ok "an upgrade keeps the config"
kill -0 "$DAEMON" || fail "the upgrade has ended the daemon"
curl -sSf http://127.0.0.1:18081/state > /dev/null || fail "it does not answer after the upgrade"
ok "an upgrade leaves the running daemon alone"

kill "$DAEMON"
wait "$DAEMON" || fail "it did not end in order"
mkdir -p /var/lib/chuckd && touch /var/lib/chuckd/a.rrd
dpkg --purge chuckd
[ -e /var/lib/chuckd/a.rrd ] || fail "recordings are gone"
[ ! -e /usr/bin/chuckd ] && [ ! -e "$CONFIG" ] || fail "something is left"
ok "removing it keeps the recordings"
