# Fessel

Robot-arm monitoring system. This tree is self-contained under
`src/fessel/` and builds independently of the host repository.

- **supervisor** — Pi-side safety/control-plane process: live
  activate/deactivate relay + heartbeat, plus the Slice 3 action surface
  (Jetson pause/stop/resume, WiZ plug power control with send-and-verify, and
  the `/state` aggregation).
- **video** — Pi-side GStreamer pipeline + live state machines: one per live
  stream, the Pi's own camera (`pi`) and the arm's cameras (`arm-<name>`),
  which it pulls from chuckd as MJPEG and encodes (`video.arm`).
- **webui** — the single cluster-side Go service: frontend (React) + API +
  the in-process Pion WHIP/WHEP live relay + the recording-store front. It
  forwards `/api/control/*` and `/api/state` to supervisor; the frontend
  dashboard shows state, plays live video, and issues control commands.
- **schemas** — canonical wire shapes (single source of truth).

See `docs/fessel/` for the requirements, architecture, and slice plans.

## Layout

```
schemas/            canonical payload + topic schemas (Python source of truth)
pi/supervisor/      supervisor process (clean venv)
pi/video/           video process (system-site-packages venv for gi)
pi/shared/          shared Pi-side code (MQTT client, config, topics)
pi/deploy/          systemd units, mosquitto.conf, config examples
webui/cmd,relay,internal/  Go service (API + WHIP/WHEP relay + store front)
webui/frontend/     React WHEP client
webui/shared/       generated TS types (do not hand-edit)
webui/deploy/       container image + deploy docs (jsonnet lives in deploy/)
tools/              generate-types.sh (+ the Go struct generator it drives)
Makefile            build/test/lint entry point
Procfile            local dev (mosquitto + supervisor + video + webui + frontend)
```

## Build & test

```
make -C src/fessel sync          # uv sync each clean-venv project
make -C src/fessel test          # pytest (clean-venv projects) + frontend tsc
make -C src/fessel types         # regenerate the TS types + Zod validators + Go structs
make -C src/fessel check-types   # fail if the generated output is stale (CI guard)
make -C src/fessel test-video    # video tests (needs the gi venv, below)
```

### Generated wire types & validators (single source of truth)

The Python models in `schemas/fessel_schemas` are the one source of truth for
every wire shape. `make types` derives two frontend artifacts from them:

- `webui/shared/schemas.ts` — compile-time TypeScript types (dependency-free,
  genuinely shared).
- `webui/frontend/src/generated/validators.ts` — runtime **Zod** validators
  (depends on `zod`, so it lives inside the frontend). The API client
  validates `/api/state` and `/api/capabilities` bodies at the fetch boundary
  (parse-don't-cast); an off-contract body logs `console.error` and throws.

Both are generated, never hand-edited. `make check-types` (run in CI as the
`types-in-sync` job) regenerates them and fails if the committed output drifted
— editing a model without re-running `make types` breaks the build rather than
silently weakening runtime validation. On the Pi side, the same discipline
applies on the bus: `MqttClient.subscribe_model(topic, Model.model_validate, …)`
validates an inbound payload before dispatch and drops a malformed message.

## PyGObject (gi) venv for `video` — IMPORTANT

`video` drives GStreamer through PyGObject (`gi`), which binds to the
**system** GObject-introspection libraries. Its venv **must** be created
with `--system-site-packages` against the **system-managed** Python, and
the process **must** be invoked via the venv binary directly. A wrapper
that re-resolves the interpreter (e.g. `uv run`) ignores
`--system-site-packages` and fails to find `gi`.

macOS (development):

```
brew install gstreamer gst-plugins-base gst-plugins-good gst-plugins-bad pygobject3
cd src/fessel/pi/video
UV_PYTHON=/opt/homebrew/bin/python3.13 uv venv --system-site-packages .venv
./.venv/bin/python -m pip install -e . -e ../../schemas -e ../shared pytest
# If a system pydantic shadows the venv copy (Homebrew installs one as a
# namespace package), force a real one into the venv:
./.venv/bin/python -m pip install --ignore-installed "pydantic>=2.6" pydantic-core
# run it (note: the binary directly, NOT `uv run`):
VIDEO_CONFIG=../deploy/video.yaml.example ./.venv/bin/video
```

Pi (apt-provided gi + GStreamer):

```
sudo apt install python3-gi gir1.2-gst-plugins-bad-1.0 \
  gstreamer1.0-plugins-base gstreamer1.0-plugins-good \
  gstreamer1.0-plugins-bad gstreamer1.0-tools v4l-utils mosquitto
cd src/fessel/pi/video
python3 -m venv --system-site-packages .venv
./.venv/bin/pip install -e . -e ../../schemas -e ../shared pytest
```

For development without a camera, set `video.camera.use_test_source: true` in
`fessel.yaml` to use a `videotestsrc` pattern. Hardware-encoder selection
still fails loud if the platform encoder is missing — it never silently
falls back to software encoding.

## Local dev

`supervisor` uses a clean uv venv; the webui runs via `go run`:

```
cd src/fessel/pi/supervisor && uv sync
```

Then run everything with a Procfile runner:

```
cd src/fessel && honcho start   # or foreman
```
