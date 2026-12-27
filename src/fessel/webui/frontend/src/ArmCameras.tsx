// A glance through the arm's own cameras (those of chuckd, not the Pi's): one
// JPEG about every second, and not video.
//
// Closed by default and silent while closed or while the tab is hidden: like
// the live stream, it costs cellular bandwidth only when somebody looks. The
// next image is asked for when the last one has arrived, so a slow link gets
// fewer images rather than a queue of them.

import { useEffect, useState } from "react";
import { AuthError, fetchArmCameraImage, fetchArmCameras, reauthenticate } from "./api";
import { config } from "./config";

// An image this old is flagged: something on its way has stalled.
const OLD_MS = 5000;

function said(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

export function ArmCameras() {
  const [open, setOpen] = useState(false);
  return (
    <section style={{ marginTop: 16 }} aria-label="Arm cameras">
      <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
        <h2 style={{ fontSize: 16 }}>Arm cameras</h2>
        <button
          type="button"
          className="fx-touch"
          aria-expanded={open}
          onClick={() => setOpen(!open)}
          style={{ ...BUTTON, marginLeft: "auto" }}
        >
          {open ? "Hide" : "Show"}
        </button>
      </div>
      {open && <Cameras />}
    </section>
  );
}

function Cameras() {
  const [names, setNames] = useState<string[] | null>(null);
  const [trouble, setTrouble] = useState<string | null>(null);
  const [chosen, setChosen] = useState<string | null>(null);

  // Until it has worked once: the arm's computer may still be starting.
  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;
    const ask = () => {
      fetchArmCameras()
        .then((n) => {
          if (cancelled) return;
          setNames(n);
          setTrouble(null);
        })
        .catch((e) => {
          if (cancelled) return;
          if (e instanceof AuthError) {
            reauthenticate();
            return;
          }
          setTrouble(said(e));
          timer = window.setTimeout(ask, config.statePollMs);
        });
    };
    ask();
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, []);

  if (names === null) {
    return <p style={NOTE}>{trouble ? `No cameras: ${trouble}` : "Loading…"}</p>;
  }
  if (names.length === 0) return <p style={NOTE}>The arm has no cameras.</p>;
  const name = chosen ?? names[0];
  return (
    <>
      {names.length > 1 && (
        <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginBottom: 8 }}>
          {names.map((n) => (
            <button
              key={n}
              type="button"
              className="fx-touch"
              aria-pressed={n === name}
              onClick={() => setChosen(n)}
              style={{ ...BUTTON, ...(n === name ? PRESSED : {}) }}
            >
              {n}
            </button>
          ))}
        </div>
      )}
      <CameraImage key={name} name={name} />
    </>
  );
}

function CameraImage({ name }: { name: string }) {
  // `takenAt` is null when the age is not known.
  const [image, setImage] = useState<{ url: string; takenAt: number | null } | null>(null);
  const [trouble, setTrouble] = useState<string | null>(null);
  const [now, setNow] = useState(() => Date.now());

  useEffect(() => {
    let stopped = false;
    let timer: number | undefined;
    let request: AbortController | null = null;
    let url: string | null = null;

    const look = async () => {
      timer = undefined;
      if (document.hidden) return; // `onVisible` goes on.
      const mine = new AbortController();
      request = mine;
      const patience = window.setTimeout(() => mine.abort(), config.armCameraTimeoutMs);
      try {
        const { jpeg, ageMs } = await fetchArmCameraImage(name, mine.signal);
        if (stopped) return;
        const last = url;
        url = URL.createObjectURL(jpeg);
        setImage({ url, takenAt: ageMs === null ? null : Date.now() - ageMs });
        setNow(Date.now());
        setTrouble(null);
        if (last) URL.revokeObjectURL(last);
      } catch (e) {
        if (stopped) return;
        if (e instanceof AuthError) {
          reauthenticate();
          return;
        }
        setTrouble(mine.signal.aborted ? "no answer in time" : said(e));
      } finally {
        window.clearTimeout(patience);
        request = null;
      }
      timer = window.setTimeout(look, config.armCameraPollMs);
    };
    const onVisible = () => {
      if (!document.hidden && timer === undefined && request === null) void look();
    };

    void look();
    document.addEventListener("visibilitychange", onVisible);
    const clock = window.setInterval(() => setNow(Date.now()), 1000);
    return () => {
      stopped = true;
      request?.abort();
      window.clearTimeout(timer);
      window.clearInterval(clock);
      document.removeEventListener("visibilitychange", onVisible);
      if (url) URL.revokeObjectURL(url);
    };
  }, [name]);

  const ageMs = image?.takenAt == null ? null : Math.max(0, now - image.takenAt);
  const old = trouble !== null || (ageMs !== null && ageMs > OLD_MS);
  return (
    <>
      {image && (
        <img
          src={image.url}
          alt={`Arm camera ${name}`}
          style={{
            display: "block",
            width: "100%",
            maxHeight: "70vh",
            objectFit: "contain",
            borderRadius: 9,
            background: "#05100e",
            opacity: old ? 0.4 : 1,
          }}
        />
      )}
      <p style={{ ...NOTE, color: old ? "#b22222" : NOTE.color }}>
        {!image && !trouble && "Loading…"}
        {image && (ageMs === null ? "Age unknown" : `Taken ${Math.floor(ageMs / 1000)} s ago`)}
        {trouble && `${image ? " · " : ""}No new image: ${trouble}`}
      </p>
    </>
  );
}

const NOTE = { color: "#666", fontSize: 13, margin: "6px 0" };
const BUTTON = {
  font: "inherit",
  fontSize: 13,
  fontWeight: 550,
  padding: "6px 14px",
  borderRadius: 9,
  border: "1px solid #dde3e6",
  background: "#fff",
  color: "#16211f",
  cursor: "pointer",
};
const PRESSED = { background: "#e9efed", borderColor: "#16211f", fontWeight: 700 };
