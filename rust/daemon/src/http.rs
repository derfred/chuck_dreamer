//! What the daemon offers over HTTP.
//!
//! For the operator, in a browser, with neither login nor encryption:
//! - `GET /`: a page with what the arm is doing, and buttons
//! - `GET /ui/state`, `GET /ui/camera/<name>`: what it shows
//! - `GET /ui/camera/<name>/stream`: every image of a camera as it comes, as
//!   `multipart/x-mixed-replace`, for the page and for fessel's Pi, which
//!   sends it on. It ends once the camera has no recent image.
//! - `POST /ui/<button>`, maybe with `?estop=<number>`: only from that page, not
//!   from others that are open in the same browser
//!
//! For fessel's supervisor:
//! - `GET /state`: `{"state": "active" | "paused" | "stopped", "arm": {...}}`
//! - `GET /healthz`
//! - `POST /control/pause`, `/control/stop`, an e-stop, and `/control/resume`,
//!   which ends a pause but never an e-stop
//!
//! Those buttons are there if the config names a file with a token, which they
//! then want to see: `Authorization: Bearer ...`.

use std::io::{BufRead, BufReader, Error as IoError, ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

use serde_json::{Value, json};

use crate::camera::{Camera, Frame};
use crate::config::{self, Error, Token};
use crate::protocol::{Code, Estop, Fault, Limp, Pose, Return, Status};
use crate::server::Until;
use crate::session::Daemon;

/// For a whole request, however it trickles in.
const PATIENCE: Duration = Duration::from_secs(2);
const MAX_HEAD: u64 = 8 * 1024;
const MAX_BODY: u64 = 64 * 1024;
const MAX_CONNECTIONS: usize = 32;
/// Of those, the streams, which stay: the rest are for the page's questions.
const MAX_STREAMS: usize = 8;
const BOUNDARY: &str = "frame";

const PAGE: &str = include_str!("page.html");

/// Before the daemon starts, so that a port that is taken touches nothing.
pub fn bind(cfg: &config::Http) -> Result<TcpListener, Error> {
    let listener = TcpListener::bind(cfg.listen);
    Ok(listener.map_err(|e| format!("http.listen, {}: {e}", cfg.listen))?)
}

/// Answer until the process ends.
pub fn serve(
    daemon: Arc<Daemon>,
    listener: TcpListener,
    token: Option<Token>,
) -> std::io::Result<()> {
    let accept = move || {
        let token = Arc::new(token);
        let open = Arc::new(AtomicUsize::new(0));
        let streams = Arc::new(AtomicUsize::new(0));
        for stream in listener.incoming() {
            let Ok(stream) = stream else {
                thread::sleep(Duration::from_millis(100));
                continue;
            };
            if open.load(Ordering::Relaxed) >= MAX_CONNECTIONS {
                continue;
            }
            open.fetch_add(1, Ordering::Relaxed);
            let (daemon, token, count, streams) = (
                Arc::clone(&daemon),
                Arc::clone(&token),
                Arc::clone(&open),
                Arc::clone(&streams),
            );
            let started = thread::Builder::new().name("http".into()).spawn(move || {
                // Whoever has gone needs no answer.
                let _ = answer(&daemon, token.as_ref().as_ref(), &streams, stream);
                count.fetch_sub(1, Ordering::Relaxed);
            });
            if started.is_err() {
                open.fetch_sub(1, Ordering::Relaxed);
            }
        }
    };
    thread::Builder::new()
        .name("http-accept".into())
        .spawn(accept)
        .map(drop)
}

struct Head {
    method: String,
    path: String,
    query: String,
    token: Option<String>,
    host: Option<String>,
    /// What a browser says of every page that posts something: where it is from.
    origin: Option<String>,
    length: u64,
}

struct Answer {
    code: u16,
    kind: &'static str,
    body: Vec<u8>,
}

impl From<(u16, Value)> for Answer {
    fn from((code, body): (u16, Value)) -> Self {
        Self {
            code,
            kind: "application/json",
            body: body.to_string().into(),
        }
    }
}

fn answer(
    daemon: &Daemon,
    token: Option<&Token>,
    streams: &AtomicUsize,
    stream: TcpStream,
) -> std::io::Result<()> {
    stream.set_write_timeout(Some(PATIENCE))?;
    let mut input = BufReader::new(Until::after(PATIENCE, &stream));
    let Answer { code, kind, body } = match head(&mut input) {
        Ok(head) => {
            // Left unread, it would have the connection reset under our answer.
            let body = (&mut input).take(head.length.min(MAX_BODY));
            std::io::copy(&mut { body }, &mut std::io::sink())?;
            match streamed(daemon, &head) {
                Some(camera) if streams.fetch_add(1, Ordering::Relaxed) < MAX_STREAMS => {
                    let sent = match camera.next_frame(None) {
                        Some(first) => send_stream(&camera, first, &stream).map(|()| None),
                        None => Ok(Some((503, json!({"error": "no recent image"})).into())),
                    };
                    streams.fetch_sub(1, Ordering::Relaxed);
                    match sent? {
                        Some(answer) => answer,
                        None => return Ok(()),
                    }
                }
                Some(_) => {
                    streams.fetch_sub(1, Ordering::Relaxed);
                    (503, json!({"error": "too many streams"})).into()
                }
                None => respond(daemon, token, &head),
            }
        }
        Err(e) if e.kind() == ErrorKind::InvalidData => {
            (400, json!({"error": "bad request"})).into()
        }
        Err(e) => return Err(e),
    };
    let reason = match code {
        200 => "OK",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        409 => "Conflict",
        503 => "Service Unavailable",
        _ => "Bad Request",
    };
    let head = format!(
        "HTTP/1.1 {code} {reason}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\n\
         Cache-Control: no-store\r\nConnection: close\r\n\
         X-Content-Type-Options: nosniff\r\nContent-Security-Policy: frame-ancestors 'none'\r\n\
         Cross-Origin-Resource-Policy: same-origin\r\n\r\n",
        body.len()
    );
    (&stream).write_all(&[head.as_bytes(), &body].concat())
}

/// The camera whose stream this asks for, if there is one.
fn streamed(daemon: &Daemon, head: &Head) -> Option<Arc<Camera>> {
    let path = head.path.strip_prefix("/ui/")?.strip_suffix("/stream")?;
    if head.method != "GET" || !path.starts_with("camera/") {
        return None;
    }
    daemon.camera(path)
}

/// Every image of the camera as it comes, from `frame` on, until it has no
/// recent one or the other side is gone.
fn send_stream(camera: &Camera, frame: Arc<Frame>, stream: &TcpStream) -> std::io::Result<()> {
    // An image should not wait for the one after it.
    stream.set_nodelay(true)?;
    let mut out = stream;
    out.write_all(
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary={BOUNDARY}\r\n\
             Cache-Control: no-store\r\nConnection: close\r\nX-Content-Type-Options: nosniff\r\n\
             Content-Security-Policy: frame-ancestors 'none'\r\n\r\n"
        )
        .as_bytes(),
    )?;
    let mut frame = Some(frame);
    while let Some(now) = frame {
        let Some(jpeg) = now.compressed() else { break };
        let part = format!(
            "--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n",
            jpeg.jpeg.len()
        );
        out.write_all(&[part.as_bytes(), &jpeg.jpeg, b"\r\n"].concat())?;
        frame = camera.next_frame(Some(&now));
    }
    out.write_all(format!("--{BOUNDARY}--\r\n").as_bytes())
}

fn head(input: &mut impl BufRead) -> std::io::Result<Head> {
    let bad = || IoError::from(ErrorKind::InvalidData);
    let mut lines = input.take(MAX_HEAD).lines();
    let first = lines.next().ok_or(ErrorKind::UnexpectedEof)??;
    let mut words = first.split(' ');
    let (Some(method), Some(target), Some(version)) = (words.next(), words.next(), words.next())
    else {
        return Err(bad());
    };
    if !version.starts_with("HTTP/1.") {
        return Err(bad());
    }
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let mut head = Head {
        method: method.into(),
        path: path.into(),
        query: query.into(),
        token: None,
        host: None,
        origin: None,
        length: 0,
    };
    loop {
        // One without its empty line is too long, or cut off.
        let line = lines.next().ok_or_else(bad)??;
        if line.is_empty() {
            return Ok(head);
        }
        let (name, value) = line.split_once(':').ok_or_else(bad)?;
        let value = value.trim();
        match name.to_ascii_lowercase().as_str() {
            "authorization" => head.token = value.strip_prefix("Bearer ").map(str::to_owned),
            "content-length" => head.length = value.parse().map_err(|_| bad())?,
            "host" => head.host = Some(value.into()),
            "origin" => head.origin = Some(value.into()),
            _ => {}
        }
    }
}

impl Head {
    /// Whether a browser sent this from a page of ours.
    fn is_from_our_page(&self) -> bool {
        let origin = self.origin.as_deref().and_then(|o| o.split_once("://"));
        origin.is_some_and(|(_, from)| Some(from) == self.host.as_deref())
    }
}

fn respond(daemon: &Daemon, token: Option<&Token>, head: &Head) -> Answer {
    let path = head.path.as_str();
    match (head.method.as_str(), path.strip_prefix("/ui/")) {
        ("GET", None) if path == "/" => Answer {
            code: 200,
            kind: "text/html; charset=utf-8",
            body: PAGE.into(),
        },
        ("GET", Some("state")) => match daemon.view() {
            Ok(view) => (200, json!(view)).into(),
            Err(e) => (503, json!({"error": e.message})).into(),
        },
        ("GET", Some(camera)) if camera.starts_with("camera/") => match daemon.picture(camera) {
            Ok(image) => Answer {
                code: 200,
                kind: "image/jpeg",
                body: image.jpeg.clone(),
            },
            Err(e) => (503, json!({"error": e})).into(),
        },
        ("POST", Some(_)) if !head.is_from_our_page() => {
            (403, json!({"error": "only from the daemon's own page"})).into()
        }
        ("POST", Some(button)) => match operate(daemon, button, &head.query) {
            Some(Ok(_)) => (200, json!({})).into(),
            Some(Err(e)) => (409, json!({"error": e.message, "code": e.code})).into(),
            None => (404, json!({"error": "not found"})).into(),
        },
        _ => respond_to_fessel(daemon, token, head).into(),
    }
}

/// A button of the operator's page; `None` if there is no such button.
fn operate(daemon: &Daemon, button: &str, query: &str) -> Option<Result<Status, Fault>> {
    // The e-stop the page showed: nobody clears one they have not seen.
    let estop = query.strip_prefix("estop=").and_then(|n| n.parse().ok());
    let go = |to| daemon.return_to(&Return { to, estop });
    Some(match button {
        "stop" => Ok(daemon.estop(Estop {
            reason: Some("the stop button of the operator's page".into()),
        })),
        "pause" => daemon.pause(),
        "resume" => daemon.resume(),
        // There is no number 0.
        "release" => daemon.release(estop.unwrap_or(0)),
        "limp" => daemon.limp(Limp { estop }),
        "hold" => daemon.hold(),
        "home" => go(Pose::Home),
        "rest" => go(Pose::Rest),
        _ => return None,
    })
}

fn respond_to_fessel(daemon: &Daemon, token: Option<&Token>, head: &Head) -> (u16, Value) {
    let error = |code, message: &str| (code, json!({"error": message}));
    match (head.method.as_str(), head.path.as_str()) {
        ("GET", "/healthz") => (200, json!({"status": "ok", "version": crate::VERSION})),
        ("GET", "/state") => (200, state(&daemon.status())),
        ("POST", button @ ("/control/pause" | "/control/stop" | "/control/resume")) => {
            let Some(token) = token else {
                return error(403, "the daemon's config has no http.token_file");
            };
            if head.origin.is_some() {
                return error(403, "not from a web page");
            }
            if !head.token.as_ref().is_some_and(|t| token.is(t)) {
                return error(401, "wrong token, or none");
            }
            press(daemon, button)
        }
        (_, "/healthz" | "/state" | "/control/pause" | "/control/stop" | "/control/resume") => {
            error(405, "not with this method")
        }
        _ => error(404, "not found"),
    }
}

fn press(daemon: &Daemon, button: &str) -> (u16, Value) {
    let done = match button {
        "/control/stop" => Ok(daemon.estop(Estop {
            reason: Some("the stop button".into()),
        })),
        "/control/pause" => match daemon.pause() {
            // The arm rests already.
            Err(e) if e.code == Code::NoSession => Ok(daemon.status()),
            done => done,
        },
        _ => daemon.resume(),
    };
    match done {
        Ok(status) => (200, json!({"state": in_a_word(&status)})),
        Err(e) => {
            let state = in_a_word(&daemon.status());
            (409, json!({"error": e.message, "state": state}))
        }
    }
}

fn in_a_word(status: &Status) -> &'static str {
    match status.mode {
        "normal" | "returning" => "active",
        "estop" => "stopped",
        _ => "paused",
    }
}

fn state(status: &Status) -> Value {
    let breach = status.estop.as_ref().and_then(|e| e.breach.as_ref());
    json!({
        "state": in_a_word(status),
        "arm": {
            "mode": status.mode,
            "faults": status.faults,
            "breach": breach,
            "ticks": status.ticks,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_head_is_read_and_nonsense_is_not() {
        let read = |text: &str| head(&mut text.as_bytes());
        let h = read(
            "POST /control/stop?now HTTP/1.1\r\nHost: x\r\nauthorization: Bearer abc\r\ncontent-length: 2\r\n\r\n{}",
        )
        .unwrap();
        assert_eq!(
            (h.method.as_str(), h.path.as_str()),
            ("POST", "/control/stop")
        );
        assert_eq!((h.token.as_deref(), h.length), (Some("abc"), 2));
        assert_eq!((h.query.as_str(), h.host.as_deref()), ("now", Some("x")));
        assert!(!h.is_from_our_page());
        for (origin, ours) in [("http://x", true), ("http://y", false), ("null", false)] {
            let h = read(&format!(
                "POST /ui/stop HTTP/1.1\r\nHost: x\r\nOrigin: {origin}\r\n\r\n"
            ));
            assert_eq!(h.unwrap().is_from_our_page(), ours, "{origin}");
        }
        for bad in [
            "",
            "GET\r\n\r\n",
            "GET / SSH-2\r\n\r\n",
            "GET / HTTP/1.1\r\nHost: x",
            "GET / HTTP/1.1\r\nnonsense\r\n\r\n",
        ] {
            assert!(read(bad).is_err(), "{bad:?}");
        }
        let endless = format!("GET / HTTP/1.1\r\nx: {}\r\n\r\n", "y".repeat(9000));
        assert!(read(&endless).is_err());
    }
}
