//! The read-only HTTP status endpoint: `GET /state` and `GET /healthz`.
//!
//! The same answers as `runtime/status_server.py`, which documents them.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::time::Duration;

use serde_json::{Value, json};

use crate::config::Status;
use crate::sensors::spawn;

const TIMEOUT: Duration = Duration::from_secs(2);

pub fn start(
    cfg: &Status,
    state: impl Fn() -> Value + Send + Sync + 'static,
) -> io::Result<std::net::SocketAddr> {
    let listener = TcpListener::bind((cfg.host.as_str(), cfg.port))?;
    let address = listener.local_addr()?;
    let state = Arc::new(state);
    spawn("status", move || {
        for stream in listener.incoming().flatten() {
            let state = Arc::clone(&state);
            let _ = spawn("status-client", move || {
                let _ = answer(&stream, &*state);
            });
        }
    })?;
    Ok(address)
}

fn answer(stream: &TcpStream, state: &dyn Fn() -> Value) -> io::Result<()> {
    stream.set_read_timeout(Some(TIMEOUT))?;
    stream.set_write_timeout(Some(TIMEOUT))?;
    let mut input = BufReader::new(stream.take(16 << 10));
    let mut request = String::new();
    input.read_line(&mut request)?;
    // Unread headers would turn our close into a reset.
    let mut line = String::new();
    while input.read_line(&mut line)? > 2 {
        line.clear();
    }
    let mut words = request.split_whitespace();
    let (method, target) = (words.next(), words.next().unwrap_or_default());
    let path = target.split('?').next().unwrap_or_default();
    let (code, body) = match (method, path) {
        (Some("GET"), "/state") => ("200 OK", state()),
        (Some("GET"), "/healthz") => ("200 OK", json!({"status": "ok"})),
        (Some("GET"), _) => ("404 Not Found", json!({"error": "not found", "path": path})),
        _ => (
            "501 Not Implemented",
            json!({"error": "only GET is supported"}),
        ),
    };
    let body = body.to_string();
    let mut out = stream;
    write!(
        out,
        "HTTP/1.1 {code}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
         Cache-Control: no-store\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}
