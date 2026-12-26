//! Connections, each with a thread of its own.
//!
//! On the socket the file's permissions say who may connect. Over the network a
//! client has to begin with a `hello` that has the token; nothing else it sends
//! is even read before that. The connection is not encrypted.

use std::fs;
use std::io::{BufReader, ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use crate::config::{Error, Token};
use crate::protocol::{
    Code, Fault, Incoming, MAX_REQUEST, Reply, Request, encode_reply, read_frame, write_frame,
};
use crate::session::{Client, Daemon};

/// For the first request of a client on the network, however it trickles in.
const PATIENCE: Duration = Duration::from_secs(5);
/// Large enough for a `hello`.
const MAX_HELLO: u32 = 4096;
/// Clients that have not shown the token yet.
const MAX_STRANGERS: usize = 16;
/// Without a word from the computer at the other end for this long, a
/// connection is closed.
const GONE_AFTER: Duration = Duration::from_secs(60);
/// A client that does not take its reply for this long is dropped.
const STUCK_AFTER: Duration = Duration::from_secs(10);

/// Fail if a daemon answers on `socket`.
pub fn refuse_second(socket: &Path) -> Result<(), Error> {
    match UnixStream::connect(socket) {
        Ok(_) => Err(format!("a daemon already answers on {}", socket.display()).into()),
        Err(e) if matches!(e.kind(), ErrorKind::NotFound | ErrorKind::ConnectionRefused) => Ok(()),
        Err(e) => Err(format!("{}: {e}", socket.display()).into()),
    }
}

/// Listen on `socket`, which only this user may ever connect to: it gets its
/// name after its permissions, replacing what a killed daemon left behind.
pub fn bind(socket: &Path) -> Result<UnixListener, Error> {
    let mut new = socket.as_os_str().to_owned();
    new.push(format!(".{}", std::process::id()));
    let _ = fs::remove_file(&new);
    let fail = |e| format!("cannot listen on {}: {e}", socket.display());
    let listener = UnixListener::bind(&new).map_err(fail)?;
    fs::set_permissions(&new, fs::Permissions::from_mode(0o600)).map_err(fail)?;
    fs::rename(&new, socket).map_err(fail)?;
    Ok(listener)
}

/// Accept clients until the process ends.
pub fn listen(daemon: Arc<Daemon>, listener: UnixListener) -> std::io::Result<()> {
    let accept = move || {
        for stream in listener.incoming() {
            let served = stream.and_then(|stream| {
                let client = Client::new(Arc::clone(&daemon));
                let serve = move || serve(client, &stream, &stream);
                thread::Builder::new().name("client".into()).spawn(serve)
            });
            if let Err(e) = served {
                eprintln!("chuckd: cannot serve a client: {e}");
                thread::sleep(Duration::from_millis(100));
            }
        }
    };
    thread::Builder::new()
        .name("accept".into())
        .spawn(accept)
        .map(drop)
}

/// Accept clients that have the token over the network until the process ends.
pub fn listen_on_network(
    daemon: Arc<Daemon>,
    listener: TcpListener,
    token: Token,
) -> std::io::Result<()> {
    let token = Arc::new(token);
    let strangers = Arc::new(AtomicUsize::new(0));
    let accept = move || {
        for stream in listener.incoming() {
            let Ok(stream) = stream else {
                thread::sleep(Duration::from_millis(100));
                continue;
            };
            if strangers.load(Ordering::Relaxed) >= MAX_STRANGERS {
                continue;
            }
            strangers.fetch_add(1, Ordering::Relaxed);
            let (daemon, token, count) = (
                Arc::clone(&daemon),
                Arc::clone(&token),
                Arc::clone(&strangers),
            );
            let started = thread::Builder::new().name("client".into()).spawn(move || {
                let admitted = admit(daemon, &token, &stream);
                count.fetch_sub(1, Ordering::Relaxed);
                match admitted {
                    Ok(Some(client)) => serve(client, &stream, &stream),
                    Ok(None) => {}
                    Err(e) => eprintln!("chuckd: a client on the network: {e}"),
                }
            });
            if started.is_err() {
                strangers.fetch_sub(1, Ordering::Relaxed);
            }
        }
    };
    thread::Builder::new()
        .name("accept-network".into())
        .spawn(accept)
        .map(drop)
}

/// Answer the first request; `None` if it does not have the token.
fn admit(
    daemon: Arc<Daemon>,
    token: &Token,
    mut stream: &TcpStream,
) -> std::io::Result<Option<Client>> {
    // An observation and its action are small, and each waits for the other.
    stream.set_nodelay(true)?;
    stream.set_write_timeout(Some(STUCK_AFTER))?;
    rustix::net::sockopt::set_socket_keepalive(stream, true)?;
    rustix::net::sockopt::set_tcp_keepidle(stream, GONE_AFTER / 2)?;
    rustix::net::sockopt::set_tcp_keepintvl(stream, GONE_AFTER / 6)?;
    rustix::net::sockopt::set_tcp_keepcnt(stream, 3)?;
    let Some(frame) = read_frame(&mut Until::after(PATIENCE, stream), MAX_HELLO)? else {
        return Ok(None);
    };
    let Incoming { id, request } = Incoming::decode(&frame);
    let known =
        matches!(&request, Ok(Request::Hello(h)) if h.token.as_ref().is_some_and(|t| token.is(t)));
    let mut client = Client::new(daemon);
    let result = if known {
        request.and_then(|r| client.handle(r))
    } else {
        let from = stream.peer_addr()?;
        eprintln!("chuckd: refused {from}: wrong token, or none");
        let message = "over the network the first request is hello, with the token";
        Err::<Reply, _>(Fault::new(Code::Unauthorized, message))
    };
    let reply = encode_reply(id, &result).map_err(std::io::Error::other)?;
    write_frame(&mut stream, &reply)?;
    stream.set_read_timeout(None)?;
    Ok(known.then_some(client))
}

/// Reads until a deadline, where a socket's own timeout is for each read.
pub struct Until<'a> {
    stream: &'a TcpStream,
    deadline: Instant,
}

impl<'a> Until<'a> {
    pub fn after(patience: Duration, stream: &'a TcpStream) -> Self {
        let deadline = Instant::now() + patience;
        Self { stream, deadline }
    }
}

impl Read for Until<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let left = self.deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(ErrorKind::TimedOut.into());
        }
        self.stream.set_read_timeout(Some(left))?;
        self.stream.read(buf)
    }
}

/// Answer requests until the connection ends or its framing is lost.
pub fn serve(mut client: Client, input: impl Read, mut output: impl Write) {
    let mut input = BufReader::new(input);
    loop {
        let frame = match read_frame(&mut input, MAX_REQUEST) {
            Ok(Some(frame)) => frame,
            Ok(None) => return,
            Err(e) => {
                eprintln!("chuckd: dropping a client: {e}");
                return;
            }
        };
        let Incoming { id, request } = Incoming::decode(&frame);
        let result = request.and_then(|r| client.handle(r));
        let sent = encode_reply(id, &result)
            .map_err(std::io::Error::other)
            .and_then(|reply| write_frame(&mut output, &reply));
        if let Err(e) = sent {
            eprintln!("chuckd: dropping a client: {e}");
            return;
        }
    }
}
