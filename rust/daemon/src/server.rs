//! Connections, each with a thread of its own.

use std::fs;
use std::io::{BufReader, ErrorKind, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use crate::config::Error;
use crate::protocol::{Incoming, MAX_REQUEST, encode_reply, read_frame, write_frame};
use crate::session::{Client, Daemon};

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
