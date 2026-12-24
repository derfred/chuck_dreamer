use std::fs;
use std::io::{ErrorKind, Read};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::channel;
use std::time::Duration;

use chuck_rt_core::control::ControlLoop;
use chuck_rt_core::fk::ArmFk;
use chuckd::config::Config;
use chuckd::hub::{Hub, log_events};
use chuckd::sensors::{Sensors, spawn};
use chuckd::server::Daemon;
use chuckd::{Error, backends, status};
use signal_hook::consts::{SIGHUP, SIGINT, SIGTERM};
use signal_hook::iterator::Signals;

const USAGE: &str = "usage: chuckd CONFIG.json [--exit-on-stdin-eof]\n\
    `python main.py daemon` writes the config and starts it.";
/// Control ticks a recording may be behind: over three minutes at 50 Hz.
const MAX_ROWS: usize = 10_000;

fn main() -> ExitCode {
    let (mut config, mut watch_stdin) = (None, false);
    for arg in std::env::args_os().skip(1) {
        match arg.to_str() {
            Some("--exit-on-stdin-eof") => watch_stdin = true,
            Some(flag) if flag.starts_with('-') => config = None,
            _ => config = Some(PathBuf::from(arg)),
        }
    }
    let Some(config) = config else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    match run(&config, watch_stdin) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprint!("chuckd: {e}");
            let mut cause = e.source();
            while let Some(c) = cause {
                eprint!(": {c}");
                cause = c.source();
            }
            eprintln!();
            ExitCode::FAILURE
        }
    }
}

fn run(config: &Path, watch_stdin: bool) -> Result<(), Error> {
    let text = fs::read(config).map_err(|e| format!("{}: {e}", config.display()))?;
    let cfg: Config =
        serde_json::from_slice(&text).map_err(|e| format!("{}: {e}", config.display()))?;
    cfg.check()?;
    // Before the arm is touched, so that a second daemon leaves it alone.
    refuse_second(&cfg.socket)?;

    // From here on a signal ends us in order rather than on the spot.
    let (end, ended) = channel();
    let mut signals = Signals::new([SIGINT, SIGTERM, SIGHUP])?;
    let end_signal = end.clone();
    spawn("signals", move || {
        for _ in signals.forever() {
            let _ = end_signal.send("asked to end");
        }
    })?;
    if watch_stdin {
        spawn("stdin", move || {
            let mut buf = [0; 64];
            while matches!(std::io::stdin().read(&mut buf), Ok(n) if n > 0) {}
            let _ = end.send("whoever started us has ended");
        })?;
    }

    let loop_cfg = cfg.control.build()?;
    let fk = ArmFk::from_urdf_file(&cfg.control.urdf, cfg.control.dq)?;
    let (hub, events) = Hub::new(MAX_ROWS);
    let hub = Arc::new(hub);
    spawn("log", move || log_events(&events))?;
    let chan = Arc::default();
    let sensors = Arc::new(Sensors::default());

    // The sensors first: without them there is no reason to move the arm.
    sensors.start(&cfg)?;
    let limp = Arc::new(AtomicBool::new(false));
    let control = ControlLoop::new(loop_cfg, Arc::clone(&chan), hub.clone());
    control.start(backends::open(&cfg, &limp)?)?;

    let daemon = Arc::new(Daemon {
        control,
        channel: chan,
        hub,
        sensors,
        fk,
        sessions: Default::default(),
        connections: Default::default(),
        cfg,
    });
    if let Some(s) = &daemon.cfg.status {
        let d = Arc::clone(&daemon);
        let address = status::start(s, move || d.state())
            .map_err(|e| format!("status endpoint on {}:{}: {e}", s.host, s.port))?;
        eprintln!("chuckd: status on http://{address}/state");
    }
    let socket = &daemon.cfg.socket;
    daemon.listen(bind(socket)?)?;
    eprintln!("chuckd: ready on {}", socket.display());

    let why = ended.recv()?;
    eprintln!("chuckd: {why}; bringing the arm to rest");
    // The backend lets go of the arm when the loop ends, if configured to.
    let stopped = daemon.shutdown(|| limp.store(true, Ordering::Relaxed));
    if !daemon.hub.wait_fetched(Duration::from_secs(5)) {
        eprintln!("chuckd: nobody fetched the rest of a recording");
    }
    let _ = fs::remove_file(socket);
    if stopped {
        Ok(())
    } else {
        Err("the control thread is stuck in the backend".into())
    }
}

fn refuse_second(socket: &Path) -> Result<(), Error> {
    match UnixStream::connect(socket) {
        Ok(_) => Err(format!("a daemon already answers on {}", socket.display()).into()),
        Err(e) if matches!(e.kind(), ErrorKind::NotFound | ErrorKind::ConnectionRefused) => Ok(()),
        Err(e) => Err(format!("{}: {e}", socket.display()).into()),
    }
}

/// Listen on `socket`, which only this user may ever connect to: it gets its
/// name after its permissions, replacing what a killed daemon left behind.
fn bind(socket: &Path) -> Result<UnixListener, Error> {
    let mut new = socket.as_os_str().to_owned();
    new.push(format!(".{}", std::process::id()));
    let _ = fs::remove_file(&new);
    let fail = |e| format!("cannot listen on {}: {e}", socket.display());
    let listener = UnixListener::bind(&new).map_err(fail)?;
    fs::set_permissions(&new, fs::Permissions::from_mode(0o600)).map_err(fail)?;
    fs::rename(&new, socket).map_err(fail)?;
    Ok(listener)
}
