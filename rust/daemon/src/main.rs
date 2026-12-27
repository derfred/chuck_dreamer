use std::collections::BTreeMap;
use std::net::TcpListener;
use std::path::Path;
use std::process::ExitCode;

use chuckd::config::{Config, Error};
use chuckd::log::Log;
use chuckd::recording::{CONFIG, Recorder};
use chuckd::session::Daemon;
use chuckd::{arm, camera, http, leader, server};
use signal_hook::consts::{SIGHUP, SIGINT, SIGTERM};
use signal_hook::iterator::Signals;

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [config] = &args[..] else {
        eprintln!("usage: chuckd CONFIG.toml");
        return ExitCode::from(2);
    };
    match run(Path::new(config)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("chuckd: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(config: &Path) -> Result<(), Error> {
    let cfg = Config::load(config)?;
    let socket = cfg.server.socket.clone();
    // Before the arm is touched, so that a second daemon leaves it alone.
    server::refuse_second(&socket)?;
    // From here on a signal ends us in order rather than on the spot.
    let mut signals = Signals::new([SIGINT, SIGTERM, SIGHUP])?;

    // Those first: a mistake in their part of the config is no reason to have
    // touched the arm.
    let network = (cfg.server.network()?)
        .map(|(at, token)| {
            let listener = TcpListener::bind(at);
            let listener = listener.map_err(|e| format!("server.listen, {at}: {e}"))?;
            Ok::<_, Error>((listener, token))
        })
        .transpose()?;
    let http = (cfg.http.as_ref())
        .map(|h| Ok::<_, Error>((http::bind(h)?, h.token()?)))
        .transpose()?;
    let cameras = camera::open(&cfg.cameras)?;
    let leader = leader::open(&cfg)?;
    let backend = arm::open(&cfg.arm)?;
    let about = BTreeMap::from([
        (CONFIG.into(), cfg.text.clone()),
        ("daemon_version".into(), env!("CARGO_PKG_VERSION").into()),
    ]);
    let recorder = Recorder::new(Log::start()?, cfg.recording.dir.clone(), about);
    let daemon = Daemon::start(cfg, backend, cameras, leader, recorder)?;
    server::listen(daemon.clone(), server::bind(&socket)?)?;
    if let Some((listener, token)) = network {
        server::listen_on_network(daemon.clone(), listener, token)?;
    }
    if let Some((listener, token)) = http {
        http::serve(daemon.clone(), listener, token)?;
    }
    eprintln!("chuckd: ready on {}", socket.display());

    signals.forever().next();
    eprintln!("chuckd: bringing the arm to rest");
    let stopped = daemon.shutdown();
    let _ = std::fs::remove_file(&socket);
    if stopped {
        Ok(())
    } else {
        Err("the control thread is stuck in the arm's driver".into())
    }
}
