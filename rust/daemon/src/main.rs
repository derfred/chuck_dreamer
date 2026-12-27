use std::collections::BTreeMap;
use std::net::TcpListener;
use std::path::Path;
use std::process::ExitCode;

use chuckd::config::{Config, Error};
use chuckd::log::Log;
use chuckd::recording::{CONFIG, Recorder};
use chuckd::session::Daemon;
use chuckd::simulator::Simulator;
use chuckd::{arm, camera, http, leader, server};
use signal_hook::consts::{SIGHUP, SIGINT, SIGTERM};
use signal_hook::iterator::Signals;

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [arg] = &args[..] else {
        eprintln!(
            "usage: chuckd CONFIG.toml\n       chuckd --version\n       chuckd --cameras    (on macOS: list the webcams)"
        );
        return ExitCode::from(2);
    };
    if arg == "--version" {
        println!("chuckd {}", chuckd::VERSION);
        return ExitCode::SUCCESS;
    }
    let done = if arg == "--cameras" {
        list_cameras()
    } else {
        run(Path::new(arg))
    };
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("chuckd: {e}");
            ExitCode::FAILURE
        }
    }
}

/// What `device`, `width`, `height` and `fps` can be with `avfoundation`.
fn list_cameras() -> Result<(), Error> {
    let cameras = chuck_webcam::list()?;
    if cameras.is_empty() {
        println!("no cameras");
    }
    for camera in cameras {
        println!("{:?}, ID {:?}", camera.name, camera.id);
        let mut modes: Vec<_> = (camera.modes.iter())
            .map(|m| {
                let rates = if m.max_fps - m.min_fps < 0.01 {
                    format!("{:.2}", m.max_fps)
                } else {
                    format!("{:.2} to {:.2}", m.min_fps, m.max_fps)
                };
                format!("  {}x{}, {rates} fps", m.width, m.height)
            })
            .collect();
        // The camera may have the same in several formats.
        let mut seen = std::collections::BTreeSet::new();
        modes.retain(|m| seen.insert(m.clone()));
        println!("{}", modes.join("\n"));
    }
    Ok(())
}

fn run(config: &Path) -> Result<(), Error> {
    let cfg = Config::load(config)?;
    let socket = cfg.server.socket.clone();
    // Before the arm is touched, so that a second daemon leaves it alone.
    server::refuse_second(&socket)?;
    // Before the signals: until the arm is there, Ctrl-C may end us on the spot,
    // and the simulator with us.
    let simulator = Simulator::start(&cfg)?;
    let hardware = simulator.as_ref().map(|s| s.hardware(&cfg));
    let hardware = hardware.as_ref().unwrap_or(&cfg);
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
    let cameras = camera::open(&hardware.cameras)?;
    let leader = leader::open(&cfg)?;
    let table = hardware.arm.table()?;
    let backend = arm::open(&hardware.arm)?;
    let about = BTreeMap::from([
        (CONFIG.into(), cfg.text.clone()),
        ("daemon_version".into(), chuckd::VERSION.into()),
    ]);
    let recorder = Recorder::new(Log::start()?, cfg.recording.dir.clone(), about);
    let daemon = Daemon::start(cfg, backend, table, cameras, leader, recorder)?;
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
