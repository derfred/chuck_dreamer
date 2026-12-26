//! The robot in MuJoCo: a process of ours that simulates the servos on a serial
//! port, and a camera. The daemon then drives those like real ones.
//!
//! That process is `python -m chuck_dreamer.sim_robot`, since the scenes are
//! made in Python. It ends with its stdin, so it cannot outlive the daemon.

use std::io::{BufRead, BufReader};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::sync_channel;
use std::thread;
use std::time::{Duration, Instant};

use serde::Deserialize;

use crate::config::{CameraDriver, Config, Error, Mujoco};

/// Loading MuJoCo and drawing the first image takes seconds, more on a busy computer.
const STARTS_WITHIN: Duration = Duration::from_secs(60);
const ENDS_WITHIN: Duration = Duration::from_secs(5);

pub struct Simulator {
    process: Child,
    stdin: Option<ChildStdin>,
    ending: Arc<AtomicBool>,
    directory: PathBuf,
}

/// What it says once everything is there.
#[derive(Deserialize)]
struct Ready {
    directory: PathBuf,
}

impl Simulator {
    /// If the arm is to be simulated: start it, and wait until it is there.
    pub fn start(cfg: &Config) -> Result<Option<Self>, Error> {
        let Some(mujoco) = &cfg.arm.mujoco else {
            return Ok(None);
        };
        let within = |e: Error| format!("the simulator, {}: {e}", mujoco.python.display());
        Ok(Some(Self::spawn(cfg, mujoco).map_err(within)?))
    }

    fn spawn(cfg: &Config, mujoco: &Mujoco) -> Result<Self, Error> {
        let mut process = Command::new(&mujoco.python)
            .args(["-m", "chuck_dreamer.sim_robot"])
            .args(arguments(cfg, mujoco))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            // Ctrl-C is for the daemon, which needs the arm to come to rest.
            .process_group(0)
            .spawn()?;
        let stdin = process.stdin.take();
        let stdout = process.stdout.take().ok_or("it has no stdout")?;
        // From here on dropping it ends the process.
        let mut simulator = Self {
            process,
            stdin,
            ending: Arc::default(),
            directory: PathBuf::new(),
        };
        let ending = Arc::clone(&simulator.ending);
        let (tell, told) = sync_channel(1);
        thread::Builder::new()
            .name("simulator".into())
            .spawn(move || {
                let mut lines = BufReader::new(stdout).lines().map_while(Result::ok);
                let Some(first) = lines.next() else { return };
                let _ = tell.send(first);
                lines.for_each(drop);
                if !ending.load(Ordering::Relaxed) {
                    eprintln!("chuckd: the simulator has ended; restart chuckd to go on");
                }
            })?;
        let ready = (told.recv_timeout(STARTS_WITHIN))
            .map_err(|_| "it did not start; what it says about it is above")?;
        simulator.directory = serde_json::from_str::<Ready>(&ready)?.directory;
        Ok(simulator)
    }

    /// The config with what is simulated in place of what is to be simulated.
    pub fn hardware(&self, cfg: &Config) -> Config {
        cfg.simulated_in(&self.directory)
    }
}

impl Drop for Simulator {
    fn drop(&mut self) {
        self.ending.store(true, Ordering::Relaxed);
        drop(self.stdin.take());
        let deadline = Instant::now() + ENDS_WITHIN;
        while matches!(self.process.try_wait(), Ok(None)) {
            if Instant::now() > deadline {
                let _ = self.process.kill();
                let _ = self.process.wait();
                return;
            }
            thread::sleep(Duration::from_millis(10));
        }
    }
}

fn arguments(cfg: &Config, mujoco: &Mujoco) -> Vec<String> {
    let list = |q: &[f64]| q.iter().map(f64::to_string).collect::<Vec<_>>().join(",");
    let (arm, jaw) = (&cfg.arm, cfg.arm.lower.len() - 1);
    // With `=`, since a list may start with a minus.
    let mut args = vec![
        format!("--start={}", list(&arm.home)),
        format!("--jaw={}", list(&[arm.lower[jaw], arm.upper[jaw]])),
    ];
    let filmed = (cfg.cameras.values()).find(|c| c.driver == CameraDriver::Mujoco);
    match filmed {
        Some(c) => args.extend([
            format!("--size={}x{}", c.width, c.height),
            format!("--fps={}", c.fps),
        ]),
        None => args.push("--fps=0".into()),
    }
    if mujoco.viewer {
        args.push("--viewer".into());
    }
    args.extend(mujoco.seed.map(|seed| format!("--override=seed={seed}")));
    args.extend(mujoco.options.iter().map(|o| format!("--override={o}")));
    args
}

/// Where the simulator puts what the daemon opens.
pub fn port(directory: &Path) -> PathBuf {
    directory.join("port")
}

pub fn calibration(directory: &Path) -> PathBuf {
    directory.join("calibration.json")
}

pub fn table(directory: &Path) -> PathBuf {
    directory.join("table.json")
}

pub fn camera(directory: &Path) -> PathBuf {
    directory.join("camera")
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXAMPLE: &str = include_str!("../../../configs/daemon/mujoco.toml");

    fn parse(text: &str) -> Config {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs/daemon");
        Config::parse(text, &dir).unwrap()
    }

    #[test]
    fn the_simulator_gets_what_the_config_says_about_the_robot() {
        let of = |text: &str| {
            let cfg = parse(text);
            arguments(&cfg, cfg.arm.mujoco.as_ref().unwrap())
        };
        let args = of(EXAMPLE);
        for arg in [
            "--start=0,-1.57,1.57,0,0,0",
            "--jaw=-0.174,1.75",
            "--size=640x480",
            "--fps=30",
        ] {
            assert!(args.contains(&arg.into()), "{arg} in {args:?}");
        }
        let table = "[arm.mujoco]\n";
        let more = format!("{table}seed = 7\noptions = [\"env.x=1\"]\n");
        let args = of(&EXAMPLE.replace(table, &more));
        assert!(args.ends_with(&["--override=seed=7".into(), "--override=env.x=1".into()]));
    }

    #[test]
    fn what_is_simulated_is_driven_like_the_real_thing() {
        let cfg = parse(EXAMPLE).simulated_in(Path::new("/there"));
        let servos = cfg.arm.servos().unwrap().unwrap();
        assert_eq!(servos.port, "/there/port");
        assert_eq!(cfg.cameras["front"].driver, CameraDriver::Socket);
        assert_eq!(cfg.cameras["front"].device(), Path::new("/there/camera"));
    }
}
