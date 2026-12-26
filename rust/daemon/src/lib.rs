//! `chuckd`: owns the arm, its cameras, the leader arm and its control loop, and serves them to policies
//! and operators over a socket.
//!
//! The messages are in [`protocol`]; [`session`] decides who may move the arm
//! and what ends that.

pub mod arm;
pub mod camera;
pub mod config;
pub mod http;
pub mod leader;
pub mod log;
pub mod protocol;
pub mod recording;
pub mod server;
pub mod session;
pub mod simulator;

/// That of the fessel release this is part of, as `deploy/dpkg/build-dpkg.sh`
/// sets it.
pub const VERSION: &str = match option_env!("CHUCKD_VERSION") {
    Some(version) => version,
    None => "dev",
};
