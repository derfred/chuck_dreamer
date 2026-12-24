//! `chuckd`: owns the arm. It runs the control loop, reads the cameras and the
//! leader arm, and serves both over a Unix socket. Policies are clients; the
//! arm keeps its safety limits, and its pose, when one of them dies.
//!
//! The protocol is in `wire.rs` (framing) and `server.rs` (operations). The
//! Python side is `chuck_dreamer/runtime/daemon/`.

pub mod backends;
pub mod camera;
pub mod config;
pub mod hub;
pub mod sensors;
pub mod server;
pub mod status;
pub mod wire;

pub type Error = Box<dyn std::error::Error + Send + Sync>;
