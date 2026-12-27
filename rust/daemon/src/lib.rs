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
