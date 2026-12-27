//! Webcams on macOS, through AVFoundation. On other systems there is the same
//! interface, and every function fails.

#[cfg(target_os = "macos")]
mod mac;
#[cfg(target_os = "macos")]
pub use mac::{authorize, capture, list};

#[cfg(not(target_os = "macos"))]
pub use elsewhere::{authorize, capture, list};

/// The camera to open, and the mode it is to have.
#[derive(Debug, Clone, Copy)]
pub struct Wanted<'a> {
    /// Its unique ID, or its name.
    pub device: &'a str,
    pub width: usize,
    pub height: usize,
    /// The nearest that it has is used.
    pub fps: f64,
}

/// An image, BGRA, rows from the top.
pub struct Frame<'a> {
    pub width: usize,
    pub height: usize,
    /// Bytes per row, padding included.
    pub stride: usize,
    pub data: &'a [u8],
    /// Since it was taken.
    pub age_s: f64,
}

/// A camera that is connected.
#[derive(Debug, Clone, PartialEq)]
pub struct Found {
    pub id: String,
    pub name: String,
    pub modes: Vec<Mode>,
}

/// A size, and a range of rates that the camera has with it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mode {
    pub width: usize,
    pub height: usize,
    pub min_fps: f64,
    pub max_fps: f64,
}

impl Mode {
    /// The nearest to `fps` that it can do.
    fn rate(&self, fps: f64) -> f64 {
        // Not `clamp`, which panics if a camera has them the wrong way round.
        fps.max(self.min_fps).min(self.max_fps)
    }
}

/// Which of the modes has just the size and is nearest to the rate.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn choose(modes: &[Mode], wanted: &Wanted) -> Option<usize> {
    let off = |m: &Mode| (m.rate(wanted.fps) - wanted.fps).abs();
    (modes.iter().enumerate())
        .filter(|(_, m)| (m.width, m.height) == (wanted.width, wanted.height))
        .min_by(|(_, a), (_, b)| off(a).total_cmp(&off(b)))
        .map(|(i, _)| i)
}

/// Such as `640x480, 1280x720`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn sizes(modes: &[Mode]) -> String {
    let mut sizes: Vec<_> = modes.iter().map(|m| (m.width, m.height)).collect();
    sizes.sort_unstable();
    sizes.dedup();
    let sizes: Vec<_> = sizes.iter().map(|(w, h)| format!("{w}x{h}")).collect();
    sizes.join(", ")
}

#[cfg(not(target_os = "macos"))]
mod elsewhere {
    use std::io;
    use std::ops::ControlFlow;

    use super::{Found, Frame, Wanted};

    fn not_here<T>() -> io::Result<T> {
        Err(io::Error::other("the driver avfoundation is for macOS"))
    }

    pub fn authorize() -> io::Result<()> {
        not_here()
    }

    pub fn list() -> io::Result<Vec<Found>> {
        not_here()
    }

    pub fn capture(
        _: &Wanted,
        _: bool,
        _: &mut dyn FnMut(Frame) -> ControlFlow<()>,
    ) -> io::Result<()> {
        not_here()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mode(width: usize, height: usize, min_fps: f64, max_fps: f64) -> Mode {
        Mode {
            width,
            height,
            min_fps,
            max_fps,
        }
    }

    #[test]
    fn the_mode_has_the_size_and_the_nearest_rate() {
        let modes = [
            mode(1280, 720, 30.0, 30.0),
            mode(640, 480, 5.0, 5.0),
            mode(640, 480, 15.0, 30.00003),
            mode(640, 480, 60.0, 60.0),
        ];
        let choose = |width, height, fps| {
            let device = "x";
            choose(
                &modes,
                &Wanted {
                    device,
                    width,
                    height,
                    fps,
                },
            )
        };
        assert_eq!(choose(640, 480, 30.0), Some(2));
        assert_eq!(choose(640, 480, 7.0), Some(1));
        assert_eq!(choose(640, 480, 100.0), Some(3));
        assert_eq!(choose(1280, 720, 5.0), Some(0));
        assert_eq!(choose(480, 640, 30.0), None);
        assert_eq!(modes[2].rate(20.0), 20.0);
        assert_eq!(modes[2].rate(60.0), 30.00003);
        assert_eq!(sizes(&modes), "640x480, 1280x720");
    }
}
