//! The servo bus over a serial port this process owns, without Python.
//!
//! Position conversions are lerobot's (`SerialMotorsBus._normalize`), since the
//! calibration they are applied to is lerobot's too.

use std::collections::BTreeMap;
use std::time::Duration;

use rustypot::bus::Bus;
use rustypot::servo::feetech::sts3215;
use rustypot::servo::{Encoding, ServoDefinition, WordOrder};
use thiserror::Error;

use crate::feetech::{BusError, FAST, N_SERVOS, SLOW, ServoBus, block_at};

/// Encoder steps per turn, less one: lerobot normalises by the largest count.
const MAX_COUNT: f64 = 4095.0;
const JAW: usize = N_SERVOS - 1;

#[derive(Debug, Clone, Error, PartialEq)]
#[error("invalid calibration: {0}")]
pub struct CalibrationError(String);

/// One servo's entry in lerobot's calibration file.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ServoCalibration {
    pub id: u8,
    pub range_min: i32,
    pub range_max: i32,
    /// Only the jaw honours it, as in lerobot's degrees mode.
    pub inverted: bool,
}

/// Counts <-> radians for the whole arm, in follower order. Joints 0 to 4 are
/// angles about the middle of their range; the jaw maps its range linearly
/// onto `jaw` (radians).
#[derive(Debug, Clone, PartialEq)]
pub struct Calibration {
    servos: [ServoCalibration; N_SERVOS],
    jaw: (f64, f64),
}

impl Calibration {
    pub fn new(
        servos: [ServoCalibration; N_SERVOS],
        jaw: (f64, f64),
    ) -> Result<Self, CalibrationError> {
        for (i, s) in servos.iter().enumerate() {
            if s.range_min >= s.range_max {
                return Err(CalibrationError(format!(
                    "servo {} has an empty range",
                    s.id
                )));
            }
            if servos[..i].iter().any(|o| o.id == s.id) {
                return Err(CalibrationError(format!("servo id {} is used twice", s.id)));
            }
        }
        if !(jaw.0.is_finite() && jaw.1.is_finite() && jaw.0 < jaw.1) {
            return Err(CalibrationError("the jaw has no range".into()));
        }
        Ok(Self { servos, jaw })
    }

    fn ids(&self) -> [u8; N_SERVOS] {
        self.servos.map(|s| s.id)
    }

    pub fn to_radians(&self, counts: &[i32]) -> Vec<f64> {
        let convert = |(i, (s, &count)): (usize, (&ServoCalibration, &i32))| {
            let (min, max) = (f64::from(s.range_min), f64::from(s.range_max));
            let count = f64::from(count);
            if i < JAW {
                return ((count - (min + max) / 2.0) * 360.0 / MAX_COUNT).to_radians();
            }
            let open = (count.clamp(min, max) - min) / (max - min);
            let open = if s.inverted { 1.0 - open } else { open };
            self.jaw.0 + open * (self.jaw.1 - self.jaw.0)
        };
        self.servos
            .iter()
            .zip(counts)
            .enumerate()
            .map(convert)
            .collect()
    }

    /// Goal counts, truncated like lerobot's rather than rounded.
    pub fn to_counts(&self, q: &[f64]) -> Vec<i64> {
        let convert = |(i, (s, &q)): (usize, (&ServoCalibration, &f64))| {
            let (min, max) = (f64::from(s.range_min), f64::from(s.range_max));
            if i < JAW {
                return (q.to_degrees() * MAX_COUNT / 360.0 + (min + max) / 2.0) as i64;
            }
            let open = ((q - self.jaw.0) / (self.jaw.1 - self.jaw.0)).clamp(0.0, 1.0);
            let open = if s.inverted { 1.0 - open } else { open };
            (open * (max - min) + min) as i64
        };
        self.servos.iter().zip(q).enumerate().map(convert).collect()
    }
}

#[derive(Debug, Error)]
pub enum OpenError {
    #[error("cannot open {port}: {source}")]
    Port {
        port: String,
        source: serialport::Error,
    },
    #[error("rustypot's STS3215 has {0} elsewhere than this driver reads it")]
    Layout(&'static str),
}

pub struct SerialBus {
    bus: Bus,
    definition: ServoDefinition,
    calibration: Calibration,
    ids: [u8; N_SERVOS],
}

impl SerialBus {
    /// Take over `port`. The servos must already be configured (gains, torque)
    /// and nobody else may have the port open.
    pub fn open(
        port: &str,
        baudrate: u32,
        timeout: Duration,
        calibration: Calibration,
    ) -> Result<Self, OpenError> {
        let definition = sts3215::DEFINITION;
        check_layout(&definition)?;
        let serial = serialport::new(port, baudrate)
            .timeout(timeout)
            .open()
            .map_err(|source| OpenError::Port {
                port: port.to_owned(),
                source,
            })?;
        let ids = calibration.ids();
        let motors: BTreeMap<_, _> = ids.iter().map(|&id| (id, definition)).collect();
        Ok(Self {
            bus: Bus::new(serial, motors),
            definition,
            calibration,
            ids,
        })
    }
}

/// A dependency update must not make us decode the wrong bytes.
fn check_layout(definition: &ServoDefinition) -> Result<(), OpenError> {
    for r in FAST.iter().chain(SLOW) {
        let sign = r
            .sign_bit
            .map_or(Encoding::Unsigned, |sign_bit| Encoding::SignMagnitude {
                sign_bit,
            });
        let same = definition.info.word_order == WordOrder::Little
            && definition
                .register(r.name)
                .is_some_and(|d| (d.addr, d.size, d.encoding) == (r.addr, r.size, sign));
        if !same {
            return Err(OpenError::Layout(r.name));
        }
    }
    Ok(())
}

fn failed(e: impl std::fmt::Display) -> BusError {
    BusError::Failed(e.to_string())
}

impl ServoBus for SerialBus {
    fn read_block(&mut self, addr: u8, len: u8) -> Result<Vec<Vec<u8>>, BusError> {
        debug_assert!(block_at(addr).is_some());
        let answers = self
            .bus
            .sync_read_raw_with_error(&self.ids, addr, len)
            .map_err(failed)?;
        // An alarm bit (overload, heat) comes with valid data; the health
        // flags judge the values themselves.
        for (id, (_, status)) in self.ids.iter().zip(&answers) {
            if self.definition.refuses(*status) {
                return Err(failed(format!("servo {id} refused the read")));
            }
        }
        Ok(answers.into_iter().map(|(bytes, _)| bytes).collect())
    }

    fn to_radians(&mut self, counts: &[i32]) -> Result<Vec<f64>, BusError> {
        Ok(self.calibration.to_radians(counts))
    }

    fn read_positions(&mut self) -> Result<Vec<f64>, BusError> {
        // Unreachable: `open` has checked the layout the block reads need.
        Err(BusError::Unsupported("only block reads are served".into()))
    }

    fn write_positions(&mut self, q: &[f64]) -> Result<(), BusError> {
        let goals = self.calibration.to_counts(q);
        self.bus
            .sync_write_register(&self.ids, "goal_position", &goals)
            .map_err(failed)
    }

    fn disable_torque(&mut self) -> Result<(), BusError> {
        let refused = self.bus.set_torque(&self.ids, false, 5);
        if refused.is_empty() {
            return Ok(());
        }
        let errors: Vec<_> = refused
            .iter()
            .map(|(id, e)| format!("servo {id}: {e}"))
            .collect();
        Err(failed(format!("torque still on: {}", errors.join(", "))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn calibration(inverted: bool) -> Calibration {
        let servos = std::array::from_fn(|i| ServoCalibration {
            id: i as u8 + 1,
            range_min: 1000,
            range_max: 3000,
            inverted,
        });
        Calibration::new(servos, (-0.2, 1.8)).unwrap()
    }

    #[test]
    fn the_installed_servo_definition_matches_the_blocks() {
        check_layout(&sts3215::DEFINITION).unwrap();
    }

    #[test]
    fn counts_and_radians_round_trip() {
        for inverted in [false, true] {
            let c = calibration(inverted);
            let q = c.to_radians(&[2000, 1000, 3000, 2500, 0, 1500]);
            assert_eq!(q[0], 0.0);
            assert!((q[5] - if inverted { 1.3 } else { 0.3 }).abs() < 1e-12);
            // Truncation may lose one count, never more.
            for (back, want) in c
                .to_counts(&q)
                .iter()
                .zip([2000, 1000, 3000, 2500, 0, 1500])
            {
                assert!((want - back) == 0 || (want - back) == 1, "{back} vs {want}");
            }
        }
    }

    #[test]
    fn the_jaw_stays_in_its_calibrated_range() {
        let c = calibration(false);
        assert_eq!(c.to_counts(&[0.0, 0.0, 0.0, 0.0, 0.0, 9.0])[5], 3000);
        assert_eq!(c.to_radians(&[2000, 2000, 2000, 2000, 2000, 0])[5], -0.2);
    }

    #[test]
    fn a_broken_calibration_is_refused() {
        let good = calibration(false).servos;
        let mut twice = good;
        twice[1].id = 1;
        let mut empty = good;
        empty[2].range_max = 1000;
        assert!(Calibration::new(twice, (0.0, 1.0)).is_err());
        assert!(Calibration::new(empty, (0.0, 1.0)).is_err());
        assert!(Calibration::new(good, (1.0, 1.0)).is_err());
    }
}
