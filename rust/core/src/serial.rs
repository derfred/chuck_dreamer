//! The servo bus over a serial port that this process owns.
//!
//! Position conversions are lerobot's (`SerialMotorsBus._normalize`), since the
//! calibration they are applied to is lerobot's too.

use std::collections::BTreeMap;
use std::time::Duration;

use rustypot::bus::Bus;
use rustypot::servo::feetech::sts3215;
use rustypot::servo::{Encoding, ServoDefinition, WordOrder};
use thiserror::Error;

use crate::feetech::{BusError, FAST, N_SERVOS, SLOW, ServoBus};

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

    /// Goal counts, truncated like lerobot's rather than rounded, and within
    /// the range that was calibrated: the servos go no further anyway, and a
    /// negative count would reach them as something else.
    pub fn to_counts(&self, q: &[f64]) -> Vec<i64> {
        let convert = |(i, (s, &q)): (usize, (&ServoCalibration, &f64))| {
            let (min, max) = (f64::from(s.range_min), f64::from(s.range_max));
            if i < JAW {
                let count = q.to_degrees() * MAX_COUNT / 360.0 + (min + max) / 2.0;
                return count.clamp(min, max) as i64;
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

/// The baud rate to ask for at `port`. macOS refuses any for a pseudo-terminal,
/// which is what simulated servos are behind; 0 has `serialport` not ask.
fn settable(port: &str, baudrate: u32) -> u32 {
    let simulated = cfg!(target_os = "macos")
        && std::fs::canonicalize(port).is_ok_and(|p| p.to_string_lossy().starts_with("/dev/ttys"));
    if simulated { 0 } else { baudrate }
}

pub struct SerialBus {
    bus: Bus,
    definition: ServoDefinition,
    calibration: Calibration,
    ids: [u8; N_SERVOS],
    /// Something went wrong, so an answer may still be on its way.
    unsettled: bool,
}

impl SerialBus {
    /// Take over `port`. The servos must be configured (see `configure_follower`)
    /// and nobody else may have the port open.
    pub fn open(
        port: &str,
        baudrate: u32,
        timeout: Duration,
        calibration: Calibration,
    ) -> Result<Self, OpenError> {
        let definition = sts3215::DEFINITION;
        check_layout(&definition)?;
        let serial = serialport::new(port, settable(port, baudrate))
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
            unsettled: false,
        })
    }
}

/// Position-loop gains of the follower's servos.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gains {
    pub p: u8,
    pub i: u8,
    pub d: u8,
}

/// Retries of a setup transaction. Unlike in the control loop, nothing is
/// waiting, and giving up means the arm does not start.
const SETUP_RETRIES: u32 = 5;
/// How late an answer may come after its time is up, say from a USB adapter
/// that was kept waiting.
const LATE_ANSWER: Duration = Duration::from_millis(50);
const STS3215_MODEL: i64 = 777;
/// Bit of the phase register that lets positions leave a single turn.
const PHASE_MULTI_TURN: i64 = 0x10;

impl SerialBus {
    /// Refuse an arm that is not the one the calibration was recorded on.
    ///
    /// `homing` holds each servo's homing offset from the calibration file.
    /// With another offset or range in the servo, every angle would be wrong.
    pub fn check_calibration(&mut self, homing: &[i32; N_SERVOS]) -> Result<(), BusError> {
        let servos = self.calibration.servos;
        for (s, &homing) in servos.iter().zip(homing) {
            let model = self.read_setting(s.id, "model_number")?;
            if model != STS3215_MODEL {
                return Err(failed(format!("servo {} is a model {model}", s.id)));
            }
            for (name, want) in [
                ("homing_offset", homing),
                ("min_position_limit", s.range_min),
                ("max_position_limit", s.range_max),
            ] {
                let got = self.read_setting(s.id, name)?;
                if got != i64::from(want) {
                    return Err(failed(format!(
                        "servo {} has {name} {got}, its calibration file {want}: \
                         calibrate the arm with lerobot first",
                        s.id
                    )));
                }
            }
        }
        Ok(())
    }

    /// Bring the follower's servos to lerobot's settings and hold the pose
    /// they are in. Returns whether they had to be reconfigured.
    ///
    /// Settings can only be written with the torque off, which drops the arm,
    /// so servos that already have them are left alone: a restarted daemon
    /// takes over an arm that is holding without letting go of it.
    pub fn configure_follower(&mut self, gains: Gains) -> Result<bool, BusError> {
        self.goals_from_here()?;
        let mut changes = Vec::new();
        let mut limp = false;
        for (i, id) in self.ids.into_iter().enumerate() {
            limp |= self.read_setting(id, "torque_enable")? == 0;
            let mut settings = common_settings();
            settings.extend([
                ("p_coefficient", i64::from(gains.p)),
                ("i_coefficient", i64::from(gains.i)),
                ("d_coefficient", i64::from(gains.d)),
            ]);
            if i == JAW {
                // Half the torque and current: a jaw closed on an object
                // stalls, and would burn out at full power.
                settings.extend([
                    ("max_torque_limit", 500),
                    ("protection_current", 250),
                    ("overload_torque", 25),
                ]);
            }
            self.collect_changes(id, settings, &mut changes)?;
        }
        if changes.is_empty() && !limp {
            return Ok(false);
        }
        self.torque(false)?;
        self.write_settings(&changes)?;
        self.hold_here()?;
        Ok(true)
    }

    /// Let go of a leader arm, which a person moves, and have its servos answer
    /// as the follower's do.
    pub fn configure_leader(&mut self) -> Result<(), BusError> {
        self.torque(false)?;
        let mut changes = Vec::new();
        for id in self.ids {
            self.collect_changes(id, common_settings(), &mut changes)?;
        }
        self.write_settings(&changes)
    }

    /// Where the joints are, rad. Takes its time: not for the control loop.
    pub fn positions(&mut self) -> Result<Vec<f64>, BusError> {
        let counts: Vec<_> = (self.read_positions()?.into_iter())
            .map(|count| count as i32)
            .collect();
        Ok(self.calibration.to_radians(&counts))
    }

    /// Where the servos are, if they can hold there.
    fn goals_from_here(&mut self) -> Result<Vec<i64>, BusError> {
        // Moved by hand past its zero, a servo counts on, and under torque it
        // would go back to its range the long way: a whole turn.
        let here = self.read_positions()?;
        for (id, at) in self.ids.into_iter().zip(&here) {
            if !(0.0..=MAX_COUNT).contains(&(*at as f64)) {
                return Err(failed(format!(
                    "servo {id} is at {at}, more than a turn from its zero: \
                     move the joint into its range and switch the arm off and on"
                )));
            }
        }
        Ok(here)
    }

    /// Give limp servos torque, right where they are.
    fn hold_here(&mut self) -> Result<(), BusError> {
        // A servo drives to its goal register the moment it gets torque, and
        // that still holds wherever it was last sent.
        let here = self.goals_from_here()?;
        let ids = self.ids;
        for (&id, &goal) in ids.iter().zip(&here) {
            self.write_setting(id, "goal_position", goal)?;
        }
        self.torque(true)
    }

    fn collect_changes(
        &mut self,
        id: u8,
        settings: Vec<(&'static str, i64)>,
        changes: &mut Vec<(u8, &'static str, i64)>,
    ) -> Result<(), BusError> {
        for (name, want) in settings {
            if self.read_setting(id, name)? != want {
                changes.push((id, name, want));
            }
        }
        let phase = self.read_setting(id, "phase")?;
        if phase & PHASE_MULTI_TURN != 0 {
            changes.push((id, "phase", phase & !PHASE_MULTI_TURN));
        }
        Ok(())
    }

    fn write_settings(&mut self, changes: &[(u8, &'static str, i64)]) -> Result<(), BusError> {
        changes
            .iter()
            .try_for_each(|&(id, name, value)| self.write_setting(id, name, value))
    }

    /// Try until it works, for everything outside the control loop.
    ///
    /// An answer does not say what it is the answer to. Asking again at once
    /// after a late one would take that for the new one, and every answer after
    /// it for the next: a servo would seem to have settings it does not have.
    /// So wait until nothing more can come; the bus drops what has arrived
    /// before it sends.
    fn persist<T, E>(&mut self, mut op: impl FnMut(&mut Self) -> Result<T, E>) -> Result<T, E> {
        let mut retries = SETUP_RETRIES;
        loop {
            if std::mem::take(&mut self.unsettled) {
                std::thread::sleep(LATE_ANSWER);
            }
            let result = op(self);
            self.unsettled = result.is_err();
            if result.is_ok() || retries == 0 {
                return result;
            }
            retries -= 1;
        }
    }

    fn read_setting(&mut self, id: u8, name: &str) -> Result<i64, BusError> {
        self.persist(|s| s.bus.read_register(id, name))
            .map_err(|e| failed(format!("servo {id}, reading {name}: {e}")))
    }

    fn write_setting(&mut self, id: u8, name: &str, value: i64) -> Result<(), BusError> {
        self.persist(|s| s.bus.write_register(id, name, value))
            .map_err(|e| failed(format!("servo {id}, writing {name}: {e}")))
    }

    fn torque(&mut self, on: bool) -> Result<(), BusError> {
        // Every servo is tried, even after one has failed.
        let errors: Vec<_> = self
            .ids
            .into_iter()
            .filter_map(|id| {
                let refused = |s: &mut Self| s.bus.set_torque(&[id], on, 0).pop_first();
                let result = self.persist(|s| refused(s).map_or(Ok(()), |(_, e)| Err(e)));
                result.err().map(|e| format!("servo {id}: {e}"))
            })
            .collect();
        if errors.is_empty() {
            return Ok(());
        }
        let state = if on { "off" } else { "on" };
        Err(failed(format!(
            "torque still {state}: {}",
            errors.join(", ")
        )))
    }

    fn read_positions(&mut self) -> Result<Vec<i64>, BusError> {
        let (addr, len) = (FAST[0].addr, FAST[0].size);
        let bytes = self.persist(|s| s.read_raw(addr, len))?;
        Ok(bytes
            .iter()
            .map(|b| FAST[0].decode(addr, b).into())
            .collect())
    }

    fn read_raw(&mut self, addr: u8, len: u8) -> Result<Vec<Vec<u8>>, BusError> {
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
}

/// What lerobot's `configure_motors` writes to every servo, and the mode.
fn common_settings() -> Vec<(&'static str, i64)> {
    vec![
        ("return_delay_time", 0),
        ("maximum_acceleration", 254),
        ("acceleration", 254),
        ("operating_mode", 0),
    ]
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
    BusError(e.to_string())
}

impl ServoBus for SerialBus {
    fn read_block(&mut self, addr: u8, len: u8) -> Result<Vec<Vec<u8>>, BusError> {
        let answer = self.read_raw(addr, len);
        self.unsettled |= answer.is_err();
        answer
    }

    fn to_radians(&self, counts: &[i32]) -> Vec<f64> {
        self.calibration.to_radians(counts)
    }

    fn write_positions(&mut self, q: &[f64]) -> Result<(), BusError> {
        let goals = self.calibration.to_counts(q);
        self.bus
            .sync_write_register(&self.ids, "goal_position", &goals)
            .map_err(failed)
    }

    fn disable_torque(&mut self) -> Result<(), BusError> {
        self.torque(false)
    }

    fn hold(&mut self) -> Result<(), BusError> {
        self.hold_here()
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
            let q = c.to_radians(&[2000, 1000, 3000, 2500, 1200, 1500]);
            assert_eq!(q[0], 0.0);
            assert!((q[5] - if inverted { 1.3 } else { 0.3 }).abs() < 1e-12);
            // Truncation may lose one count, never more.
            for (back, want) in c
                .to_counts(&q)
                .iter()
                .zip([2000, 1000, 3000, 2500, 1200, 1500])
            {
                assert!((want - back) == 0 || (want - back) == 1, "{back} vs {want}");
            }
        }
    }

    #[test]
    fn goals_stay_in_the_calibrated_range() {
        let c = calibration(false);
        assert_eq!(c.to_counts(&[-9.0; 6]), [1000; 6]);
        assert_eq!(c.to_counts(&[9.0; 6]), [3000; 6]);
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
