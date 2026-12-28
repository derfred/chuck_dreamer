//! Cameras: the latest frame of each, as an RGB image.
//!
//! Every camera has a thread that reads and decodes all its frames, so that
//! nobody who asks for an image waits for one, and a slow camera delays neither
//! the arm nor another camera. A camera that is lost is opened again until it
//! is back. In the meantime its last frame soon counts for nothing.

use std::collections::BTreeMap;
use std::ops::ControlFlow;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError, Weak};
use std::thread;
use std::time::Duration;

use chuck_rt_core::clock;
use jpeg_encoder::{ColorType, Encoder, SamplingFactor};
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

use crate::config::{self, CameraDriver, Error};
use crate::protocol::{Array, Dtype, Images, Jpeg, Modality, Sample, Sent, SourceStatus};

/// What `decode` reads, best first. MJPG lets a USB camera deliver large images
/// at its full rate.
pub const DECODABLE: [[u8; 4]; 4] = [*b"MJPG", *b"YUYV", *b"RGB3", *b"BGR3"];

/// By the names of their modalities.
pub type Cameras = BTreeMap<String, Arc<Camera>>;

/// How long a camera may take to deliver its first frame.
const FIRST_FRAME: Duration = Duration::from_secs(5);
/// Without a frame for this long a camera that has delivered is opened again.
const FRAME_TIMEOUT: Duration = Duration::from_secs(1);
/// Of images that are only compressed to be sent.
const JPEG_QUALITY: u8 = 92;
const REOPEN_AFTER: Duration = Duration::from_millis(500);
/// Damaged frames in a row that are worth a line in the log. One now and then
/// is normal on USB.
const BAD_FRAMES: u32 = 10;

pub struct Camera {
    modality: String,
    cfg: config::Camera,
    latest: Mutex<Latest>,
    /// Told of every new frame.
    fresh: Condvar,
}

#[derive(Default)]
struct Latest {
    frame: Option<Arc<Frame>>,
    /// What went wrong since that frame.
    trouble: Option<String>,
    bad: u32,
}

pub struct Frame {
    /// When it was taken, on `clock::monotonic`.
    pub at: f64,
    pub image: Arc<Array>,
    /// As the camera sent it, if it was a JPEG: far smaller, to be kept.
    pub jpeg: Option<Vec<u8>>,
    /// For those who want it as one, made when the first of them asks.
    sent: OnceLock<Option<Arc<Jpeg>>>,
}

impl Frame {
    fn age(&self, now: f64) -> f64 {
        (now - self.at).max(0.0)
    }

    pub fn sample(&self, now: f64, images: Images) -> Sample {
        let jpeg = match images {
            Images::Raw => None,
            Images::Jpeg => self.compressed(),
        };
        Sample {
            age_s: self.age(now),
            value: jpeg.map_or_else(|| Sent::Array(Arc::clone(&self.image)), Sent::Jpeg),
        }
    }

    pub fn compressed(&self) -> Option<Arc<Jpeg>> {
        let make = || {
            let jpeg = self.jpeg.clone().or_else(|| encode_jpeg(&self.image))?;
            Some(Arc::new(Jpeg { jpeg }))
        };
        self.sent.get_or_init(make).clone()
    }
}

/// A frame as the camera delivers it.
struct Raw<'a> {
    fourcc: [u8; 4],
    width: usize,
    height: usize,
    /// Bytes per line; 0 if there is no padding.
    stride: usize,
    data: &'a [u8],
    /// Since it was taken.
    age_s: f64,
}

/// Open all cameras, and wait until each has delivered a frame.
pub fn open(cameras: &BTreeMap<String, config::Camera>) -> Result<Cameras, Error> {
    if (cameras.values()).any(|c| c.driver == CameraDriver::Avfoundation) {
        // Now, since the user may take longer to answer than a first frame may.
        chuck_webcam::authorize()?;
    }
    let opened = (cameras.iter())
        .map(|(name, cfg)| Camera::start(name, cfg.clone()))
        .collect::<Result<Vec<_>, _>>()?;
    (opened.into_iter())
        .map(|(camera, first)| {
            let why = match first.recv_timeout(FIRST_FRAME) {
                Ok(Ok(())) => return Ok((camera.modality.clone(), camera)),
                Ok(Err(e)) => e,
                Err(_) => {
                    let trouble = camera.latest().trouble.take();
                    trouble.unwrap_or_else(|| "it delivers no frames".into())
                }
            };
            Err(format!("{}: {why}", camera.modality).into())
        })
        .collect()
}

impl Camera {
    /// Also what will tell of the first frame, or why there will be none.
    fn start(name: &str, cfg: config::Camera) -> Result<(Arc<Self>, Receiver<Opened>), Error> {
        let camera = Arc::new(Self {
            modality: format!("camera/{name}"),
            cfg,
            latest: Mutex::default(),
            fresh: Condvar::new(),
        });
        let (tell, first) = sync_channel(1);
        let weak = Arc::downgrade(&camera);
        thread::Builder::new()
            .name(name.chars().take(15).collect())
            .spawn(move || run(&weak, tell))?;
        Ok((camera, first))
    }

    fn latest(&self) -> MutexGuard<'_, Latest> {
        self.latest.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn modality(&self) -> Modality {
        Modality {
            dtype: Dtype::U8,
            shape: vec![self.cfg.height, self.cfg.width, 3],
            unit: "rgb",
            frame: None,
            rate_hz: self.cfg.fps,
            description: (self.cfg.description.clone())
                .unwrap_or_else(|| "image, rows from the top".into()),
            trouble: self.trouble(clock::monotonic()),
        }
    }

    /// The latest frame, unless it is too old to pass for the present.
    pub fn frame(&self, now: f64) -> Option<Arc<Frame>> {
        let latest = self.latest();
        let frame = latest.frame.as_ref()?;
        (frame.age(now) <= self.cfg.stale_after_s).then(|| Arc::clone(frame))
    }

    /// The first frame after `seen`, or the latest if nothing was seen,
    /// waiting for it. `None` once there is no frame recent enough to pass for
    /// the present: `seen` has grown too old, or nothing came in that time.
    pub fn next_frame(&self, seen: Option<&Arc<Frame>>) -> Option<Arc<Frame>> {
        let stale = self.cfg.stale_after_s;
        let deadline = seen.map_or_else(clock::monotonic, |f| f.at) + stale;
        let mut latest = self.latest();
        loop {
            let now = clock::monotonic();
            if let Some(frame) = &latest.frame
                && seen.is_none_or(|seen| !Arc::ptr_eq(frame, seen))
                && frame.age(now) <= stale
            {
                return Some(Arc::clone(frame));
            }
            let left = deadline - now;
            if left <= 0.0 {
                return None;
            }
            let wait = self
                .fresh
                .wait_timeout(latest, Duration::from_secs_f64(left));
            latest = wait.unwrap_or_else(PoisonError::into_inner).0;
        }
    }

    /// Why there is no frame, if there is none.
    pub fn trouble(&self, now: f64) -> Option<String> {
        if self.frame(now).is_some() {
            return None;
        }
        let trouble = self.latest().trouble.clone();
        Some(trouble.unwrap_or_else(|| "its last image is too old".into()))
    }

    pub fn status(&self) -> SourceStatus {
        let latest = self.latest();
        let now = clock::monotonic();
        SourceStatus {
            age_s: latest.frame.as_ref().map(|f| f.age(now)),
            trouble: latest.trouble.clone(),
        }
    }

    /// Take a frame; `false` if it is of no use.
    fn put(&self, raw: &Raw) -> bool {
        // Before the time it takes to decode it.
        let at = clock::monotonic() - raw.age_s;
        let (width, height) = (self.cfg.width, self.cfg.height);
        let decoded = decode(raw).and_then(|image| {
            let shape = [height, width, 3];
            if image.shape == shape {
                return Ok(image);
            }
            let (h, w) = (image.shape[0], image.shape[1]);
            Err(format!("its images are {w}x{h}, not {width}x{height}"))
        });
        let mut latest = self.latest();
        match decoded {
            Ok(image) => {
                if latest.trouble.take().is_some() && latest.bad == 0 {
                    eprintln!("chuckd: {}: delivers again", self.modality);
                }
                latest.bad = 0;
                let image = Arc::new(image);
                let jpeg = (raw.fourcc == *b"MJPG").then(|| with_tables(raw.data));
                latest.frame = Some(Arc::new(Frame {
                    at,
                    image,
                    jpeg,
                    sent: OnceLock::new(),
                }));
                self.fresh.notify_all();
                true
            }
            Err(e) => {
                latest.bad += 1;
                if latest.bad == BAD_FRAMES {
                    eprintln!("chuckd: {}: {e}", self.modality);
                }
                latest.trouble = Some(e);
                false
            }
        }
    }

    fn lost(&self, why: String) {
        let mut latest = self.latest();
        latest.bad = 0;
        if latest.trouble.as_ref() != Some(&why) {
            eprintln!("chuckd: {}: {why}; opening it again", self.modality);
            latest.trouble = Some(why);
        }
    }
}

type Opened = Result<(), String>;

/// Read a camera for as long as somebody has it.
fn run(camera: &Weak<Camera>, first: SyncSender<Opened>) {
    let mut first = Some(first);
    loop {
        let Some(cfg) = camera.upgrade().map(|c| c.cfg.clone()) else {
            return;
        };
        let first_time = first.is_some();
        let mut put = |raw: Raw| {
            let Some(camera) = camera.upgrade() else {
                return ControlFlow::Break(());
            };
            if camera.put(&raw)
                && let Some(first) = first.take()
            {
                let _ = first.send(Ok(()));
            }
            ControlFlow::Continue(())
        };
        let ended = match cfg.driver {
            CameraDriver::V4l2 => v4l2::capture(&cfg, first_time, &mut put),
            CameraDriver::Avfoundation => avfoundation(&cfg, first_time, &mut put),
            // By now a simulated one is a socket (`Config::simulated_in`).
            CameraDriver::Socket | CameraDriver::Mujoco => {
                socket::capture(&cfg, first_time, &mut put)
            }
        };
        let Err(e) = ended else { return };
        let Some(camera) = camera.upgrade() else {
            return;
        };
        let why = format!("{}: {e}", cfg.device().display());
        if let Some(first) = &first {
            // The daemon does not start without it.
            let _ = first.send(Err(why));
            return;
        }
        camera.lost(why);
        drop(camera);
        thread::sleep(REOPEN_AFTER);
    }
}

/// How long to wait for a frame of a camera that was just opened.
fn patience(first_time: bool) -> Duration {
    if first_time {
        FIRST_FRAME
    } else {
        FRAME_TIMEOUT
    }
}

fn decode(raw: &Raw) -> Result<Array, String> {
    let (width, height) = (raw.width, raw.height);
    let line = match &raw.fourcc {
        b"MJPG" => return decode_jpeg(raw.data),
        b"YUYV" if width.is_multiple_of(2) => width.checked_mul(2),
        b"RGB3" | b"BGR3" => width.checked_mul(3),
        b"BGRA" => width.checked_mul(4),
        other => {
            let code = other.escape_ascii();
            return Err(format!("cannot decode {code}, {width} pixels wide"));
        }
    };
    let short = || format!("only {} bytes of a frame", raw.data.len());
    let line = line.filter(|&n| n > 0).ok_or_else(short)?;
    let stride = raw.stride.max(line);
    // The last line may come without its padding.
    let whole = (height.checked_sub(1))
        .and_then(|n| n.checked_mul(stride))
        .and_then(|n| n.checked_add(line));
    if whole.is_none_or(|n| raw.data.len() < n) {
        return Err(short());
    }
    let lines = raw.data.chunks(stride).take(height).map(|l| &l[..line]);
    let mut rgb = Vec::with_capacity(width * height * 3);
    match &raw.fourcc {
        b"RGB3" => lines.for_each(|l| rgb.extend_from_slice(l)),
        b"BGR3" => lines.for_each(|l| {
            rgb.extend(l.as_chunks::<3>().0.iter().flat_map(|p| [p[2], p[1], p[0]]));
        }),
        b"BGRA" => lines.for_each(|l| {
            rgb.extend(l.as_chunks::<4>().0.iter().flat_map(|p| [p[2], p[1], p[0]]));
        }),
        _ => lines.for_each(|l| {
            for p in l.as_chunks::<4>().0 {
                rgb.extend(yuv_to_rgb(p[0], p[1], p[3]));
                rgb.extend(yuv_to_rgb(p[2], p[1], p[3]));
            }
        }),
    }
    Ok(image(width, height, rgb))
}

fn image(width: usize, height: usize, rgb: Vec<u8>) -> Array {
    Array {
        dtype: Dtype::U8,
        shape: vec![height, width, 3],
        data: rgb,
    }
}

/// BT.601 with limited range, which is what OpenCV assumes of YUYV.
fn yuv_to_rgb(y: u8, u: u8, v: u8) -> [u8; 3] {
    let (y, u, v) = (i32::from(y) - 16, i32::from(u) - 128, i32::from(v) - 128);
    let y = 298 * y.max(0) + 128;
    [
        (y + 409 * v) >> 8,
        (y - 100 * u - 208 * v) >> 8,
        (y + 516 * u) >> 8,
    ]
    .map(|c| u8::try_from(c.clamp(0, 255)).unwrap_or(u8::MAX))
}

/// The tables that a JPEG without any relies on (JPEG standard, annex K.3).
const HUFFMAN_TABLES: &[u8] = include_bytes!("standard.dht");

/// Many cameras leave them out, but not every reader knows them.
fn with_tables(jpeg: &[u8]) -> Vec<u8> {
    let mut at = 2;
    // Along the segments of the header, up to the image itself.
    while let Some(&[0xff, marker, hi, lo]) = jpeg.get(at..at + 4) {
        match marker {
            0xc4 => return jpeg.to_vec(),
            0xda => return [&jpeg[..at], HUFFMAN_TABLES, &jpeg[at..]].concat(),
            _ => at += 2 + usize::from(u16::from_be_bytes([hi, lo])),
        }
    }
    jpeg.to_vec()
}

/// `None` if it is too large for a JPEG.
fn encode_jpeg(image: &Array) -> Option<Vec<u8>> {
    let (height, width) = (image.shape[0], image.shape[1]);
    let size = (width.try_into().ok()?, height.try_into().ok()?);
    let mut out = Vec::new();
    let mut encoder = Encoder::new(&mut out, JPEG_QUALITY);
    encoder.set_sampling_factor(SamplingFactor::F_1_1);
    encoder
        .encode(&image.data, size.0, size.1, ColorType::Rgb)
        .ok()?;
    Some(out)
}

fn decode_jpeg(data: &[u8]) -> Result<Array, String> {
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(data), options);
    let rgb = decoder.decode().map_err(|e| format!("a bad JPEG: {e:?}"))?;
    let (width, height) = decoder.dimensions().ok_or("a JPEG without a size")?;
    if rgb.len() != width * height * 3 {
        return Err("a JPEG that is not RGB".into());
    }
    Ok(image(width, height, rgb))
}

/// Webcams on macOS.
fn avfoundation(
    cfg: &config::Camera,
    announce: bool,
    put: &mut dyn FnMut(Raw) -> ControlFlow<()>,
) -> std::io::Result<()> {
    let device = cfg.device().to_string_lossy();
    let wanted = chuck_webcam::Wanted {
        device: &device,
        width: cfg.width,
        height: cfg.height,
        fps: cfg.fps,
    };
    chuck_webcam::capture(&wanted, announce, &mut |frame| {
        put(Raw {
            fourcc: *b"BGRA",
            width: frame.width,
            height: frame.height,
            stride: frame.stride,
            data: frame.data,
            age_s: frame.age_s,
        })
    })
}

/// Frames from another program, such as a simulation: the daemon connects to
/// its Unix socket and reads messages framed as in `protocol`, with the fields
/// of `Message`. See `chuck_dreamer.sim_camera`.
mod socket {
    use std::io::{self, BufReader, ErrorKind};
    use std::ops::ControlFlow;
    use std::os::unix::net::UnixStream;

    use serde::Deserialize;

    use super::{FRAME_TIMEOUT, Raw, patience, system_monotonic};
    use crate::config::Camera;
    use crate::protocol::read_frame;

    const MAX_MESSAGE: u32 = 64 << 20;

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Message {
        fourcc: String,
        width: usize,
        height: usize,
        /// When it was taken, on the system's monotonic clock; now if missing.
        #[serde(default)]
        t: Option<f64>,
        #[serde(with = "serde_bytes")]
        data: Vec<u8>,
    }

    pub fn capture(
        cfg: &Camera,
        first_time: bool,
        put: &mut dyn FnMut(Raw) -> ControlFlow<()>,
    ) -> io::Result<()> {
        let stream = UnixStream::connect(cfg.device())?;
        stream.set_read_timeout(Some(patience(first_time)))?;
        let mut input = BufReader::new(stream);
        loop {
            let message = match read_frame(&mut input, MAX_MESSAGE) {
                Ok(Some(message)) => message,
                Ok(None) => return Err(io::Error::other("it hung up")),
                Err(e) if e.kind() == ErrorKind::WouldBlock => {
                    return Err(io::Error::other("it delivers no frames"));
                }
                Err(e) => return Err(e),
            };
            let m: Message = rmp_serde::from_slice(&message).map_err(io::Error::other)?;
            let age_s = m.t.map_or(0.0, |t| system_monotonic() - t);
            let raw = Raw {
                fourcc: (m.fourcc.as_bytes().try_into()).unwrap_or(*b"????"),
                width: m.width,
                height: m.height,
                stride: 0,
                data: &m.data,
                age_s: if age_s.is_finite() {
                    age_s.max(0.0)
                } else {
                    0.0
                },
            };
            if put(raw).is_break() {
                return Ok(());
            }
            input.get_ref().set_read_timeout(Some(FRAME_TIMEOUT))?;
        }
    }
}

/// The clock that drivers and other programs share, which counts from a time
/// of its own.
fn system_monotonic() -> f64 {
    let t = rustix::time::clock_gettime(rustix::time::ClockId::Monotonic);
    t.tv_sec as f64 + t.tv_nsec as f64 * 1e-9
}

#[cfg(not(target_os = "linux"))]
mod v4l2 {
    use std::io;

    use super::{ControlFlow, Raw, config};

    pub fn capture(
        _: &config::Camera,
        _: bool,
        _: &mut dyn FnMut(Raw) -> ControlFlow<()>,
    ) -> io::Result<()> {
        Err(io::Error::other("the driver v4l2 is for Linux"))
    }
}

/// USB cameras.
#[cfg(target_os = "linux")]
mod v4l2 {
    use std::io;
    use std::ops::ControlFlow;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use v4l::buffer::{Flags, Metadata, Type};
    use v4l::fraction::Fraction;
    use v4l::io::traits::CaptureStream;
    use v4l::prelude::{Device, MmapStream};
    use v4l::video::Capture;
    use v4l::video::capture::Parameters;
    use v4l::{Format, FourCC};

    use super::{DECODABLE, FRAME_TIMEOUT, Raw, patience, system_monotonic};
    use crate::config::Camera;

    /// Few, since they are old frames once decoding falls behind.
    const BUFFERS: u32 = 3;

    pub fn capture(
        cfg: &Camera,
        first_time: bool,
        put: &mut dyn FnMut(Raw) -> ControlFlow<()>,
    ) -> io::Result<()> {
        // The library panics when it closes a stream that broke.
        catch_unwind(AssertUnwindSafe(|| {
            let (dev, format) = open(cfg, first_time)?;
            stream(&dev, &format, first_time, put)
        }))
        .unwrap_or_else(|_| Err(io::Error::other("the stream broke")))
    }

    fn open(cfg: &Camera, announce: bool) -> io::Result<(Device, Format)> {
        let dev = Device::with_path(cfg.device())?;
        let mut offered = Vec::new();
        for f in dev.enum_formats()? {
            offered.push(f.fourcc.repr);
        }
        let fourcc = match cfg.fourcc() {
            Some(code) => code,
            None => (DECODABLE.into_iter())
                .find(|code| offered.contains(code))
                .ok_or_else(|| {
                    let offered: Vec<_> = offered.iter().map(FourCC::new).collect();
                    let offered: Vec<_> = offered.iter().map(ToString::to_string).collect();
                    let offered = offered.join(", ");
                    io::Error::other(format!("its formats cannot be decoded: {offered}"))
                })?,
        };
        let (width, height) = (cfg.width as u32, cfg.height as u32);
        // It answers with the nearest it can do.
        let got = dev.set_format(&Format::new(width, height, FourCC::new(&fourcc)))?;
        if (got.width, got.height, got.fourcc.repr) != (width, height, fourcc) {
            let want = FourCC::new(&fourcc);
            return Err(io::Error::other(format!(
                "it has no {width}x{height} {want}, only {}x{} {}; its modes: \
                 v4l2-ctl -d {} --list-formats-ext",
                got.width,
                got.height,
                got.fourcc,
                cfg.device().display(),
            )));
        }
        // In thousandths, for rates such as 29.97. Not every camera has a
        // choice, and a wrong rate does no harm.
        let interval = Fraction::new(1000, (cfg.fps * 1000.0).round() as u32);
        let rate = match dev.set_params(&Parameters::new(interval)) {
            Ok(p) => {
                let i = p.interval;
                format!("{:.1}", f64::from(i.denominator) / f64::from(i.numerator))
            }
            Err(_) => "an unknown number of".into(),
        };
        if announce {
            eprintln!(
                "chuckd: {}: {width}x{height} {}, {rate} frames per second (asked for {})",
                cfg.device().display(),
                got.fourcc,
                cfg.fps
            );
        }
        Ok((dev, got))
    }

    fn stream(
        dev: &Device,
        format: &Format,
        first_time: bool,
        put: &mut dyn FnMut(Raw) -> ControlFlow<()>,
    ) -> io::Result<()> {
        let mut stream = MmapStream::with_buffers(dev, Type::VideoCapture, BUFFERS)?;
        stream.set_timeout(patience(first_time));
        loop {
            let (buffer, meta) = stream.next().map_err(|e| match e.kind() {
                io::ErrorKind::TimedOut => io::Error::other("it delivers no frames"),
                _ => e,
            })?;
            if meta.flags.contains(Flags::ERROR) {
                continue;
            }
            let raw = Raw {
                fourcc: format.fourcc.repr,
                width: format.width as usize,
                height: format.height as usize,
                stride: format.stride as usize,
                data: &buffer[..buffer.len().min(meta.bytesused as usize)],
                age_s: age(meta),
            };
            if put(raw).is_break() {
                return Ok(());
            }
            stream.set_timeout(FRAME_TIMEOUT);
        }
    }

    /// By the driver's time stamp, if it is one on our clock.
    fn age(meta: &Metadata) -> f64 {
        let t = meta.timestamp;
        let age = system_monotonic() - (t.sec as f64 + t.usec as f64 * 1e-6);
        let known = (meta.flags & Flags::TIMESTAMP_MASK) == Flags::TIMESTAMP_MONOTONIC;
        if known && (0.0..10.0).contains(&age) {
            age
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw(
        fourcc: &[u8; 4],
        (width, height, stride): (usize, usize, usize),
        data: &[u8],
    ) -> Result<Array, String> {
        decode(&Raw {
            fourcc: *fourcc,
            width,
            height,
            stride,
            data,
            age_s: 0.0,
        })
    }

    #[test]
    fn raw_formats_become_rgb_without_their_padding() {
        let bgr = [3, 2, 1, 6, 5, 4, 0, 0, 9, 8, 7, 12, 11, 10];
        let got = raw(b"BGR3", (2, 2, 8), &bgr).unwrap();
        assert_eq!(got.shape, [2, 2, 3]);
        assert_eq!(got.data, (1..=12).collect::<Vec<u8>>());
        assert_eq!(raw(b"RGB3", (2, 2, 8), &bgr).unwrap().data[..3], [3, 2, 1]);
        let bgra = [3, 2, 1, 255, 0, 0, 6, 5, 4, 255];
        let got = raw(b"BGRA", (1, 2, 6), &bgra).unwrap();
        assert_eq!(got.data, [1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn yuyv_matches_known_colours() {
        // White, black; then red in BT.601 limited range.
        let got = raw(b"YUYV", (2, 1, 0), &[235, 128, 16, 128]).unwrap();
        assert_eq!(got.data, [255, 255, 255, 0, 0, 0]);
        let red = raw(b"YUYV", (2, 1, 0), &[81, 90, 81, 240]).unwrap();
        assert!(red.data[0] >= 253 && red.data[1] <= 2 && red.data[2] <= 2);
    }

    #[test]
    fn damaged_frames_are_errors() {
        let data = [0; 14];
        assert!(raw(b"BGR3", (2, 2, 8), &data[..13]).is_err());
        assert!(raw(b"BGR3", (2, 0, 8), &data).is_err());
        assert!(raw(b"BGR3", (0, 2, 8), &data).is_err());
        assert!(raw(b"BGR3", (usize::MAX, 2, 0), &data).is_err());
        assert!(raw(b"RGB3", (1, usize::MAX, 0), &data).is_err());
        assert!(raw(b"YUYV", (3, 1, 0), &data).is_err());
        assert!(raw(b"H264", (2, 2, 0), &data).is_err());
        assert!(raw(b"MJPG", (2, 1, 0), &[0xff, 0xd8, 0xff]).is_err());
    }
}
