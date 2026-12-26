use std::io;
use std::ops::ControlFlow;
use std::panic::AssertUnwindSafe;
use std::sync::mpsc::{RecvTimeoutError, SyncSender, sync_channel};
use std::time::Duration;

use block2::RcBlock;
use dispatch2::DispatchQueue;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{AnyObject, Bool, NSObjectProtocol, ProtocolObject};
use objc2::{AnyThread, DefinedClass, define_class, msg_send};
use objc2_av_foundation::{
    AVAuthorizationStatus, AVCaptureConnection, AVCaptureDevice, AVCaptureDeviceFormat,
    AVCaptureDeviceInput, AVCaptureOutput, AVCaptureSession, AVCaptureVideoDataOutput,
    AVCaptureVideoDataOutputSampleBufferDelegate, AVFrameRateRange, AVMediaType, AVMediaTypeVideo,
};
use objc2_core_foundation::CFString;
use objc2_core_media::{CMClock, CMSampleBuffer, CMTime, CMVideoFormatDescriptionGetDimensions};
use objc2_core_video::{
    CVPixelBufferGetBaseAddress, CVPixelBufferGetBytesPerRow, CVPixelBufferGetHeight,
    CVPixelBufferGetPixelFormatType, CVPixelBufferGetWidth, CVPixelBufferLockBaseAddress,
    CVPixelBufferLockFlags, CVPixelBufferUnlockBaseAddress, kCVPixelBufferPixelFormatTypeKey,
    kCVPixelFormatType_32BGRA,
};
use objc2_foundation::{NSDictionary, NSError, NSNumber, NSObject, NSString};

use crate::{Found, Frame, Mode, Wanted, choose, sizes};

/// How long the user may take to answer whether we may use the camera.
const ANSWER: Duration = Duration::from_secs(60);
/// Cameras need a moment to start.
const FIRST_FRAME: Duration = Duration::from_secs(4);
/// Without a frame for this long a camera counts as lost.
const FRAME_TIMEOUT: Duration = Duration::from_secs(1);

const DENIED: &str = "macOS does not let us use the camera: allow it for the app that starts \
                      chuckd, such as Terminal, in System Settings > Privacy & Security > Camera";

/// Have macOS ask the user whether we may use the camera, unless it knows.
pub fn authorize() -> io::Result<()> {
    guarded(|| {
        let video = video()?;
        // SAFETY: `video` is a media type that has an authorization.
        match unsafe { AVCaptureDevice::authorizationStatusForMediaType(video) } {
            AVAuthorizationStatus::Authorized => return Ok(()),
            AVAuthorizationStatus::NotDetermined => {}
            _ => return Err(io::Error::other(DENIED)),
        }
        eprintln!("chuckd: macOS asks whether the camera may be used");
        let (tell, answer) = sync_channel(1);
        let handler = RcBlock::new(move |granted: Bool| {
            let _ = tell.try_send(granted.as_bool());
        });
        // SAFETY: as above. The handler may be called on any thread: all it has
        // is a `SyncSender`. The framework keeps a copy of it.
        unsafe {
            AVCaptureDevice::requestAccessForMediaType_completionHandler(video, &handler);
        }
        match answer.recv_timeout(ANSWER) {
            Ok(true) => Ok(()),
            Ok(false) => Err(io::Error::other(DENIED)),
            Err(_) => Err(io::Error::other(
                "nobody answered whether the camera may be used",
            )),
        }
    })
}

/// The cameras that are connected.
pub fn list() -> io::Result<Vec<Found>> {
    guarded(|| Ok(devices()?.iter().map(|d| found(d)).collect()))
}

/// Pass the camera's frames to `put` until it breaks. An error if the camera
/// cannot be opened, or is lost.
pub fn capture(
    wanted: &Wanted,
    announce: bool,
    put: &mut dyn FnMut(Frame) -> ControlFlow<()>,
) -> io::Result<()> {
    guarded(|| {
        let (tell, frames) = sync_channel(1);
        let running = Running::start(wanted, announce, tell)?;
        let mut timeout = FIRST_FRAME;
        loop {
            let grabbed = frames.recv_timeout(timeout).map_err(|e| {
                io::Error::other(match e {
                    RecvTimeoutError::Timeout => "it delivers no frames",
                    RecvTimeoutError::Disconnected => "the stream broke",
                })
            })?;
            timeout = FRAME_TIMEOUT;
            let frame = Frame {
                width: grabbed.width,
                height: grabbed.height,
                stride: grabbed.stride,
                data: &grabbed.data,
                age_s: age(grabbed.taken, seconds_on(&running.clock)),
            };
            if put(frame).is_break() {
                return Ok(());
            }
        }
    })
}

/// With what AVFoundation throws as an error, and what it leaves behind freed.
fn guarded<T>(f: impl FnOnce() -> io::Result<T>) -> io::Result<T> {
    autoreleasepool(|_| {
        objc2::exception::catch(AssertUnwindSafe(f)).unwrap_or_else(|e| {
            let what = e.map_or_else(|| "an exception".into(), |e| e.to_string());
            Err(io::Error::other(format!("AVFoundation: {what}")))
        })
    })
}

fn video() -> io::Result<&'static AVMediaType> {
    // SAFETY: a constant of the framework.
    unsafe { AVMediaTypeVideo }.ok_or_else(|| io::Error::other("AVFoundation has no video"))
}

fn failed(what: &str, e: &NSError) -> io::Error {
    io::Error::other(format!("{what}: {}", e.localizedDescription()))
}

fn devices() -> io::Result<Vec<Retained<AVCaptureDevice>>> {
    // Deprecated for a discovery session, which has to be told all kinds of
    // cameras there are, and the names of those differ between versions of macOS.
    #[allow(deprecated)]
    // SAFETY: it takes any media type.
    let devices = unsafe { AVCaptureDevice::devicesWithMediaType(video()?) };
    Ok(devices.to_vec())
}

fn id_and_name(device: &AVCaptureDevice) -> (String, String) {
    // SAFETY: plain getters.
    let (id, name) = unsafe { (device.uniqueID(), device.localizedName()) };
    (id.to_string(), name.to_string())
}

fn found(device: &AVCaptureDevice) -> Found {
    let (id, name) = id_and_name(device);
    let modes = modes(device).into_iter().map(|(m, ..)| m).collect();
    Found { id, name, modes }
}

type Rates = Retained<AVFrameRateRange>;

fn modes(device: &AVCaptureDevice) -> Vec<(Mode, Retained<AVCaptureDeviceFormat>, Rates)> {
    let mut modes = Vec::new();
    // SAFETY: plain getters; the formats of a video device describe video.
    unsafe {
        for format in device.formats() {
            let size = CMVideoFormatDescriptionGetDimensions(&format.formatDescription());
            for rates in format.videoSupportedFrameRateRanges() {
                let mode = Mode {
                    width: usize::try_from(size.width).unwrap_or(0),
                    height: usize::try_from(size.height).unwrap_or(0),
                    min_fps: rates.minFrameRate(),
                    max_fps: rates.maxFrameRate(),
                };
                modes.push((mode, format.clone(), rates));
            }
        }
    }
    modes
}

fn find(wanted: &str) -> io::Result<Retained<AVCaptureDevice>> {
    let devices = devices()?;
    let known: Vec<_> = devices.iter().map(|d| id_and_name(d)).collect();
    if let Some(i) = known.iter().position(|(id, _)| id == wanted) {
        return Ok(devices[i].clone());
    }
    let mut named = (known.iter().zip(&devices)).filter(|((_, name), _)| name == wanted);
    match (named.next(), named.next()) {
        (Some((_, device)), None) => Ok(device.clone()),
        (Some(_), Some(_)) => Err(io::Error::other(
            "several cameras have this name: use the ID, from chuckd --cameras",
        )),
        (None, _) => {
            let known: Vec<_> = known.iter().map(|(_, name)| format!("{name:?}")).collect();
            let known = if known.is_empty() {
                "none".into()
            } else {
                known.join(", ")
            };
            Err(io::Error::other(format!(
                "there is no such camera, only: {known}"
            )))
        }
    }
}

/// How long a frame lasts at `mode`'s rate nearest to `fps`. AVFoundation throws
/// at anything outside the range, so its ends are taken from itself.
fn frame_duration(mode: &Mode, rates: &AVFrameRateRange, fps: f64) -> CMTime {
    const CLOSE: f64 = 0.01;
    let rate = mode.rate(fps);
    // SAFETY: plain getters, and arithmetic.
    unsafe {
        if rate >= mode.max_fps - CLOSE {
            rates.minFrameDuration()
        } else if rate <= mode.min_fps + CLOSE {
            rates.maxFrameDuration()
        } else {
            CMTime::new(1000, (rate * 1000.0).round() as i32)
        }
    }
}

/// A camera at work. Stops it when dropped.
struct Running {
    session: Retained<AVCaptureSession>,
    output: Retained<AVCaptureVideoDataOutput>,
    /// What the frames' time stamps are on.
    clock: Retained<CMClock>,
    _grabber: Retained<Grabber>,
}

impl Drop for Running {
    fn drop(&mut self) {
        // SAFETY: neither needs anything of the session's state.
        unsafe {
            self.output.setSampleBufferDelegate_queue(None, None);
            self.session.stopRunning();
        }
    }
}

/// The right to change a device's settings, for as long as it is there.
struct Locked<'a>(&'a AVCaptureDevice);

impl<'a> Locked<'a> {
    fn new(device: &'a AVCaptureDevice) -> io::Result<Self> {
        // SAFETY: undone once, in `drop`.
        unsafe { device.lockForConfiguration() }
            .map_err(|e| failed("its mode cannot be set", &e))?;
        Ok(Self(device))
    }
}

impl Drop for Locked<'_> {
    fn drop(&mut self) {
        // SAFETY: `new` has locked it.
        unsafe { self.0.unlockForConfiguration() }
    }
}

impl Running {
    fn start(wanted: &Wanted, announce: bool, tell: SyncSender<Grabbed>) -> io::Result<Self> {
        let device = find(wanted.device)?;
        let modes = modes(&device);
        let plain: Vec<_> = modes.iter().map(|(m, ..)| *m).collect();
        let (mode, format, rates) = choose(&plain, wanted).map(|i| &modes[i]).ok_or_else(|| {
            let (w, h, sizes) = (wanted.width, wanted.height, sizes(&plain));
            io::Error::other(format!("it has no {w}x{h}, only {sizes}"))
        })?;

        // SAFETY: `device` is a video device.
        let input = unsafe { AVCaptureDeviceInput::deviceInputWithDevice_error(&device) }
            .map_err(|e| failed("it cannot be opened", &e))?;
        let grabber = Grabber::new(tell);
        let queue = DispatchQueue::new("chuckd.camera", None);
        // SAFETY: the settings are a dictionary of the documented kind, the queue
        // is serial, and `Running` keeps the delegate until it is taken off.
        let (session, output) = unsafe {
            let (session, output) = (AVCaptureSession::new(), AVCaptureVideoDataOutput::new());
            // Whatever the camera sends, macOS converts it, and knows its colours.
            output.setVideoSettings(Some(&bgra()));
            output.setAlwaysDiscardsLateVideoFrames(true);
            output.setSampleBufferDelegate_queue(
                Some(ProtocolObject::from_ref(&*grabber)),
                Some(&queue),
            );
            if !session.canAddInput(&input) || !session.canAddOutput(&output) {
                return Err(io::Error::other("it cannot be read"));
            }
            session.addInput(&input);
            session.addOutput(&output);
            (session, output)
        };

        let locked = Locked::new(&device)?;
        let duration = frame_duration(mode, rates, wanted.fps);
        // SAFETY: the format and the duration are the device's own, and it is
        // locked.
        unsafe {
            device.setActiveFormat(format);
            device.setActiveVideoMinFrameDuration(duration);
            device.setActiveVideoMaxFrameDuration(duration);
            session.startRunning();
        }
        // Not before: a session that starts gives an unlocked device a mode of
        // its own choice.
        drop(locked);

        #[allow(deprecated)] // for one that needs macOS 12.3
        // SAFETY: a plain getter.
        let clock = unsafe { session.masterClock() };
        let running = clock.map(|clock| Self {
            session,
            output,
            clock,
            _grabber: grabber,
        });
        let running = running.ok_or_else(|| io::Error::other("it does not start"))?;
        if announce {
            let (id, name) = id_and_name(&device);
            eprintln!(
                "chuckd: {name} ({id}): {}x{}, {:.1} frames per second (asked for {})",
                mode.width,
                mode.height,
                mode.rate(wanted.fps),
                wanted.fps
            );
        }
        Ok(running)
    }
}

fn bgra() -> Retained<NSDictionary<NSString, AnyObject>> {
    // SAFETY: a constant of the framework.
    let key: *const CFString = unsafe { kCVPixelBufferPixelFormatTypeKey };
    // SAFETY: CFString and NSString are the same ("toll-free bridged").
    let key = unsafe { &*key.cast::<NSString>() };
    let value = NSNumber::new_u32(kCVPixelFormatType_32BGRA);
    let value: &AnyObject = value.as_ref();
    NSDictionary::from_slices(&[key], &[value])
}

/// A copy of a frame, on its way to the thread that reads the camera.
struct Grabbed {
    width: usize,
    height: usize,
    stride: usize,
    data: Vec<u8>,
    /// On the session's clock, in seconds.
    taken: f64,
}

define_class!(
    // SAFETY: NSObject may be subclassed by anybody, and Grabber has no Drop.
    #[unsafe(super(NSObject))]
    #[name = "ChuckWebcamGrabber"]
    #[ivars = SyncSender<Grabbed>]
    struct Grabber;

    // SAFETY: NSObjectProtocol has no requirements.
    unsafe impl NSObjectProtocol for Grabber {}

    // SAFETY: the signature is that of the protocol.
    unsafe impl AVCaptureVideoDataOutputSampleBufferDelegate for Grabber {
        #[unsafe(method(captureOutput:didOutputSampleBuffer:fromConnection:))]
        fn grabbed(&self, _: &AVCaptureOutput, sample: &CMSampleBuffer, _: &AVCaptureConnection) {
            if let Some(grabbed) = grab(sample) {
                // If the reader is behind, it does without this one.
                let _ = self.ivars().try_send(grabbed);
            }
        }
    }
);

impl Grabber {
    fn new(tell: SyncSender<Grabbed>) -> Retained<Self> {
        let this = Self::alloc().set_ivars(tell);
        // SAFETY: NSObject's init, which takes nothing.
        unsafe { msg_send![super(this), init] }
    }
}

fn grab(sample: &CMSampleBuffer) -> Option<Grabbed> {
    // SAFETY: plain getters.
    let (image, taken) = unsafe {
        (
            sample.image_buffer()?,
            sample.presentation_time_stamp().seconds(),
        )
    };
    if CVPixelBufferGetPixelFormatType(&image) != kCVPixelFormatType_32BGRA {
        return None;
    }
    // SAFETY: unlocked below, with the same flags.
    if unsafe { CVPixelBufferLockBaseAddress(&image, CVPixelBufferLockFlags::ReadOnly) } != 0 {
        return None;
    }
    let (width, height) = (
        CVPixelBufferGetWidth(&image),
        CVPixelBufferGetHeight(&image),
    );
    let stride = CVPixelBufferGetBytesPerRow(&image);
    let start = CVPixelBufferGetBaseAddress(&image).cast::<u8>();
    let data = (!start.is_null()).then(|| {
        // SAFETY: a buffer that is not planar, as BGRA is, has `height` rows of
        // `stride` bytes from its base address. It is locked, so they stay there.
        unsafe { std::slice::from_raw_parts(start, stride * height) }.to_vec()
    });
    // SAFETY: locked above.
    unsafe { CVPixelBufferUnlockBaseAddress(&image, CVPixelBufferLockFlags::ReadOnly) };
    Some(Grabbed {
        width,
        height,
        stride,
        data: data?,
        taken,
    })
}

fn seconds_on(clock: &CMClock) -> f64 {
    // SAFETY: a clock can be read at any time.
    unsafe { clock.time().seconds() }
}

/// 0 if the time stamp makes no sense, such as one that is missing.
fn age(taken: f64, now: f64) -> f64 {
    let age = now - taken;
    if (0.0..10.0).contains(&age) { age } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use std::ptr::{NonNull, null, null_mut};

    use objc2_core_foundation::CFRetained;
    use objc2_core_media::{CMSampleTimingInfo, CMVideoFormatDescriptionCreateForImageBuffer};
    use objc2_core_video::CVPixelBufferCreate;

    use super::*;

    /// A frame as the framework would deliver it. Every byte of an image row is
    /// the row's number.
    fn sample(
        width: usize,
        height: usize,
        format: u32,
        taken: CMTime,
    ) -> CFRetained<CMSampleBuffer> {
        let mut image = null_mut();
        // SAFETY: every pointer is to a local of the right type, results are
        // checked before use, and "create" functions hand over a reference.
        unsafe {
            let out = NonNull::from(&mut image);
            assert_eq!(
                CVPixelBufferCreate(None, width, height, format, None, out),
                0
            );
            let image = CFRetained::from_raw(NonNull::new(image).unwrap());
            let flags = CVPixelBufferLockFlags(0);
            assert_eq!(CVPixelBufferLockBaseAddress(&image, flags), 0);
            let start = CVPixelBufferGetBaseAddress(&image).cast::<u8>();
            let stride = CVPixelBufferGetBytesPerRow(&image);
            for row in 0..height {
                start.add(row * stride).write_bytes(row as u8, stride);
            }
            CVPixelBufferUnlockBaseAddress(&image, flags);

            let mut about = null();
            let out = NonNull::from(&mut about);
            assert_eq!(
                CMVideoFormatDescriptionCreateForImageBuffer(None, &image, out),
                0
            );
            let about = CFRetained::from_raw(NonNull::new(about.cast_mut()).unwrap());
            let mut timing = CMSampleTimingInfo {
                duration: CMTime::new(1, 30),
                presentationTimeStamp: taken,
                decodeTimeStamp: taken,
            };
            let mut sample = null_mut();
            let made = CMSampleBuffer::create_ready_with_image_buffer(
                None,
                &image,
                &about,
                NonNull::from(&mut timing),
                NonNull::from(&mut sample),
            );
            assert_eq!(made, 0);
            CFRetained::from_raw(NonNull::new(sample).unwrap())
        }
    }

    #[test]
    fn a_frame_is_copied_with_its_size_padding_and_time() {
        // SAFETY: arithmetic.
        let taken = unsafe { CMTime::new(1500, 1000) };
        // A width for which rows are padded.
        let got = grab(&sample(33, 5, kCVPixelFormatType_32BGRA, taken)).unwrap();
        assert_eq!((got.width, got.height, got.taken), (33, 5, 1.5));
        assert!(got.stride >= 33 * 4);
        assert_eq!(got.data.len(), got.stride * 5);
        for (i, row) in got.data.chunks(got.stride).enumerate() {
            assert!(row.iter().all(|b| usize::from(*b) == i));
        }
        let yuyv = u32::from_be_bytes(*b"yuvs");
        assert!(grab(&sample(32, 4, yuyv, taken)).is_none());
    }

    #[test]
    fn the_age_is_on_the_clock_of_the_time_stamp() {
        // SAFETY: the clock is always there.
        let clock = unsafe { CMClock::host_time_clock() };
        let before = seconds_on(&clock);
        std::thread::sleep(Duration::from_millis(50));
        let age_s = age(before, seconds_on(&clock));
        assert!((0.05..5.0).contains(&age_s), "{age_s}");
        assert_eq!(age(f64::NAN, 1.0), 0.0);
        assert_eq!(age(2.0, 1.0), 0.0);
    }

    #[test]
    fn a_camera_that_is_not_there_is_an_error() {
        list().unwrap();
        let wanted = Wanted {
            device: "no such camera",
            width: 640,
            height: 480,
            fps: 30.0,
        };
        let e = capture(&wanted, false, &mut |_| ControlFlow::Break(())).unwrap_err();
        assert!(e.to_string().contains("no such camera"), "{e}");
    }

    #[test]
    fn what_the_framework_throws_is_an_error() {
        let e = guarded::<()>(|| {
            // SAFETY: a session starts only after its configuration is committed,
            // and throws otherwise, which is what this is about.
            unsafe {
                let session = AVCaptureSession::new();
                session.beginConfiguration();
                session.startRunning();
            }
            Ok(())
        });
        assert!(e.unwrap_err().to_string().contains("AVFoundation"));
    }

    #[test]
    fn the_output_takes_our_settings() {
        guarded(|| {
            // SAFETY: as in `Running::start`.
            unsafe { AVCaptureVideoDataOutput::new().setVideoSettings(Some(&bgra())) };
            Ok(())
        })
        .unwrap();
    }
}
