//! USB cameras through V4L2 (Linux only), as RGB frames.

use std::sync::Arc;

use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

use crate::Error;
use crate::config::Camera;
use crate::sensors::Sensors;
use crate::wire::Array;

/// Open `cam` and publish its frames from a thread of its own.
#[cfg(target_os = "linux")]
pub fn start(cam: Camera, sensors: Arc<Sensors>) -> Result<(), Error> {
    linux::start(cam, sensors)
}

#[cfg(not(target_os = "linux"))]
pub fn start(cam: Camera, _: Arc<Sensors>) -> Result<(), Error> {
    Err(format!(
        "camera {}: the daemon reads cameras on Linux only",
        cam.device
    )
    .into())
}

fn image(width: usize, height: usize, rgb: Vec<u8>) -> Array {
    Array {
        dtype: "|u1".into(),
        shape: vec![height, width, 3],
        data: Arc::new(rgb),
    }
}

/// One captured buffer as an RGB image. `stride` is the bytes per line.
pub fn decode(
    fourcc: [u8; 4],
    (width, height, stride): (usize, usize, usize),
    data: &[u8],
) -> Result<Array, String> {
    let line = match &fourcc {
        b"MJPG" | b"JPEG" => return decode_jpeg(data),
        b"YUYV" => width * 2,
        b"RGB3" | b"BGR3" => width * 3,
        _ => return Err(format!("cannot decode {}", fourcc.escape_ascii())),
    };
    let stride = stride.max(line);
    // The last line may come without its padding.
    if line == 0 || height == 0 || data.len() < stride * (height - 1) + line {
        return Err(format!("short frame: {} bytes", data.len()));
    }
    let lines = data.chunks(stride).take(height).map(|l| &l[..line]);
    let mut rgb = Vec::with_capacity(width * height * 3);
    match &fourcc {
        b"RGB3" => lines.for_each(|l| rgb.extend_from_slice(l)),
        b"BGR3" => {
            lines.for_each(|l| {
                rgb.extend(l.as_chunks::<3>().0.iter().flat_map(|p| [p[2], p[1], p[0]]))
            });
        }
        _ => lines.for_each(|l| {
            for p in l.as_chunks::<4>().0 {
                rgb.extend(yuv_to_rgb(p[0], p[1], p[3]));
                rgb.extend(yuv_to_rgb(p[2], p[1], p[3]));
            }
        }),
    }
    if rgb.len() != width * height * 3 {
        return Err(format!("a {width} pixel wide YUYV image"));
    }
    Ok(image(width, height, rgb))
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

fn decode_jpeg(data: &[u8]) -> Result<Array, String> {
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(data), options);
    let rgb = decoder.decode().map_err(|e| format!("bad JPEG: {e:?}"))?;
    let (width, height) = decoder.dimensions().ok_or("a JPEG without a size")?;
    if rgb.len() != width * height * 3 {
        return Err("a JPEG that is not RGB".into());
    }
    Ok(image(width, height, rgb))
}

#[cfg(target_os = "linux")]
mod linux {
    use std::io;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::Arc;
    use std::sync::mpsc::{SyncSender, sync_channel};
    use std::thread;
    use std::time::Duration;

    use v4l::buffer::Type;
    use v4l::fraction::Fraction;
    use v4l::io::traits::CaptureStream;
    use v4l::prelude::{Device, MmapStream};
    use v4l::video::Capture;
    use v4l::video::capture::Parameters;
    use v4l::{Format, FourCC};

    use super::decode;
    use crate::Error;
    use crate::config::Camera;
    use crate::sensors::{Sensors, spawn};

    /// What `decode` reads, best first.
    const DECODABLE: [&[u8; 4]; 5] = [b"MJPG", b"YUYV", b"RGB3", b"BGR3", b"JPEG"];
    const FRAME_TIMEOUT: Duration = Duration::from_secs(1);
    const REOPEN_AFTER: Duration = Duration::from_secs(1);

    pub fn start(cam: Camera, sensors: Arc<Sensors>) -> Result<(), Error> {
        // The device lives on its thread; only the first opening is reported.
        let (opened, result) = sync_channel(1);
        spawn("camera", move || run(&cam, &sensors, &opened))?;
        result.recv()??;
        Ok(())
    }

    fn run(cam: &Camera, sensors: &Sensors, opened: &SyncSender<Result<(), String>>) {
        let mut first = true;
        loop {
            // The library panics when a stream that broke is closed.
            let session = catch_unwind(AssertUnwindSafe(|| -> io::Result<()> {
                let (dev, format) = open(cam)?;
                if std::mem::take(&mut first) {
                    let _ = opened.send(Ok(()));
                }
                capture(cam, &dev, &format, sensors)
            }));
            let error = match session {
                Ok(Ok(())) => continue,
                Ok(Err(e)) => e.to_string(),
                Err(_) => "the stream broke".into(),
            };
            let error = format!("camera {}: {error}", cam.device);
            if first {
                let _ = opened.send(Err(error));
                return;
            }
            eprintln!("chuckd: {error}; opening it again");
            thread::sleep(REOPEN_AFTER);
        }
    }

    fn open(cam: &Camera) -> io::Result<(Device, Format)> {
        let dev = match cam.device.parse() {
            Ok(index) => Device::new(index)?,
            Err(_) => Device::with_path(&cam.device)?,
        };
        let mut want = dev.format()?;
        (want.width, want.height) = (cam.width, cam.height);
        if let Some(code) = &cam.fourcc {
            let code: &[u8; 4] = code
                .as_bytes()
                .try_into()
                .map_err(|_| io::Error::other(format!("{code:?} is not a fourcc")))?;
            want.fourcc = FourCC::new(code);
        } else if !DECODABLE.contains(&&want.fourcc.repr) {
            let offered = dev.enum_formats()?;
            let usable = DECODABLE
                .into_iter()
                .find(|code| offered.iter().any(|f| f.fourcc.repr == **code));
            want.fourcc = usable
                .map(FourCC::new)
                .ok_or_else(|| io::Error::other("it offers no format we can decode"))?;
        }
        let format = dev.set_format(&want)?;
        if !DECODABLE.contains(&&format.fourcc.repr) {
            let e = format!("it insists on {}, which we cannot decode", format.fourcc);
            return Err(io::Error::other(e));
        }
        if let Some(fps) = cam.fps {
            // In thousandths, for rates such as 29.97.
            let interval = Fraction::new(1000, (fps * 1000.0).round() as u32);
            dev.set_params(&Parameters::new(interval))?;
        }
        eprintln!(
            "chuckd: camera {} delivers {}x{} {} (asked for {}x{})",
            cam.device, format.width, format.height, format.fourcc, cam.width, cam.height
        );
        Ok((dev, format))
    }

    fn capture(cam: &Camera, dev: &Device, format: &Format, sensors: &Sensors) -> io::Result<()> {
        let mut stream = MmapStream::with_buffers(dev, Type::VideoCapture, 4)?;
        stream.set_timeout(FRAME_TIMEOUT);
        let size = [format.width, format.height, format.stride].map(|n| n as usize);
        let mut bad = 0;
        loop {
            let (data, meta) = stream.next()?;
            let used = data.len().min(meta.bytesused as usize);
            match decode(
                format.fourcc.repr,
                (size[0], size[1], size[2]),
                &data[..used],
            ) {
                Ok(image) => {
                    bad = 0;
                    sensors.put(&cam.modality, image, cam.stale_after_s);
                }
                // A damaged frame now and then is normal on USB.
                Err(e) => {
                    bad += 1;
                    if bad == 30 {
                        return Err(io::Error::other(e));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_formats_become_rgb_without_their_padding() {
        let bgr = [3, 2, 1, 6, 5, 4, 0, 0, 9, 8, 7, 12, 11, 10];
        let got = decode(*b"BGR3", (2, 2, 8), &bgr).unwrap();
        assert_eq!(got.shape, [2, 2, 3]);
        assert_eq!(*got.data, (1..=12).collect::<Vec<u8>>());
        assert!(decode(*b"BGR3", (2, 2, 8), &bgr[..13]).is_err());
        assert!(decode(*b"H264", (2, 2, 8), &bgr).is_err());
    }

    #[test]
    fn yuyv_matches_known_colours() {
        // White, black; then red in BT.601 limited range.
        let got = decode(*b"YUYV", (2, 1, 0), &[235, 128, 16, 128]).unwrap();
        assert_eq!(*got.data, [255, 255, 255, 0, 0, 0]);
        let red = decode(*b"YUYV", (2, 1, 0), &[81, 90, 81, 240]).unwrap();
        assert!(red.data[0] >= 253 && red.data[1] <= 2 && red.data[2] <= 2);
    }

    #[test]
    fn a_truncated_jpeg_is_an_error() {
        assert!(decode(*b"MJPG", (2, 1, 0), &[0xff, 0xd8, 0xff]).is_err());
    }
}
