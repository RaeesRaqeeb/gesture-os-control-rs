//! Linux webcam capture via Video4Linux2 (`v4l` crate).
//!
//! Prefers YUYV (YUY2) and converts to RGB888 in-process — avoids MJPEG decode
//! backends that fail on some laptop webcams.

use thiserror::Error;

use crate::RgbFrame;

#[derive(Debug, Error)]
pub enum CaptureError {
    #[error("camera unavailable: {0}")]
    Unavailable(String),
    #[error("capture failed: {0}")]
    Failed(String),
}

/// Owns a decoded RGB888 frame buffer.
#[derive(Clone)]
pub struct OwnedRgbFrame {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl OwnedRgbFrame {
    pub fn as_view(&self) -> RgbFrame<'_> {
        RgbFrame {
            width: self.width,
            height: self.height,
            data: &self.data,
        }
    }

    /// Horizontal selfie flip (match Python `cv2.flip(frame, 1)` on RGB).
    pub fn flip_horizontal_inplace(&mut self) {
        let w = self.width as usize;
        let h = self.height as usize;
        let row_stride = w * 3;
        for y in 0..h {
            let row = &mut self.data[y * row_stride..(y + 1) * row_stride];
            for x in 0..(w / 2) {
                let left = x * 3;
                let right = (w - 1 - x) * 3;
                for c in 0..3 {
                    row.swap(left + c, right + c);
                }
            }
        }
    }
}

pub trait CameraCapture {
    fn grab(&mut self) -> Result<OwnedRgbFrame, CaptureError>;
    fn frame_size(&self) -> (u32, u32);
}

#[cfg(feature = "camera")]
mod v4l_backend {
    use super::*;
    use std::io;

    use v4l::buffer::Type;
    use v4l::io::traits::CaptureStream;
    use v4l::prelude::MmapStream;
    use v4l::video::Capture;
    use v4l::{Device, FourCC};

    fn yuyv_to_rgb(yuyv: &[u8], width: u32, height: u32) -> Result<Vec<u8>, CaptureError> {
        let w = width as usize;
        let h = height as usize;
        let need = w * h * 2;
        if yuyv.len() < need {
            return Err(CaptureError::Failed(format!(
                "YUYV buffer short: got {} need {need}",
                yuyv.len()
            )));
        }
        let mut rgb = vec![0u8; w * h * 3];
        for row in 0..h {
            for x in (0..w).step_by(2) {
                let i = (row * w + x) * 2;
                let y0 = yuyv[i] as i32;
                let u = yuyv[i + 1] as i32 - 128;
                let y1 = yuyv[i + 2] as i32;
                let v = yuyv[i + 3] as i32 - 128;
                let o0 = (row * w + x) * 3;
                let (r0, g0, b0) = yuv_to_rgb(y0, u, v);
                let (r1, g1, b1) = yuv_to_rgb(y1, u, v);
                rgb[o0] = r0;
                rgb[o0 + 1] = g0;
                rgb[o0 + 2] = b0;
                if x + 1 < w {
                    let o1 = o0 + 3;
                    rgb[o1] = r1;
                    rgb[o1 + 1] = g1;
                    rgb[o1 + 2] = b1;
                }
            }
        }
        Ok(rgb)
    }

    fn yuv_to_rgb(y: i32, u: i32, v: i32) -> (u8, u8, u8) {
        let r = (y + ((351 * v) >> 8)).clamp(0, 255) as u8;
        let g = (y - ((179 * v + 86 * u) >> 8)).clamp(0, 255) as u8;
        let b = (y + ((443 * u) >> 8)).clamp(0, 255) as u8;
        (r, g, b)
    }

    /// V4L2 camera. The device is leaked for `'static` stream lifetime and reclaimed
    /// when the process exits (session-scoped; one camera per process).
    pub struct V4lCamera {
        stream: MmapStream<'static>,
        width: u32,
        height: u32,
    }

    impl V4lCamera {
        pub fn open(index: u32) -> Result<Self, CaptureError> {
            let path = format!("/dev/video{index}");
            let dev = Device::with_path(&path)
                .map_err(|e| CaptureError::Unavailable(format!("open {path}: {e}")))?;

            let mut fmt = dev
                .format()
                .map_err(|e| CaptureError::Unavailable(format!("get format: {e}")))?;
            fmt.fourcc = FourCC::new(b"YUYV");
            let mut applied = None;
            for (w, h) in [(1280u32, 720u32), (640, 480), (320, 240)] {
                fmt.width = w;
                fmt.height = h;
                if let Ok(f) = dev.set_format(&fmt) {
                    if f.fourcc == FourCC::new(b"YUYV") && f.width > 0 {
                        applied = Some(f);
                        break;
                    }
                }
            }
            let fmt = applied.ok_or_else(|| {
                CaptureError::Unavailable(format!(
                    "{path} did not accept YUYV; need a YUYV V4L2 mode"
                ))
            })?;

            let width = fmt.width;
            let height = fmt.height;
            let dev_ref: &'static Device = Box::leak(Box::new(dev));
            let stream = MmapStream::with_buffers(dev_ref, Type::VideoCapture, 4)
                .map_err(|e| CaptureError::Unavailable(format!("mmap stream: {e}")))?;

            Ok(Self {
                stream,
                width,
                height,
            })
        }
    }

    impl CameraCapture for V4lCamera {
        fn grab(&mut self) -> Result<OwnedRgbFrame, CaptureError> {
            let (buf, _meta) = self
                .stream
                .next()
                .map_err(|e: io::Error| CaptureError::Failed(format!("dqbuf: {e}")))?;
            let rgb = yuyv_to_rgb(buf, self.width, self.height)?;
            Ok(OwnedRgbFrame {
                width: self.width,
                height: self.height,
                data: rgb,
            })
        }

        fn frame_size(&self) -> (u32, u32) {
            (self.width, self.height)
        }
    }
}

#[cfg(feature = "camera")]
pub use v4l_backend::V4lCamera;

#[cfg(not(feature = "camera"))]
pub struct V4lCamera;

#[cfg(not(feature = "camera"))]
impl V4lCamera {
    pub fn open(_index: u32) -> Result<Self, CaptureError> {
        Err(CaptureError::Unavailable(
            "rebuild with `--features camera` (V4L2)".into(),
        ))
    }
}

#[cfg(not(feature = "camera"))]
impl CameraCapture for V4lCamera {
    fn grab(&mut self) -> Result<OwnedRgbFrame, CaptureError> {
        Err(CaptureError::Unavailable("camera feature disabled".into()))
    }
    fn frame_size(&self) -> (u32, u32) {
        (0, 0)
    }
}
