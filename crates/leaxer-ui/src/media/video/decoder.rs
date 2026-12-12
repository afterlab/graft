//! The decode thread: one ffmpeg child per running decode, scaling to display size and writing BGRA
//! frames to a pipe; a thread reads whole frames into a bounded ring (a channel of [`RING_FRAMES`])
//! that the player drains by its clock. Dropping the [`Decoder`] kills the child and ends the thread.

use std::{
    io::Read,
    path::{Path, PathBuf},
    process::{Child, ChildStderr, ChildStdout, Stdio},
    sync::{Arc, Mutex, PoisonError},
};

use crate::media::{MediaError, ffmpeg, pool};

/// Decoded frames buffered ahead of the clock.
pub const RING_FRAMES: usize = 6;

/// One frame in the GPU's byte order (BGRA, premultiplication not needed: video is opaque).
pub struct DecodedFrame {
    pub index: u64,
    pub pts: f64,
    pub width: u32,
    pub height: u32,
    pub bgra: Vec<u8>,
}

pub enum DecoderMsg {
    Frame(DecodedFrame),
    /// The decode reached the end of the clip (Ok) or failed.
    End(Result<(), MediaError>),
}

/// What to decode: from frame `start` at the source rate, scaled to `size`, at most `limit` frames.
#[derive(Clone, Debug)]
pub struct DecodeRequest {
    pub path: PathBuf,
    pub start: u64,
    pub fps: f64,
    pub size: (u32, u32),
    pub limit: Option<u64>,
}

/// A running decode. Frames arrive in order through [`Decoder::try_next`].
///
/// Frame buffers are allocated by the owner's thread (the UI thread) and handed to the reader through
/// `empty`: the reader runs on a pool worker, and buffers it allocated itself would land in that
/// worker's allocator arena, so every restart (seek, loop) on another worker would grow the process.
pub struct Decoder {
    pub request: DecodeRequest,
    rx: async_channel::Receiver<DecoderMsg>,
    empty: async_channel::Sender<Vec<u8>>,
    child: Arc<Mutex<Option<Child>>>,
}

/// Start ffmpeg for `request`: raw BGRA frames on stdout, errors on stderr.
fn start(request: &DecodeRequest) -> Result<(Child, ChildStdout, ChildStderr), MediaError> {
    let paths = ffmpeg::ffmpeg()?;
    let (w, h) = request.size;
    let mut cmd = ffmpeg::ffmpeg_command(&paths);
    if request.start > 0 {
        // Half a frame early, so the frame whose timestamp was rounded down is still the first out.
        cmd.arg("-ss")
            .arg(format!("{:.6}", (request.start as f64 - 0.5) / request.fps));
    }
    cmd.arg("-i").arg(ffmpeg::file_arg(&request.path));
    cmd.args(["-map", "0:v:0", "-an", "-sn", "-dn"]);
    cmd.arg("-vf")
        .arg(format!("scale={w}:{h}:flags=bilinear,format=bgra"));
    if let Some(n) = request.limit {
        cmd.arg("-frames:v").arg(n.to_string());
    }
    cmd.args(["-f", "rawvideo", "-pix_fmt", "bgra", "pipe:1"]);
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| MediaError::Spawn {
            tool: "ffmpeg",
            reason: e.to_string(),
        })?;
    let (Some(stdout), Some(stderr)) = (child.stdout.take(), child.stderr.take()) else {
        let _ = child.kill();
        let _ = child.wait();
        return Err(MediaError::Spawn {
            tool: "ffmpeg",
            reason: "no pipes".into(),
        });
    };
    Ok((child, stdout, stderr))
}

impl Decoder {
    /// Start a playback decode; a media worker reads its frames into the ring.
    pub fn spawn(request: DecodeRequest) -> Result<Self, MediaError> {
        let (child, stdout, stderr) = start(&request)?;
        let (tx, rx) = async_channel::bounded(RING_FRAMES);
        // One buffer per ring slot, one being filled, one in flight.
        let (empty, empty_rx) = async_channel::bounded(RING_FRAMES + 2);
        for _ in 0..RING_FRAMES + 2 {
            let _ = empty.try_send(frame_buffer(request.size));
        }
        let child = Arc::new(Mutex::new(Some(child)));
        let thread_child = child.clone();
        let req = request.clone();
        let started = pool::run(move || {
            let end = read_frames(stdout, &req, &tx, &empty_rx);
            let status = thread_child
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take()
                .map(|mut c| c.wait());
            let end = end.and_then(|()| match status {
                Some(Ok(s)) if !s.success() && !tx.is_closed() => Err(MediaError::Failed {
                    tool: "ffmpeg",
                    stderr: read_tail(stderr),
                }),
                _ => Ok(()),
            });
            let _ = tx.send_blocking(DecoderMsg::End(end));
        });
        let decoder = Self {
            request,
            rx,
            empty,
            child,
        };
        started.map(|()| decoder)
    }

    /// The next message if one is ready (never blocks). Each frame taken is replaced by a fresh
    /// buffer allocated here, on the caller's thread.
    pub fn try_next(&self) -> Option<DecoderMsg> {
        let msg = self.rx.try_recv().ok()?;
        if matches!(msg, DecoderMsg::Frame(_)) {
            let _ = self.empty.try_send(frame_buffer(self.request.size));
        }
        Some(msg)
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        self.rx.close();
        self.empty.close();
        if let Some(child) = self
            .child
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_mut()
        {
            let _ = child.kill();
        }
    }
}

fn read_frames(
    mut out: impl Read,
    req: &DecodeRequest,
    tx: &async_channel::Sender<DecoderMsg>,
    empty: &async_channel::Receiver<Vec<u8>>,
) -> Result<(), MediaError> {
    let (w, h) = req.size;
    for n in 0.. {
        let Ok(mut bgra) = empty.recv_blocking() else {
            return Ok(()); // the player dropped the decoder
        };
        if !read_full(&mut out, &mut bgra) {
            return Ok(());
        }
        let index = req.start + n;
        let frame = DecodedFrame {
            index,
            pts: index as f64 / req.fps,
            width: w,
            height: h,
            bgra,
        };
        if tx.send_blocking(DecoderMsg::Frame(frame)).is_err() {
            return Ok(()); // the player dropped the decoder
        }
    }
    Ok(())
}

/// A zeroed BGRA buffer for one frame of `(w, h)`.
pub fn frame_buffer((w, h): (u32, u32)) -> Vec<u8> {
    vec![0u8; w as usize * h as usize * 4]
}

/// Fill `buf` completely; `false` at end of stream (a partial last frame is dropped).
fn read_full(out: &mut impl Read, buf: &mut [u8]) -> bool {
    let mut filled = 0;
    while filled < buf.len() {
        match out.read(&mut buf[filled..]) {
            Ok(0) | Err(_) => return false,
            Ok(n) => filled += n,
        }
    }
    true
}

fn read_tail(mut err: impl Read) -> String {
    const MAX_STDERR: u64 = 16 << 10;
    let mut text = String::new();
    let _ = (&mut err).take(MAX_STDERR).read_to_string(&mut text);
    text
}

/// Decode the single frame `index` into `bgra` (a [`frame_buffer`] of the decode size) synchronously,
/// reading in the calling thread (call off the UI thread).
pub fn decode_one(
    path: &Path,
    index: u64,
    fps: f64,
    size: (u32, u32),
    mut bgra: Vec<u8>,
) -> Result<DecodedFrame, MediaError> {
    bgra.resize(size.0 as usize * size.1 as usize * 4, 0);
    let request = DecodeRequest {
        path: path.to_path_buf(),
        start: index,
        fps,
        size,
        limit: Some(1),
    };
    let (mut child, mut stdout, stderr) = start(&request)?;
    let complete = read_full(&mut stdout, &mut bgra);
    drop(stdout);
    let status = child.wait().map_err(|e| MediaError::Spawn {
        tool: "ffmpeg",
        reason: e.to_string(),
    })?;
    match (complete, status.success()) {
        (true, _) => Ok(DecodedFrame {
            index,
            pts: index as f64 / fps,
            width: size.0,
            height: size.1,
            bgra,
        }),
        (false, false) => Err(MediaError::Failed {
            tool: "ffmpeg",
            stderr: read_tail(stderr),
        }),
        (false, true) => Err(MediaError::Unsupported(format!(
            "no frame at index {index}"
        ))),
    }
}
