//! Moments of a film, by ffmpeg.

use super::pixels::{self, Pixels};
use graft_core::types::process::hide_console;
use std::{
    ffi::OsString,
    io::Read,
    path::Path,
    process::{Command, Stdio},
    time::{Duration, Instant},
};

const PATIENCE: Duration = Duration::from_secs(30);
/// One picture of a film, packed, and what ffmpeg says of a file.
const MOST: u64 = 256 << 20;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Film {
    /// None: the file does not say.
    pub seconds: Option<f64>,
    pub fps: Option<f64>,
}

/// How long it is, in ffmpeg's words about the file.
pub(super) fn about(ffmpeg: &Path, file: &Path) -> Result<Film, String> {
    let mut cmd = Command::new(ffmpeg);
    cmd.args([
        "-nostdin",
        "-hide_banner",
        "-protocol_whitelist",
        "file",
        "-i",
    ])
    .arg(plain(file));
    // It ends with an error, since nothing is to be made of it.
    let (_, said) = run(cmd, Stream::Errors)?;
    let said = String::from_utf8_lossy(&said);
    if !said.contains("Video:") {
        return Err("it has no picture that ffmpeg can read".into());
    }
    Ok(read(&said))
}

fn read(said: &str) -> Film {
    let seconds = said.split("Duration: ").nth(1).and_then(|rest| {
        let clock = rest.split(',').next()?;
        let mut parts = clock.trim().split(':').map(|p| p.parse::<f64>().ok());
        let (h, m, s) = (parts.next()??, parts.next()??, parts.next()??);
        Some(h * 3600.0 + m * 60.0 + s)
    });
    let video = said.split("Video:").nth(1).and_then(|v| v.lines().next());
    let fps = video.and_then(|v| {
        let before = v.split(" fps").next().filter(|b| b.len() < v.len())?;
        before.rsplit([' ', ',']).next()?.parse().ok()
    });
    Film {
        seconds: seconds.filter(|s| *s > 0.0),
        fps: fps.filter(|f: &f64| *f > 0.0),
    }
}

/// `n` moments spread over the film, the first and the last picture with them.
pub(super) fn moments(film: Film, n: usize) -> Vec<f64> {
    let Some(seconds) = film.seconds else {
        return vec![0.0];
    };
    let frame = 1.0 / film.fps.unwrap_or(24.0);
    let last = (seconds - 1.5 * frame).max(0.0);
    let n = n.min((seconds / frame).ceil() as usize).max(1);
    match n {
        1 => vec![last / 2.0],
        n => (0..n).map(|i| last * i as f64 / (n - 1) as f64).collect(),
    }
}

/// The picture at `at` seconds.
pub(super) fn picture(ffmpeg: &Path, file: &Path, at: f64) -> Result<Pixels, String> {
    // The sound can go on after the last picture.
    for back in [0.0, 0.1, 0.5, 1.5] {
        let mut cmd = Command::new(ffmpeg);
        cmd.args(["-v", "error", "-nostdin", "-protocol_whitelist", "file"])
            .args(["-ss", &format!("{:.3}", (at - back).max(0.0))])
            .arg("-i")
            .arg(plain(file))
            .args(["-frames:v", "1", "-an", "-sn", "-dn"])
            .args(["-f", "image2pipe", "-c:v", "png", "-"]);
        let (well, png) = run(cmd, Stream::Out)?;
        if well && !png.is_empty() {
            return pixels::decode(std::io::Cursor::new(png));
        }
        if at - back <= 0.0 {
            break;
        }
    }
    Err(format!("ffmpeg gives no picture at {at:.2} s"))
}

/// ffmpeg reads `file:` as a path whatever the name looks like (`-x`, `concat:`).
fn plain(path: &Path) -> OsString {
    let mut arg = OsString::from("file:");
    arg.push(path);
    arg
}

#[derive(Clone, Copy, PartialEq)]
enum Stream {
    Out,
    Errors,
}

/// Whether it ended well, and what it wrote.
fn run(mut cmd: Command, stream: Stream) -> Result<(bool, Vec<u8>), String> {
    hide_console(&mut cmd);
    let pipe = |of: Stream| match of == stream {
        true => Stdio::piped(),
        false => Stdio::null(),
    };
    let child = cmd
        .stdin(Stdio::null())
        .stdout(pipe(Stream::Out))
        .stderr(pipe(Stream::Errors))
        .spawn();
    let mut child = child.map_err(|e| format!("ffmpeg does not start: {e}"))?;
    let out: Option<Box<dyn Read + Send>> = match stream {
        Stream::Out => child.stdout.take().map(|o| Box::new(o) as _),
        Stream::Errors => child.stderr.take().map(|o| Box::new(o) as _),
    };
    let reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        let read = out.map(|o| o.take(MOST).read_to_end(&mut bytes));
        read.transpose().map(|_| bytes)
    });
    let start = Instant::now();
    let ended = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Ok(status.success()),
            Ok(None) if start.elapsed() < PATIENCE => {
                std::thread::sleep(Duration::from_millis(5));
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                break Err("ffmpeg took too long".to_owned());
            }
        }
    };
    let bytes = reader.join().map_err(|_| "ffmpeg cannot be read")?;
    Ok((ended?, bytes.map_err(|e| e.to_string())?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_length_is_read_from_what_ffmpeg_says() {
        let said = "Input #0, mov, from 'file:a.mp4':\n  Duration: 00:01:05.04, start: 0.000000, bitrate: 9 kb/s\n  \
            Stream #0:0[0x1](und): Video: h264 (High), yuv420p(progressive), 1280x720 [SAR 1:1 DAR 16:9], 7 kb/s, 23.98 fps, 24 tbr\n";
        let film = read(said);
        assert_eq!(film.fps, Some(23.98));
        assert!((film.seconds.unwrap() - 65.04).abs() < 1e-9);
        assert_eq!(
            read("  Duration: N/A, start: 0\n Video: vp9, 64x64"),
            Film::default()
        );
    }

    #[test]
    fn the_moments_have_both_ends() {
        let film = |seconds, fps| Film {
            seconds: Some(seconds),
            fps: Some(fps),
        };
        let all = moments(film(5.0, 10.0), 6);
        assert_eq!(all.len(), 6);
        assert_eq!(all[0], 0.0);
        assert!((all[5] - 4.85).abs() < 1e-9);
        // No picture twice in a very short one.
        assert_eq!(moments(film(0.2, 10.0), 6).len(), 2);
        assert_eq!(moments(Film::default(), 6), [0.0]);
    }
}
