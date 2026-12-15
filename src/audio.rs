//! PulseAudio/PipeWire audio playback sink via `paplay`.
//!
//! Uses `paplay` (from `pulseaudio-utils`) so the static musl binary needs no
//! C audio library linking and automatically routes through PipeWire inside
//! the Gh0st OS sandbox (internal speaker, 3.5 mm jack, and Bluetooth audio).

use crate::dsp::AUDIO_RATE;
use std::io::Write;
use std::process::{Child, ChildStdin, Command, Stdio};

pub struct AudioSink {
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    enabled: bool,
}

impl AudioSink {
    pub fn open(enabled: bool) -> Self {
        if !enabled {
            return Self {
                child: None,
                stdin: None,
                enabled: false,
            };
        }
        match Self::spawn_paplay() {
            Some((child, stdin)) => Self {
                child: Some(child),
                stdin: Some(stdin),
                enabled: true,
            },
            None => Self {
                child: None,
                stdin: None,
                enabled: false,
            },
        }
    }

    fn spawn_paplay() -> Option<(Child, ChildStdin)> {
        let mut child = Command::new("paplay")
            .args([
                "--raw",
                "--format=s16le",
                &format!("--rate={AUDIO_RATE}"),
                "--channels=1",
                "--latency-msec=80",
                "--client-name=airseek",
                "--stream-name=AirSeek",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        let stdin = child.stdin.take()?;
        Some((child, stdin))
    }

    pub fn write_pcm(&mut self, samples: &[i16]) {
        if !self.enabled || samples.is_empty() {
            return;
        }
        let bytes = unsafe {
            std::slice::from_raw_parts(samples.as_ptr().cast::<u8>(), samples.len() * 2)
        };
        if let Some(stdin) = self.stdin.as_mut()
            && stdin.write_all(bytes).is_err()
        {
            self.stop();
        }
    }

    pub fn stop(&mut self) {
        self.stdin.take();
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for AudioSink {
    fn drop(&mut self) {
        self.stop();
    }
}
