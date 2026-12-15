//! SDR I/Q source abstraction.
//!
//! Backends:
//! - `RtlLocal`: spawns `/usr/bin/rtl_tcp` on loopback (127.0.0.1) so we get
//!   full `librtlsdr0` 2.0.2 hardware support (RTL-SDR V3/V4, R820T2, etc.)
//!   from a pure-Rust static musl binary, inside the Gh0st OS sandbox!
//! - `RtlTcp`: connects to an external `rtl_tcp` server (e.g. PC / remote host).
//! - `Mock`: realistic synthetic VHF Airband I/Q stream for offline `--sim` tests.

use crate::dsp::SAMPLE_RATE;
use std::f32::consts::PI;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

const CMD_SET_FREQ: u8 = 0x01;
const CMD_SET_SAMPLE_RATE: u8 = 0x02;
const CMD_SET_GAIN_MODE: u8 = 0x03;
const CMD_SET_GAIN: u8 = 0x04;
const CMD_SET_RTL_AGC: u8 = 0x08;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SourceKind {
    UsbRtlSdr,
    #[allow(dead_code)]
    RemoteTcp(String),
    DemoSim,
}

impl SourceKind {
    pub fn label(&self) -> &str {
        match self {
            Self::UsbRtlSdr => "USB RTL-SDR",
            Self::RemoteTcp(_) => "rtl_tcp",
            Self::DemoSim => "Demo Sim",
        }
    }
}

pub trait SdrStream: Send {
    fn tuner_name(&self) -> &str;
    fn set_freq(&mut self, center_hz: u32) -> io::Result<()>;
    fn set_gain(&mut self, tenths_db: Option<u32>) -> io::Result<()>;
    fn read_exact(&mut self, buf: &mut [u8]) -> io::Result<()>;
    /// Discard buffered I/Q samples after retuning so stale frequency data isn't analyzed.
    fn flush_after_tune(&mut self, bytes: usize) -> io::Result<()> {
        let mut scratch = [0u8; 8192];
        let mut left = bytes;
        while left > 0 {
            let chunk = left.min(scratch.len());
            self.read_exact(&mut scratch[..chunk])?;
            left -= chunk;
        }
        Ok(())
    }
}

pub fn open_source(kind: &SourceKind) -> io::Result<Box<dyn SdrStream>> {
    match kind {
        SourceKind::UsbRtlSdr => Ok(Box::new(RtlTcpStream::spawn_local()?)),
        SourceKind::RemoteTcp(addr) => Ok(Box::new(RtlTcpStream::connect(addr, None)?)),
        SourceKind::DemoSim => Ok(Box::new(MockSdrStream::new())),
    }
}

pub struct RtlTcpStream {
    child: Option<Child>,
    stream: TcpStream,
    tuner: String,
}

impl RtlTcpStream {
    fn spawn_local() -> io::Result<Self> {
        // Pick a free ephemeral loopback port.
        let port = {
            let listener = TcpListener::bind("127.0.0.1:0")?;
            listener.local_addr()?.port()
        };

        let mut child = Command::new("rtl_tcp")
            .args([
                "-a",
                "127.0.0.1",
                "-p",
                &port.to_string(),
                "-s",
                &SAMPLE_RATE.to_string(),
                "-b",
                "8",
                "-n",
                "24",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| io::Error::new(e.kind(), format!("rtl_tcp not available: {e}")))?;

        let addr = format!("127.0.0.1:{port}");
        let deadline = Instant::now() + Duration::from_millis(2500);
        loop {
            if let Ok(Some(status)) = child.try_wait() {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("No RTL-SDR found (rtl_tcp exit {status})"),
                ));
            }
            match TcpStream::connect(&addr) {
                Ok(stream) => {
                    return Self::from_stream(stream, Some(child));
                }
                Err(_) if Instant::now() < deadline => {
                    thread::sleep(Duration::from_millis(40));
                }
                Err(e) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(io::Error::new(
                        e.kind(),
                        format!("RTL-SDR connect timeout: {e}"),
                    ));
                }
            }
        }
    }

    fn connect(addr: &str, child: Option<Child>) -> io::Result<Self> {
        let stream = TcpStream::connect(addr)?;
        Self::from_stream(stream, child)
    }

    fn from_stream(mut stream: TcpStream, mut child: Option<Child>) -> io::Result<Self> {
        stream.set_nodelay(true).ok();
        stream.set_read_timeout(Some(Duration::from_secs(3))).ok();
        stream.set_write_timeout(Some(Duration::from_secs(2))).ok();

        let mut hdr = [0u8; 12];
        if let Err(e) = stream.read_exact(&mut hdr) {
            if let Some(c) = child.as_mut() {
                let _ = c.kill();
                let _ = c.wait();
            }
            return Err(io::Error::new(e.kind(), format!("rtl_tcp header error: {e}")));
        }
        if &hdr[0..4] != b"RTL0" {
            if let Some(c) = child.as_mut() {
                let _ = c.kill();
                let _ = c.wait();
            }
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Unexpected rtl_tcp magic",
            ));
        }

        let tuner_id = u32::from_be_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
        let tuner = match tuner_id {
            1 => "E4000",
            2 => "FC0012",
            3 => "FC0013",
            4 => "FC2580",
            5 => "R820T",
            6 => "R828D",
            _ => "RTL-SDR",
        }
        .to_string();

        let mut this = Self {
            child,
            stream,
            tuner,
        };
        this.send_cmd(CMD_SET_SAMPLE_RATE, SAMPLE_RATE)?;
        this.send_cmd(CMD_SET_RTL_AGC, 1)?;
        Ok(this)
    }

    fn send_cmd(&mut self, cmd: u8, param: u32) -> io::Result<()> {
        let mut pkt = [0u8; 5];
        pkt[0] = cmd;
        pkt[1..5].copy_from_slice(&param.to_be_bytes());
        self.stream.write_all(&pkt)
    }
}

impl SdrStream for RtlTcpStream {
    fn tuner_name(&self) -> &str {
        &self.tuner
    }

    fn set_freq(&mut self, center_hz: u32) -> io::Result<()> {
        self.send_cmd(CMD_SET_FREQ, center_hz)
    }

    fn set_gain(&mut self, tenths_db: Option<u32>) -> io::Result<()> {
        match tenths_db {
            None => {
                self.send_cmd(CMD_SET_GAIN_MODE, 0)?;
                self.send_cmd(CMD_SET_RTL_AGC, 1)
            }
            Some(g) => {
                self.send_cmd(CMD_SET_GAIN_MODE, 1)?;
                self.send_cmd(CMD_SET_RTL_AGC, 0)?;
                self.send_cmd(CMD_SET_GAIN, g)
            }
        }
    }

    fn read_exact(&mut self, buf: &mut [u8]) -> io::Result<()> {
        self.stream.read_exact(buf)
    }
}

impl Drop for RtlTcpStream {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// Synthetic VHF Airband I/Q source with simulated AM carriers & noise.
pub struct MockSdrStream {
    center_hz: u32,
    sample_idx: u64,
    rng: u64,
}

struct MockSignal {
    freq_hz: u32,
    strength: f32,
    audio_hz: f32,
}

const MOCK_SIGNALS: &[MockSignal] = &[
    // Airband (EBAW / EBBR)
    MockSignal { freq_hz: 118_250_000, strength: 0.32, audio_hz: 620.0 },
    MockSignal { freq_hz: 118_600_000, strength: 0.40, audio_hz: 780.0 },
    MockSignal { freq_hz: 121_500_000, strength: 0.36, audio_hz: 880.0 },
    MockSignal { freq_hz: 124_200_000, strength: 0.30, audio_hz: 520.0 },
    MockSignal { freq_hz: 135_200_000, strength: 0.44, audio_hz: 700.0 },
    // FM Broadcast
    MockSignal { freq_hz: 97_500_000, strength: 0.48, audio_hz: 440.0 },
    MockSignal { freq_hz: 100_900_000, strength: 0.42, audio_hz: 580.0 },
    // 2m Amateur (ON0AN Antwerp + Calling)
    MockSignal { freq_hz: 145_500_000, strength: 0.35, audio_hz: 660.0 },
    MockSignal { freq_hz: 145_762_500, strength: 0.45, audio_hz: 820.0 },
    // Marine VHF (Ch 16)
    MockSignal { freq_hz: 156_800_000, strength: 0.40, audio_hz: 740.0 },
    // PMR446 Ch 1
    MockSignal { freq_hz: 446_006_250, strength: 0.38, audio_hz: 600.0 },
];

impl MockSdrStream {
    pub fn new() -> Self {
        Self {
            center_hz: 121_500_000 - crate::dsp::LO_OFFSET_HZ,
            sample_idx: 0,
            rng: 0x1234_5678_9abc_def0,
        }
    }

    #[inline]
    fn next_noise(&mut self) -> f32 {
        // Xorshift64 -> [-1.0, 1.0]
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng = x;
        ((x >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }
}

impl SdrStream for MockSdrStream {
    fn tuner_name(&self) -> &str {
        "DemoSim"
    }

    fn set_freq(&mut self, center_hz: u32) -> io::Result<()> {
        self.center_hz = center_hz;
        Ok(())
    }

    fn set_gain(&mut self, _tenths_db: Option<u32>) -> io::Result<()> {
        Ok(())
    }

    fn flush_after_tune(&mut self, _bytes: usize) -> io::Result<()> {
        Ok(())
    }

    fn read_exact(&mut self, buf: &mut [u8]) -> io::Result<()> {
        let n_samples = buf.len() / 2;
        let half_bw = (SAMPLE_RATE / 2) as i64;
        let center = self.center_hz as i64;

        // Collect simulated signals falling inside this capture window.
        let mut active: [(f32, f32, f32); 4] = [(0.0, 0.0, 0.0); 4];
        let mut active_len = 0usize;
        for sig in MOCK_SIGNALS {
            let delta = sig.freq_hz as i64 - center;
            if delta.abs() < half_bw - 20_000 && active_len < active.len() {
                let omega = 2.0 * PI * (delta as f32) / SAMPLE_RATE as f32;
                let audio_omega = 2.0 * PI * sig.audio_hz / SAMPLE_RATE as f32;
                active[active_len] = (omega, sig.strength, audio_omega);
                active_len += 1;
            }
        }

        let start = self.sample_idx;
        for i in 0..n_samples {
            let k = (start + i as u64) as f32;
            let mut re = self.next_noise() * 0.04;
            let mut im = self.next_noise() * 0.04;
            for &(omega, strength, audio_omega) in &active[..active_len] {
                // Syllabic speech-like modulation (4 Hz syllables + dual formants) so VAD verifies it cleanly.
                let t_sec = k / SAMPLE_RATE as f32;
                let syll = 0.5 + 0.5 * (2.0 * PI * 4.0 * t_sec).sin();
                let voice = 0.55 * (audio_omega * k).sin() + 0.35 * (audio_omega * 1.9 * k).sin();
                let env = strength * (1.0 + 0.72 * syll * syll * voice);
                let ph = omega * k;
                re += env * ph.cos();
                im += env * ph.sin();
            }
            buf[i * 2] = (127.5 + re * 120.0).clamp(0.0, 255.0) as u8;
            buf[i * 2 + 1] = (127.5 + im * 120.0).clamp(0.0, 255.0) as u8;
        }
        self.sample_idx = self.sample_idx.wrapping_add(n_samples as u64);

        // Pace mock stream roughly to real time (~16 ms per 32 KB).
        let ms = ((n_samples as u64) * 1000 / SAMPLE_RATE as u64).clamp(1, 25);
        thread::sleep(Duration::from_millis(ms));
        Ok(())
    }
}
