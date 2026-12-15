//! Real-time multi-mode SDR DSP pipeline (AM, NFM, WFM) + Voice Activity Detector (VAD)
//! optimized for ARM Cortex-A53.
//!
//! All modes share:
//! - Input: unsigned 8-bit I/Q at 1,024,000 Hz.
//! - LO offset: RTL-SDR tuned to `target_freq - 256,000 Hz` (+Fs/4), shifted to
//!   baseband with a zero-multiply 4-state cycle that rejects the DC spike.
//! - Output: 16,000 Hz mono `i16` PCM.
//! - VAD: distinguishes real human speech (300–2500 Hz, syllabic dynamics, clear
//!   voice-to-hiss ratio) from white noise/hiss, dead unmodulated carriers,
//!   50/100 Hz hum, and high-pitched chirps/birdies.

use crate::bandplan::Modulation;
use std::f32::consts::PI;

pub const SAMPLE_RATE: u32 = 1_024_000;
pub const LO_OFFSET_HZ: u32 = SAMPLE_RATE / 4; // 256,000 Hz
pub const AUDIO_RATE: u32 = SAMPLE_RATE / 64; // 16,000 Hz

const NARROW_STAGE1_DECIM: usize = 16; // 1,024 kHz -> 64 kHz
const WFM_STAGE1_DECIM: usize = 4; // 1,024 kHz -> 256 kHz
const WFM_AUDIO_DECIM: usize = 16; // 256 kHz -> 16 kHz
const NARROW_TAPS: usize = 23;
const WFM_TAPS: usize = 11;

fn design_lpf<const N: usize>(cutoff_hz: f32, sample_rate_hz: f32) -> [f32; N] {
    let mut coeffs = [0.0f32; N];
    let fc = cutoff_hz / sample_rate_hz;
    let mid = (N - 1) as f32 * 0.5;
    let mut sum = 0.0f32;
    for (n, c) in coeffs.iter_mut().enumerate() {
        let x = n as f32 - mid;
        let sinc = if x.abs() < 1e-6 {
            2.0 * fc
        } else {
            (2.0 * PI * fc * x).sin() / (PI * x)
        };
        let win = 0.5 * (1.0 - (2.0 * PI * n as f32 / (N - 1) as f32).cos());
        *c = sinc * win;
        sum += *c;
    }
    if sum > 0.0 {
        for c in &mut coeffs {
            *c /= sum;
        }
    }
    coeffs
}

/// 38 standard EIA CTCSS sub-tones (67.0 – 250.3 Hz) for PMR446 / 2m / 70cm / Marine NFM.
const CTCSS_TONES: &[f32] = &[
    67.0, 71.9, 74.4, 77.0, 79.7, 82.5, 85.4, 88.5, 91.5, 94.8, 97.4,
    100.0, 103.5, 107.2, 110.9, 114.8, 118.8, 123.0, 127.3, 131.8, 136.5,
    141.3, 146.2, 151.4, 156.7, 162.2, 167.9, 173.8, 179.9, 186.2, 192.8,
    203.5, 210.7, 218.1, 225.7, 233.6, 241.8, 250.3,
];

fn detect_ctcss_2khz(samples: &[f32]) -> Option<f32> {
    let n = samples.len();
    if n < 256 {
        return None;
    }
    let mean = samples.iter().sum::<f32>() / n as f32;
    let mut win_s = [0.0f32; 512];
    let len = n.min(512);
    for (i, dst) in win_s.iter_mut().take(len).enumerate() {
        let w = 0.5 * (1.0 - (2.0 * PI * i as f32 / (len - 1) as f32).cos());
        *dst = (samples[i] - mean) * w;
    }
    let mut powers = [0.0f32; 38];
    let mut best_i = 0usize;
    let mut best_p = 0.0f32;
    for (ti, &hz) in CTCSS_TONES.iter().enumerate() {
        let w = 2.0 * PI * hz / 2000.0;
        let coeff = 2.0 * w.cos();
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        for &x in &win_s[..len] {
            let s0 = x + coeff * s1 - s2;
            s2 = s1;
            s1 = s0;
        }
        let p = (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0);
        powers[ti] = p;
        if p > best_p {
            best_p = p;
            best_i = ti;
        }
    }
    let mut sorted = powers;
    sorted.sort_by(|a, b| a.total_cmp(b));
    let med = sorted[sorted.len() / 2].max(1e-12);
    let snr_db = 10.0 * (best_p / med).max(1e-6).log10();
    if snr_db >= 9.5 && best_p > 1e-4 {
        Some(CTCSS_TONES[best_i])
    } else {
        None
    }
}

/// Metrics returned for each processed I/Q block (~16 ms = 256 audio samples).
#[derive(Debug, Clone, Copy, Default)]
pub struct DemodFrame {
    #[allow(dead_code)]
    pub rssi_db: f32,
    pub voice_detected: bool,
    #[allow(dead_code)]
    pub voice_ratio: f32,
    pub ctcss_hz: Option<f32>,
}

/// Lightweight 16 kHz speech vs noise/chirp/dead-carrier detector.
struct VoiceDetector {
    // 1-pole LPF (~3.0 kHz) for voice band (300–2800 Hz)
    v_lp: f32,
    // First-difference state for high-band hiss/chirp energy (4–8 kHz)
    h_prev_x: f32,
    // Zero-crossing tracker on voice band
    prev_v: f32,
    // Rolling 16-frame (~256 ms) voice RMS history for syllabic dynamics check
    rms_hist: [f32; 16],
    hist_pos: usize,
    hist_len: usize,
    warmup: u8,
    // Consecutive voice-positive frame counter for smooth hysteresis
    voice_streak: u8,
}

impl VoiceDetector {
    fn new() -> Self {
        Self {
            v_lp: 0.0,
            h_prev_x: 0.0,
            prev_v: 0.0,
            rms_hist: [0.0; 16],
            hist_pos: 0,
            hist_len: 0,
            warmup: 0,
            voice_streak: 0,
        }
    }

    fn reset(&mut self) {
        self.v_lp = 0.0;
        self.h_prev_x = 0.0;
        self.prev_v = 0.0;
        self.rms_hist.fill(0.0);
        self.hist_pos = 0;
        self.hist_len = 0;
        self.warmup = 0;
        self.voice_streak = 0;
    }

    /// Analyze a 16 kHz DC-blocked raw demodulated audio frame (before voice LPF/AGC).
    /// - For AM: `am_carrier_env` is `Some(mean_envelope)` so we verify true AM modulation depth.
    /// - For NFM: `am_carrier_env` is `None` and `raw_samples` is normalized FM discriminator output.
    fn analyze(&mut self, raw_samples: &[f32], am_carrier_env: Option<f32>) -> (bool, f32) {
        if raw_samples.is_empty() {
            return (false, 0.0);
        }

        // Voice band 1-pole LPF @ ~3.0 kHz (at 16 kHz): preserves 300–2600 Hz speech formants
        const V_ALPHA: f32 = 0.65;

        let mut v_sq = 0.0f32;
        let mut h_sq = 0.0f32;
        let mut zc = 0u32;

        for &x in raw_samples {
            self.v_lp += V_ALPHA * (x - self.v_lp);
            let v = self.v_lp;

            // First-difference high-band (4–8 kHz) cleanly separated from voice formants
            let h = 0.5 * (x - self.h_prev_x);
            self.h_prev_x = x;

            v_sq += v * v;
            h_sq += h * h;

            if (v >= 0.0) != (self.prev_v >= 0.0) {
                zc += 1;
            }
            self.prev_v = v;
        }

        let n = raw_samples.len() as f32;
        let v_rms = (v_sq / n).sqrt();
        let h_rms = (h_sq / n).sqrt();
        let vhr = v_rms / (h_rms + 1e-6);

        // Estimated zero-crossing frequency in Hz (2 crossings per cycle).
        let zcr_hz = (zc as f32 * 0.5) * (AUDIO_RATE as f32 / n);

        // Skip first 2 warmup frames so IIR startup transients don't fake syllabic variation.
        if self.warmup < 2 {
            self.warmup += 1;
            return (false, vhr);
        }

        // Push voice RMS into 256 ms rolling window to measure syllabic amplitude dynamics.
        self.rms_hist[self.hist_pos] = v_rms;
        self.hist_pos = (self.hist_pos + 1) % self.rms_hist.len();
        if self.hist_len < self.rms_hist.len() {
            self.hist_len += 1;
        }

        // 1. Modulation level check: reject dead unmodulated carriers / tiny idle floor.
        let level_ok = match am_carrier_env {
            Some(env) => {
                // AM modulation depth RMS: real aviation speech (even distant aircraft) is ~0.04..0.40;
                // dead carrier / USB birdie is < 0.02.
                env > 1e-4 && (v_rms / env) >= 0.035
            }
            None => {
                // NFM discriminator output RMS: dead carrier is < 0.008; speech is 0.015..0.25.
                v_rms >= 0.012
            }
        };

        // 2. Voice-to-Hiss Ratio check: white hiss is ~0.92, 4.5 kHz chirps are ~0.45,
        //    real noisy speech is ~1.7..6.0.
        let vhr_ok = vhr >= 1.45;

        // 3. Human speech ZCR band: rejects 50/100 Hz mains hum and high-pitched digital whines.
        let zcr_ok = (150.0..=3200.0).contains(&zcr_hz);

        // 4. Syllabic dynamics check (requires >= 8 frames = 128 ms of steady history):
        //    Pure steady tones / continuous birdies have flat RMS (max/min < 1.12);
        //    human speech fluctuates clearly between syllables and consonants.
        let dynamics_ok = if self.hist_len >= 8 {
            let slice = &self.rms_hist[..self.hist_len];
            let mut mn = f32::MAX;
            let mut mx = 0.0f32;
            for &val in slice {
                if val < mn {
                    mn = val;
                }
                if val > mx {
                    mx = val;
                }
            }
            mx > mn * 1.12
        } else {
            false
        };

        let frame_is_voice = level_ok && vhr_ok && zcr_ok && dynamics_ok;
        if frame_is_voice {
            self.voice_streak = self.voice_streak.saturating_add(1).min(12);
        } else {
            self.voice_streak = self.voice_streak.saturating_sub(1);
        }

        (self.voice_streak >= 2, vhr)
    }
}

pub struct RadioDemodulator {
    modulation: Modulation,

    // Shared Fs/4 shift state
    mix_phase: usize,
    acc_i: f32,
    acc_q: f32,
    acc_count: usize,

    // Narrowband (AM & NFM) 64 kHz FIR state
    am_coeffs: [f32; NARROW_TAPS],
    nfm_coeffs: [f32; NARROW_TAPS],
    nb_i: [f32; NARROW_TAPS],
    nb_q: [f32; NARROW_TAPS],
    nb_pos: usize,
    nb_decim_count: usize,

    // Wideband (WFM) 256 kHz FIR + decimator state
    wfm_coeffs: [f32; WFM_TAPS],
    wb_i: [f32; WFM_TAPS],
    wb_q: [f32; WFM_TAPS],
    wb_pos: usize,
    wfm_deemph: f32,
    wfm_audio_acc: f32,
    wfm_audio_count: usize,

    // FM polar discriminator state
    prev_i: f32,
    prev_q: f32,
    nfm_deemph: f32,
    nfm_audio_acc: f32,
    nfm_audio_count: usize,

    // Audio post-processing at 16 kHz
    prev_env: f32,
    dc_y: f32,
    audio_lp: f32,
    agc_gain: f32,
    squelch_env: f32,

    // Voice Activity Detector + reusable raw-audio scratch buffer
    vad: VoiceDetector,
    vad_buf: Vec<f32>,

    // Live CTCSS sub-tone detector (16 kHz -> 2 kHz decimator + 512-sample Goertzel)
    ctcss_acc: f32,
    ctcss_decim: usize,
    ctcss_buf: Vec<f32>,
    last_ctcss_hz: Option<f32>,
}

impl RadioDemodulator {
    pub fn new(modulation: Modulation) -> Self {
        Self {
            modulation,
            mix_phase: 0,
            acc_i: 0.0,
            acc_q: 0.0,
            acc_count: 0,
            am_coeffs: design_lpf::<NARROW_TAPS>(4_500.0, 64_000.0),
            nfm_coeffs: design_lpf::<NARROW_TAPS>(6_500.0, 64_000.0),
            nb_i: [0.0; NARROW_TAPS],
            nb_q: [0.0; NARROW_TAPS],
            nb_pos: 0,
            nb_decim_count: 0,
            wfm_coeffs: design_lpf::<WFM_TAPS>(95_000.0, 256_000.0),
            wb_i: [0.0; WFM_TAPS],
            wb_q: [0.0; WFM_TAPS],
            wb_pos: 0,
            wfm_deemph: 0.0,
            wfm_audio_acc: 0.0,
            wfm_audio_count: 0,
            prev_i: 1.0,
            prev_q: 0.0,
            nfm_deemph: 0.0,
            nfm_audio_acc: 0.0,
            nfm_audio_count: 0,
            prev_env: 0.0,
            dc_y: 0.0,
            audio_lp: 0.0,
            agc_gain: 4.0,
            squelch_env: 0.0,
            vad: VoiceDetector::new(),
            vad_buf: Vec::with_capacity(512),
            ctcss_acc: 0.0,
            ctcss_decim: 0,
            ctcss_buf: Vec::with_capacity(512),
            last_ctcss_hz: None,
        }
    }

    pub fn set_modulation(&mut self, modulation: Modulation) {
        if self.modulation != modulation {
            self.modulation = modulation;
            self.reset();
        }
    }

    pub fn reset(&mut self) {
        self.mix_phase = 0;
        self.acc_i = 0.0;
        self.acc_q = 0.0;
        self.acc_count = 0;
        self.nb_i.fill(0.0);
        self.nb_q.fill(0.0);
        self.nb_pos = 0;
        self.nb_decim_count = 0;
        self.wb_i.fill(0.0);
        self.wb_q.fill(0.0);
        self.wb_pos = 0;
        self.wfm_deemph = 0.0;
        self.wfm_audio_acc = 0.0;
        self.wfm_audio_count = 0;
        self.prev_i = 1.0;
        self.prev_q = 0.0;
        self.nfm_deemph = 0.0;
        self.nfm_audio_acc = 0.0;
        self.nfm_audio_count = 0;
        self.prev_env = 0.0;
        self.dc_y = 0.0;
        self.audio_lp = 0.0;
        self.agc_gain = 4.0;
        self.squelch_env = 0.0;
        self.vad.reset();
        self.vad_buf.clear();
        self.ctcss_acc = 0.0;
        self.ctcss_decim = 0;
        self.ctcss_buf.clear();
        self.last_ctcss_hz = None;
    }

    pub fn process_u8(
        &mut self,
        iq: &[u8],
        squelch_open: bool,
        pcm_out: &mut Vec<i16>,
    ) -> DemodFrame {
        match self.modulation {
            Modulation::Am => self.process_am(iq, squelch_open, pcm_out),
            Modulation::Nfm => self.process_nfm(iq, squelch_open, pcm_out),
            Modulation::Wfm => self.process_wfm(iq, squelch_open, pcm_out),
        }
    }

    #[inline]
    fn shift_fs4(&mut self, ri: f32, rq: f32) -> (f32, f32) {
        let out = match self.mix_phase & 3 {
            0 => (ri, rq),
            1 => (rq, -ri),
            2 => (-ri, -rq),
            _ => (-rq, ri),
        };
        self.mix_phase = self.mix_phase.wrapping_add(1);
        out
    }

    #[inline]
    fn step_squelch(&mut self, open: bool) -> f32 {
        const SQL_STEP: f32 = 1.0 / 80.0;
        if open {
            self.squelch_env = (self.squelch_env + SQL_STEP).min(1.0);
        } else {
            self.squelch_env = (self.squelch_env - SQL_STEP).max(0.0);
        }
        self.squelch_env
    }

    fn process_am(&mut self, iq: &[u8], squelch_open: bool, pcm_out: &mut Vec<i16>) -> DemodFrame {
        const INV_127: f32 = 1.0 / 127.5;
        const INV_S1: f32 = 1.0 / NARROW_STAGE1_DECIM as f32;
        const LP_ALPHA: f32 = 0.57;

        let mut pwr_sum = 0.0f32;
        let mut env_sum = 0.0f32;
        let mut pwr_count = 0usize;
        self.vad_buf.clear();

        for pair in iq.chunks_exact(2) {
            let (si, sq) = self.shift_fs4(
                (pair[0] as f32 - 127.5) * INV_127,
                (pair[1] as f32 - 127.5) * INV_127,
            );
            self.acc_i += si;
            self.acc_q += sq;
            self.acc_count += 1;
            if self.acc_count < NARROW_STAGE1_DECIM {
                continue;
            }

            self.nb_i[self.nb_pos] = self.acc_i * INV_S1;
            self.nb_q[self.nb_pos] = self.acc_q * INV_S1;
            self.nb_pos = (self.nb_pos + 1) % NARROW_TAPS;
            self.acc_i = 0.0;
            self.acc_q = 0.0;
            self.acc_count = 0;

            self.nb_decim_count += 1;
            if self.nb_decim_count < 4 {
                continue;
            }
            self.nb_decim_count = 0;

            let mut fi = 0.0f32;
            let mut fq = 0.0f32;
            let mut idx = self.nb_pos;
            for &coeff in &self.am_coeffs {
                idx = if idx == 0 { NARROW_TAPS - 1 } else { idx - 1 };
                fi += self.nb_i[idx] * coeff;
                fq += self.nb_q[idx] * coeff;
            }

            let mag2 = fi * fi + fq * fq;
            let env = mag2.sqrt();
            pwr_sum += mag2;
            env_sum += env;
            pwr_count += 1;

            // DC blocker (~220 Hz HPF): strips AM carrier DC and 50/100 Hz hum.
            let hp = env - self.prev_env + 0.915 * self.dc_y;
            self.prev_env = env;
            self.dc_y = hp;

            // Feed raw DC-blocked audio (before 3.4 kHz LPF) to VAD so it sees both voice & hiss bands!
            self.vad_buf.push(hp);

            self.audio_lp += LP_ALPHA * (hp - self.audio_lp);
            let voice = self.audio_lp;

            let abs_s = (voice * self.agc_gain).abs();
            if abs_s > 0.28 {
                self.agc_gain = (self.agc_gain * 0.992).max(0.25);
            } else {
                self.agc_gain = (self.agc_gain * 1.0004).min(60.0);
            }

            let gate = self.step_squelch(squelch_open);
            let out = (voice * self.agc_gain * 1.6).tanh() * gate * 24_000.0;
            pcm_out.push(out.clamp(-32_767.0, 32_767.0) as i16);
        }

        let mean_env = if pwr_count == 0 {
            0.0
        } else {
            env_sum / pwr_count as f32
        };
        let (voice_detected, voice_ratio) = self.vad.analyze(&self.vad_buf, Some(mean_env));
        let rssi_db = if pwr_count == 0 {
            -120.0
        } else {
            10.0 * (pwr_sum / pwr_count as f32).max(1e-12).log10()
        };
        DemodFrame {
            rssi_db,
            voice_detected,
            voice_ratio,
            ctcss_hz: None,
        }
    }

    fn process_nfm(&mut self, iq: &[u8], squelch_open: bool, pcm_out: &mut Vec<i16>) -> DemodFrame {
        const INV_127: f32 = 1.0 / 127.5;
        const INV_S1: f32 = 1.0 / NARROW_STAGE1_DECIM as f32;
        const DEEMPH_ALPHA: f32 = 0.38;
        const LP_ALPHA: f32 = 0.57;

        let mut pwr_sum = 0.0f32;
        let mut pwr_count = 0usize;
        self.vad_buf.clear();

        for pair in iq.chunks_exact(2) {
            let (si, sq) = self.shift_fs4(
                (pair[0] as f32 - 127.5) * INV_127,
                (pair[1] as f32 - 127.5) * INV_127,
            );
            self.acc_i += si;
            self.acc_q += sq;
            self.acc_count += 1;
            if self.acc_count < NARROW_STAGE1_DECIM {
                continue;
            }

            self.nb_i[self.nb_pos] = self.acc_i * INV_S1;
            self.nb_q[self.nb_pos] = self.acc_q * INV_S1;
            self.nb_pos = (self.nb_pos + 1) % NARROW_TAPS;
            self.acc_i = 0.0;
            self.acc_q = 0.0;
            self.acc_count = 0;

            self.nb_decim_count += 1;
            if self.nb_decim_count < 2 {
                continue;
            }
            self.nb_decim_count = 0;

            let mut fi = 0.0f32;
            let mut fq = 0.0f32;
            let mut idx = self.nb_pos;
            for &coeff in &self.nfm_coeffs {
                idx = if idx == 0 { NARROW_TAPS - 1 } else { idx - 1 };
                fi += self.nb_i[idx] * coeff;
                fq += self.nb_q[idx] * coeff;
            }

            let mag2 = fi * fi + fq * fq;
            pwr_sum += mag2;
            pwr_count += 1;

            let cross = fq * self.prev_i - fi * self.prev_q;
            let dot = fi * self.prev_i + fq * self.prev_q;
            self.prev_i = fi;
            self.prev_q = fq;
            let dphi = cross.atan2(dot) * (1.0 / PI);

            self.nfm_deemph += DEEMPH_ALPHA * (dphi - self.nfm_deemph);
            self.nfm_audio_acc += self.nfm_deemph;
            self.nfm_audio_count += 1;
            if self.nfm_audio_count < 2 {
                continue;
            }
            let sample_16k = self.nfm_audio_acc * 0.5;
            self.nfm_audio_acc = 0.0;
            self.nfm_audio_count = 0;

            // Feed raw pre-HPF discriminator audio to 2 kHz CTCSS sub-tone bank
            self.ctcss_acc += sample_16k;
            self.ctcss_decim += 1;
            if self.ctcss_decim >= 8 {
                self.ctcss_buf.push(self.ctcss_acc * 0.125);
                self.ctcss_acc = 0.0;
                self.ctcss_decim = 0;
                if self.ctcss_buf.len() >= 512 {
                    self.last_ctcss_hz = detect_ctcss_2khz(&self.ctcss_buf);
                    self.ctcss_buf.clear();
                }
            }

            // 250 Hz HPF strips DC offset and CTCSS repeater tones (67–250 Hz).
            let hp = sample_16k - self.prev_env + 0.905 * self.dc_y;
            self.prev_env = sample_16k;
            self.dc_y = hp;

            self.vad_buf.push(hp);

            self.audio_lp += LP_ALPHA * (hp - self.audio_lp);
            let gate = self.step_squelch(squelch_open);
            let out = (self.audio_lp * 3.8).tanh() * gate * 24_000.0;
            pcm_out.push(out.clamp(-32_767.0, 32_767.0) as i16);
        }

        let (voice_detected, voice_ratio) = self.vad.analyze(&self.vad_buf, None);
        let rssi_db = if pwr_count == 0 {
            -120.0
        } else {
            10.0 * (pwr_sum / pwr_count as f32).max(1e-12).log10()
        };
        DemodFrame {
            rssi_db,
            voice_detected,
            voice_ratio,
            ctcss_hz: self.last_ctcss_hz,
        }
    }

    fn process_wfm(&mut self, iq: &[u8], squelch_open: bool, pcm_out: &mut Vec<i16>) -> DemodFrame {
        const INV_127: f32 = 1.0 / 127.5;
        const INV_S1: f32 = 1.0 / WFM_STAGE1_DECIM as f32;
        const INV_AUDIO: f32 = 1.0 / WFM_AUDIO_DECIM as f32;
        const DEEMPH_ALPHA: f32 = 0.0725;

        let mut pwr_sum = 0.0f32;
        let mut pwr_count = 0usize;

        for pair in iq.chunks_exact(2) {
            let (si, sq) = self.shift_fs4(
                (pair[0] as f32 - 127.5) * INV_127,
                (pair[1] as f32 - 127.5) * INV_127,
            );
            self.acc_i += si;
            self.acc_q += sq;
            self.acc_count += 1;
            if self.acc_count < WFM_STAGE1_DECIM {
                continue;
            }

            self.wb_i[self.wb_pos] = self.acc_i * INV_S1;
            self.wb_q[self.wb_pos] = self.acc_q * INV_S1;
            self.wb_pos = (self.wb_pos + 1) % WFM_TAPS;
            self.acc_i = 0.0;
            self.acc_q = 0.0;
            self.acc_count = 0;

            let mut fi = 0.0f32;
            let mut fq = 0.0f32;
            let mut idx = self.wb_pos;
            for &coeff in &self.wfm_coeffs {
                idx = if idx == 0 { WFM_TAPS - 1 } else { idx - 1 };
                fi += self.wb_i[idx] * coeff;
                fq += self.wb_q[idx] * coeff;
            }

            let mag2 = fi * fi + fq * fq;
            pwr_sum += mag2;
            pwr_count += 1;

            let cross = fq * self.prev_i - fi * self.prev_q;
            let dot = fi * self.prev_i + fq * self.prev_q;
            self.prev_i = fi;
            self.prev_q = fq;
            let dphi = cross.atan2(dot) * (1.0 / PI);

            self.wfm_deemph += DEEMPH_ALPHA * (dphi - self.wfm_deemph);
            self.wfm_audio_acc += self.wfm_deemph;
            self.wfm_audio_count += 1;
            if self.wfm_audio_count < WFM_AUDIO_DECIM {
                continue;
            }

            let sample_16k = self.wfm_audio_acc * INV_AUDIO;
            self.wfm_audio_acc = 0.0;
            self.wfm_audio_count = 0;

            let hp = sample_16k - self.prev_env + 0.985 * self.dc_y;
            self.prev_env = sample_16k;
            self.dc_y = hp;

            let gate = self.step_squelch(squelch_open);
            let out = (hp * 2.2).tanh() * gate * 25_000.0;
            pcm_out.push(out.clamp(-32_767.0, 32_767.0) as i16);
        }

        let rssi_db = if pwr_count == 0 {
            -120.0
        } else {
            10.0 * (pwr_sum / pwr_count as f32).max(1e-12).log10()
        };
        // WFM broadcast carries music & talk: don't gate with narrowband speech VAD.
        DemodFrame {
            rssi_db,
            voice_detected: true,
            voice_ratio: 5.0,
            ctcss_hz: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_vad_on_audio(synth: impl Fn(usize) -> f32, am_env: Option<f32>) -> bool {
        let mut vad = VoiceDetector::new();
        let mut hits = 0;
        let mut buf = [0.0f32; 256];
        for frame in 0..25 {
            for i in 0..256 {
                buf[i] = synth(frame * 256 + i);
            }
            let (is_v, _) = vad.analyze(&buf, am_env);
            if frame >= 12 && is_v {
                hits += 1;
            }
        }
        hits >= 4
    }

    #[test]
    fn vad_rejects_noise_dead_carrier_tone_chirp_and_accepts_speech() {
        // 1. White noise / hiss -> REJECT
        let mut rng: u64 = 0xdead_beef_cafe_1234;
        let mut noise = vec![0.0f32; 25 * 256];
        for x in &mut noise {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            *x = (((rng >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0) * 0.25;
        }
        assert!(!run_vad_on_audio(|n| noise[n], Some(0.5)), "must reject white hiss");

        // 2. Dead unmodulated carrier (tiny noise floor) -> REJECT
        assert!(!run_vad_on_audio(|n| noise[n] * 0.02, Some(0.5)), "must reject dead carrier");

        // 3. Steady 1 kHz continuous beacon/tone (no syllabic variation) -> REJECT
        assert!(
            !run_vad_on_audio(|n| 0.25 * (2.0 * PI * 1000.0 * n as f32 / 16000.0).sin(), Some(0.5)),
            "must reject steady 1 kHz tone"
        );

        // 4. High-frequency chirp (4.5 kHz) -> REJECT
        assert!(
            !run_vad_on_audio(|n| 0.30 * (2.0 * PI * 4500.0 * n as f32 / 16000.0).sin(), Some(0.5)),
            "must reject 4.5 kHz chirp"
        );

        // 5. Realistic syllabic human speech (formants at 420 Hz + 1150 Hz modulated at 4 Hz syllables) -> ACCEPT
        let speech = |n: usize| {
            let t = n as f32 / 16000.0;
            let syll = (0.5 + 0.5 * (2.0 * PI * 4.0 * t).sin()).powi(2);
            let formants = 0.6 * (2.0 * PI * 420.0 * t).sin() + 0.4 * (2.0 * PI * 1150.0 * t).sin();
            0.25 * syll * formants + noise[n] * 0.05
        };
        assert!(run_vad_on_audio(speech, Some(0.5)), "must accept AM human speech");
        assert!(run_vad_on_audio(speech, None), "must accept NFM human speech");

        // 6. Weak, noisy distant AM pilot transmission (~+10 dB SNR, higher formants) -> ACCEPT
        let noisy_speech = |n: usize| {
            let t = n as f32 / 16000.0;
            let syll = (0.35 + 0.65 * (2.0 * PI * 3.5 * t).sin().abs()).powi(2);
            let formants = 0.5 * (2.0 * PI * 680.0 * t).sin() + 0.5 * (2.0 * PI * 1850.0 * t).sin();
            0.12 * syll * formants + noise[n] * 0.22
        };
        assert!(
            run_vad_on_audio(noisy_speech, Some(0.5)),
            "must accept weak noisy AM pilot speech"
        );
    }
}
