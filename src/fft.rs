//! Zero-dependency in-place radix-2 Cooley-Tukey FFT for fast spectrum & seek.

use std::f32::consts::PI;

pub const FFT_SIZE: usize = 1024;

pub struct FftPlan {
    window: [f32; FFT_SIZE],
    twiddle_re: [f32; FFT_SIZE / 2],
    twiddle_im: [f32; FFT_SIZE / 2],
    bitrev: [u16; FFT_SIZE],
}

impl FftPlan {
    pub fn new() -> Self {
        let mut window = [0.0f32; FFT_SIZE];
        let denom = (FFT_SIZE - 1) as f32;
        for (i, w) in window.iter_mut().enumerate() {
            // Hann window normalized so full-scale tone stays well calibrated.
            *w = 0.5 * (1.0 - (2.0 * PI * i as f32 / denom).cos());
        }

        let mut twiddle_re = [0.0f32; FFT_SIZE / 2];
        let mut twiddle_im = [0.0f32; FFT_SIZE / 2];
        for k in 0..(FFT_SIZE / 2) {
            let angle = -2.0 * PI * k as f32 / FFT_SIZE as f32;
            twiddle_re[k] = angle.cos();
            twiddle_im[k] = angle.sin();
        }

        let bits = FFT_SIZE.trailing_zeros();
        let mut bitrev = [0u16; FFT_SIZE];
        for (i, slot) in bitrev.iter_mut().enumerate() {
            *slot = (i.reverse_bits() >> (usize::BITS - bits)) as u16;
        }

        Self {
            window,
            twiddle_re,
            twiddle_im,
            bitrev,
        }
    }

    /// Compute FFT-shifted power spectrum (linear power, DC at index `FFT_SIZE/2`)
    /// from raw RTL-SDR unsigned 8-bit I/Q bytes (`iq.len() >= FFT_SIZE * 2`).
    /// Accumulates into `power_acc` so multiple frames can be averaged.
    pub fn accumulate_power_u8(&self, iq: &[u8], power_acc: &mut [f32; FFT_SIZE]) {
        debug_assert!(iq.len() >= FFT_SIZE * 2);

        let mut re = [0.0f32; FFT_SIZE];
        let mut im = [0.0f32; FFT_SIZE];

        // Load with Hann window and bit-reversal permutation.
        // Scale raw u8 [0..255] to [-1.0..1.0].
        const INV_127: f32 = 1.0 / 127.5;
        for i in 0..FFT_SIZE {
            let w = self.window[i];
            let s_re = (iq[i * 2] as f32 - 127.5) * INV_127 * w;
            let s_im = (iq[i * 2 + 1] as f32 - 127.5) * INV_127 * w;
            let j = self.bitrev[i] as usize;
            re[j] = s_re;
            im[j] = s_im;
        }

        // Iterative Cooley-Tukey radix-2 DIT FFT.
        let mut len = 2;
        while len <= FFT_SIZE {
            let half = len / 2;
            let step = FFT_SIZE / len;
            for start in (0..FFT_SIZE).step_by(len) {
                for k in 0..half {
                    let tw = k * step;
                    let wr = self.twiddle_re[tw];
                    let wi = self.twiddle_im[tw];

                    let u = start + k;
                    let v = u + half;

                    let tr = wr * re[v] - wi * im[v];
                    let ti = wr * im[v] + wi * re[v];

                    let ur = re[u];
                    let ui = im[u];
                    re[u] = ur + tr;
                    im[u] = ui + ti;
                    re[v] = ur - tr;
                    im[v] = ui - ti;
                }
            }
            len <<= 1;
        }

        // Accumulate FFT-shifted power: bin 0..N/2 goes to N/2..N, bin N/2..N goes to 0..N/2.
        let half = FFT_SIZE / 2;
        let norm = 1.0 / (FFT_SIZE as f32 * FFT_SIZE as f32);
        for i in 0..FFT_SIZE {
            let dst = (i + half) & (FFT_SIZE - 1);
            power_acc[dst] += (re[i] * re[i] + im[i] * im[i]) * norm;
        }
    }
}

/// Convert linear power array (averaged over `frames` FFTs) to dBFS.
pub fn power_to_db(power_acc: &[f32; FFT_SIZE], frames: usize, out_db: &mut [f32; FFT_SIZE]) {
    let inv = 1.0 / (frames.max(1) as f32);
    for (p, dst) in power_acc.iter().zip(out_db.iter_mut()) {
        let lin = (*p * inv).max(1e-12);
        *dst = 10.0 * lin.log10();
    }
}

/// Robust noise-floor estimate in dB using the median (50th percentile) across
/// `[lo..hi]` (skipping center DC bins `[508..516]`).
pub fn estimate_noise_floor(db: &[f32; FFT_SIZE], lo: usize, hi: usize) -> f32 {
    let mut vals = Vec::with_capacity(hi.saturating_sub(lo));
    for (idx, &v) in db.iter().enumerate().take(hi.min(FFT_SIZE)).skip(lo) {
        if !(508..=516).contains(&idx) {
            vals.push(v);
        }
    }
    if vals.is_empty() {
        return -90.0;
    }
    vals.sort_unstable_by(|a, b| a.total_cmp(b));
    vals[vals.len() / 2]
}

/// Measure channel power in dB around `center_bin`.
/// For narrowband (AM/NFM, `half_khz <= 5`), averages the center `±half_khz` bins
/// to sharply detect carriers while rejecting single-bin noise spikes.
/// For wideband FM (`half_khz > 5`), averages the top energy across `±half_khz`
/// (up to ±45 kHz) so wide broadcast signals register accurately.
pub fn channel_carrier_db(db: &[f32; FFT_SIZE], center_bin: usize, half_khz: usize) -> f32 {
    let span = half_khz.clamp(1, 50);
    let lo = center_bin.saturating_sub(span);
    let hi = (center_bin + span).min(FFT_SIZE - 1);
    let mut sum = 0.0f32;
    let mut cnt = 0usize;
    for &v in &db[lo..=hi] {
        sum += v;
        cnt += 1;
    }
    if cnt == 0 { -120.0 } else { sum / cnt as f32 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_tone_at_expected_bin() {
        let plan = FftPlan::new();
        // Generate complex tone at +100 kHz for Fs = 1,024,000 Hz -> bin = 512 + 100 = 612.
        let bin_offset = 100.0f32;
        let mut iq = vec![0u8; FFT_SIZE * 2];
        for n in 0..FFT_SIZE {
            let phase = 2.0 * PI * bin_offset * n as f32 / FFT_SIZE as f32;
            iq[n * 2] = (127.5 + 80.0 * phase.cos()).clamp(0.0, 255.0) as u8;
            iq[n * 2 + 1] = (127.5 + 80.0 * phase.sin()).clamp(0.0, 255.0) as u8;
        }
        let mut acc = [0.0f32; FFT_SIZE];
        plan.accumulate_power_u8(&iq, &mut acc);
        let mut db = [0.0f32; FFT_SIZE];
        power_to_db(&acc, 1, &mut db);

        let peak_bin = db
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap();
        assert_eq!(peak_bin, 512 + 100);
        let floor = estimate_noise_floor(&db, 112, 912);
        assert!(db[peak_bin] - floor > 35.0);
    }
}
