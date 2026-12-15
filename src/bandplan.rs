//! Complete multi-band catalog for RTL-SDR V3 (24 – 1700 MHz) with European/Benelux grids.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Modulation {
    Am,
    Nfm,
    Wfm,
}

impl Modulation {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Am => "AM",
            Self::Nfm => "NFM",
            Self::Wfm => "WFM",
        }
    }

    pub const fn all() -> &'static [Modulation] {
        &[Self::Am, Self::Nfm, Self::Wfm]
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Band {
    pub id: &'static str,
    pub name: &'static str,
    pub short_range: &'static str,
    pub start_hz: u32,
    pub end_hz: u32,
    pub default_hz: u32,
    pub steps_hz: &'static [u32],
    pub modulation: Modulation,
    /// Half-width in kHz used to measure channel power during FFT seek & listening.
    pub channel_half_khz: usize,
}

impl Band {
    pub fn clamp(&self, hz: u32) -> u32 {
        hz.clamp(self.start_hz, self.end_hz)
    }

    pub fn snap(&self, hz: u32, step_hz: u32) -> u32 {
        let clamped = self.clamp(hz);
        if step_hz == 0 {
            return clamped;
        }
        let offset = clamped - self.start_hz;
        let idx = (offset + step_hz / 2) / step_hz;
        let snapped = self.start_hz.saturating_add(idx.saturating_mul(step_hz));
        self.clamp(snapped)
    }

    pub fn step_wrap(&self, hz: u32, step_hz: u32, dir: i32) -> u32 {
        if dir >= 0 {
            let next = hz.saturating_add(step_hz);
            if next > self.end_hz {
                self.start_hz
            } else {
                next
            }
        } else if hz < self.start_hz.saturating_add(step_hz) {
            self.snap(self.end_hz, step_hz)
        } else {
            hz - step_hz
        }
    }
}

const AIRBAND_STEPS: &[u32] = &[25_000, 8_333];
const FM_STEPS: &[u32] = &[100_000, 50_000];
const HAM_STEPS: &[u32] = &[12_500, 25_000, 5_000];
const MARINE_STEPS: &[u32] = &[25_000, 12_500];
const MILAIR_STEPS: &[u32] = &[25_000, 50_000];
const PMR_STEPS: &[u32] = &[12_500];
const CB_STEPS: &[u32] = &[10_000, 5_000];
const WIDE_STEPS: &[u32] = &[25_000, 12_500, 100_000, 5_000];

pub const BANDS: &[Band] = &[
    Band {
        id: "airband",
        name: "Airband",
        short_range: "118-137 MHz",
        start_hz: 118_000_000,
        end_hz: 136_975_000,
        default_hz: 135_200_000,
        steps_hz: AIRBAND_STEPS,
        modulation: Modulation::Am,
        channel_half_khz: 2,
    },
    Band {
        id: "fm",
        name: "FM Broadcast",
        short_range: "87.5-108 MHz",
        start_hz: 87_500_000,
        end_hz: 108_000_000,
        default_hz: 97_500_000,
        steps_hz: FM_STEPS,
        modulation: Modulation::Wfm,
        channel_half_khz: 45,
    },
    Band {
        id: "2m",
        name: "2m Amateur",
        short_range: "144-146 MHz",
        start_hz: 144_000_000,
        end_hz: 146_000_000,
        default_hz: 145_500_000,
        steps_hz: HAM_STEPS,
        modulation: Modulation::Nfm,
        channel_half_khz: 3,
    },
    Band {
        id: "marine",
        name: "Marine VHF",
        short_range: "156-162 MHz",
        start_hz: 156_000_000,
        end_hz: 162_025_000,
        default_hz: 156_800_000,
        steps_hz: MARINE_STEPS,
        modulation: Modulation::Nfm,
        channel_half_khz: 3,
    },
    Band {
        id: "70cm",
        name: "70cm Amateur",
        short_range: "430-440 MHz",
        start_hz: 430_000_000,
        end_hz: 440_000_000,
        default_hz: 433_500_000,
        steps_hz: HAM_STEPS,
        modulation: Modulation::Nfm,
        channel_half_khz: 3,
    },
    Band {
        id: "pmr446",
        name: "PMR446",
        short_range: "446.0-446.2",
        start_hz: 446_006_250,
        end_hz: 446_193_750,
        default_hz: 446_006_250,
        steps_hz: PMR_STEPS,
        modulation: Modulation::Nfm,
        channel_half_khz: 3,
    },
    Band {
        id: "milair",
        name: "UHF MilAir",
        short_range: "225-400 MHz",
        start_hz: 225_000_000,
        end_hz: 399_975_000,
        default_hz: 243_000_000,
        steps_hz: MILAIR_STEPS,
        modulation: Modulation::Am,
        channel_half_khz: 3,
    },
    Band {
        id: "cb",
        name: "CB 27 MHz",
        short_range: "26.9-27.4",
        start_hz: 26_965_000,
        end_hz: 27_405_000,
        default_hz: 27_185_000,
        steps_hz: CB_STEPS,
        modulation: Modulation::Nfm,
        channel_half_khz: 3,
    },
    Band {
        id: "wide",
        name: "Wide / All",
        short_range: "24-1700 MHz",
        start_hz: 24_000_000,
        end_hz: 1_700_000_000,
        default_hz: 145_500_000,
        steps_hz: WIDE_STEPS,
        modulation: Modulation::Nfm,
        channel_half_khz: 3,
    },
];

pub fn band_index_by_id(id: &str) -> usize {
    BANDS.iter().position(|b| b.id == id).unwrap_or(0)
}

pub fn format_freq_mhz(hz: u32) -> String {
    let mhz = hz / 1_000_000;
    let rem = hz % 1_000_000;
    if rem % 1_000 == 0 {
        format!("{mhz}.{:03}", rem / 1_000)
    } else {
        // Show 4 decimals for 12.5 kHz / 6.25 kHz channels (e.g. 145.7625, 446.0062).
        format!("{mhz}.{:04}", rem / 100)
    }
}

pub const fn format_step(step_hz: u32) -> &'static str {
    match step_hz {
        5_000 => "5k",
        8_333 => "8.33k",
        10_000 => "10k",
        12_500 => "12.5k",
        25_000 => "25k",
        50_000 => "50k",
        100_000 => "100k",
        _ => "step",
    }
}
