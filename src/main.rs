//! AirSeek — Multi-Band Self-Learning SDR Scanner for Cardputer Zero / Gh0st OS.
//!
//! Supports all RTL-SDR V3 bands (Airband AM, FM Broadcast WFM, 2m & 70cm Amateur NFM,
//! Marine VHF NFM, PMR446 NFM, UHF MilAir AM, CB 27 MHz, and Wide 24-1700 MHz),
//! with self-learning Monitor mode, per-band Zones, and extensible Benelux DBs.

mod audio;
mod bandplan;
mod dsp;
mod engine;
mod fft;
mod freqdb;
mod monitor;
mod recon;
mod sdr;

use bandplan::{BANDS, Modulation, band_index_by_id, format_freq_mhz, format_step};
use engine::{
    ANALYZER_BINS, EngineCmd, EngineConfig, EngineHandle, RunMode, SPECTRUM_BARS, SharedZones,
    Telemetry,
};
use gh0st_app::gfx::Rect;
use gh0st_app::prelude::*;
use monitor::{ChannelEntry, MonitorStyle, SkipState, ZoneSummary};
use recon::{DEFAULT_REF_LAT, DEFAULT_REF_LON, ReconHandle, ReconMode, ReconSnapshot};
use sdr::SourceKind;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

const WFALL_ROWS: usize = 22;

#[inline]
fn rgb565(r: u8, g: u8, b: u8) -> u16 {
    (((r as u16) >> 3) << 11) | (((g as u16) >> 2) << 5) | ((b as u16) >> 3)
}

fn thermal_color(val: u8) -> u16 {
    let v = val.min(100) as i32;
    let (r, g, b) = if v < 25 {
        (4, 10 + v * 3, 28 + v * 6)
    } else if v < 50 {
        let t = v - 25;
        (4, 85 + t * 6, 178 - t * 4)
    } else if v < 75 {
        let t = v - 50;
        (t * 10, 235, 78 - t * 3)
    } else {
        let t = v - 75;
        (250, (235 - t * 8).max(20), 0)
    };
    rgb565(r as u8, g as u8, b as u8)
}

// Persisted setting keys (namespaced under `airseek.*`).
const KEY_BAND_ID: &str = "airseek.band_id";
const KEY_FREQ: &str = "airseek.freq_hz";
const KEY_STEP: &str = "airseek.step_hz";
const KEY_SQUELCH: &str = "airseek.squelch_db";
const KEY_GAIN_IDX: &str = "airseek.gain_idx";
const KEY_HANG_IDX: &str = "airseek.hang_idx";
const KEY_AWAKE: &str = "airseek.awake";
const KEY_SOURCE: &str = "airseek.source";
const KEY_ZONE_ID: &str = "airseek.zone_id";
const KEY_MON_STYLE: &str = "airseek.mon_style";
const KEY_MIN_HITS: &str = "airseek.min_hits";
const KEY_AUTO_SKIP_CONST: &str = "airseek.auto_skip_const";
const KEY_VOICE_FILTER: &str = "airseek.voice_filter";

// Main page command IDs.
const CMD_TOGGLE_MON: u32 = 1;
const CMD_NEXT: u32 = 2;
const CMD_SKIP: u32 = 3;
const CMD_HOLD: u32 = 4;
const CMD_BANDS: u32 = 5;
const CMD_CHANNELS: u32 = 6;
const CMD_ZONES: u32 = 7;
const CMD_MON_STYLE: u32 = 8;
const CMD_MIN_HITS: u32 = 9;
const CMD_AUTO_SKIP_CONST: u32 = 10;
const CMD_VOICE_FILTER: u32 = 21;
const CMD_SEEK_DOWN: u32 = 11;
const CMD_SEEK_UP: u32 = 12;
const CMD_TUNE_DIALOG: u32 = 13;
const CMD_MODULATION: u32 = 14;
const CMD_STEP_SIZE: u32 = 15;
const CMD_GAIN: u32 = 16;
const CMD_HANG: u32 = 17;
const CMD_SOURCE: u32 = 18;
const CMD_RECONNECT: u32 = 19;
const CMD_KEEP_AWAKE: u32 = 20;
const CMD_ANALYZER: u32 = 22;
const CMD_SPEC_BASE: u32 = 23;
const CMD_SPEC_DELTA: u32 = 24;
const CMD_SPEC_WFALL: u32 = 25;
const CMD_SPEC_CLEAR: u32 = 26;
const CMD_SPEC_NEXT_BAND: u32 = 27;
const CMD_OPEN_RECON: u32 = 28;

// ReconPage command IDs.
const REC_MODE: u32 = 301;
const REC_OPT: u32 = 302;
const REC_VIEW: u32 = 303;

// ChannelsPage command IDs.
const CH_HOP_ONLY: u32 = 101;
const CH_TOGGLE_SKIP: u32 = 102;
const CH_PRUNE_WEAK: u32 = 103;
const CH_AUTO_NAME: u32 = 104;
const CH_RESET_BAND: u32 = 105;

// ZonesPage command IDs.
const ZN_NEW: u32 = 201;
const ZN_RENAME: u32 = 202;
const ZN_DELETE: u32 = 203;
const ZN_AUTO_NAME: u32 = 204;

const GAIN_OPTIONS: &[(Option<u32>, &str)] = &[
    (None, "Auto"),
    (Some(144), "14 dB"),
    (Some(229), "23 dB"),
    (Some(328), "33 dB"),
    (Some(421), "42 dB"),
    (Some(496), "49 dB"),
];

const HANG_OPTIONS: &[(u32, &str)] = &[
    (1000, "1.0 s"),
    (1500, "1.5 s"),
    (2500, "2.5 s"),
    (4000, "4.0 s"),
];

const MON_STYLES: &[MonitorStyle] = &[
    MonitorStyle::LearnHop,
    MonitorStyle::HopOnly,
    MonitorStyle::SilentMap,
];

const MIN_HITS_LABELS: &[&str] = &["1+ (all)", "2+ (verified)", "3+ (strong)"];

#[derive(Debug, Clone)]
enum PendingAction {
    Tune(u32),
    SwitchBand(usize),
    StartHopOnly,
    ZoneChanged,
}

struct AirSeekPage {
    sim_mode: bool,
    band_idx: usize,
    modulation: Modulation,
    freq_hz: u32,
    step_idx: usize,
    squelch_db: i32,
    gain_idx: usize,
    hang_idx: usize,
    monitoring: bool,
    mon_style_idx: usize,
    min_hits_idx: usize,
    auto_skip_const: bool,
    voice_filter: bool,
    use_demo: bool,
    keep_awake: bool,
    zone_id: String,
    context_str: String,

    zones: Option<Arc<Mutex<SharedZones>>>,
    pending: Arc<Mutex<Option<PendingAction>>>,
    engine: Option<EngineHandle>,
    refresh_timer: Option<Timer>,
    tel: Telemetry,
    last_seq: u64,
    in_front: bool,

    // On-device FFT Spectrum Analyzer + Thermal Waterfall + Baseline/Delta Anomaly state
    analyzer_view: bool,
    show_waterfall: bool,
    show_max_hold: bool,
    marker_bin: usize,
    waterfall: Vec<[u8; ANALYZER_BINS]>,
    baseline_db: Option<[f32; ANALYZER_BINS]>,
    baseline_accum: [f32; ANALYZER_BINS],
    baseline_left: u8,
    delta_view: bool,
    last_band_sweep: u32,
}

impl AirSeekPage {
    fn new(sim_mode: bool) -> Self {
        let band = &BANDS[0];
        let cfg = EngineConfig {
            source: if sim_mode {
                SourceKind::DemoSim
            } else {
                SourceKind::UsbRtlSdr
            },
            band_idx: 0,
            modulation: band.modulation,
            freq_hz: band.default_hz,
            step_hz: band.steps_hz[0],
            squelch_db: 10,
            gain_tenths_db: None,
            hang_ms: 1500,
            audio_enabled: !sim_mode,
            monitoring: false,
            monitor_style: MonitorStyle::LearnHop,
            min_hits: 1,
            auto_skip_const: true,
            voice_filter: true,
        };
        Self {
            sim_mode,
            band_idx: 0,
            modulation: band.modulation,
            freq_hz: band.default_hz,
            step_idx: 0,
            squelch_db: 10,
            gain_idx: 0,
            hang_idx: 1,
            monitoring: false,
            mon_style_idx: 0,
            min_hits_idx: 0,
            auto_skip_const: true,
            voice_filter: true,
            use_demo: sim_mode,
            keep_awake: false,
            zone_id: "zone-1".into(),
            context_str: band.name.to_string(),
            zones: None,
            pending: Arc::new(Mutex::new(None)),
            engine: None,
            refresh_timer: None,
            tel: Telemetry::initial(&cfg, "New Zone"),
            last_seq: 0,
            in_front: true,
            analyzer_view: false,
            show_waterfall: true,
            show_max_hold: true,
            marker_bin: ANALYZER_BINS / 2,
            waterfall: Vec::with_capacity(WFALL_ROWS),
            baseline_db: None,
            baseline_accum: [0.0; ANALYZER_BINS],
            baseline_left: 0,
            delta_view: false,
            last_band_sweep: 0,
        }
    }

    fn marker_freq_hz(&self) -> u32 {
        let b = &BANDS[self.band_idx];
        let span = b.end_hz.saturating_sub(b.start_hz).max(1);
        b.start_hz
            + ((span as u64 * self.marker_bin.min(ANALYZER_BINS - 1) as u64)
                / (ANALYZER_BINS as u64 - 1)) as u32
    }

    fn current_source(&self) -> SourceKind {
        if self.use_demo {
            SourceKind::DemoSim
        } else {
            SourceKind::UsbRtlSdr
        }
    }

    fn current_step_hz(&self) -> u32 {
        let steps = BANDS[self.band_idx].steps_hz;
        steps[self.step_idx.min(steps.len() - 1)]
    }

    fn current_mon_style(&self) -> MonitorStyle {
        MON_STYLES[self.mon_style_idx.min(MON_STYLES.len() - 1)]
    }

    fn current_min_hits(&self) -> u32 {
        (self.min_hits_idx as u32 + 1).clamp(1, 3)
    }

    fn refresh_context(&mut self) {
        let band_name = BANDS[self.band_idx].name;
        if !self.tel.zone_name.is_empty() && self.tel.zone_name != "New Zone" {
            self.context_str = format!("{} · {}", self.tel.zone_name, band_name);
        } else {
            self.context_str = band_name.to_string();
        }
    }

    fn switch_to_band(&mut self, new_idx: usize, cx: &mut Cx) {
        let idx = new_idx.min(BANDS.len() - 1);
        let b = &BANDS[idx];
        self.band_idx = idx;
        self.step_idx = 0;
        self.freq_hz = b.default_hz;
        self.modulation = b.modulation;
        self.waterfall.clear();
        self.baseline_db = None;
        self.baseline_left = 0;
        self.delta_view = false;
        self.refresh_context();
        self.save_settings(cx);
        self.send(EngineCmd::SetBand(
            idx,
            self.freq_hz,
            self.current_step_hz(),
            self.modulation,
        ));
    }

    fn start_engine(&mut self, cx: &mut Cx) {
        if self.engine.is_some() {
            return;
        }
        let Some(zones) = self.zones.as_ref().cloned() else {
            return;
        };
        let zone_name = zones
            .lock()
            .map(|z| z.active.name.clone())
            .unwrap_or_else(|_| "Zone".into());
        let cfg = EngineConfig {
            source: self.current_source(),
            band_idx: self.band_idx,
            modulation: self.modulation,
            freq_hz: self.freq_hz,
            step_hz: self.current_step_hz(),
            squelch_db: self.squelch_db,
            gain_tenths_db: GAIN_OPTIONS[self.gain_idx].0,
            hang_ms: HANG_OPTIONS[self.hang_idx].0,
            audio_enabled: !self.sim_mode,
            monitoring: self.monitoring,
            monitor_style: self.current_mon_style(),
            min_hits: self.current_min_hits(),
            auto_skip_const: self.auto_skip_const,
            voice_filter: self.voice_filter,
        };
        self.tel = Telemetry::initial(&cfg, &zone_name);
        self.refresh_context();
        self.engine = Some(EngineHandle::start(cfg, zones));
        if self.refresh_timer.is_none() {
            self.refresh_timer = Some(cx.every(80));
        }
    }

    fn stop_engine(&mut self, cx: &mut Cx) {
        if let Some(t) = self.refresh_timer.take() {
            cx.cancel(t);
        }
        if let Some(mut eng) = self.engine.take() {
            let snap = eng.snapshot();
            self.freq_hz = snap.freq_hz;
            self.monitoring = snap.monitoring;
            eng.shutdown();
        }
        if let Some(z) = self.zones.as_ref()
            && let Ok(mut g) = z.lock()
        {
            g.save_active();
        }
        self.tel.mode = RunMode::Paused;
        self.tel.squelch_open = false;
        self.tel.status_line = "Paused (battery save)".into();
    }

    fn save_settings(&self, cx: &mut Cx) {
        let s = cx.settings();
        s.set_str(KEY_BAND_ID, BANDS[self.band_idx].id);
        s.set_str(KEY_FREQ, &self.freq_hz.to_string());
        s.set_str(KEY_STEP, &self.step_idx.to_string());
        s.set_str(KEY_SQUELCH, &self.squelch_db.to_string());
        s.set_str(KEY_GAIN_IDX, &self.gain_idx.to_string());
        s.set_str(KEY_HANG_IDX, &self.hang_idx.to_string());
        s.set_bool(KEY_AWAKE, self.keep_awake);
        s.set_str(KEY_SOURCE, if self.use_demo { "demo" } else { "usb" });
        s.set_str(KEY_ZONE_ID, &self.zone_id);
        s.set_str(KEY_MON_STYLE, self.current_mon_style().code());
        s.set_str(KEY_MIN_HITS, &self.min_hits_idx.to_string());
        s.set_bool(KEY_AUTO_SKIP_CONST, self.auto_skip_const);
        s.set_bool(KEY_VOICE_FILTER, self.voice_filter);
    }

    fn send(&self, cmd: EngineCmd) {
        if let Some(eng) = self.engine.as_ref() {
            eng.send(cmd);
        }
    }

    fn sync_telemetry(&mut self) -> bool {
        if let Some(eng) = self.engine.as_ref() {
            let snap = eng.snapshot();
            if snap.seq != self.last_seq {
                self.last_seq = snap.seq;
                self.freq_hz = snap.freq_hz;
                self.monitoring = snap.monitoring;
                self.modulation = snap.modulation;
                if self.analyzer_view && snap.band_sweep_seq != self.last_band_sweep {
                    self.last_band_sweep = snap.band_sweep_seq;
                    if self.baseline_left > 0 {
                        for i in 0..ANALYZER_BINS {
                            self.baseline_accum[i] += snap.band_spec_db[i];
                        }
                        self.baseline_left -= 1;
                        if self.baseline_left == 0 {
                            let mut base = [0.0f32; ANALYZER_BINS];
                            for i in 0..ANALYZER_BINS {
                                base[i] = self.baseline_accum[i] / 3.0;
                            }
                            self.baseline_db = Some(base);
                        }
                    }
                    let mut row = [0u8; ANALYZER_BINS];
                    let delta_on = self.delta_view && self.baseline_db.is_some();
                    for i in 0..ANALYZER_BINS {
                        let norm = if delta_on {
                            let base = self.baseline_db.unwrap()[i];
                            ((snap.band_spec_db[i] - base - 1.5) / 28.0).clamp(0.0, 1.0)
                        } else {
                            ((snap.band_spec_db[i] - (snap.band_noise_db - 2.0)) / 42.0).clamp(0.0, 1.0)
                        };
                        row[i] = (norm * 100.0) as u8;
                    }
                    if self.waterfall.len() >= WFALL_ROWS {
                        self.waterfall.pop();
                    }
                    self.waterfall.insert(0, row);
                }
                self.tel = snap;
                self.refresh_context();
                return true;
            }
        }
        false
    }

    fn open_freq_dialog(&self, cx: &mut Cx) {
        let b = &BANDS[self.band_idx];
        let title = format!("Tune MHz ({})", b.short_range);
        let d = Dialog::text(&title, &format_freq_mhz(b.default_hz))
            .value(&format_freq_mhz(self.freq_hz))
            .yes("tune");
        cx.ask(CMD_TUNE_DIALOG, d);
    }

    fn open_bands_page(&self, cx: &mut Cx) {
        if let Some(zones) = self.zones.as_ref().cloned() {
            cx.push(BandsPage::new(
                zones,
                Arc::clone(&self.pending),
                self.band_idx,
            ));
        }
    }

    fn open_channels_page(&self, cx: &mut Cx) {
        if let Some(zones) = self.zones.as_ref().cloned() {
            cx.push(ChannelsPage::new(
                zones,
                Arc::clone(&self.pending),
                self.band_idx,
                self.auto_skip_const,
            ));
        }
    }

    fn open_zones_page(&self, cx: &mut Cx) {
        if let Some(zones) = self.zones.as_ref().cloned() {
            cx.push(ZonesPage::new(zones, Arc::clone(&self.pending)));
        }
    }
}

impl Page for AirSeekPage {
    fn title(&self) -> &str {
        "AirSeek"
    }

    fn icon(&self) -> &str {
        "radio"
    }

    fn context(&self) -> Option<&str> {
        Some(&self.context_str)
    }

    fn status(&self) -> Option<(&str, Tone)> {
        match self.tel.mode {
            RunMode::RxActive => Some(("RX", Tone::Ok)),
            RunMode::Verifying => Some(("CHK", Tone::Info)),
            RunMode::Monitoring => Some(("MON", Tone::Info)),
            RunMode::Mapping => Some(("MAP", Tone::Info)),
            RunMode::Analyzer => Some((if self.delta_view { "DELTA" } else { "SPEC" }, Tone::Info)),
            RunMode::SeekingUp | RunMode::SeekingDown => Some(("SEEK", Tone::Info)),
            RunMode::Holding => Some(("HOLD", Tone::Warning)),
            RunMode::Connecting => Some(("INIT", Tone::Info)),
            RunMode::NoDevice => Some(("NO SDR", Tone::Critical)),
            RunMode::Paused => None,
        }
    }

    fn about(&self) -> &str {
        "Multi-band SDR scanner (AM/NFM/WFM) with self-learning Monitor, Zones & Benelux DB. b switches Band, 5 toggles Monitor, 6 hops/seeks, 7 skips, l=Channels, o=Zones."
    }

    fn bars(&self) -> Bars {
        if self.analyzer_view {
            let base_lbl = if self.baseline_db.is_some() { "ClrBs" } else { "Base" };
            return Bars::top()
                .chip(5, Chip::new("radio", BANDS[self.band_idx].id).runs(CMD_SPEC_NEXT_BAND))
                .chip(
                    6,
                    Chip::new("layers", base_lbl)
                        .runs(CMD_SPEC_BASE)
                        .on(self.baseline_db.is_some()),
                )
                .chip(
                    7,
                    Chip::new("zap", "Delta")
                        .runs(CMD_SPEC_DELTA)
                        .on(self.delta_view),
                );
        }
        let next_label = if self.monitoring { "Next" } else { "Seek>" };
        Bars::top()
            .chip(
                5,
                Chip::new("radar", "Mon")
                    .runs(CMD_TOGGLE_MON)
                    .on(self.monitoring),
            )
            .chip(6, Chip::new("chevron-right", next_label).runs(CMD_NEXT))
            .chip(7, Chip::new("ban", "Skip").runs(CMD_SKIP))
    }

    fn commands(&self, c: &mut Commands) {
        c.group("Recon & Spectrum");
        c.add(
            Command::toggle(CMD_ANALYZER, "FFT Spectrum & Waterfall", self.analyzer_view).keys("w"),
        );
        c.add(
            Command::action(CMD_OPEN_RECON, "Digital Recon (ADS-B/AIS/433)")
                .keys("t")
                .opens(),
        );
        c.add(Command::action(CMD_SPEC_BASE, "Capture/Clear Baseline").keys("n"));
        c.add(Command::toggle(CMD_SPEC_DELTA, "Delta Anomaly (Live-Base)", self.delta_view).keys("d"));
        c.add(Command::toggle(CMD_SPEC_WFALL, "Spectrum Waterfall", self.show_waterfall).keys("h"));
        c.add(Command::action(CMD_SPEC_CLEAR, "Clear Peak-Hold & Wfall").keys("p"));

        c.group("Bands & Monitor");
        c.add(
            Command::action(CMD_BANDS, "Switch band")
                .keys("b")
                .opens(),
        );
        c.add(Command::action(CMD_CHANNELS, "Active channels").keys("l").opens());
        c.add(Command::action(CMD_ZONES, "Zones").keys("o").opens());
        c.add(Command::choice(
            CMD_MON_STYLE,
            "Monitor style",
            self.current_mon_style().label(),
        ));
        c.add(Command::choice(
            CMD_MIN_HITS,
            "Min hits",
            MIN_HITS_LABELS[self.min_hits_idx],
        ));
        c.add(Command::toggle(
            CMD_VOICE_FILTER,
            "Voice filter (VAD)",
            self.voice_filter,
        ).keys("v"));
        c.add(Command::toggle(
            CMD_AUTO_SKIP_CONST,
            "Auto-skip CONST",
            self.auto_skip_const,
        ));

        c.group("Scanner");
        c.add(
            Command::action(
                CMD_HOLD,
                if self.monitoring || self.tel.auto_scan {
                    "Hold channel"
                } else {
                    "Start monitor"
                },
            )
            .keys("Space"),
        );
        c.add(Command::action(CMD_SEEK_DOWN, "Seek down").keys("a"));
        c.add(Command::action(CMD_SEEK_UP, "Seek up").keys("s"));
        c.add(Command::action(CMD_TUNE_DIALOG, "Enter frequency").keys("g").opens());

        c.group("Radio");
        c.add(Command::choice(
            CMD_MODULATION,
            "Modulation",
            self.modulation.label(),
        ));
        c.add(Command::choice(
            CMD_STEP_SIZE,
            "Step",
            format_step(self.current_step_hz()),
        ));
        c.add(Command::choice(CMD_GAIN, "Gain", GAIN_OPTIONS[self.gain_idx].1));
        c.add(Command::choice(CMD_HANG, "Hang time", HANG_OPTIONS[self.hang_idx].1));

        c.group("System");
        c.add(Command::choice(
            CMD_SOURCE,
            "Source",
            if self.use_demo { "Demo Sim" } else { "USB RTL-SDR" },
        ));
        c.add(Command::action(CMD_RECONNECT, "Reconnect SDR").keys("r"));
        c.add(Command::toggle(CMD_KEEP_AWAKE, "Keep screen on", self.keep_awake).keys("k"));
    }

    fn start(&mut self, cx: &mut Cx) {
        let s = cx.settings();
        if let Some(bid) = s.get_str(KEY_BAND_ID) {
            self.band_idx = band_index_by_id(bid);
        }
        let b = &BANDS[self.band_idx];
        self.modulation = b.modulation;
        self.freq_hz = b.default_hz;
        if let Some(v) = s.get_str(KEY_FREQ).and_then(|v| v.parse::<u32>().ok()) {
            self.freq_hz = b.clamp(v);
        }
        if let Some(v) = s.get_str(KEY_STEP).and_then(|v| v.parse::<usize>().ok()) {
            self.step_idx = v.min(b.steps_hz.len() - 1);
        }
        if let Some(v) = s.get_str(KEY_SQUELCH).and_then(|v| v.parse::<i32>().ok()) {
            self.squelch_db = v.clamp(2, 36);
        }
        if let Some(v) = s.get_str(KEY_GAIN_IDX).and_then(|v| v.parse::<usize>().ok()) {
            self.gain_idx = v.min(GAIN_OPTIONS.len() - 1);
        }
        if let Some(v) = s.get_str(KEY_HANG_IDX).and_then(|v| v.parse::<usize>().ok()) {
            self.hang_idx = v.min(HANG_OPTIONS.len() - 1);
        }
        if let Some(v) = s.get_str(KEY_ZONE_ID)
            && !v.is_empty()
        {
            self.zone_id = v.to_string();
        }
        if let Some(v) = s.get_str(KEY_MON_STYLE) {
            let st = MonitorStyle::from_code(v);
            self.mon_style_idx = MON_STYLES.iter().position(|&m| m == st).unwrap_or(0);
        }
        if let Some(v) = s.get_str(KEY_MIN_HITS).and_then(|v| v.parse::<usize>().ok()) {
            self.min_hits_idx = v.min(MIN_HITS_LABELS.len() - 1);
        }
        self.auto_skip_const = s.get_bool(KEY_AUTO_SKIP_CONST).unwrap_or(true);
        self.voice_filter = s.get_bool(KEY_VOICE_FILTER).unwrap_or(true);
        self.keep_awake = s.get_bool(KEY_AWAKE).unwrap_or(false);
        if !self.sim_mode
            && let Some(src) = s.get_str(KEY_SOURCE)
        {
            self.use_demo = src == "demo";
        }

        let data_dir = cx.data_dir();
        let shared = SharedZones::open(&data_dir, &self.zone_id);
        self.zone_id = shared.active.id.clone();
        self.zones = Some(Arc::new(Mutex::new(shared)));

        cx.keep_awake(self.keep_awake);
        self.in_front = true;
        self.start_engine(cx);
    }

    fn uncovered(&mut self, cx: &mut Cx) {
        let action = self.pending.lock().ok().and_then(|mut g| g.take());
        if let Some(zones) = self.zones.as_ref()
            && let Ok(z) = zones.lock()
        {
            self.zone_id = z.active.id.clone();
            self.tel.zone_name = z.active.name.clone();
        }
        self.refresh_context();
        match action {
            Some(PendingAction::Tune(hz)) => {
                self.freq_hz = hz;
                self.monitoring = false;
                self.send(EngineCmd::Tune(hz));
            }
            Some(PendingAction::SwitchBand(idx)) => {
                self.switch_to_band(idx, cx);
            }
            Some(PendingAction::StartHopOnly) => {
                self.mon_style_idx = 1;
                self.monitoring = true;
                self.send(EngineCmd::SetMonitorStyle(MonitorStyle::HopOnly));
                self.send(EngineCmd::SetMonitoring(true));
            }
            Some(PendingAction::ZoneChanged) => {
                self.save_settings(cx);
                self.send(EngineCmd::ZoneChanged);
            }
            None => {}
        }
        // Re-start SDR engine if we just returned from ReconPage (which owned the RTL-SDR)
        if self.engine.is_none() && self.in_front {
            self.start_engine(cx);
        }
    }

    fn front(&mut self, in_front: bool, cx: &mut Cx) {
        self.in_front = in_front;
        if in_front {
            cx.keep_awake(self.keep_awake);
            self.start_engine(cx);
        } else {
            self.save_settings(cx);
            self.stop_engine(cx);
        }
    }

    fn stop(&mut self, cx: &mut Cx) {
        self.save_settings(cx);
        self.stop_engine(cx);
    }

    fn timer(&mut self, _: Timer, cx: &mut Cx) {
        if self.sync_telemetry() {
            cx.redraw();
        }
    }

    fn command(&mut self, id: u32, step: Step, cx: &mut Cx) {
        match id {
            CMD_TOGGLE_MON => {
                self.monitoring = !self.monitoring;
                self.send(EngineCmd::SetMonitoring(self.monitoring));
            }
            CMD_NEXT => self.send(EngineCmd::NextActive),
            CMD_SKIP => {
                self.send(EngineCmd::SkipCurrent);
                cx.toast(&format!("Skipped {}", format_freq_mhz(self.freq_hz)));
            }
            CMD_HOLD => self.send(EngineCmd::ToggleHold),
            CMD_BANDS => self.open_bands_page(cx),
            CMD_CHANNELS => self.open_channels_page(cx),
            CMD_ZONES => self.open_zones_page(cx),
            CMD_MON_STYLE => {
                let len = MON_STYLES.len();
                self.mon_style_idx = match step {
                    Step::Prev => (self.mon_style_idx + len - 1) % len,
                    _ => (self.mon_style_idx + 1) % len,
                };
                self.send(EngineCmd::SetMonitorStyle(self.current_mon_style()));
            }
            CMD_MIN_HITS => {
                let len = MIN_HITS_LABELS.len();
                self.min_hits_idx = match step {
                    Step::Prev => (self.min_hits_idx + len - 1) % len,
                    _ => (self.min_hits_idx + 1) % len,
                };
                self.send(EngineCmd::SetMinHits(self.current_min_hits()));
            }
            CMD_VOICE_FILTER => {
                self.voice_filter = !self.voice_filter;
                self.send(EngineCmd::SetVoiceFilter(self.voice_filter));
            }
            CMD_AUTO_SKIP_CONST => {
                self.auto_skip_const = !self.auto_skip_const;
                self.send(EngineCmd::SetAutoSkipConst(self.auto_skip_const));
            }
            CMD_SEEK_DOWN => {
                self.monitoring = false;
                self.send(EngineCmd::Seek(-1));
            }
            CMD_SEEK_UP => {
                self.monitoring = false;
                self.send(EngineCmd::Seek(1));
            }
            CMD_TUNE_DIALOG => self.open_freq_dialog(cx),
            CMD_MODULATION => {
                let all = Modulation::all();
                let cur = all.iter().position(|&m| m == self.modulation).unwrap_or(0);
                let next = match step {
                    Step::Prev => (cur + all.len() - 1) % all.len(),
                    _ => (cur + 1) % all.len(),
                };
                self.modulation = all[next];
                self.send(EngineCmd::SetModulation(self.modulation));
            }
            CMD_STEP_SIZE => {
                let len = BANDS[self.band_idx].steps_hz.len();
                self.step_idx = match step {
                    Step::Prev => (self.step_idx + len - 1) % len,
                    _ => (self.step_idx + 1) % len,
                };
                self.send(EngineCmd::SetStep(self.current_step_hz()));
            }
            CMD_GAIN => {
                let len = GAIN_OPTIONS.len();
                self.gain_idx = match step {
                    Step::Prev => (self.gain_idx + len - 1) % len,
                    _ => (self.gain_idx + 1) % len,
                };
                self.send(EngineCmd::SetGain(GAIN_OPTIONS[self.gain_idx].0));
            }
            CMD_HANG => {
                let len = HANG_OPTIONS.len();
                self.hang_idx = match step {
                    Step::Prev => (self.hang_idx + len - 1) % len,
                    _ => (self.hang_idx + 1) % len,
                };
                self.send(EngineCmd::SetHang(HANG_OPTIONS[self.hang_idx].0));
            }
            CMD_SOURCE => {
                self.use_demo = !self.use_demo;
                self.send(EngineCmd::Reconnect(self.current_source()));
            }
            CMD_RECONNECT => {
                self.send(EngineCmd::Reconnect(self.current_source()));
                cx.toast("Reconnecting SDR…");
            }
            CMD_KEEP_AWAKE => {
                self.keep_awake = !self.keep_awake;
                cx.keep_awake(self.keep_awake);
            }
            CMD_ANALYZER => {
                self.analyzer_view = !self.analyzer_view;
                self.waterfall.clear();
                self.send(EngineCmd::SetAnalyzer(self.analyzer_view));
            }
            CMD_SPEC_NEXT_BAND => {
                let next = (self.band_idx + 1) % BANDS.len();
                self.switch_to_band(next, cx);
                if self.analyzer_view {
                    self.send(EngineCmd::SetAnalyzer(true));
                }
            }
            CMD_SPEC_BASE => {
                if self.baseline_db.is_some() || self.baseline_left > 0 {
                    self.baseline_db = None;
                    self.baseline_left = 0;
                    self.delta_view = false;
                    cx.toast("Baseline cleared");
                } else {
                    self.baseline_accum = [0.0; ANALYZER_BINS];
                    self.baseline_left = 3;
                    cx.toast("Capturing 3x baseline…");
                }
            }
            CMD_SPEC_DELTA => {
                if self.baseline_db.is_none() {
                    self.baseline_db = Some(self.tel.band_spec_db);
                    self.delta_view = true;
                    self.waterfall.clear();
                    cx.toast("Snap Baseline + Delta ON");
                } else {
                    self.delta_view = !self.delta_view;
                    self.waterfall.clear();
                }
            }
            CMD_SPEC_WFALL => {
                self.show_waterfall = !self.show_waterfall;
            }
            CMD_SPEC_CLEAR => {
                self.waterfall.clear();
                self.send(EngineCmd::ResetMaxHold);
                cx.toast("Peaks cleared");
            }
            CMD_OPEN_RECON => {
                // Release rtl_tcp cleanly so ReconPage owns the USB RTL-SDR dongle!
                self.analyzer_view = false;
                self.stop_engine(cx);
                let data_dir = cx.data_dir();
                cx.push(ReconPage::new(data_dir, self.use_demo));
            }
            _ => {}
        }
    }

    fn answer(&mut self, id: u32, answer: Answer, cx: &mut Cx) {
        if let (CMD_TUNE_DIALOG, Answer::Yes(raw)) = (id, answer) {
            if let Ok(mhz) = raw.trim().replace(',', ".").parse::<f64>() {
                let hz = (mhz * 1_000_000.0).round() as u32;
                let band = &BANDS[self.band_idx];
                if hz >= band.start_hz && hz <= band.end_hz {
                    self.freq_hz = band.snap(hz, self.current_step_hz());
                    self.monitoring = false;
                    self.send(EngineCmd::Tune(self.freq_hz));
                } else {
                    cx.toast_tone(Tone::Warning, &format!("Range: {}", band.short_range));
                }
            } else {
                cx.toast_tone(Tone::Warning, "Invalid frequency");
            }
        }
    }

    fn key(&mut self, key: Key, cx: &mut Cx) {
        if self.analyzer_view {
            match key {
                Key::Left => {
                    self.marker_bin = self.marker_bin.saturating_sub(2);
                    cx.redraw();
                }
                Key::Right => {
                    self.marker_bin = (self.marker_bin + 2).min(ANALYZER_BINS - 1);
                    cx.redraw();
                }
                Key::Up => {
                    self.marker_bin = self.tel.band_peak_bin.min(ANALYZER_BINS - 1);
                    cx.redraw();
                }
                Key::Down => {
                    self.show_max_hold = !self.show_max_hold;
                    cx.redraw();
                }
                Key::Enter => {
                    let target = BANDS[self.band_idx]
                        .snap(self.marker_freq_hz(), self.current_step_hz());
                    self.analyzer_view = false;
                    self.freq_hz = target;
                    self.monitoring = false;
                    self.send(EngineCmd::SetAnalyzer(false));
                    self.send(EngineCmd::Tune(target));
                    cx.toast(&format!("Tuned {} MHz", format_freq_mhz(target)));
                }
                _ => {}
            }
            return;
        }
        match key {
            Key::Left => {
                self.monitoring = false;
                self.send(EngineCmd::Step(-1));
            }
            Key::Right => {
                self.monitoring = false;
                self.send(EngineCmd::Step(1));
            }
            Key::Up => {
                self.squelch_db = (self.squelch_db + 1).min(36);
                self.send(EngineCmd::SetSquelch(self.squelch_db));
            }
            Key::Down => {
                self.squelch_db = (self.squelch_db - 1).max(2);
                self.send(EngineCmd::SetSquelch(self.squelch_db));
            }
            Key::Enter => self.send(EngineCmd::ToggleHold),
            Key::Soft(5) => {
                self.monitoring = !self.monitoring;
                self.send(EngineCmd::SetMonitoring(self.monitoring));
            }
            Key::Soft(6) => self.send(EngineCmd::NextActive),
            Key::Soft(7) => {
                self.send(EngineCmd::SkipCurrent);
                cx.toast(&format!("Skipped {}", format_freq_mhz(self.freq_hz)));
            }
            _ => {}
        }
    }

    fn draw(&self, ui: &mut Ui) {
        let t = *ui.theme();
        let (x, w) = ui.column();
        let band = &BANDS[self.band_idx];

        if self.analyzer_view {
            let mbin = self.marker_bin.min(ANALYZER_BINS - 1);
            let m_hz = self.marker_freq_hz();
            let m_live = self.tel.band_spec_db[mbin];
            let m_peak = self.tel.band_max_db[mbin];
            let delta_on = self.delta_view && self.baseline_db.is_some();

            // 1. Marker readout header (16 px)
            let r1 = ui.take(16);
            let hdr = if let Some(base) = self.baseline_db.as_ref() {
                let dm = m_live - base[mbin];
                let tag = if dm >= 6.0 { "NEW!" } else if delta_on { "DELTA" } else { "BASE" };
                format!(
                    "{} {}M {:+.0}dB PK:{:.0} {}",
                    if delta_on { "dMKR" } else { "MKR" },
                    format_freq_mhz(m_hz),
                    dm,
                    m_peak,
                    tag
                )
            } else if self.baseline_left > 0 {
                format!("CAPTURING BASELINE ({})…", self.baseline_left)
            } else {
                format!(
                    "MKR {}M  {:.0}dB  PK:{:.0}  FLR:{:.0}",
                    format_freq_mhz(m_hz),
                    m_live,
                    m_peak,
                    self.tel.band_noise_db
                )
            };
            let hdr_col = if self.baseline_db.is_some_and(|b| m_live - b[mbin] >= 6.0) {
                t.c.tone(Tone::Critical)
            } else {
                t.c.accent
            };
            t.f.small_bold.draw_elided(ui.canvas(), x, r1.y + 11, &hdr, w, hdr_col);

            // 2. Spectrum plot (54 px with waterfall, 94 px without)
            let spec_h = if self.show_waterfall { 54 } else { 94 };
            let r2 = ui.take(spec_h);
            let sbox = Rect::new(x, r2.y + 1, w, r2.h - 2);
            ui.canvas().round_rect(sbox, 3, t.c.surface);

            let ix = sbox.x + 2;
            let iy = sbox.y + 2;
            let iw = (sbox.w - 4).max(1);
            let ih = (sbox.h - 4).max(1);

            let val_to_y = |v: f32| -> i32 {
                let norm = if delta_on {
                    (v / 36.0).clamp(0.0, 1.0)
                } else {
                    ((v + 108.0) / 76.0).clamp(0.0, 1.0)
                };
                iy + ih - (norm * ih as f32) as i32
            };
            if delta_on {
                let ty = val_to_y(6.0);
                ui.canvas().fill(Rect::new(ix, ty, iw, 1), rgb565(170, 50, 50));
            } else {
                let flr_y = val_to_y(self.tel.band_noise_db);
                ui.canvas().fill(Rect::new(ix, flr_y, iw, 1), rgb565(55, 72, 95));
            }

            for i in 0..ANALYZER_BINS {
                let bx0 = ix + (i as i32 * iw) / ANALYZER_BINS as i32;
                let bx1 = ix + ((i + 1) as i32 * iw) / ANALYZER_BINS as i32;
                let bw = (bx1 - bx0).max(1);
                let base_v = self.baseline_db.map(|b| b[i]);
                let delta_v = base_v.map(|b| self.tel.band_spec_db[i] - b).unwrap_or(0.0);
                let is_anom = base_v.is_some() && delta_v >= 6.0;
                let plot_v = if delta_on { delta_v.max(0.0) } else { self.tel.band_spec_db[i] };
                let live_y = val_to_y(plot_v);
                let bh = (iy + ih - live_y).max(0);
                if bh > 0 {
                    let snr = self.tel.band_spec_db[i] - self.tel.band_noise_db;
                    let col = if is_anom {
                        t.c.tone(Tone::Critical)
                    } else if snr >= self.tel.squelch_db as f32 {
                        t.c.tone(Tone::Ok)
                    } else {
                        t.c.accent
                    };
                    ui.canvas().fill(Rect::new(bx0, live_y, bw, bh), col);
                }
                if let Some(bv) = base_v {
                    if !delta_on {
                        ui.canvas().fill(Rect::new(bx0, val_to_y(bv), bw, 1), rgb565(45, 212, 191));
                    }
                    if is_anom {
                        ui.canvas().fill(Rect::new(bx0, iy, bw, 3), t.c.tone(Tone::Critical));
                    }
                }
                if self.show_max_hold {
                    let pk_v = if delta_on {
                        (self.tel.band_max_db[i] - base_v.unwrap_or(self.tel.band_noise_db)).max(0.0)
                    } else {
                        self.tel.band_max_db[i]
                    };
                    ui.canvas().fill(Rect::new(bx0, val_to_y(pk_v), bw, 2), t.c.tone(Tone::Warning));
                }
            }
            let mx = ix + (mbin as i32 * iw) / ANALYZER_BINS as i32;
            ui.canvas().fill(Rect::new(mx, iy, 1, ih), t.c.tone(Tone::Critical));

            // 3. Scrolling Thermal Waterfall (42 px)
            if self.show_waterfall {
                let r3 = ui.take(42);
                let wbox = Rect::new(x, r3.y + 2, w, r3.h - 3);
                ui.canvas().fill(wbox, rgb565(6, 10, 18));
                let wx = wbox.x + 2;
                let wy = wbox.y + 1;
                let ww = (wbox.w - 4).max(1);
                let row_h = ((wbox.h - 2) / WFALL_ROWS as i32).max(1);
                for (ri, row) in self.waterfall.iter().take(WFALL_ROWS).enumerate() {
                    let ry = wy + ri as i32 * row_h;
                    if ry + row_h > wbox.y + wbox.h {
                        break;
                    }
                    for (i, &val) in row.iter().enumerate() {
                        let bx0 = wx + (i as i32 * ww) / ANALYZER_BINS as i32;
                        let bx1 = wx + ((i + 1) as i32 * ww) / ANALYZER_BINS as i32;
                        ui.canvas().fill(
                            Rect::new(bx0, ry, (bx1 - bx0).max(1), row_h),
                            thermal_color(val),
                        );
                    }
                }
                ui.canvas().fill(Rect::new(mx, wy, 1, wbox.h - 2), rgb565(255, 255, 255));
            }

            // 4. Footer axis
            let r4 = ui.take(14);
            let s_lbl = format_freq_mhz(band.start_hz);
            let e_lbl = format_freq_mhz(band.end_hz);
            let c_lbl = "Ent=Tune · w=Back · t=Recon";
            t.f.small.draw(ui.canvas(), x, r4.y + 10, &s_lbl, t.c.muted);
            let ew = t.f.small.measure(&e_lbl);
            t.f.small.draw(ui.canvas(), x + w - ew, r4.y + 10, &e_lbl, t.c.muted);
            let cw = t.f.small.measure(c_lbl);
            t.f.small.draw(ui.canvas(), x + (w - cw) / 2, r4.y + 10, c_lbl, t.c.muted);
            return;
        }

        // 1. Frequency row (30 px) + mode/step badge on right.
        let freq_rect = ui.take(30);
        let freq_str = format!("{} MHz", format_freq_mhz(self.tel.freq_hz));
        let freq_color = if self.tel.squelch_open {
            t.c.tone(Tone::Ok)
        } else if self.tel.mode == RunMode::NoDevice {
            t.c.muted
        } else {
            t.c.fg
        };
        t.f.big
            .draw(ui.canvas(), x, freq_rect.y + 24, &freq_str, freq_color);

        let badge = format!(
            "{} · {}",
            self.tel.modulation.label(),
            format_step(self.tel.step_hz)
        );
        let bw = t.f.small.measure(&badge);
        let badge_rect = Rect::new(x + w - bw - 10, freq_rect.y + 6, bw + 10, 17);
        ui.canvas().round_rect(badge_rect, 4, t.c.surface);
        t.f.small.draw(
            ui.canvas(),
            badge_rect.x + 5,
            badge_rect.y + 12,
            &badge,
            t.c.accent,
        );

        // 2. Station label + active channel count row (15 px).
        let id_row = ui.take(15);
        let right_info = if self.tel.channel_hits > 0 {
            format!("{}x · {} ch", self.tel.channel_hits, self.tel.active_count)
        } else {
            format!(
                "{} active / {} ch",
                self.tel.active_count, self.tel.learned_count
            )
        };
        let rw_info = t.f.small.measure(&right_info);
        t.f.small.draw(
            ui.canvas(),
            x + w - rw_info,
            id_row.y + 11,
            &right_info,
            t.c.muted,
        );

        let left_w = (w - rw_info - 8).max(40);
        if !self.tel.station_label.is_empty() {
            let lbl_col = if self.tel.squelch_open {
                t.c.tone(Tone::Ok)
            } else {
                t.c.accent
            };
            t.f.small_bold.draw_elided(
                ui.canvas(),
                x,
                id_row.y + 11,
                &self.tel.station_label,
                left_w,
                lbl_col,
            );
        } else {
            let fallback = if self.tel.mode == RunMode::Mapping {
                format!("Sweep #{}", self.tel.total_sweeps + 1)
            } else {
                format!("{} {}", band.name, self.tel.modulation.label())
            };
            t.f.small
                .draw_elided(ui.canvas(), x, id_row.y + 11, &fallback, left_w, t.c.muted);
        }

        // 3. S-Meter bar + Squelch threshold tick + SNR readout (22 px).
        let meter_row = ui.take(22);
        let label_str = format!(
            "SNR {:+02.0}dB  SQL +{}dB",
            self.tel.snr_db, self.tel.squelch_db
        );
        t.f.small
            .draw(ui.canvas(), x, meter_row.y + 9, &label_str, t.c.muted);

        let right_lbl = if let Some(ct) = self.tel.ctcss_hz {
            format!("CT {ct:.1}Hz")
        } else if self.tel.mode == RunMode::Verifying {
            "CHK".into()
        } else if self.tel.squelch_open {
            if self.tel.voice_filter && self.tel.modulation != Modulation::Wfm {
                "VOICE".into()
            } else {
                "OPEN".into()
            }
        } else {
            "MUTED".into()
        };
        let rw = t.f.small.measure(&right_lbl);
        let right_col = if self.tel.ctcss_hz.is_some() {
            t.c.tone(Tone::Warning)
        } else if self.tel.mode == RunMode::Verifying {
            t.c.tone(Tone::Info)
        } else if self.tel.squelch_open {
            t.c.tone(Tone::Ok)
        } else {
            t.c.muted
        };
        t.f.small
            .draw(ui.canvas(), x + w - rw, meter_row.y + 9, &right_lbl, right_col);

        let bar_y = meter_row.y + 13;
        let bar_h = 7;
        ui.canvas()
            .round_rect(Rect::new(x, bar_y, w, bar_h), 2, t.c.surface);

        let fill_frac = (self.tel.snr_db / 36.0).clamp(0.0, 1.0);
        let fill_w = (w as f32 * fill_frac) as i32;
        if fill_w > 1 {
            let fill_col = if self.tel.squelch_open {
                t.c.tone(Tone::Ok)
            } else {
                t.c.accent
            };
            ui.canvas()
                .round_rect(Rect::new(x, bar_y, fill_w, bar_h), 2, fill_col);
        }

        let sql_x =
            x + ((w as f32) * (self.tel.squelch_db as f32 / 36.0).clamp(0.0, 1.0)) as i32;
        ui.canvas().fill(
            Rect::new(sql_x.clamp(x, x + w - 2), bar_y - 2, 2, bar_h + 4),
            t.c.tone(Tone::Warning),
        );

        // 4. Compact 64-bar live mini-spectrum (42 px).
        let spec_rect = ui.take(42);
        let spec_box = Rect::new(x, spec_rect.y + 3, w, spec_rect.h - 5);
        ui.canvas().round_rect(spec_box, 3, t.c.surface);

        let inner_x = spec_box.x + 2;
        let inner_y = spec_box.y + 2;
        let inner_w = (spec_box.w - 4).max(1);
        let inner_h = (spec_box.h - 4).max(1);

        let mid_x = inner_x + inner_w / 2;
        ui.canvas()
            .fill(Rect::new(mid_x, inner_y, 1, inner_h), t.c.border);

        for (i, &val) in self.tel.spectrum.iter().enumerate() {
            let bx0 = inner_x + (i as i32 * inner_w) / SPECTRUM_BARS as i32;
            let bx1 = inner_x + ((i + 1) as i32 * inner_w) / SPECTRUM_BARS as i32;
            let bw = (bx1 - bx0).max(1);
            let bh = ((val as i32) * inner_h) / 100;
            if bh > 0 {
                let is_center = (29..=34).contains(&i);
                let col = if is_center && self.tel.squelch_open {
                    t.c.tone(Tone::Ok)
                } else if is_center {
                    t.c.accent
                } else {
                    t.c.muted
                };
                ui.canvas()
                    .fill(Rect::new(bx0, inner_y + inner_h - bh, bw, bh), col);
            }
        }

        // 5. Status line (18 px).
        let foot = ui.take(18);
        let status_col = if self.tel.mode == RunMode::NoDevice {
            t.c.tone(Tone::Critical)
        } else {
            t.c.muted
        };
        t.f.small.draw_elided(
            ui.canvas(),
            x,
            foot.y + 12,
            &self.tel.status_line,
            w,
            status_col,
        );
    }
}

/// Page 2: Band Selector (`b` key) covering all RTL-SDR V3 bands.
struct BandsPage {
    zones: Arc<Mutex<SharedZones>>,
    pending: Arc<Mutex<Option<PendingAction>>>,
    current_idx: usize,
    list: List,
    counts: Vec<usize>,
}

impl BandsPage {
    fn new(
        zones: Arc<Mutex<SharedZones>>,
        pending: Arc<Mutex<Option<PendingAction>>>,
        current_idx: usize,
    ) -> Self {
        let mut list = List::new();
        list.select(current_idx);
        let counts = if let Ok(z) = zones.lock() {
            BANDS.iter().map(|b| z.active.band_count(b.id)).collect()
        } else {
            vec![0; BANDS.len()]
        };
        Self {
            zones,
            pending,
            current_idx,
            list,
            counts,
        }
    }
}

impl Page for BandsPage {
    fn title(&self) -> &str {
        "Bands"
    }

    fn key(&mut self, key: Key, cx: &mut Cx) {
        if let Some(Action::Open(idx)) = self.list.key(key)
            && idx < BANDS.len()
        {
            if let Ok(mut p) = self.pending.lock() {
                *p = Some(PendingAction::SwitchBand(idx));
            }
            cx.toast(&format!("{} ({})", BANDS[idx].name, BANDS[idx].modulation.label()));
            cx.back();
        }
    }

    fn draw(&self, ui: &mut Ui) {
        let _ = &self.zones;
        let labels: Vec<String> = BANDS
            .iter()
            .zip(self.counts.iter())
            .map(|(b, &cnt)| {
                if cnt > 0 {
                    format!("{} ({cnt})", b.name)
                } else {
                    b.name.to_string()
                }
            })
            .collect();

        let values: Vec<String> = BANDS
            .iter()
            .map(|b| format!("{} · {}", b.short_range, b.modulation.label()))
            .collect();

        let rows: Vec<Row<'_>> = labels
            .iter()
            .zip(values.iter())
            .enumerate()
            .map(|(i, (lbl, val))| {
                if i == self.current_idx {
                    Row::pick(lbl, true).value(val)
                } else {
                    Row::link(lbl).value(val)
                }
            })
            .collect();

        ui.list(&self.list, &rows);
    }
}

/// Page 3: Learned Active Channels in the current Zone & Band (sorted by hits).
struct ChannelsPage {
    zones: Arc<Mutex<SharedZones>>,
    pending: Arc<Mutex<Option<PendingAction>>>,
    band_idx: usize,
    auto_skip_const: bool,
    list: List,
    items: Vec<ChannelEntry>,
    header_ctx: String,
    refresh_timer: Option<Timer>,
}

impl ChannelsPage {
    fn new(
        zones: Arc<Mutex<SharedZones>>,
        pending: Arc<Mutex<Option<PendingAction>>>,
        band_idx: usize,
        auto_skip_const: bool,
    ) -> Self {
        let mut this = Self {
            zones,
            pending,
            band_idx,
            auto_skip_const,
            list: List::new(),
            items: Vec::new(),
            header_ctx: String::new(),
            refresh_timer: None,
        };
        this.reload();
        this
    }

    fn band_id(&self) -> &'static str {
        BANDS[self.band_idx].id
    }

    fn reload(&mut self) {
        let bid = self.band_id();
        if let Ok(z) = self.zones.lock() {
            self.header_ctx = format!("{} · {}", z.active.name, BANDS[self.band_idx].name);
            self.items = z.active.sorted_channels(bid, self.auto_skip_const);
        }
    }

    fn selected_channel(&self) -> Option<&ChannelEntry> {
        self.items.get(self.list.selected())
    }
}

impl Page for ChannelsPage {
    fn title(&self) -> &str {
        "Active Channels"
    }

    fn context(&self) -> Option<&str> {
        Some(&self.header_ctx)
    }

    fn bars(&self) -> Bars {
        let skip_lbl = match self.selected_channel() {
            Some(ch) if ch.is_effectively_skipped(self.auto_skip_const) => "Keep",
            _ => "Skip",
        };
        Bars::top()
            .chip(
                5,
                Chip::new("radar", "Hop")
                    .runs(CH_HOP_ONLY)
                    .disabled(self.items.is_empty()),
            )
            .chip(
                7,
                Chip::new("ban", skip_lbl)
                    .runs(CH_TOGGLE_SKIP)
                    .disabled(self.items.is_empty()),
            )
    }

    fn commands(&self, c: &mut Commands) {
        c.group("Band Channels");
        c.add(
            Command::action(CH_HOP_ONLY, "Hop active only")
                .keys("5")
                .enabled(!self.items.is_empty()),
        );
        c.add(
            Command::action(CH_TOGGLE_SKIP, "Toggle skip/keep")
                .keys("7")
                .enabled(!self.items.is_empty()),
        );
        c.add(
            Command::action(CH_PRUNE_WEAK, "Prune 1-hit noise")
                .enabled(!self.items.is_empty()),
        );
        c.add(Command::action(CH_AUTO_NAME, "Auto-name zone"));
        c.add(
            Command::action(CH_RESET_BAND, "Clear this band")
                .confirm()
                .enabled(!self.items.is_empty()),
        );
    }

    fn start(&mut self, cx: &mut Cx) {
        self.reload();
        self.refresh_timer = Some(cx.every(600));
    }

    fn stop(&mut self, cx: &mut Cx) {
        if let Some(t) = self.refresh_timer.take() {
            cx.cancel(t);
        }
    }

    fn timer(&mut self, _: Timer, cx: &mut Cx) {
        self.reload();
        cx.redraw();
    }

    fn command(&mut self, id: u32, _: Step, cx: &mut Cx) {
        let bid = self.band_id();
        match id {
            CH_HOP_ONLY => {
                if let Ok(mut p) = self.pending.lock() {
                    *p = Some(PendingAction::StartHopOnly);
                }
                cx.back();
            }
            CH_TOGGLE_SKIP => {
                if let Some(ch) = self.selected_channel().cloned() {
                    let state = if let Ok(mut z) = self.zones.lock() {
                        let next = z.active.toggle_skip(bid, ch.freq_hz, self.auto_skip_const);
                        z.save_active();
                        next
                    } else {
                        SkipState::Auto
                    };
                    self.reload();
                    let msg = match state {
                        SkipState::Skipped => "Channel skipped",
                        SkipState::ForceKeep => "Channel kept in hop",
                        SkipState::Auto => "Channel active",
                    };
                    cx.toast(msg);
                }
            }
            CH_PRUNE_WEAK => {
                let removed = if let Ok(mut z) = self.zones.lock() {
                    let r = z.active.prune_single_hits(bid);
                    z.save_active();
                    r
                } else {
                    0
                };
                self.reload();
                cx.toast(&format!("Pruned {removed} weak"));
            }
            CH_AUTO_NAME => {
                let name = if let Ok(mut z) = self.zones.lock() {
                    z.force_auto_name();
                    z.active.name.clone()
                } else {
                    String::new()
                };
                self.reload();
                cx.toast(&format!("Zone: {name}"));
            }
            CH_RESET_BAND => {
                if let Ok(mut z) = self.zones.lock() {
                    z.reset_band_channels(bid);
                }
                if let Ok(mut p) = self.pending.lock() {
                    *p = Some(PendingAction::ZoneChanged);
                }
                self.reload();
                cx.toast("Band channels cleared");
            }
            _ => {}
        }
    }

    fn key(&mut self, key: Key, cx: &mut Cx) {
        if let Some(Action::Open(idx)) = self.list.key(key)
            && let Some(ch) = self.items.get(idx)
        {
            if let Ok(mut p) = self.pending.lock() {
                *p = Some(PendingAction::Tune(ch.freq_hz));
            }
            cx.back();
        }
    }

    fn draw(&self, ui: &mut Ui) {
        if self.items.is_empty() {
            ui.notice(
                "radio",
                Some(Tone::Info),
                "No RX frequencies learned yet",
                "Press 5 (Mon) on the main screen to start learning active frequencies in this band.",
                &[],
            );
            return;
        }

        let labels: Vec<String> = self
            .items
            .iter()
            .map(|ch| {
                let f = format_freq_mhz(ch.freq_hz);
                if ch.label.is_empty() {
                    format!("{f} MHz")
                } else {
                    format!("{f} {}", ch.label)
                }
            })
            .collect();

        let values: Vec<String> = self
            .items
            .iter()
            .map(|ch| {
                if ch.skip_state == SkipState::Skipped {
                    "SKIP".to_string()
                } else if ch.constant && ch.skip_state == SkipState::Auto {
                    if self.auto_skip_const {
                        format!("{}x CONST", ch.hits)
                    } else {
                        format!("{}x +{:.0}dB", ch.hits, ch.peak_snr)
                    }
                } else {
                    format!("{}x +{:.0}dB", ch.hits, ch.peak_snr)
                }
            })
            .collect();

        let rows: Vec<Row<'_>> = labels
            .iter()
            .zip(values.iter())
            .zip(self.items.iter())
            .map(|((lbl, val), ch)| {
                let icon = if ch.is_effectively_skipped(self.auto_skip_const) {
                    "ban"
                } else {
                    "radio"
                };
                Row::link(lbl).value(val).icon(icon)
            })
            .collect();

        ui.list(&self.list, &rows);
    }
}

/// Page 4: Saved Location Zones (switch, create for new area, rename, delete).
struct ZonesPage {
    zones: Arc<Mutex<SharedZones>>,
    pending: Arc<Mutex<Option<PendingAction>>>,
    list: List,
    items: Vec<ZoneSummary>,
    active_id: String,
}

impl ZonesPage {
    fn new(zones: Arc<Mutex<SharedZones>>, pending: Arc<Mutex<Option<PendingAction>>>) -> Self {
        let mut this = Self {
            zones,
            pending,
            list: List::new(),
            items: Vec::new(),
            active_id: String::new(),
        };
        this.reload();
        this
    }

    fn reload(&mut self) {
        if let Ok(mut z) = self.zones.lock() {
            z.save_active();
            self.active_id = z.active.id.clone();
            self.items = z.zones.clone();
        }
    }

    fn selected_zone(&self) -> Option<&ZoneSummary> {
        self.items.get(self.list.selected())
    }
}

impl Page for ZonesPage {
    fn title(&self) -> &str {
        "Zones"
    }

    fn bars(&self) -> Bars {
        let can_del = self
            .selected_zone()
            .is_some_and(|z| z.id != self.active_id);
        Bars::top()
            .chip(5, Chip::new("plus", "New").runs(ZN_NEW))
            .chip(6, Chip::new("pencil", "Rename").runs(ZN_RENAME))
            .chip(
                7,
                Chip::new("trash-2", "Delete")
                    .runs(ZN_DELETE)
                    .danger()
                    .hold()
                    .disabled(!can_del),
            )
    }

    fn commands(&self, c: &mut Commands) {
        c.group("Zones");
        c.add(Command::action(ZN_NEW, "New zone (new area)").keys("n"));
        c.add(Command::action(ZN_RENAME, "Rename zone").keys("r").opens());
        c.add(Command::action(ZN_AUTO_NAME, "Auto-name active"));
        c.add(
            Command::action(ZN_DELETE, "Delete zone")
                .confirm()
                .enabled(self.selected_zone().is_some_and(|z| z.id != self.active_id)),
        );
    }

    fn start(&mut self, _: &mut Cx) {
        self.reload();
    }

    fn command(&mut self, id: u32, _: Step, cx: &mut Cx) {
        match id {
            ZN_NEW => {
                if let Ok(mut z) = self.zones.lock() {
                    z.create_zone(None);
                }
                if let Ok(mut p) = self.pending.lock() {
                    *p = Some(PendingAction::ZoneChanged);
                }
                self.reload();
                cx.toast("Created new zone");
                cx.back();
            }
            ZN_RENAME => {
                if let Some(z) = self.selected_zone() {
                    let d = Dialog::text("Zone name", "e.g. Antwerp")
                        .value(&z.name)
                        .yes("save");
                    cx.ask(ZN_RENAME, d);
                }
            }
            ZN_AUTO_NAME => {
                let name = if let Ok(mut z) = self.zones.lock() {
                    z.force_auto_name();
                    z.active.name.clone()
                } else {
                    String::new()
                };
                self.reload();
                cx.toast(&format!("Zone: {name}"));
            }
            ZN_DELETE => {
                if let Some(sel) = self.selected_zone().cloned() {
                    let ok = self
                        .zones
                        .lock()
                        .map(|mut z| z.delete_zone(&sel.id))
                        .unwrap_or(false);
                    self.reload();
                    if ok {
                        cx.toast(&format!("Deleted {}", sel.name));
                    } else {
                        cx.toast_tone(Tone::Warning, "Cannot delete active zone");
                    }
                }
            }
            _ => {}
        }
    }

    fn answer(&mut self, id: u32, answer: Answer, cx: &mut Cx) {
        if let (ZN_RENAME, Answer::Yes(name)) = (id, answer)
            && let Some(sel) = self.selected_zone().cloned()
            && !name.trim().is_empty()
        {
            if let Ok(mut z) = self.zones.lock() {
                z.rename_zone(&sel.id, &name);
            }
            if let Ok(mut p) = self.pending.lock() {
                *p = Some(PendingAction::ZoneChanged);
            }
            self.reload();
            cx.toast(&format!("Renamed to {}", name.trim()));
        }
    }

    fn key(&mut self, key: Key, cx: &mut Cx) {
        if let Some(Action::Open(idx)) = self.list.key(key)
            && let Some(sel) = self.items.get(idx).cloned()
        {
            if let Ok(mut z) = self.zones.lock() {
                z.switch_zone(&sel.id);
            }
            if let Ok(mut p) = self.pending.lock() {
                *p = Some(PendingAction::ZoneChanged);
            }
            cx.toast(&format!("Zone: {}", sel.name));
            cx.back();
        }
    }

    fn draw(&self, ui: &mut Ui) {
        let labels: Vec<String> = self
            .items
            .iter()
            .map(|z| format!("{} ({} ch)", z.name, z.channel_count))
            .collect();

        let rows: Vec<Row<'_>> = labels
            .iter()
            .zip(self.items.iter())
            .map(|(lbl, z)| Row::pick(lbl, z.id == self.active_id))
            .collect();

        ui.list(&self.list, &rows);
    }
}

/// Page 5: Standalone Digital RF Recon (`t` key) — ADS-B 1090 Radar, AIS 162 Vessels, rtl_433 / TPMS!
struct ReconPage {
    data_dir: PathBuf,
    demo: bool,
    mode: ReconMode,
    rtl433_freq_hz: u32,
    radar_view: bool,
    range_km: f32,
    scroll: usize,
    handle: Option<ReconHandle>,
    timer: Option<Timer>,
    snap: ReconSnapshot,
    last_seq: u64,
}

impl ReconPage {
    fn new(data_dir: PathBuf, demo: bool) -> Self {
        Self {
            data_dir,
            demo,
            mode: ReconMode::Adsb1090,
            rtl433_freq_hz: 433_920_000,
            radar_view: true,
            range_km: 100.0,
            scroll: 0,
            handle: None,
            timer: None,
            snap: ReconSnapshot::initial(ReconMode::Adsb1090, 433_920_000),
            last_seq: 0,
        }
    }

    fn restart_worker(&mut self) {
        if let Some(mut h) = self.handle.take() {
            h.stop();
        }
        self.scroll = 0;
        self.last_seq = 0;
        self.snap = ReconSnapshot::initial(self.mode, self.rtl433_freq_hz);
        self.handle = Some(ReconHandle::spawn(
            self.mode,
            self.rtl433_freq_hz,
            self.data_dir.clone(),
            self.demo,
        ));
    }

    fn draw_radar(&self, ui: &mut Ui, x: i32, w: i32, h: i32) {
        let t = *ui.theme();
        let area = ui.take(h);
        let box_r = Rect::new(x, area.y + 1, w, area.h - 2);
        ui.canvas().fill(box_r, rgb565(6, 11, 20));

        // Left square circular radar scope + right telemetry legend
        let rad = ((box_r.h - 8) / 2).min(48).max(20);
        let cx = box_r.x + rad + 8;
        let cy = box_r.y + box_r.h / 2;

        // Concentric range rings (50% & 100%) via pixel circle plot
        for (r_frac, col) in [(0.5f32, rgb565(24, 42, 62)), (1.0f32, rgb565(42, 72, 102))] {
            let rr = (rad as f32 * r_frac) as i32;
            for deg in (0..360).step_by(4) {
                let a = (deg as f32).to_radians();
                let px = cx + (rr as f32 * a.cos()) as i32;
                let py = cy + (rr as f32 * a.sin()) as i32;
                ui.canvas().fill(Rect::new(px, py, 1, 1), col);
            }
        }
        // Crosshair + receiver QTH dot
        ui.canvas().fill(Rect::new(cx - rad, cy, rad * 2 + 1, 1), rgb565(18, 32, 48));
        ui.canvas().fill(Rect::new(cx, cy - rad, 1, rad * 2 + 1), rgb565(18, 32, 48));
        ui.canvas().fill(Rect::new(cx - 2, cy - 2, 4, 4), rgb565(244, 114, 182));

        let km_per_deg_lat = 111.32f64;
        let km_per_deg_lon = 111.32f64 * DEFAULT_REF_LAT.to_radians().cos();

        let info_x = cx + rad + 10;
        let info_w = (box_r.x + box_r.w - info_x - 3).max(40);
        let mut y_cur = box_r.y + 12;

        if self.mode == ReconMode::Adsb1090 {
            let hdr = format!("ADS-B {}km ({})", self.range_km as i32, self.snap.aircraft.len());
            t.f.small_bold.draw_elided(ui.canvas(), info_x, y_cur, &hdr, info_w, t.c.accent);
            y_cur += 14;
            for (idx, ac) in self.snap.aircraft.iter().enumerate() {
                if let (Some(lat), Some(lon)) = (ac.lat, ac.lon) {
                    let dx_km = (lon - DEFAULT_REF_LON) * km_per_deg_lon;
                    let dy_km = (lat - DEFAULT_REF_LAT) * km_per_deg_lat;
                    let px = cx + ((dx_km / self.range_km as f64) * rad as f64) as i32;
                    let py = cy - ((dy_km / self.range_km as f64) * rad as f64) as i32;
                    if (px - cx).abs() <= rad && (py - cy).abs() <= rad {
                        ui.canvas().fill(Rect::new(px - 2, py - 2, 4, 4), t.c.accent);
                    }
                }
                if idx < 5 && y_cur <= box_r.y + box_r.h - 4 {
                    let name = if ac.callsign.is_empty() { &ac.icao } else { &ac.callsign };
                    let fl = ac.alt_ft.map(|a| format!("F{:03}", (a / 100).max(0))).unwrap_or_else(|| "—".into());
                    let dk = ac.dist_km.map(|d| format!("{d:.0}k")).unwrap_or_else(|| "—".into());
                    let row = format!("{name:<7} {fl} {dk}");
                    t.f.small.draw_elided(ui.canvas(), info_x, y_cur, &row, info_w, t.c.fg);
                    y_cur += 13;
                }
            }
            if self.snap.aircraft.is_empty() {
                t.f.small.draw_elided(ui.canvas(), info_x, y_cur, "Listening 1090…", info_w, t.c.muted);
            }
        } else {
            let hdr = format!("AIS {}km ({})", self.range_km as i32, self.snap.vessels.len());
            t.f.small_bold.draw_elided(ui.canvas(), info_x, y_cur, &hdr, info_w, t.c.tone(Tone::Ok));
            y_cur += 14;
            for (idx, v) in self.snap.vessels.iter().enumerate() {
                if let (Some(lat), Some(lon)) = (v.lat, v.lon) {
                    let dx_km = (lon - DEFAULT_REF_LON) * km_per_deg_lon;
                    let dy_km = (lat - DEFAULT_REF_LAT) * km_per_deg_lat;
                    let px = cx + ((dx_km / self.range_km as f64) * rad as f64) as i32;
                    let py = cy - ((dy_km / self.range_km as f64) * rad as f64) as i32;
                    if (px - cx).abs() <= rad && (py - cy).abs() <= rad {
                        ui.canvas().fill(Rect::new(px - 2, py - 2, 4, 4), t.c.tone(Tone::Ok));
                    }
                }
                if idx < 5 && y_cur <= box_r.y + box_r.h - 4 {
                    let name = if v.name.is_empty() { &v.mmsi } else { &v.name };
                    let sog = v.sog_kt.map(|s| format!("{s:.0}kt")).unwrap_or_else(|| "—".into());
                    let row = format!("{name} {sog}");
                    t.f.small.draw_elided(ui.canvas(), info_x, y_cur, &row, info_w, t.c.fg);
                    y_cur += 13;
                }
            }
            if self.snap.vessels.is_empty() {
                t.f.small.draw_elided(ui.canvas(), info_x, y_cur, "Listening 162MHz…", info_w, t.c.muted);
            }
        }
    }
}

impl Page for ReconPage {
    fn title(&self) -> &str {
        "Digital Recon"
    }

    fn icon(&self) -> &str {
        "radar"
    }

    fn status(&self) -> Option<(&str, Tone)> {
        if self.snap.running {
            Some((self.mode.label(), Tone::Ok))
        } else {
            Some(("STOP", Tone::Warning))
        }
    }

    fn bars(&self) -> Bars {
        let opt_lbl = match self.mode {
            ReconMode::Rtl433 => {
                if self.rtl433_freq_hz > 600_000_000 {
                    "868M"
                } else {
                    "433M"
                }
            }
            _ => match self.range_km as i32 {
                50 => "50km",
                200 => "200k",
                _ => "100k",
            },
        };
        let view_lbl = if self.mode == ReconMode::Rtl433 {
            "List"
        } else if self.radar_view {
            "List"
        } else {
            "Radar"
        };
        Bars::top()
            .chip(5, Chip::new("repeat", self.mode.label()).runs(REC_MODE))
            .chip(6, Chip::new("radio", opt_lbl).runs(REC_OPT))
            .chip(7, Chip::new("layers", view_lbl).runs(REC_VIEW))
    }

    fn start(&mut self, cx: &mut Cx) {
        self.timer = Some(cx.every(300));
        self.restart_worker();
    }

    fn stop(&mut self, cx: &mut Cx) {
        if let Some(t) = self.timer.take() {
            cx.cancel(t);
        }
        if let Some(mut h) = self.handle.take() {
            h.stop();
        }
    }

    fn timer(&mut self, _: Timer, cx: &mut Cx) {
        if let Some(h) = self.handle.as_ref() {
            let s = h.snapshot();
            if s.seq != self.last_seq {
                self.last_seq = s.seq;
                self.snap = s;
                cx.redraw();
            }
        }
    }

    fn command(&mut self, id: u32, _: Step, cx: &mut Cx) {
        match id {
            REC_MODE => {
                self.mode = self.mode.next();
                self.restart_worker();
                cx.toast(&format!("Recon: {}", self.mode.label()));
            }
            REC_OPT => {
                if self.mode == ReconMode::Rtl433 {
                    self.rtl433_freq_hz = if self.rtl433_freq_hz > 600_000_000 {
                        433_920_000
                    } else {
                        868_300_000
                    };
                    self.restart_worker();
                } else {
                    self.range_km = match self.range_km as i32 {
                        50 => 100.0,
                        100 => 200.0,
                        _ => 50.0,
                    };
                    cx.redraw();
                }
            }
            REC_VIEW => {
                self.radar_view = !self.radar_view;
                cx.redraw();
            }
            _ => {}
        }
    }

    fn key(&mut self, key: Key, cx: &mut Cx) {
        match key {
            Key::Up => {
                self.scroll = self.scroll.saturating_sub(1);
                cx.redraw();
            }
            Key::Down => {
                self.scroll = self.scroll.saturating_add(1);
                cx.redraw();
            }
            Key::Enter => {
                if self.mode != ReconMode::Rtl433 {
                    self.radar_view = !self.radar_view;
                    cx.redraw();
                }
            }
            _ => {}
        }
    }

    fn draw(&self, ui: &mut Ui) {
        let t = *ui.theme();
        let (x, w) = ui.column();

        // Status / mode banner (15 px)
        let r_top = ui.take(15);
        t.f.small_bold.draw_elided(
            ui.canvas(),
            x,
            r_top.y + 11,
            &self.snap.status,
            w,
            if self.snap.running { t.c.accent } else { t.c.tone(Tone::Warning) },
        );

        if self.mode != ReconMode::Rtl433 && self.radar_view {
            self.draw_radar(ui, x, w, 96);
        } else {
            // Scrollable table list (6 rows x 16 px = 96 px)
            let area = ui.take(96);
            ui.canvas().round_rect(Rect::new(x, area.y + 1, w, area.h - 2), 3, t.c.surface);
            let mut ry = area.y + 13;
            match self.mode {
                ReconMode::Adsb1090 => {
                    let max_s = self.snap.aircraft.len().saturating_sub(6);
                    let start = self.scroll.min(max_s);
                    for ac in self.snap.aircraft.iter().skip(start).take(6) {
                        let name = if ac.callsign.is_empty() { &ac.icao } else { &ac.callsign };
                        let alt = ac.alt_ft.map(|a| format!("{a}ft")).unwrap_or_else(|| "—".into());
                        let spd = ac.speed_kt.map(|s| format!("{s:.0}kt")).unwrap_or_else(|| "—".into());
                        let dk = ac.dist_km.map(|d| format!("{d:.0}km")).unwrap_or_else(|| "—".into());
                        let line = format!("{:<7} {:>7} {:>5} {:>5} {}", name, alt, spd, dk, ac.country);
                        t.f.small.draw_elided(ui.canvas(), x + 4, ry, &line, w - 8, t.c.fg);
                        ry += 15;
                    }
                    if self.snap.aircraft.is_empty() {
                        t.f.small.draw(ui.canvas(), x + 6, ry, "Waiting for 1090 MHz ADS-B frames…", t.c.muted);
                    }
                }
                ReconMode::Ais162 => {
                    let max_s = self.snap.vessels.len().saturating_sub(6);
                    let start = self.scroll.min(max_s);
                    for v in self.snap.vessels.iter().skip(start).take(6) {
                        let name = if v.name.is_empty() { &v.mmsi } else { &v.name };
                        let sog = v.sog_kt.map(|s| format!("{s:.1}kt")).unwrap_or_else(|| "—".into());
                        let line = format!("{} {} {} {}", name, sog, v.destination, v.country);
                        t.f.small.draw_elided(ui.canvas(), x + 4, ry, &line, w - 8, t.c.tone(Tone::Ok));
                        ry += 15;
                    }
                    if self.snap.vessels.is_empty() {
                        t.f.small.draw(ui.canvas(), x + 6, ry, "Listening AIS Ch87B/88B (162 MHz)…", t.c.muted);
                    }
                }
                ReconMode::Rtl433 => {
                    let max_s = self.snap.devices.len().saturating_sub(6);
                    let start = self.scroll.min(max_s);
                    for d in self.snap.devices.iter().skip(start).take(6) {
                        let tag = if d.is_tpms { "TPMS" } else { "DEV" };
                        let line = format!("[{tag}] {} · {} ({:.0}dB)", d.model, d.summary, d.rssi);
                        let col = if d.is_tpms { t.c.tone(Tone::Warning) } else { t.c.fg };
                        t.f.small.draw_elided(ui.canvas(), x + 4, ry, &line, w - 8, col);
                        ry += 15;
                    }
                    if self.snap.devices.is_empty() {
                        t.f.small.draw(ui.canvas(), x + 6, ry, "Listening rtl_433 (250+ protocols)…", t.c.muted);
                    }
                }
            }
        }

        // Footer hint (14 px)
        let foot = ui.take(14);
        let hint = "5=Mode  6=Band/Rng  7=View  Esc=SDR";
        t.f.small.draw_elided(ui.canvas(), x, foot.y + 10, hint, w, t.c.muted);
    }
}

fn main() {
    let sim_mode = std::env::args().any(|a| a == "--sim");
    gh0st_app::run(AirSeekPage::new(sim_mode));
}
