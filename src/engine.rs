//! Background SDR engine: multi-band (AM/NFM/WFM) Manual/Seek AND self-learning
//! Monitor (`Learn + Hop`, `Hop Only`, `Silent Map`) with Voice Activity Detection
//! (`Voice Verify / CHK`) so Monitor never gets stuck on chirps, birdies, or hiss.

use crate::audio::AudioSink;
use crate::bandplan::{BANDS, Band, Modulation, format_freq_mhz};
use crate::dsp::{LO_OFFSET_HZ, RadioDemodulator};
use crate::fft::{FFT_SIZE, FftPlan, channel_carrier_db, estimate_noise_floor, power_to_db};
use crate::freqdb::FreqDb;
use crate::monitor::{MonitorStyle, SkipState, ZoneData, ZoneStore, ZoneSummary};
use crate::sdr::{SdrStream, SourceKind, open_source};
use std::collections::HashMap;
use std::path::Path;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub const SPECTRUM_BARS: usize = 64;
pub const ANALYZER_BINS: usize = 96;

const SEEK_HALF_HZ: u32 = 380_000;
const SEEK_STEP_HZ: u32 = 700_000;
const LISTEN_CENTER_BIN: usize = 768;
const DISCOVERY_INTERVAL: Duration = Duration::from_secs(15);
const SWEEP_FLUSH_BYTES: usize = 65_536;
/// Max 16 ms frames to wait during Voice Verify (`CHK`) before rejecting (~900 ms).
const VERIFY_MAX_FRAMES: u32 = 56;
/// Voice-positive 16 ms frames required to confirm human speech.
const VERIFY_REQUIRED_HITS: u32 = 2;
/// Cooldown after rejecting a non-voice chirp/carrier so Monitor doesn't immediately re-lock it.
const REJECT_COOLDOWN: Duration = Duration::from_secs(20);

pub struct SharedZones {
    pub db: FreqDb,
    pub store: ZoneStore,
    pub active: ZoneData,
    pub zones: Vec<ZoneSummary>,
}

impl SharedZones {
    pub fn open(data_dir: &Path, active_zone_id: &str) -> Self {
        let db = FreqDb::load(data_dir);
        let store = ZoneStore::new(data_dir);
        let mut active = store.load_or_create(active_zone_id);
        for b in BANDS {
            active.relabel_band(b.id, &db, b.modulation);
        }
        let zones = store.list_zones();
        Self {
            db,
            store,
            active,
            zones,
        }
    }

    pub fn save_active(&mut self) {
        if self.active.dirty {
            let _ = self.store.save_zone(&self.active);
            self.active.dirty = false;
            self.zones = self.store.list_zones();
        }
    }

    pub fn switch_zone(&mut self, id: &str) {
        self.save_active();
        let mut z = self.store.load_or_create(id);
        for b in BANDS {
            z.relabel_band(b.id, &self.db, b.modulation);
        }
        self.active = z;
        self.zones = self.store.list_zones();
    }

    pub fn create_zone(&mut self, name: Option<String>) -> String {
        self.save_active();
        let id = self.store.next_zone_id();
        let (display, auto) = match name {
            Some(n) if !n.trim().is_empty() => (n.trim().to_string(), false),
            _ => ("New Zone".to_string(), true),
        };
        let mut z = ZoneData::new(id.clone(), display);
        z.auto_name = auto;
        let _ = self.store.save_zone(&z);
        z.dirty = false;
        self.active = z;
        self.zones = self.store.list_zones();
        id
    }

    pub fn rename_zone(&mut self, id: &str, new_name: &str) {
        let clean = new_name.trim();
        if clean.is_empty() {
            return;
        }
        if self.active.id == id {
            self.active.name = clean.to_string();
            self.active.auto_name = false;
            self.active.dirty = true;
            self.save_active();
        } else if let Some(mut z) = self.store.load_zone(id) {
            z.name = clean.to_string();
            z.auto_name = false;
            let _ = self.store.save_zone(&z);
            self.zones = self.store.list_zones();
        }
    }

    pub fn delete_zone(&mut self, id: &str) -> bool {
        if self.active.id == id {
            return false;
        }
        self.store.delete_zone(id);
        self.zones = self.store.list_zones();
        true
    }

    pub fn reset_band_channels(&mut self, band_id: &str) {
        self.active.clear_band(band_id);
        if self.active.channels.is_empty() && self.active.auto_name {
            self.active.name = "New Zone".to_string();
        }
        self.save_active();
    }

    pub fn force_auto_name(&mut self) -> bool {
        self.active.auto_name = true;
        let changed = self.active.refresh_auto_name();
        self.active.dirty = true;
        self.save_active();
        changed
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunMode {
    Connecting,
    Holding,
    Verifying,
    RxActive,
    SeekingUp,
    SeekingDown,
    Monitoring,
    Mapping,
    Analyzer,
    NoDevice,
    Paused,
}

#[derive(Debug, Clone)]
pub struct Telemetry {
    pub seq: u64,
    pub mode: RunMode,
    pub band_idx: usize,
    pub modulation: Modulation,
    pub freq_hz: u32,
    pub step_hz: u32,
    pub squelch_db: i32,
    pub gain_tenths_db: Option<u32>,
    pub hang_ms: u32,
    pub monitoring: bool,
    pub monitor_style: MonitorStyle,
    pub min_hits: u32,
    pub auto_skip_const: bool,
    pub voice_filter: bool,
    pub voice_active: bool,
    pub auto_scan: bool,
    pub squelch_open: bool,
    pub rssi_db: f32,
    pub noise_db: f32,
    pub snr_db: f32,
    pub tuner_name: String,
    pub station_label: String,
    pub channel_hits: u32,
    pub zone_name: String,
    pub active_count: usize,
    pub learned_count: usize,
    pub skip_count: usize,
    pub total_sweeps: u32,
    pub spectrum: [u8; SPECTRUM_BARS],
    pub ctcss_hz: Option<f32>,
    pub band_spec_db: [f32; ANALYZER_BINS],
    pub band_max_db: [f32; ANALYZER_BINS],
    pub band_peak_bin: usize,
    pub band_noise_db: f32,
    pub band_sweep_seq: u32,
    pub status_line: String,
}

impl Telemetry {
    pub fn initial(cfg: &EngineConfig, zone_name: &str) -> Self {
        let band = &BANDS[cfg.band_idx.min(BANDS.len() - 1)];
        Self {
            seq: 0,
            mode: RunMode::Connecting,
            band_idx: cfg.band_idx,
            modulation: cfg.modulation,
            freq_hz: band.snap(cfg.freq_hz, cfg.step_hz),
            step_hz: cfg.step_hz,
            squelch_db: cfg.squelch_db,
            gain_tenths_db: cfg.gain_tenths_db,
            hang_ms: cfg.hang_ms,
            monitoring: cfg.monitoring,
            monitor_style: cfg.monitor_style,
            min_hits: cfg.min_hits,
            auto_skip_const: cfg.auto_skip_const,
            voice_filter: cfg.voice_filter,
            voice_active: false,
            auto_scan: false,
            squelch_open: false,
            rssi_db: -90.0,
            noise_db: -90.0,
            snr_db: 0.0,
            tuner_name: String::new(),
            station_label: String::new(),
            channel_hits: 0,
            zone_name: zone_name.to_string(),
            active_count: 0,
            learned_count: 0,
            skip_count: 0,
            total_sweeps: 0,
            spectrum: [0; SPECTRUM_BARS],
            ctcss_hz: None,
            band_spec_db: [-95.0; ANALYZER_BINS],
            band_max_db: [-95.0; ANALYZER_BINS],
            band_peak_bin: ANALYZER_BINS / 2,
            band_noise_db: -95.0,
            band_sweep_seq: 0,
            status_line: "Starting SDR…".into(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub source: SourceKind,
    pub band_idx: usize,
    pub modulation: Modulation,
    pub freq_hz: u32,
    pub step_hz: u32,
    pub squelch_db: i32,
    pub gain_tenths_db: Option<u32>,
    pub hang_ms: u32,
    pub audio_enabled: bool,
    pub monitoring: bool,
    pub monitor_style: MonitorStyle,
    pub min_hits: u32,
    pub auto_skip_const: bool,
    pub voice_filter: bool,
}

#[derive(Debug, Clone)]
pub enum EngineCmd {
    Tune(u32),
    Step(i32),
    Seek(i32),
    NextActive,
    ToggleHold,
    SetBand(usize, u32, u32, Modulation),
    SetModulation(Modulation),
    SetMonitoring(bool),
    SetMonitorStyle(MonitorStyle),
    SetMinHits(u32),
    SetAutoSkipConst(bool),
    SetVoiceFilter(bool),
    SetSquelch(i32),
    SetGain(Option<u32>),
    SetStep(u32),
    SetHang(u32),
    SkipCurrent,
    ZoneChanged,
    SetAnalyzer(bool),
    ResetMaxHold,
    Reconnect(SourceKind),
    Stop,
}

pub struct EngineHandle {
    tx: Sender<EngineCmd>,
    telemetry: Arc<Mutex<Telemetry>>,
    thread: Option<JoinHandle<()>>,
}

impl EngineHandle {
    pub fn start(cfg: EngineConfig, zones: Arc<Mutex<SharedZones>>) -> Self {
        let (tx, rx) = mpsc::channel();
        let zone_name = zones
            .lock()
            .map(|z| z.active.name.clone())
            .unwrap_or_else(|_| "Zone".into());
        let telemetry = Arc::new(Mutex::new(Telemetry::initial(&cfg, &zone_name)));
        let tel_clone = Arc::clone(&telemetry);
        let thread = thread::spawn(move || {
            worker_main(cfg, zones, rx, tel_clone);
        });
        Self {
            tx,
            telemetry,
            thread: Some(thread),
        }
    }

    pub fn send(&self, cmd: EngineCmd) {
        let _ = self.tx.send(cmd);
    }

    pub fn snapshot(&self) -> Telemetry {
        self.telemetry
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|e| e.into_inner().clone())
    }

    pub fn shutdown(&mut self) {
        let _ = self.tx.send(EngineCmd::Stop);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for EngineHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct WorkerState {
    source_kind: SourceKind,
    audio_enabled: bool,
    band_idx: usize,
    modulation: Modulation,
    freq_hz: u32,
    step_hz: u32,
    squelch_db: i32,
    gain_tenths_db: Option<u32>,
    hang_ms: u32,

    monitoring: bool,
    monitor_style: MonitorStyle,
    min_hits: u32,
    auto_skip_const: bool,
    voice_filter: bool,
    hop_cursor: usize,
    discovery_cursor: u32,
    last_discovery: Instant,
    last_save: Instant,
    listening_monitor_rx: bool,

    // Voice Verification (`CHK`) state — keeps audio muted while verifying speech vs chirp/hiss.
    verifying: bool,
    verify_frames: u32,
    verify_voice_hits: u32,
    verify_return_seek_dir: Option<i32>,
    voice_active: bool,

    // Cooldown map to temporarily suppress noise/chirp bursts without permanently skipping.
    cooldowns: HashMap<u32, Instant>,

    seek_dir: Option<i32>,
    auto_scan: bool,
    noise_ema: f32,
    squelch_open: bool,
    last_signal: Option<Instant>,
    tuner_name: String,
    spectrum: [u8; SPECTRUM_BARS],
    ctcss_hz: Option<f32>,
    analyzer_mode: bool,
    band_spec_db: [f32; ANALYZER_BINS],
    band_max_db: [f32; ANALYZER_BINS],
    band_peak_bin: usize,
    band_noise_db: f32,
    band_sweep_seq: u32,
    rssi_db: f32,
    snr_db: f32,
    status_line: String,
    mode: RunMode,
    tuned_center_hz: u32,
    needs_retune: bool,
    needs_reconnect: bool,
    stop: bool,
}

impl WorkerState {
    fn band(&self) -> &'static Band {
        &BANDS[self.band_idx.min(BANDS.len() - 1)]
    }

    fn vad_active(&self) -> bool {
        self.voice_filter && self.modulation != Modulation::Wfm
    }

    fn channel_half_khz(&self) -> usize {
        match self.modulation {
            Modulation::Wfm => 45,
            Modulation::Nfm => 3,
            Modulation::Am => self.band().channel_half_khz.min(4),
        }
    }

    fn start_verify(&mut self, freq_hz: u32, snr_db: f32, from_monitor: bool, seek_dir: Option<i32>) {
        self.freq_hz = freq_hz;
        self.snr_db = snr_db;
        self.listening_monitor_rx = from_monitor;
        self.verify_return_seek_dir = seek_dir;
        self.needs_retune = true;
        self.voice_active = false;
        if self.vad_active() {
            self.verifying = true;
            self.verify_frames = 0;
            self.verify_voice_hits = 0;
            self.squelch_open = false;
            self.last_signal = None;
            self.mode = RunMode::Verifying;
            self.status_line = format!("Checking voice {}…", format_freq_mhz(freq_hz));
        } else {
            self.verifying = false;
            self.squelch_open = true;
            self.last_signal = Some(Instant::now());
            self.mode = RunMode::RxActive;
            self.status_line = format!("RX {} MHz", format_freq_mhz(freq_hz));
        }
    }

    fn is_in_cooldown(&self, freq_hz: u32) -> bool {
        self.cooldowns
            .get(&freq_hz)
            .is_some_and(|t| t.elapsed() < REJECT_COOLDOWN)
    }

    fn apply_cmd(
        &mut self,
        cmd: EngineCmd,
        sdr: &mut Option<Box<dyn SdrStream>>,
        demod: &mut RadioDemodulator,
        zones: &Arc<Mutex<SharedZones>>,
    ) {
        match cmd {
            EngineCmd::Tune(hz) => {
                let b = self.band();
                self.freq_hz = b.snap(hz, self.step_hz);
                self.monitoring = false;
                self.listening_monitor_rx = false;
                self.verifying = false;
                self.seek_dir = None;
                self.auto_scan = false;
                self.squelch_open = false;
                self.last_signal = None;
                self.needs_retune = true;
                self.status_line = "Tuned manually".into();
            }
            EngineCmd::Step(dir) => {
                let b = self.band();
                self.freq_hz = b.step_wrap(self.freq_hz, self.step_hz, dir);
                self.monitoring = false;
                self.listening_monitor_rx = false;
                self.verifying = false;
                self.seek_dir = None;
                self.auto_scan = false;
                self.squelch_open = false;
                self.last_signal = None;
                self.needs_retune = true;
                self.status_line = "Manual step".into();
            }
            EngineCmd::Seek(dir) => {
                let d = if dir >= 0 { 1 } else { -1 };
                self.monitoring = false;
                self.listening_monitor_rx = false;
                self.verifying = false;
                self.seek_dir = Some(d);
                self.auto_scan = true;
                self.squelch_open = false;
                self.last_signal = None;
                self.status_line = if d > 0 {
                    "Seeking up…".into()
                } else {
                    "Seeking down…".into()
                };
            }
            EngineCmd::NextActive => {
                self.cooldowns.insert(self.freq_hz, Instant::now());
                self.verifying = false;
                self.squelch_open = false;
                self.last_signal = None;
                if self.monitoring {
                    self.listening_monitor_rx = false;
                    self.hop_cursor = self.hop_cursor.wrapping_add(1);
                    self.status_line = "Hopping next…".into();
                } else {
                    self.seek_dir = Some(1);
                    self.auto_scan = true;
                    self.status_line = "Seeking up…".into();
                }
            }
            EngineCmd::ToggleHold => {
                if self.monitoring || self.seek_dir.is_some() || self.auto_scan || self.verifying {
                    self.monitoring = false;
                    self.listening_monitor_rx = false;
                    self.verifying = false;
                    self.seek_dir = None;
                    self.auto_scan = false;
                    self.needs_retune = true;
                    self.status_line = "Holding channel".into();
                } else {
                    self.monitoring = true;
                    self.listening_monitor_rx = false;
                    self.verifying = false;
                    self.seek_dir = None;
                    self.auto_scan = false;
                    self.squelch_open = false;
                    self.last_signal = None;
                    self.status_line = format!("Monitor ({})", self.monitor_style.label());
                }
            }
            EngineCmd::SetBand(idx, freq_hz, step_hz, modulation) => {
                self.band_idx = idx.min(BANDS.len() - 1);
                let b = self.band();
                self.step_hz = step_hz;
                self.freq_hz = b.snap(freq_hz, step_hz);
                self.modulation = modulation;
                demod.set_modulation(modulation);
                self.hop_cursor = 0;
                self.discovery_cursor = 0;
                self.last_discovery = Instant::now() - DISCOVERY_INTERVAL;
                self.listening_monitor_rx = false;
                self.verifying = false;
                self.seek_dir = None;
                self.auto_scan = false;
                self.squelch_open = false;
                self.last_signal = None;
                self.cooldowns.clear();
                self.noise_ema = -85.0;
                self.needs_retune = true;
                self.status_line = format!("Band: {} ({})", b.name, modulation.label());
            }
            EngineCmd::SetModulation(m) => {
                self.modulation = m;
                demod.set_modulation(m);
                self.status_line = format!("Mode: {}", m.label());
            }
            EngineCmd::SetMonitoring(on) => {
                self.monitoring = on;
                self.listening_monitor_rx = false;
                self.verifying = false;
                self.seek_dir = None;
                self.auto_scan = false;
                self.squelch_open = false;
                self.last_signal = None;
                if !on {
                    self.needs_retune = true;
                    self.status_line = "Holding channel".into();
                } else {
                    self.status_line = format!("Monitor ({})", self.monitor_style.label());
                }
            }
            EngineCmd::SetMonitorStyle(style) => {
                self.monitor_style = style;
                if self.monitoring {
                    self.listening_monitor_rx = false;
                    self.verifying = false;
                    self.squelch_open = false;
                    self.status_line = format!("Monitor ({})", style.label());
                }
            }
            EngineCmd::SetMinHits(m) => {
                self.min_hits = m.clamp(1, 5);
            }
            EngineCmd::SetAutoSkipConst(v) => {
                self.auto_skip_const = v;
            }
            EngineCmd::SetVoiceFilter(v) => {
                self.voice_filter = v;
                self.verifying = false;
                self.status_line = if v {
                    "Voice filter ON".into()
                } else {
                    "Voice filter OFF (RF squelch)".into()
                };
            }
            EngineCmd::SetSquelch(db) => {
                self.squelch_db = db.clamp(2, 36);
            }
            EngineCmd::SetGain(g) => {
                self.gain_tenths_db = g;
                if let Some(dev) = sdr.as_mut() {
                    let _ = dev.set_gain(g);
                }
            }
            EngineCmd::SetStep(step) => {
                self.step_hz = step;
                let b = self.band();
                self.freq_hz = b.snap(self.freq_hz, step);
                self.needs_retune = true;
            }
            EngineCmd::SetHang(ms) => {
                self.hang_ms = ms.clamp(400, 6000);
            }
            EngineCmd::SkipCurrent => {
                let f = self.freq_hz;
                let band_id = self.band().id;
                let m = self.modulation;
                if let Ok(mut z) = zones.lock() {
                    let db = z.db.clone();
                    z.active.set_skip(band_id, f, SkipState::Skipped, &db, m);
                    z.save_active();
                }
                self.verifying = false;
                self.squelch_open = false;
                self.last_signal = None;
                if self.monitoring {
                    self.listening_monitor_rx = false;
                } else {
                    let dir = self.seek_dir.unwrap_or(1);
                    self.seek_dir = Some(dir);
                    self.auto_scan = true;
                }
                self.status_line = format!("Skipped {} MHz", format_freq_mhz(f));
            }
            EngineCmd::ZoneChanged => {
                self.hop_cursor = 0;
                self.discovery_cursor = 0;
                self.last_discovery = Instant::now() - DISCOVERY_INTERVAL;
                self.listening_monitor_rx = false;
                self.verifying = false;
                self.squelch_open = false;
                self.cooldowns.clear();
            }
            EngineCmd::SetAnalyzer(on) => {
                self.analyzer_mode = on;
                self.verifying = false;
                self.squelch_open = false;
                self.listening_monitor_rx = false;
                if on {
                    self.mode = RunMode::Analyzer;
                    self.band_max_db = [-95.0; ANALYZER_BINS];
                    self.band_spec_db = [-95.0; ANALYZER_BINS];
                    self.status_line = format!("Spectrum {}", self.band().name);
                } else {
                    self.needs_retune = true;
                    self.mode = RunMode::Holding;
                    self.status_line = "Holding channel".into();
                }
            }
            EngineCmd::ResetMaxHold => {
                self.band_max_db = self.band_spec_db;
            }
            EngineCmd::Reconnect(kind) => {
                self.source_kind = kind;
                self.needs_reconnect = true;
            }
            EngineCmd::Stop => {
                self.stop = true;
            }
        }
    }

    fn publish(&mut self, shared: &Arc<Mutex<Telemetry>>, zones: &Arc<Mutex<SharedZones>>) {
        let band_id = self.band().id;
        let m = self.modulation;
        let (zone_name, active_count, learned_count, skip_count, total_sweeps, station_label, channel_hits) =
            if let Ok(mut z) = zones.lock() {
                if z.active.dirty && self.last_save.elapsed() >= Duration::from_secs(5) {
                    z.save_active();
                    self.last_save = Instant::now();
                }
                let weights = z.active.site_weights();
                let ch_info = z.active.get_channel(band_id, self.freq_hz);
                let hits = ch_info.map(|c| c.hits).unwrap_or(0);
                let label = ch_info
                    .and_then(|c| if c.label.is_empty() { None } else { Some(c.label.clone()) })
                    .or_else(|| z.db.lookup(self.freq_hz, m, &weights).map(|e| e.label.clone()))
                    .unwrap_or_default();
                (
                    z.active.name.clone(),
                    z.active.eligible_count(band_id, self.min_hits, self.auto_skip_const),
                    z.active.band_count(band_id),
                    z.active.skip_count(band_id, self.auto_skip_const),
                    z.active.total_sweeps,
                    label,
                    hits,
                )
            } else {
                (String::new(), 0, 0, 0, 0, String::new(), 0)
            };

        if let Ok(mut g) = shared.lock() {
            g.seq = g.seq.wrapping_add(1);
            g.mode = self.mode;
            g.band_idx = self.band_idx;
            g.modulation = self.modulation;
            g.freq_hz = self.freq_hz;
            g.step_hz = self.step_hz;
            g.squelch_db = self.squelch_db;
            g.gain_tenths_db = self.gain_tenths_db;
            g.hang_ms = self.hang_ms;
            g.monitoring = self.monitoring;
            g.monitor_style = self.monitor_style;
            g.min_hits = self.min_hits;
            g.auto_skip_const = self.auto_skip_const;
            g.voice_filter = self.voice_filter;
            g.voice_active = self.voice_active;
            g.auto_scan = self.auto_scan;
            g.squelch_open = self.squelch_open;
            g.rssi_db = self.rssi_db;
            g.noise_db = self.noise_ema;
            g.snr_db = self.snr_db;
            g.tuner_name.clone_from(&self.tuner_name);
            g.station_label = station_label;
            g.channel_hits = channel_hits;
            g.zone_name = zone_name;
            g.active_count = active_count;
            g.learned_count = learned_count;
            g.skip_count = skip_count;
            g.total_sweeps = total_sweeps;
            g.spectrum = self.spectrum;
            g.ctcss_hz = self.ctcss_hz;
            g.band_spec_db = self.band_spec_db;
            g.band_max_db = self.band_max_db;
            g.band_peak_bin = self.band_peak_bin;
            g.band_noise_db = self.band_noise_db;
            g.band_sweep_seq = self.band_sweep_seq;
            g.status_line.clone_from(&self.status_line);
        }
    }
}

fn worker_main(
    cfg: EngineConfig,
    zones: Arc<Mutex<SharedZones>>,
    rx: Receiver<EngineCmd>,
    shared: Arc<Mutex<Telemetry>>,
) {
    let band = &BANDS[cfg.band_idx.min(BANDS.len() - 1)];
    let mut st = WorkerState {
        source_kind: cfg.source,
        audio_enabled: cfg.audio_enabled,
        band_idx: cfg.band_idx,
        modulation: cfg.modulation,
        freq_hz: band.snap(cfg.freq_hz, cfg.step_hz),
        step_hz: cfg.step_hz,
        squelch_db: cfg.squelch_db,
        gain_tenths_db: cfg.gain_tenths_db,
        hang_ms: cfg.hang_ms,
        monitoring: cfg.monitoring,
        monitor_style: cfg.monitor_style,
        min_hits: cfg.min_hits,
        auto_skip_const: cfg.auto_skip_const,
        voice_filter: cfg.voice_filter,
        hop_cursor: 0,
        discovery_cursor: 0,
        last_discovery: Instant::now() - DISCOVERY_INTERVAL,
        last_save: Instant::now(),
        listening_monitor_rx: false,
        verifying: false,
        verify_frames: 0,
        verify_voice_hits: 0,
        verify_return_seek_dir: None,
        voice_active: false,
        cooldowns: HashMap::new(),
        seek_dir: None,
        auto_scan: false,
        noise_ema: -75.0,
        squelch_open: false,
        last_signal: None,
        tuner_name: String::new(),
        spectrum: [0; SPECTRUM_BARS],
        ctcss_hz: None,
        analyzer_mode: false,
        band_spec_db: [-95.0; ANALYZER_BINS],
        band_max_db: [-95.0; ANALYZER_BINS],
        band_peak_bin: ANALYZER_BINS / 2,
        band_noise_db: -95.0,
        band_sweep_seq: 0,
        rssi_db: -85.0,
        snr_db: 0.0,
        status_line: "Connecting SDR…".into(),
        mode: RunMode::Connecting,
        tuned_center_hz: 0,
        needs_retune: true,
        needs_reconnect: true,
        stop: false,
    };

    let fft = FftPlan::new();
    let mut demod = RadioDemodulator::new(st.modulation);
    let mut sdr: Option<Box<dyn SdrStream>> = None;
    let mut audio = AudioSink::open(st.audio_enabled);
    let mut iq_buf = vec![0u8; 32_768];
    let mut pcm_buf = Vec::with_capacity(512);
    let mut fft_tick: u32 = 0;

    while !st.stop {
        while let Ok(cmd) = rx.try_recv() {
            st.apply_cmd(cmd, &mut sdr, &mut demod, &zones);
            if st.stop {
                break;
            }
        }
        if st.stop {
            break;
        }

        if st.needs_reconnect || sdr.is_none() {
            sdr = None;
            st.mode = RunMode::Connecting;
            st.status_line = format!("Opening {}…", st.source_kind.label());
            st.publish(&shared, &zones);

            match open_source(&st.source_kind) {
                Ok(mut dev) => {
                    st.tuner_name = dev.tuner_name().to_string();
                    let _ = dev.set_gain(st.gain_tenths_db);
                    sdr = Some(dev);
                    st.needs_reconnect = false;
                    st.needs_retune = true;
                    demod.reset();
                    st.status_line = format!("Ready ({})", st.tuner_name);
                    st.publish(&shared, &zones);
                }
                Err(e) => {
                    st.needs_reconnect = false;
                    st.mode = RunMode::NoDevice;
                    st.tuner_name.clear();
                    st.spectrum.fill(0);
                    st.status_line = e.to_string();
                    st.publish(&shared, &zones);
                    if let Ok(cmd) = rx.recv_timeout(Duration::from_millis(500)) {
                        st.apply_cmd(cmd, &mut sdr, &mut demod, &zones);
                    }
                    continue;
                }
            }
        }

        if st.analyzer_mode {
            run_analyzer_sweep(&mut st, &mut sdr, &mut demod, &fft, &rx, &shared, &zones);
            continue;
        }

        if st.monitoring && !st.listening_monitor_rx && !st.verifying {
            let outcome = run_monitor_step(&mut st, &mut sdr, &mut demod, &fft, &rx, &shared, &zones);
            match outcome {
                MonitorStep::Candidate(freq, snr) => {
                    st.start_verify(freq, snr, true, None);
                    demod.reset();
                    if !st.verifying {
                        let band_id = st.band().id;
                        let m = st.modulation;
                        if let Ok(mut z) = zones.lock() {
                            let db = z.db.clone();
                            z.active.record_rx_hit(band_id, freq, snr, &db, m);
                        }
                    }
                    st.publish(&shared, &zones);
                }
                MonitorStep::Continue => {
                    st.publish(&shared, &zones);
                }
                MonitorStep::DeviceError(msg) => {
                    sdr = None;
                    st.mode = RunMode::NoDevice;
                    st.status_line = msg;
                    st.publish(&shared, &zones);
                }
            }
            continue;
        }

        if let Some(dir) = st.seek_dir {
            let res = run_seek_sweep(&mut st, &mut sdr, &mut demod, &fft, &rx, &shared, &zones, dir);
            match res {
                SeekOutcome::Found(freq, snr) => {
                    st.seek_dir = None;
                    st.start_verify(freq, snr, false, Some(dir));
                    demod.reset();
                    if !st.verifying {
                        let band_id = st.band().id;
                        let m = st.modulation;
                        if let Ok(mut z) = zones.lock() {
                            let db = z.db.clone();
                            z.active.record_rx_hit(band_id, freq, snr, &db, m);
                        }
                    }
                    st.publish(&shared, &zones);
                }
                SeekOutcome::Interrupted => {
                    st.publish(&shared, &zones);
                }
                SeekOutcome::NoSignal => {
                    st.status_line = "No voice found · scanning…".into();
                    st.publish(&shared, &zones);
                }
                SeekOutcome::DeviceError(msg) => {
                    sdr = None;
                    st.mode = RunMode::NoDevice;
                    st.status_line = msg;
                    st.publish(&shared, &zones);
                }
            }
            continue;
        }

        let dev = match sdr.as_mut() {
            Some(d) => d,
            None => continue,
        };

        let target_center = st.freq_hz.saturating_sub(LO_OFFSET_HZ);
        if st.needs_retune || st.tuned_center_hz != target_center {
            if let Err(e) = dev.set_freq(target_center) {
                sdr = None;
                st.mode = RunMode::NoDevice;
                st.status_line = format!("Tune failed: {e}");
                st.publish(&shared, &zones);
                continue;
            }
            let _ = dev.flush_after_tune(49_152);
            st.tuned_center_hz = target_center;
            st.needs_retune = false;
            demod.reset();
            fft_tick = 0;
        }

        if let Err(e) = dev.read_exact(&mut iq_buf) {
            sdr = None;
            st.mode = RunMode::NoDevice;
            st.status_line = format!("SDR read error: {e}");
            st.publish(&shared, &zones);
            continue;
        }

        // Demodulate + run Voice Activity Detector + live CTCSS on every 16 ms block!
        pcm_buf.clear();
        let dframe = demod.process_u8(&iq_buf, st.squelch_open && !st.verifying, &mut pcm_buf);
        st.voice_active = dframe.voice_detected;
        st.ctcss_hz = if st.squelch_open && st.modulation == Modulation::Nfm {
            dframe.ctcss_hz
        } else {
            None
        };

        // Handle Voice Verification (`CHK`) window before opening audio or logging RX.
        if st.verifying {
            st.verify_frames += 1;
            if dframe.voice_detected {
                st.verify_voice_hits += 1;
            }

            if st.verify_voice_hits >= VERIFY_REQUIRED_HITS {
                // Confirmed human speech! Open audio & log into Zone.
                st.verifying = false;
                st.squelch_open = true;
                st.last_signal = Some(Instant::now());
                st.mode = RunMode::RxActive;
                let band_id = st.band().id;
                let m = st.modulation;
                if let Ok(mut z) = zones.lock() {
                    let db = z.db.clone();
                    z.active.record_rx_hit(band_id, st.freq_hz, st.snr_db, &db, m);
                }
                st.status_line = format!("Voice RX {} MHz", format_freq_mhz(st.freq_hz));
                st.publish(&shared, &zones);
            } else if st.verify_frames >= VERIFY_MAX_FRAMES {
                // Timed out with no human voice -> chirp, birdie, or static hiss!
                // Use a temporary cooldown (never permanently auto-skip a real ATC channel).
                let rejected_f = st.freq_hz;
                st.verifying = false;
                st.squelch_open = false;
                st.listening_monitor_rx = false;
                st.cooldowns.insert(rejected_f, Instant::now());
                st.status_line = format!("Ignored chirp/noise {}", format_freq_mhz(rejected_f));
                if let Some(dir) = st.verify_return_seek_dir.take()
                    && !st.monitoring
                {
                    st.seek_dir = Some(dir);
                }
                st.publish(&shared, &zones);
                continue;
            } else {
                // Still inside CHK window: check RF carrier every 4 frames — abort immediately if chirp vanished!
                if st.verify_frames % 4 == 0 {
                    let (db, floor) = compute_avg_fft(&fft, &iq_buf[0..FFT_SIZE * 4], 2);
                    st.noise_ema = floor;
                    let peak = channel_carrier_db(&db, LISTEN_CENTER_BIN, st.channel_half_khz());
                    st.snr_db = (peak - floor).max(-5.0);
                    fill_mini_spectrum(&db, LISTEN_CENTER_BIN, floor, &mut st.spectrum);
                    if st.verify_frames >= 8 && st.snr_db < (st.squelch_db as f32 - 3.0) {
                        // Brief impulse/chirp already gone -> bail out instantly (~128 ms)!
                        let rejected_f = st.freq_hz;
                        st.verifying = false;
                        st.squelch_open = false;
                        st.listening_monitor_rx = false;
                        st.cooldowns.insert(rejected_f, Instant::now());
                        st.status_line = format!("Chirp gone {}", format_freq_mhz(rejected_f));
                        if let Some(dir) = st.verify_return_seek_dir.take()
                            && !st.monitoring
                        {
                            st.seek_dir = Some(dir);
                        }
                        st.publish(&shared, &zones);
                        continue;
                    }
                    st.publish(&shared, &zones);
                }
                continue;
            }
        }

        // Write audio to PulseAudio when not verifying.
        audio.write_pcm(&pcm_buf);

        fft_tick = fft_tick.wrapping_add(1);
        if fft_tick % 3 == 1 {
            let (db, floor) = compute_avg_fft(&fft, &iq_buf[0..FFT_SIZE * 4], 2);
            if st.noise_ema < -115.0 || (st.noise_ema - floor).abs() > 25.0 {
                st.noise_ema = floor;
            } else {
                st.noise_ema = st.noise_ema * 0.85 + floor * 0.15;
            }

            let half_khz = st.channel_half_khz();
            let peak = channel_carrier_db(&db, LISTEN_CENTER_BIN, half_khz);
            st.rssi_db = peak;
            st.snr_db = (peak - st.noise_ema).max(-5.0);

            fill_mini_spectrum(&db, LISTEN_CENTER_BIN, st.noise_ema, &mut st.spectrum);

            let thresh = st.squelch_db as f32;
            let rf_ok = st.snr_db >= thresh;
            let signal_valid = if st.vad_active() {
                rf_ok && st.voice_active
            } else {
                rf_ok
            };

            let was_open = st.squelch_open;
            if signal_valid {
                st.squelch_open = true;
                st.last_signal = Some(Instant::now());
                if !was_open {
                    let band_id = st.band().id;
                    let m = st.modulation;
                    if let Ok(mut z) = zones.lock() {
                        let db = z.db.clone();
                        z.active.record_rx_hit(band_id, st.freq_hz, st.snr_db, &db, m);
                    }
                }
            } else if st.squelch_open {
                let expired = st
                    .last_signal
                    .map(|t| t.elapsed() >= Duration::from_millis(st.hang_ms as u64))
                    .unwrap_or(true);
                if expired {
                    st.squelch_open = false;
                    if st.listening_monitor_rx {
                        st.listening_monitor_rx = false;
                        st.status_line = "Resuming monitor hop…".into();
                        st.publish(&shared, &zones);
                        continue;
                    }
                    if st.auto_scan {
                        st.seek_dir = Some(1);
                        st.status_line = "Resuming seek…".into();
                        st.publish(&shared, &zones);
                        continue;
                    }
                }
            }

            st.mode = if st.squelch_open {
                RunMode::RxActive
            } else {
                RunMode::Holding
            };

            if st.squelch_open {
                let tag = if st.vad_active() { "Voice" } else { "RX" };
                if st.listening_monitor_rx {
                    st.status_line = format!("{tag} monitor · {}", st.tuner_name);
                } else if st.auto_scan {
                    st.status_line = format!("{tag} auto-seek · {}", st.tuner_name);
                } else {
                    st.status_line = format!("{tag} holding · {}", st.tuner_name);
                }
            } else if rf_ok && st.vad_active() {
                st.status_line = format!("Carrier (no voice) · {}", st.tuner_name);
            } else {
                st.status_line = format!("Holding · {} · b=Band 5=Mon", st.tuner_name);
            }
            st.publish(&shared, &zones);
        }
    }

    if let Ok(mut z) = zones.lock() {
        z.save_active();
    }
    audio.stop();
    drop(sdr);
    st.mode = RunMode::Paused;
    st.status_line = "Paused".into();
    st.publish(&shared, &zones);
}

enum MonitorStep {
    Candidate(u32, f32),
    Continue,
    DeviceError(String),
}

fn run_monitor_step(
    st: &mut WorkerState,
    sdr: &mut Option<Box<dyn SdrStream>>,
    demod: &mut RadioDemodulator,
    fft: &FftPlan,
    rx: &Receiver<EngineCmd>,
    shared: &Arc<Mutex<Telemetry>>,
    zones: &Arc<Mutex<SharedZones>>,
) -> MonitorStep {
    if st.monitor_style == MonitorStyle::SilentMap {
        return run_discovery_sweep(st, sdr, demod, fft, rx, shared, zones, false);
    }

    let band_id = st.band().id;
    let windows = if let Ok(z) = zones.lock() {
        z.active
            .build_hop_windows(band_id, st.min_hits, st.auto_skip_const)
    } else {
        Vec::new()
    };

    let need_discovery = windows.is_empty()
        || (st.monitor_style == MonitorStyle::LearnHop
            && st.last_discovery.elapsed() >= DISCOVERY_INTERVAL);

    if need_discovery {
        let res = run_discovery_sweep(st, sdr, demod, fft, rx, shared, zones, true);
        st.last_discovery = Instant::now();
        return res;
    }

    st.mode = RunMode::Monitoring;
    let half_khz = st.channel_half_khz();
    let thresh = st.squelch_db as f32;
    let mut fft_buf_a = vec![0u8; FFT_SIZE * 2 * 4];
    let mut fft_buf_b = vec![0u8; FFT_SIZE * 2 * 4];

    let total_wins = windows.len();
    for step in 0..total_wins {
        while let Ok(cmd) = rx.try_recv() {
            st.apply_cmd(cmd, sdr, demod, zones);
            if st.stop || !st.monitoring || st.needs_reconnect {
                return MonitorStep::Continue;
            }
        }

        let idx = (st.hop_cursor + step) % total_wins;
        let win = &windows[idx];
        let dev = match sdr.as_mut() {
            Some(d) => d,
            None => return MonitorStep::DeviceError("No SDR device".into()),
        };

        if let Err(e) = dev.set_freq(win.center_hz) {
            return MonitorStep::DeviceError(format!("Hop tune error: {e}"));
        }
        if let Err(e) = dev.flush_after_tune(SWEEP_FLUSH_BYTES) {
            return MonitorStep::DeviceError(format!("Hop flush error: {e}"));
        }
        if let Err(e) = dev.read_exact(&mut fft_buf_a) {
            return MonitorStep::DeviceError(format!("Hop read error: {e}"));
        }
        if let Err(e) = dev.read_exact(&mut fft_buf_b) {
            return MonitorStep::DeviceError(format!("Hop read error: {e}"));
        }

        let (db_a, floor_a) = compute_avg_fft(fft, &fft_buf_a, 4);
        let (db_b, floor_b) = compute_avg_fft(fft, &fft_buf_b, 4);
        let floor = 0.5 * (floor_a + floor_b);
        st.noise_ema = floor;
        st.freq_hz = win.freqs[0];
        fill_mini_spectrum(&db_b, FFT_SIZE / 2, floor_b, &mut st.spectrum);

        let mut strongest: Option<(u32, f32)> = None;
        for &f in &win.freqs {
            if st.is_in_cooldown(f) {
                continue;
            }
            let delta_khz = (f as i64 - win.center_hz as i64) / 1_000;
            let bin = (FFT_SIZE as isize / 2) + delta_khz as isize;
            if (bin - (FFT_SIZE as isize / 2)).abs() <= 5
                || bin < 132
                || bin >= (FFT_SIZE as isize - 132)
            {
                continue;
            }
            let snr_a = channel_carrier_db(&db_a, bin as usize, half_khz) - floor_a;
            let snr_b = channel_carrier_db(&db_b, bin as usize, half_khz) - floor_b;
            let snr = snr_a.min(snr_b);
            if snr >= thresh && strongest.is_none_or(|(_, s)| snr > s) {
                strongest = Some((f, snr));
            }
        }

        if let Some((hit_f, snr)) = strongest {
            st.hop_cursor = (idx + 1) % total_wins;
            return MonitorStep::Candidate(hit_f, snr);
        }

        let active_n = windows.iter().map(|w| w.freqs.len()).sum::<usize>();
        st.snr_db = 0.0;
        st.rssi_db = floor;
        st.status_line = format!(
            "Hop {} active ({} win) · {}",
            active_n,
            total_wins,
            if st.vad_active() { "Voice" } else { "RF" }
        );
        st.publish(shared, zones);
    }

    st.hop_cursor = 0;
    MonitorStep::Continue
}

fn run_discovery_sweep(
    st: &mut WorkerState,
    sdr: &mut Option<Box<dyn SdrStream>>,
    demod: &mut RadioDemodulator,
    fft: &FftPlan,
    rx: &Receiver<EngineCmd>,
    shared: &Arc<Mutex<Telemetry>>,
    zones: &Arc<Mutex<SharedZones>>,
    lock_on_active: bool,
) -> MonitorStep {
    st.mode = RunMode::Mapping;
    let band = st.band();
    let step_hz = st.step_hz;
    let half_khz = st.channel_half_khz();
    let thresh = st.squelch_db as f32;

    let (sweep_start, sweep_end) = if band.end_hz - band.start_hz > 40_000_000 {
        let lo = st.freq_hz.saturating_sub(15_000_000).max(band.start_hz);
        let hi = st.freq_hz.saturating_add(15_000_000).min(band.end_hz);
        (lo, hi)
    } else {
        (band.start_hz, band.end_hz)
    };

    let mut fft_buf_a = vec![0u8; FFT_SIZE * 2 * 4];
    let mut fft_buf_b = vec![0u8; FFT_SIZE * 2 * 4];
    let mut all_hits: Vec<(u32, f32)> = Vec::new();
    let band_id = band.id;
    let m = st.modulation;

    // Build the list of window starts across [sweep_start, sweep_end].
    let mut win_starts: Vec<u32> = Vec::new();
    if sweep_end.saturating_sub(sweep_start) <= SEEK_HALF_HZ * 2 {
        win_starts.push(sweep_start);
    } else {
        let mut ws = sweep_start;
        while ws <= sweep_end {
            win_starts.push(ws);
            let next = ws.saturating_add(SEEK_STEP_HZ);
            if next <= ws {
                break;
            }
            ws = next;
        }
    }

    let num_wins = win_starts.len().max(1);
    let start_idx = if lock_on_active && st.discovery_cursor >= sweep_start && st.discovery_cursor <= sweep_end {
        win_starts
            .iter()
            .position(|&w| w >= st.discovery_cursor)
            .unwrap_or(0)
    } else {
        0
    };

    for offset in 0..num_wins {
        let w_idx = (start_idx + offset) % num_wins;
        let win_start = win_starts[w_idx];

        while let Ok(cmd) = rx.try_recv() {
            st.apply_cmd(cmd, sdr, demod, zones);
            if st.stop || !st.monitoring || st.needs_reconnect {
                return MonitorStep::Continue;
            }
        }

        let dev = match sdr.as_mut() {
            Some(d) => d,
            None => return MonitorStep::DeviceError("No SDR device".into()),
        };

        let center_hz = if sweep_end.saturating_sub(sweep_start) <= SEEK_HALF_HZ * 2 {
            sweep_start.saturating_sub(150_000)
        } else {
            win_start
                .saturating_add(SEEK_HALF_HZ)
                .min(sweep_end.saturating_sub(50_000))
                .saturating_add(12_500)
        };

        if let Err(e) = dev.set_freq(center_hz) {
            return MonitorStep::DeviceError(format!("Map tune error: {e}"));
        }
        if let Err(e) = dev.flush_after_tune(SWEEP_FLUSH_BYTES) {
            return MonitorStep::DeviceError(format!("Map flush error: {e}"));
        }
        if let Err(e) = dev.read_exact(&mut fft_buf_a) {
            return MonitorStep::DeviceError(format!("Map read error: {e}"));
        }
        if let Err(e) = dev.read_exact(&mut fft_buf_b) {
            return MonitorStep::DeviceError(format!("Map read error: {e}"));
        }

        let (db_a, floor_a) = compute_avg_fft(fft, &fft_buf_a, 4);
        let (db_b, floor_b) = compute_avg_fft(fft, &fft_buf_b, 4);
        let floor = 0.5 * (floor_a + floor_b);
        st.noise_ema = floor;
        st.freq_hz = band.snap(center_hz.clamp(sweep_start, sweep_end), step_hz);
        fill_mini_spectrum(&db_b, FFT_SIZE / 2, floor_b, &mut st.spectrum);

        let lo_hz = center_hz.saturating_sub(SEEK_HALF_HZ).max(sweep_start);
        let hi_hz = center_hz.saturating_add(SEEK_HALF_HZ).min(sweep_end);
        let mut f = band.snap(lo_hz, step_hz);
        let max_steps = (SEEK_HALF_HZ * 2 / step_hz.max(1)) + 4;

        let mut win_hits: Vec<(u32, f32)> = Vec::new();
        for _ in 0..max_steps {
            if f > hi_hz {
                break;
            }
            let delta_khz = (f as i64 - center_hz as i64) / 1_000;
            let bin = (FFT_SIZE as isize / 2) + delta_khz as isize;
            if (bin - (FFT_SIZE as isize / 2)).abs() > 5
                && bin >= 132
                && bin < (FFT_SIZE as isize - 132)
            {
                let snr_a = channel_carrier_db(&db_a, bin as usize, half_khz) - floor_a;
                let snr_b = channel_carrier_db(&db_b, bin as usize, half_khz) - floor_b;
                let snr = snr_a.min(snr_b);
                if snr >= thresh {
                    if let Some(last) = win_hits.last_mut()
                        && f.abs_diff(last.0) <= step_hz
                    {
                        if snr > last.1 {
                            *last = (f, snr);
                        }
                    } else {
                        win_hits.push((f, snr));
                    }
                }
            }
            let next = f.saturating_add(step_hz);
            if next <= f {
                break;
            }
            f = next;
        }

        // In Learn+Hop mode, lock onto the strongest valid peak in THIS window immediately (~100 ms)
        // instead of waiting 3 seconds for the whole band to finish (short ATC calls would be over!).
        if lock_on_active && !win_hits.is_empty() {
            let mut win_best: Option<(u32, f32)> = None;
            if let Ok(mut z) = zones.lock() {
                if !st.vad_active() {
                    let db = z.db.clone();
                    z.active.record_sweep(band_id, &win_hits, &db, m);
                    z.save_active();
                }
                for &(hf, snr) in &win_hits {
                    if st.is_in_cooldown(hf) {
                        continue;
                    }
                    let skipped = z
                        .active
                        .get_channel(band_id, hf)
                        .map(|c| c.is_effectively_skipped(st.auto_skip_const))
                        .unwrap_or(false);
                    if !skipped && win_best.is_none_or(|(_, s)| snr > s) {
                        win_best = Some((hf, snr));
                    }
                }
            }
            if let Some((hf, snr)) = win_best {
                let next_idx = (w_idx + 1) % num_wins;
                st.discovery_cursor = win_starts[next_idx];
                return MonitorStep::Candidate(hf, snr);
            }
        }

        all_hits.extend(win_hits);

        st.status_line = format!(
            "Scanning {} MHz · {} peaks",
            format_freq_mhz(st.freq_hz),
            all_hits.len()
        );
        st.publish(shared, zones);
    }

    st.discovery_cursor = sweep_start;
    if let Ok(mut z) = zones.lock() {
        // In Silent Map or when Voice Filter is OFF, record all sweep peaks directly.
        if !st.vad_active() || !lock_on_active {
            let db = z.db.clone();
            z.active.record_sweep(band_id, &all_hits, &db, m);
            z.save_active();
        } else {
            z.active.total_sweeps = z.active.total_sweeps.saturating_add(1);
        }
    }

    MonitorStep::Continue
}

enum SeekOutcome {
    Found(u32, f32),
    NoSignal,
    Interrupted,
    DeviceError(String),
}

fn run_seek_sweep(
    st: &mut WorkerState,
    sdr: &mut Option<Box<dyn SdrStream>>,
    demod: &mut RadioDemodulator,
    fft: &FftPlan,
    rx: &Receiver<EngineCmd>,
    shared: &Arc<Mutex<Telemetry>>,
    zones: &Arc<Mutex<SharedZones>>,
    dir: i32,
) -> SeekOutcome {
    let band = st.band();
    let band_id = band.id;
    let step_hz = st.step_hz;
    let half_khz = st.channel_half_khz();
    let thresh = st.squelch_db as f32;

    st.mode = if dir >= 0 {
        RunMode::SeekingUp
    } else {
        RunMode::SeekingDown
    };

    let start_channel = band.step_wrap(st.freq_hz, step_hz, dir);
    let band_span = band.end_hz.saturating_sub(band.start_hz);
    let num_windows = ((band_span / SEEK_STEP_HZ) + 2).min(60);

    let mut fft_buf_a = vec![0u8; FFT_SIZE * 2 * 4];
    let mut fft_buf_b = vec![0u8; FFT_SIZE * 2 * 4];
    let mut win_start = start_channel;

    for _ in 0..num_windows {
        while let Ok(cmd) = rx.try_recv() {
            st.apply_cmd(cmd, sdr, demod, zones);
            if st.stop || st.seek_dir != Some(dir) || st.needs_reconnect {
                return SeekOutcome::Interrupted;
            }
        }

        let dev = match sdr.as_mut() {
            Some(d) => d,
            None => return SeekOutcome::DeviceError("No SDR device".into()),
        };

        let center_hz = if band_span <= SEEK_HALF_HZ * 2 {
            band.start_hz.saturating_sub(150_000)
        } else if dir >= 0 {
            let c = win_start.saturating_add(SEEK_HALF_HZ);
            c.min(band.end_hz.saturating_sub(50_000))
                .saturating_add(12_500)
        } else {
            let c = win_start.saturating_sub(SEEK_HALF_HZ);
            c.max(band.start_hz.saturating_add(50_000))
                .saturating_add(12_500)
        };

        if let Err(e) = dev.set_freq(center_hz) {
            return SeekOutcome::DeviceError(format!("Seek tune error: {e}"));
        }
        if let Err(e) = dev.flush_after_tune(SWEEP_FLUSH_BYTES) {
            return SeekOutcome::DeviceError(format!("Seek flush error: {e}"));
        }
        if let Err(e) = dev.read_exact(&mut fft_buf_a) {
            return SeekOutcome::DeviceError(format!("Seek read error: {e}"));
        }
        if let Err(e) = dev.read_exact(&mut fft_buf_b) {
            return SeekOutcome::DeviceError(format!("Seek read error: {e}"));
        }

        let (db_a, floor_a) = compute_avg_fft(fft, &fft_buf_a, 4);
        let (db_b, floor_b) = compute_avg_fft(fft, &fft_buf_b, 4);
        let floor = 0.5 * (floor_a + floor_b);
        st.noise_ema = floor;
        st.freq_hz = band.snap(center_hz.clamp(band.start_hz, band.end_hz), step_hz);
        fill_mini_spectrum(&db_b, FFT_SIZE / 2, floor_b, &mut st.spectrum);

        let lo_hz = center_hz.saturating_sub(SEEK_HALF_HZ).max(band.start_hz);
        let hi_hz = center_hz.saturating_add(SEEK_HALF_HZ).min(band.end_hz);

        let mut f = if dir >= 0 {
            band.snap(lo_hz.max(win_start), step_hz)
        } else {
            band.snap(hi_hz.min(win_start), step_hz)
        };

        let mut best_hit: Option<(u32, f32, f32)> = None;
        let max_steps = (SEEK_HALF_HZ * 2 / step_hz.max(1)) + 4;
        for _ in 0..max_steps {
            if f < lo_hz || f > hi_hz {
                break;
            }
            let skipped = st.is_in_cooldown(f)
                || zones
                    .lock()
                    .ok()
                    .and_then(|z| {
                        z.active
                            .get_channel(band_id, f)
                            .map(|c| c.is_effectively_skipped(st.auto_skip_const))
                    })
                    .unwrap_or(false);

            if !skipped {
                let delta_khz = (f as i64 - center_hz as i64) / 1_000;
                let bin = (FFT_SIZE as isize / 2) + delta_khz as isize;
                if (bin - (FFT_SIZE as isize / 2)).abs() > 5
                    && bin >= 132
                    && bin < (FFT_SIZE as isize - 132)
                {
                    let pa = channel_carrier_db(&db_a, bin as usize, half_khz);
                    let pb = channel_carrier_db(&db_b, bin as usize, half_khz);
                    let snr = (pa - floor_a).min(pb - floor_b);
                    let peak = pa.min(pb);
                    if snr >= thresh {
                        match best_hit {
                            None => best_hit = Some((f, peak, snr)),
                            Some((prev_f, prev_p, _))
                                if f.abs_diff(prev_f) <= step_hz && peak > prev_p =>
                            {
                                best_hit = Some((f, peak, snr));
                            }
                            Some(_) => break,
                        }
                    } else if best_hit.is_some() {
                        break;
                    }
                }
            }
            if dir >= 0 {
                let next = f.saturating_add(step_hz);
                if next > hi_hz || next <= f {
                    break;
                }
                f = next;
            } else {
                if f < band.start_hz.saturating_add(step_hz) {
                    break;
                }
                let next = f - step_hz;
                if next < lo_hz {
                    break;
                }
                f = next;
            }
        }

        if let Some((hit_freq, peak, snr)) = best_hit {
            st.freq_hz = hit_freq;
            st.rssi_db = peak;
            st.snr_db = snr;
            return SeekOutcome::Found(hit_freq, snr);
        }

        st.snr_db = 0.0;
        st.rssi_db = floor;
        st.status_line = format!(
            "Seeking {} MHz · SQL +{} dB",
            format_freq_mhz(st.freq_hz),
            st.squelch_db
        );
        st.publish(shared, zones);

        if dir >= 0 {
            let next = win_start.saturating_add(SEEK_STEP_HZ);
            win_start = if next > band.end_hz {
                band.start_hz
            } else {
                next
            };
        } else if win_start <= band.start_hz.saturating_add(SEEK_STEP_HZ) {
            win_start = band.end_hz;
        } else {
            win_start -= SEEK_STEP_HZ;
        }
    }

    SeekOutcome::NoSignal
}

fn compute_avg_fft(fft: &FftPlan, buf: &[u8], frames: usize) -> ([f32; FFT_SIZE], f32) {
    let mut acc = [0.0f32; FFT_SIZE];
    for frame in 0..frames {
        let off = frame * FFT_SIZE * 2;
        fft.accumulate_power_u8(&buf[off..off + FFT_SIZE * 2], &mut acc);
    }
    let mut db = [0.0f32; FFT_SIZE];
    power_to_db(&acc, frames, &mut db);
    let floor = estimate_noise_floor(&db, 132, 892);
    (db, floor)
}

fn run_analyzer_sweep(
    st: &mut WorkerState,
    sdr: &mut Option<Box<dyn SdrStream>>,
    demod: &mut RadioDemodulator,
    fft: &FftPlan,
    rx: &Receiver<EngineCmd>,
    shared: &Arc<Mutex<Telemetry>>,
    zones: &Arc<Mutex<SharedZones>>,
) {
    let band = st.band();
    let start_hz = band.start_hz;
    let end_hz = band.end_hz.max(start_hz + 100_000);
    let span = (end_hz - start_hz) as u64;
    let usable: u64 = 720_000;
    let n_hops = ((span + usable - 1) / usable).clamp(1, 28) as usize;

    let mut bins = [-120.0f32; ANALYZER_BINS];
    let mut hit = [false; ANALYZER_BINS];
    let mut sweep_buf = vec![0u8; FFT_SIZE * 2 * 3];
    let mut interrupted = false;

    for h in 0..n_hops {
        while let Ok(cmd) = rx.try_recv() {
            st.apply_cmd(cmd, sdr, demod, zones);
            if st.stop || !st.analyzer_mode || st.needs_reconnect {
                interrupted = true;
                break;
            }
        }
        if interrupted {
            break;
        }
        let dev = match sdr.as_mut() {
            Some(d) => d,
            None => return,
        };
        let center_hz = if n_hops == 1 {
            start_hz + (span / 2) as u32
        } else {
            let step = span / n_hops as u64;
            start_hz + ((h as u64 * step) + step / 2).min(span) as u32
        };
        if let Err(e) = dev.set_freq(center_hz) {
            *sdr = None;
            st.mode = RunMode::NoDevice;
            st.status_line = format!("Analyzer tune err: {e}");
            st.publish(shared, zones);
            return;
        }
        if n_hops > 1 {
            let _ = dev.flush_after_tune(24_576);
        }
        if let Err(e) = dev.read_exact(&mut sweep_buf) {
            *sdr = None;
            st.mode = RunMode::NoDevice;
            st.status_line = format!("Analyzer read err: {e}");
            st.publish(shared, zones);
            return;
        }
        let (db, _flr) = compute_avg_fft(fft, &sweep_buf, 3);
        // Usable center 720 bins of 1024-pt FFT @ 1.024 MSPS (1 kHz/bin), skipping DC bin 512
        for k in 152..872usize {
            if k == 512 {
                continue;
            }
            let freq = center_hz as i64 + (k as i64 - 512) * 1000;
            if freq < start_hz as i64 || freq > end_hz as i64 {
                continue;
            }
            let idx = ((((freq - start_hz as i64) as u64) * (ANALYZER_BINS as u64 - 1)) / span.max(1))
                .min(ANALYZER_BINS as u64 - 1) as usize;
            let val = db[k] - 32.0; // align onto familiar -105..-25 dBm scale
            if !hit[idx] || val > bins[idx] {
                bins[idx] = val;
                hit[idx] = true;
            }
        }
    }

    if interrupted {
        return;
    }

    // Fill any unhit bin on ultra-wide overview bands by nearest neighbor
    let mut last_v = -95.0f32;
    for i in 0..ANALYZER_BINS {
        if hit[i] {
            last_v = bins[i];
        } else {
            bins[i] = last_v;
        }
    }
    let mut sorted = bins;
    sorted.sort_by(|a, b| a.total_cmp(b));
    let noise = sorted[ANALYZER_BINS / 2];

    let mut peak_bin = 0usize;
    let mut peak_val = -200.0f32;
    for i in 0..ANALYZER_BINS {
        st.band_spec_db[i] = bins[i];
        if st.band_sweep_seq == 0 || bins[i] > st.band_max_db[i] {
            st.band_max_db[i] = bins[i];
        }
        if st.band_max_db[i] > peak_val {
            peak_val = st.band_max_db[i];
            peak_bin = i;
        }
    }
    st.band_noise_db = noise;
    st.band_peak_bin = peak_bin;
    st.band_sweep_seq = st.band_sweep_seq.wrapping_add(1);
    st.mode = RunMode::Analyzer;
    st.status_line = format!("{} · {} hops", band.name, n_hops);
    st.publish(shared, zones);
}

fn fill_mini_spectrum(
    db: &[f32; FFT_SIZE],
    center_bin: usize,
    noise_floor: f32,
    out: &mut [u8; SPECTRUM_BARS],
) {
    let start = center_bin.saturating_sub(128);
    for (i, bar) in out.iter_mut().enumerate() {
        let b0 = (start + i * 4).min(FFT_SIZE - 1);
        let b1 = (b0 + 4).min(FFT_SIZE);
        let mut peak = -120.0f32;
        for &v in &db[b0..b1] {
            if v > peak {
                peak = v;
            }
        }
        let norm = ((peak - (noise_floor - 2.0)) / 40.0).clamp(0.0, 1.0);
        *bar = (norm * 100.0) as u8;
    }
}
