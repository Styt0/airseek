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
mod sdr;

use bandplan::{BANDS, Modulation, band_index_by_id, format_freq_mhz, format_step};
use engine::{EngineCmd, EngineConfig, EngineHandle, RunMode, SPECTRUM_BARS, SharedZones, Telemetry};
use gh0st_app::gfx::Rect;
use gh0st_app::prelude::*;
use monitor::{ChannelEntry, MonitorStyle, SkipState, ZoneSummary};
use sdr::SourceKind;
use std::sync::{Arc, Mutex};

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
        }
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

        let right_lbl = if self.tel.mode == RunMode::Verifying {
            "CHK"
        } else if self.tel.squelch_open {
            if self.tel.voice_filter && self.tel.modulation != Modulation::Wfm {
                "VOICE"
            } else {
                "OPEN"
            }
        } else {
            "MUTED"
        };
        let rw = t.f.small.measure(right_lbl);
        let right_col = if self.tel.mode == RunMode::Verifying {
            t.c.tone(Tone::Info)
        } else if self.tel.squelch_open {
            t.c.tone(Tone::Ok)
        } else {
            t.c.muted
        };
        t.f.small
            .draw(ui.canvas(), x + w - rw, meter_row.y + 9, right_lbl, right_col);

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

fn main() {
    let sim_mode = std::env::args().any(|a| a == "--sim");
    gh0st_app::run(AirSeekPage::new(sim_mode));
}
