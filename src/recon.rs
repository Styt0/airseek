//! Standalone on-device Digital RF Recon engine for Cardputer Zero (`AirSeek v0.4.0`).
//!
//! Runs 100% locally without a PC:
//! - `Adsb1090`: spawns `/usr/bin/rtl_adsb` -> Mode-S CRC-24 + DF17/18 Callsign, Alt, Speed, Heading, CPR Lat/Lon
//! - `Ais162`:   spawns local `rtl_tcp -s 240000` @ 162.000 MHz -> dual-channel +/-25 kHz 9600 bps GMSK -> ITU-R M.1371
//! - `Rtl433`:   spawns `/usr/bin/rtl_433 -F json` @ 433.92 or 868.30 MHz -> 250+ protocols + TPMS vehicle detector

use std::collections::HashMap;
use std::f32::consts::PI;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const DEFAULT_REF_LAT: f64 = 51.2194; // Antwerp / EBAW area
pub const DEFAULT_REF_LON: f64 = 4.4025;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReconMode {
    Adsb1090,
    Ais162,
    Rtl433,
}

impl ReconMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Adsb1090 => "ADS-B",
            Self::Ais162 => "AIS 162",
            Self::Rtl433 => "rtl433",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Adsb1090 => Self::Ais162,
            Self::Ais162 => Self::Rtl433,
            Self::Rtl433 => Self::Adsb1090,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Aircraft {
    pub icao: String,
    pub country: &'static str,
    pub callsign: String,
    pub alt_ft: Option<i32>,
    pub speed_kt: Option<f32>,
    pub heading: Option<f32>,
    pub vrate_fpm: Option<i32>,
    pub lat: Option<f64>,
    pub lon: Option<f64>,
    pub dist_km: Option<f32>,
    pub msgs: u32,
    pub last_seen: u64,
    cpr_e: Option<(u32, u32, Instant)>,
    cpr_o: Option<(u32, u32, Instant)>,
}

#[derive(Debug, Clone)]
pub struct Vessel {
    pub mmsi: String,
    pub country: &'static str,
    pub name: String,
    pub ship_type: String,
    pub destination: String,
    pub sog_kt: Option<f32>,
    pub cog: Option<f32>,
    pub lat: Option<f64>,
    pub lon: Option<f64>,
    pub dist_km: Option<f32>,
    pub channel: char,
    pub rssi: f32,
    pub msgs: u32,
    pub last_seen: u64,
}

#[derive(Debug, Clone)]
pub struct Rtl433Device {
    pub key: String,
    pub id: String,
    pub model: String,
    pub is_tpms: bool,
    pub summary: String,
    pub rssi: f32,
    pub freq_mhz: f32,
    pub hits: u32,
    pub last_seen: u64,
}

#[derive(Debug, Clone)]
pub struct ReconSnapshot {
    pub seq: u64,
    pub mode: ReconMode,
    pub rtl433_freq_hz: u32,
    pub running: bool,
    pub frames_rx: u32,
    pub status: String,
    pub aircraft: Vec<Aircraft>,
    pub vessels: Vec<Vessel>,
    pub devices: Vec<Rtl433Device>,
    pub tpms_count: usize,
}

impl ReconSnapshot {
    pub fn initial(mode: ReconMode, rtl433_freq_hz: u32) -> Self {
        Self {
            seq: 0,
            mode,
            rtl433_freq_hz,
            running: false,
            frames_rx: 0,
            status: format!("Starting {}…", mode.label()),
            aircraft: Vec::new(),
            vessels: Vec::new(),
            devices: Vec::new(),
            tpms_count: 0,
        }
    }
}

pub struct ReconHandle {
    stop_flag: Arc<AtomicBool>,
    child_pid: Arc<Mutex<Option<u32>>>,
    shared: Arc<Mutex<ReconSnapshot>>,
    join: Option<JoinHandle<()>>,
}

impl ReconHandle {
    pub fn spawn(mode: ReconMode, rtl433_freq_hz: u32, data_dir: PathBuf, demo: bool) -> Self {
        let stop_flag = Arc::new(AtomicBool::new(false));
        let child_pid = Arc::new(Mutex::new(None));
        let shared = Arc::new(Mutex::new(ReconSnapshot::initial(mode, rtl433_freq_hz)));

        let sf = stop_flag.clone();
        let cp = child_pid.clone();
        let sh = shared.clone();
        let join = thread::Builder::new()
            .name("airseek-recon".into())
            .spawn(move || {
                if demo {
                    run_demo_recon(mode, rtl433_freq_hz, sf, sh);
                } else {
                    match mode {
                        ReconMode::Adsb1090 => run_adsb_worker(&data_dir, sf, cp, sh),
                        ReconMode::Ais162 => run_ais_worker(&data_dir, sf, cp, sh),
                        ReconMode::Rtl433 => run_rtl433_worker(rtl433_freq_hz, &data_dir, sf, cp, sh),
                    }
                }
            })
            .ok();

        Self {
            stop_flag,
            child_pid,
            shared,
            join,
        }
    }

    pub fn snapshot(&self) -> ReconSnapshot {
        self.shared
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|_| ReconSnapshot::initial(ReconMode::Adsb1090, 433_920_000))
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Ok(mut pid_guard) = self.child_pid.lock() {
            if let Some(pid) = pid_guard.take() {
                let _ = Command::new("kill")
                    .args(["-TERM", &pid.to_string()])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
            }
        }
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for ReconHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn append_jsonl(dir: &Path, file: &str, line: &str) {
    let _ = fs::create_dir_all(dir);
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(dir.join(file)) {
        let _ = writeln!(f, "{line}");
    }
}

fn haversine_km(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let r = 6371.0;
    let p1 = lat1.to_radians();
    let p2 = lat2.to_radians();
    let dp = (lat2 - lat1).to_radians();
    let dl = (lon2 - lon1).to_radians();
    let a = (dp * 0.5).sin().powi(2) + p1.cos() * p2.cos() * (dl * 0.5).sin().powi(2);
    2.0 * r * a.sqrt().min(1.0).asin()
}

fn icao_country(icao: u32) -> &'static str {
    match icao {
        0x448000..=0x44FFFF => "BE",
        0x480000..=0x487FFF => "NL",
        0x4D0000..=0x4D03FF => "LU",
        0x3C0000..=0x3FFFFF => "DE",
        0x380000..=0x3BFFFF => "FR",
        0x400000..=0x43FFFF => "UK",
        0x4CA000..=0x4CAFFF => "IE",
        0x340000..=0x37FFFF => "ES",
        0x300000..=0x33FFFF => "IT",
        0x4B0000..=0x4B7FFF => "CH",
        0x440000..=0x447FFF => "AT",
        0x458000..=0x45FFFF => "DK",
        0xA00000..=0xAFFFFF => "US",
        _ => "EU",
    }
}

fn mid_country(mid: u32) -> &'static str {
    match mid {
        205 => "BE",
        244..=246 => "NL",
        253 => "LU",
        211 | 218 => "DE",
        226..=228 => "FR",
        232..=235 => "UK",
        219..=220 => "DK",
        257..=259 => "NO",
        265..=266 => "SE",
        _ => "INT",
    }
}

// =========================================================================
// 1. ADS-B 1090 MHz MODE-S CRC-24 + DF17/18 + CPR DECODER
// =========================================================================

const ADSB_CHARSET: &[u8] = b"#ABCDEFGHIJKLMNOPQRSTUVWXYZ#####_###############0123456789######";

fn modes_crc_ok(raw: &[u8; 14]) -> bool {
    const GEN: u32 = 0xFFF409;
    let mut crc: u32 = 0;
    for &b in &raw[..11] {
        crc ^= (b as u32) << 16;
        for _ in 0..8 {
            if (crc & 0x800000) != 0 {
                crc = ((crc << 1) ^ GEN) & 0xFFFFFF;
            } else {
                crc = (crc << 1) & 0xFFFFFF;
            }
        }
    }
    let rx = ((raw[11] as u32) << 16) | ((raw[12] as u32) << 8) | (raw[13] as u32);
    crc == rx
}

fn cpr_nl(lat: f64) -> i32 {
    if lat.abs() >= 87.0 {
        return 1;
    }
    if lat == 0.0 {
        return 59;
    }
    let a = 1.0 - (std::f64::consts::PI / 30.0).cos();
    let b = (lat.abs().to_radians()).cos().powi(2);
    let val = 1.0 - a / b.max(1e-12);
    if val <= -1.0 {
        return 1;
    }
    if val >= 1.0 {
        return 59;
    }
    ((2.0 * std::f64::consts::PI) / val.acos()).floor().clamp(1.0, 59.0) as i32
}

fn decode_cpr_local(lat_cpr: u32, lon_cpr: u32, odd: bool, ref_lat: f64, ref_lon: f64) -> Option<(f64, f64)> {
    let dlat = 360.0 / if odd { 59.0 } else { 60.0 };
    let yz = lat_cpr as f64 / 131072.0;
    let j = (ref_lat / dlat).floor() + (0.5 + (ref_lat.rem_euclid(dlat) / dlat) - yz).floor();
    let lat = dlat * (j + yz);
    if !(-90.0..=90.0).contains(&lat) {
        return None;
    }
    let nl = (cpr_nl(lat) - if odd { 1 } else { 0 }).max(1);
    let dlon = 360.0 / nl as f64;
    let xz = lon_cpr as f64 / 131072.0;
    let m = (ref_lon / dlon).floor() + (0.5 + (ref_lon.rem_euclid(dlon) / dlon) - xz).floor();
    let mut lon = dlon * (m + xz);
    if lon > 180.0 {
        lon -= 360.0;
    }
    if lon < -180.0 {
        lon += 360.0;
    }
    if haversine_km(ref_lat, ref_lon, lat, lon) > 420.0 {
        return None;
    }
    Some((lat, lon))
}

fn decode_cpr_global(le: u32, lo_e: u32, lo: u32, lo_o: u32, newest_odd: bool) -> Option<(f64, f64)> {
    let ye = le as f64 / 131072.0;
    let xe = lo_e as f64 / 131072.0;
    let yo = lo as f64 / 131072.0;
    let xo = lo_o as f64 / 131072.0;
    let j = (59.0 * ye - 60.0 * yo + 0.5).floor();
    let mut rlat_e = (360.0 / 60.0) * (j.rem_euclid(60.0) + ye);
    let mut rlat_o = (360.0 / 59.0) * (j.rem_euclid(59.0) + yo);
    if rlat_e >= 270.0 {
        rlat_e -= 360.0;
    }
    if rlat_o >= 270.0 {
        rlat_o -= 360.0;
    }
    if cpr_nl(rlat_e) != cpr_nl(rlat_o) {
        return None;
    }
    let rlat = if newest_odd { rlat_o } else { rlat_e };
    let nl = cpr_nl(rlat);
    let ni = (nl - if newest_odd { 1 } else { 0 }).max(1);
    let dlon = 360.0 / ni as f64;
    let m = (xe * (nl - 1) as f64 - xo * nl as f64 + 0.5).floor();
    let mut rlon = dlon * (m.rem_euclid(ni as f64) + if newest_odd { xo } else { xe });
    if rlon >= 180.0 {
        rlon -= 360.0;
    }
    if (-90.0..=90.0).contains(&rlat) && (-180.0..=180.0).contains(&rlon) {
        Some((rlat, rlon))
    } else {
        None
    }
}

fn parse_hex_14(line: &str) -> Option<[u8; 14]> {
    let clean = line.trim().trim_start_matches('*').trim_end_matches(';');
    if clean.len() != 28 {
        return None;
    }
    let mut out = [0u8; 14];
    for (i, dst) in out.iter_mut().enumerate() {
        *dst = u8::from_str_radix(&clean[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(out)
}

fn apply_adsb_frame(line: &str, map: &mut HashMap<String, Aircraft>) -> Option<String> {
    let raw = parse_hex_14(line)?;
    let df = (raw[0] >> 3) & 0x1F;
    if df != 17 && df != 18 {
        return None;
    }
    if !modes_crc_ok(&raw) {
        return None;
    }
    let icao_u32 = ((raw[1] as u32) << 16) | ((raw[2] as u32) << 8) | (raw[3] as u32);
    let icao = format!("{icao_u32:06X}");
    let me = &raw[4..11];
    let tc = (me[0] >> 3) & 0x1F;
    let now_s = now_unix();
    let now_i = Instant::now();

    let ac = map.entry(icao.clone()).or_insert_with(|| Aircraft {
        icao: icao.clone(),
        country: icao_country(icao_u32),
        callsign: String::new(),
        alt_ft: None,
        speed_kt: None,
        heading: None,
        vrate_fpm: None,
        lat: None,
        lon: None,
        dist_km: None,
        msgs: 0,
        last_seen: now_s,
        cpr_e: None,
        cpr_o: None,
    });
    ac.msgs = ac.msgs.saturating_add(1);
    ac.last_seen = now_s;

    if (1..=4).contains(&tc) {
        let mut bits: u64 = 0;
        for &b in &me[1..7] {
            bits = (bits << 8) | b as u64;
        }
        let mut cs = String::with_capacity(8);
        for shift in (0..=42).rev().step_by(6) {
            let idx = ((bits >> shift) & 0x3F) as usize;
            let ch = ADSB_CHARSET.get(idx).copied().unwrap_or(b' ') as char;
            if ch != '_' && ch != '#' {
                cs.push(ch);
            }
        }
        let trimmed = cs.trim().to_string();
        if !trimmed.is_empty() {
            ac.callsign = trimmed;
        }
    } else if (9..=18).contains(&tc) || (20..=22).contains(&tc) {
        let alt_bits = (((me[1] as u16) << 4) | ((me[2] as u16) >> 4)) & 0x0FFF;
        if alt_bits != 0 && ((alt_bits >> 4) & 1) == 1 {
            let n = (((alt_bits >> 5) << 4) | (alt_bits & 0x0F)) as i32;
            ac.alt_ft = Some(n * 25 - 1000);
        }
        let odd = ((me[2] >> 2) & 1) == 1;
        let lat_cpr = (((me[2] & 0x03) as u32) << 15) | ((me[3] as u32) << 7) | ((me[4] as u32) >> 1);
        let lon_cpr = (((me[4] & 0x01) as u32) << 16) | ((me[5] as u32) << 8) | (me[6] as u32);
        if odd {
            ac.cpr_o = Some((lat_cpr, lon_cpr, now_i));
        } else {
            ac.cpr_e = Some((lat_cpr, lon_cpr, now_i));
        }
        let mut pos = None;
        if let (Some((le, loe, te)), Some((lo, loo, to))) = (ac.cpr_e, ac.cpr_o) {
            let dt = if te > to { te - to } else { to - te };
            if dt <= Duration::from_secs(12) {
                pos = decode_cpr_global(le, loe, lo, loo, odd);
            }
        }
        if pos.is_none() {
            pos = decode_cpr_local(lat_cpr, lon_cpr, odd, DEFAULT_REF_LAT, DEFAULT_REF_LON);
        }
        if let Some((lat, lon)) = pos {
            ac.lat = Some(lat);
            ac.lon = Some(lon);
            ac.dist_km = Some(haversine_km(DEFAULT_REF_LAT, DEFAULT_REF_LON, lat, lon) as f32);
        }
    } else if tc == 19 {
        let st = me[0] & 0x07;
        if st == 1 || st == 2 {
            let ew_s = ((me[1] >> 2) & 1) == 1;
            let ew_v = ((((me[1] & 0x03) as i32) << 8) | me[2] as i32) - 1;
            let ns_s = ((me[3] >> 7) & 1) == 1;
            let ns_v = ((((me[3] & 0x7F) as i32) << 3) | ((me[4] as i32) >> 5)) - 1;
            if ew_v >= 0 && ns_v >= 0 {
                let mult = if st == 2 { 4.0 } else { 1.0 };
                let vx = (if ew_s { -ew_v } else { ew_v }) as f32 * mult;
                let vy = (if ns_s { -ns_v } else { ns_v }) as f32 * mult;
                ac.speed_kt = Some(vx.hypot(vy));
                ac.heading = Some((vx.atan2(vy).to_degrees() + 360.0) % 360.0);
            }
        }
        let vr_s = ((me[4] >> 3) & 1) == 1;
        let vr_raw = ((((me[4] & 0x07) as i32) << 6) | ((me[5] as i32) >> 2)) - 1;
        if vr_raw >= 0 {
            let vr = vr_raw * 64;
            ac.vrate_fpm = Some(if vr_s { -vr } else { vr });
        }
    }
    Some(icao)
}

fn run_adsb_worker(
    data_dir: &Path,
    stop: Arc<AtomicBool>,
    child_pid: Arc<Mutex<Option<u32>>>,
    shared: Arc<Mutex<ReconSnapshot>>,
) {
    let mut child = match Command::new("rtl_adsb")
        .args(["-Q", "1", "-e", "5"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            if let Ok(mut g) = shared.lock() {
                g.seq += 1;
                g.running = false;
                g.status = format!("rtl_adsb err: {e}");
            }
            return;
        }
    };
    if let Ok(mut p) = child_pid.lock() {
        *p = Some(child.id());
    }
    if let Ok(mut g) = shared.lock() {
        g.seq += 1;
        g.running = true;
        g.status = "ADS-B 1090 MHz listening…".into();
    }

    let Some(stdout) = child.stdout.take() else {
        return;
    };
    let mut reader = BufReader::new(stdout);
    let mut map: HashMap<String, Aircraft> = HashMap::new();
    let mut line = String::new();
    let mut frames_rx = 0u32;

    while !stop.load(Ordering::Relaxed) {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {
                if let Some(icao) = apply_adsb_frame(&line, &mut map) {
                    frames_rx = frames_rx.saturating_add(1);
                    if let Some(ac) = map.get(&icao) {
                        if ac.msgs == 1 || ac.msgs == 5 || ac.msgs % 30 == 0 {
                            let j = format!(
                                "{{\"icao\":\"{}\",\"country\":\"{}\",\"callsign\":\"{}\",\"alt_ft\":{},\"speed_kt\":{},\"heading\":{},\"lat\":{},\"lon\":{},\"msgs\":{},\"last_seen\":{}}}",
                                ac.icao,
                                ac.country,
                                ac.callsign,
                                ac.alt_ft.map(|v| v.to_string()).unwrap_or_else(|| "null".into()),
                                ac.speed_kt.map(|v| format!("{v:.1}")).unwrap_or_else(|| "null".into()),
                                ac.heading.map(|v| format!("{v:.1}")).unwrap_or_else(|| "null".into()),
                                ac.lat.map(|v| format!("{v:.5}")).unwrap_or_else(|| "null".into()),
                                ac.lon.map(|v| format!("{v:.5}")).unwrap_or_else(|| "null".into()),
                                ac.msgs,
                                ac.last_seen,
                            );
                            append_jsonl(data_dir, "adsb_log.jsonl", &j);
                        }
                    }
                    let mut list: Vec<Aircraft> = map.values().cloned().collect();
                    list.sort_by(|a, b| b.last_seen.cmp(&a.last_seen).then_with(|| b.msgs.cmp(&a.msgs)));
                    list.truncate(40);
                    if let Ok(mut g) = shared.lock() {
                        g.seq += 1;
                        g.frames_rx = frames_rx;
                        g.status = format!("ADS-B 1090 · {} planes · {}f", list.len(), frames_rx);
                        g.aircraft = list;
                    }
                }
            }
            Err(_) => break,
        }
    }
    let _ = child.kill();
    let _ = child.wait();
    if let Ok(mut g) = shared.lock() {
        g.seq += 1;
        g.running = false;
    }
}

// =========================================================================
// 2. RTL_433 + TPMS 250+ PROTOCOL AUTO-ID WORKER
// =========================================================================

fn json_str_field<'a>(line: &'a str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let pos = line.find(&needle)?;
    let rest = line[pos + needle.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let rest = rest.strip_prefix('"')?;
    let mut out = String::new();
    let mut esc = false;
    for ch in rest.chars() {
        if esc {
            out.push(ch);
            esc = false;
        } else if ch == '\\' {
            esc = true;
        } else if ch == '"' {
            return Some(out);
        } else {
            out.push(ch);
        }
    }
    None
}

fn json_num_field(line: &str, key: &str) -> Option<f64> {
    let needle = format!("\"{key}\"");
    let pos = line.find(&needle)?;
    let rest = line[pos + needle.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    if rest.starts_with('"') {
        let s = json_str_field(line, key)?;
        return s.parse::<f64>().ok();
    }
    let end = rest
        .find(|c: char| !matches!(c, '0'..='9' | '-' | '+' | '.' | 'e' | 'E'))
        .unwrap_or(rest.len());
    rest[..end].parse::<f64>().ok()
}

pub fn parse_rtl433_json(line: &str, default_mhz: f32) -> Option<Rtl433Device> {
    let trimmed = line.trim();
    if !trimmed.starts_with('{') {
        return None;
    }
    let model = json_str_field(trimmed, "model").unwrap_or_else(|| "433 Device".into());
    let id = json_str_field(trimmed, "id")
        .or_else(|| json_num_field(trimmed, "id").map(|v| format!("{}", v as i64)))
        .or_else(|| json_str_field(trimmed, "code"))
        .unwrap_or_else(|| "—".into());
    let low_m = model.to_lowercase();
    let is_tpms = low_m.contains("tpms")
        || json_str_field(trimmed, "type").is_some_and(|t| t.eq_ignore_ascii_case("TPMS"))
        || json_num_field(trimmed, "pressure_kPa").is_some()
        || json_num_field(trimmed, "pressure_bar").is_some()
        || json_num_field(trimmed, "pressure_PSI").is_some();

    let mut parts: Vec<String> = Vec::new();
    if let Some(bar) = json_num_field(trimmed, "pressure_bar")
        .or_else(|| json_num_field(trimmed, "pressure_kPa").map(|k| k / 100.0))
        .or_else(|| json_num_field(trimmed, "pressure_PSI").map(|p| p * 0.0689476))
    {
        parts.push(format!("{bar:.2}bar"));
    }
    if let Some(tc) = json_num_field(trimmed, "temperature_C")
        .or_else(|| json_num_field(trimmed, "temperature_F").map(|f| (f - 32.0) * 5.0 / 9.0))
    {
        parts.push(format!("{tc:.1}C"));
    }
    if let Some(hum) = json_num_field(trimmed, "humidity") {
        parts.push(format!("{hum:.0}%"));
    }
    if let Some(b) = json_num_field(trimmed, "battery_ok") {
        parts.push(if b > 0.5 { "BatOK".into() } else { "BatLO".into() });
    }
    if let Some(st) = json_str_field(trimmed, "state").or_else(|| json_str_field(trimmed, "cmd")) {
        parts.push(st);
    }
    if parts.is_empty() {
        parts.push(format!("ID:{id}"));
    }
    let rssi = json_num_field(trimmed, "rssi").unwrap_or(-65.0) as f32;
    let freq_mhz = json_num_field(trimmed, "freq").unwrap_or(default_mhz as f64) as f32;
    Some(Rtl433Device {
        key: format!("{model}:{id}"),
        id,
        model,
        is_tpms,
        summary: parts.join(" "),
        rssi,
        freq_mhz,
        hits: 1,
        last_seen: now_unix(),
    })
}

fn run_rtl433_worker(
    freq_hz: u32,
    data_dir: &Path,
    stop: Arc<AtomicBool>,
    child_pid: Arc<Mutex<Option<u32>>>,
    shared: Arc<Mutex<ReconSnapshot>>,
) {
    let mut child = match Command::new("rtl_433")
        .args([
            "-f",
            &freq_hz.to_string(),
            "-F",
            "json",
            "-M",
            "time:iso",
            "-M",
            "level",
            "-M",
            "protocol",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            if let Ok(mut g) = shared.lock() {
                g.seq += 1;
                g.running = false;
                g.status = format!("rtl_433 err: {e}");
            }
            return;
        }
    };
    if let Ok(mut p) = child_pid.lock() {
        *p = Some(child.id());
    }
    let mhz = freq_hz as f32 / 1_000_000.0;
    if let Ok(mut g) = shared.lock() {
        g.seq += 1;
        g.running = true;
        g.status = format!("rtl_433 {mhz:.2}MHz · 250+ protos");
    }

    let Some(stdout) = child.stdout.take() else {
        return;
    };
    let mut reader = BufReader::new(stdout);
    let mut map: HashMap<String, Rtl433Device> = HashMap::new();
    let mut line = String::new();
    let mut frames_rx = 0u32;

    while !stop.load(Ordering::Relaxed) {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {
                if let Some(dev) = parse_rtl433_json(&line, mhz) {
                    frames_rx = frames_rx.saturating_add(1);
                    append_jsonl(data_dir, "rtl433_log.jsonl", line.trim());
                    map.entry(dev.key.clone())
                        .and_modify(|e| {
                            e.hits = e.hits.saturating_add(1);
                            e.rssi = dev.rssi;
                            e.summary = dev.summary.clone();
                            e.last_seen = dev.last_seen;
                        })
                        .or_insert(dev);
                    let mut list: Vec<Rtl433Device> = map.values().cloned().collect();
                    list.sort_by(|a, b| b.last_seen.cmp(&a.last_seen));
                    list.truncate(40);
                    let tpms_count = list.iter().filter(|d| d.is_tpms).count();
                    if let Ok(mut g) = shared.lock() {
                        g.seq += 1;
                        g.frames_rx = frames_rx;
                        g.tpms_count = tpms_count;
                        g.status = format!("rtl_433 {mhz:.2} · {} dev ({} TPMS)", list.len(), tpms_count);
                        g.devices = list;
                    }
                }
            }
            Err(_) => break,
        }
    }
    let _ = child.kill();
    let _ = child.wait();
    if let Ok(mut g) = shared.lock() {
        g.seq += 1;
        g.running = false;
    }
}

// =========================================================================
// 3. AIS 161.975 & 162.025 MHz DUAL-CHANNEL 9600 bps GMSK WORKER
// =========================================================================

const AIS_CHARSET: &[u8] = b"@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_ !\"#$%&'()*+,-./0123456789:;<=>?";

fn crc16_ais(payload: &[u8]) -> u16 {
    let mut crc: u16 = 0xFFFF;
    for &b in payload {
        crc ^= b as u16;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0x8408;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn bits_uint(bytes: &[u8], start: usize, len: usize) -> u32 {
    let mut v = 0u32;
    for i in 0..len {
        let bi = start + i;
        let byte_i = bi / 8;
        if byte_i >= bytes.len() {
            break;
        }
        let bit = (bytes[byte_i] >> (7 - (bi % 8))) & 1;
        v = (v << 1) | bit as u32;
    }
    v
}

fn bits_sint(bytes: &[u8], start: usize, len: usize) -> i32 {
    let u = bits_uint(bytes, start, len);
    let sign = 1u32 << (len - 1);
    if (u & sign) != 0 {
        (u as i32) - ((1i64 << len) as i32)
    } else {
        u as i32
    }
}

fn bits_str6(bytes: &[u8], start: usize, len: usize) -> String {
    let mut s = String::new();
    let mut i = start;
    while i + 6 <= start + len && (i + 5) / 8 < bytes.len() {
        let idx = bits_uint(bytes, i, 6) as usize;
        let ch = AIS_CHARSET.get(idx).copied().unwrap_or(b' ') as char;
        if ch != '@' {
            s.push(ch);
        }
        i += 6;
    }
    s.trim().to_string()
}

pub fn apply_ais_payload(payload: &[u8], ch: char, rssi: f32, map: &mut HashMap<String, Vessel>) -> Option<String> {
    if payload.len() < 16 {
        return None;
    }
    let msg_type = bits_uint(payload, 0, 6);
    let mmsi_u32 = bits_uint(payload, 8, 30);
    if mmsi_u32 == 0 {
        return None;
    }
    let mmsi = format!("{mmsi_u32:09}");
    let mid = mmsi[..3].parse::<u32>().unwrap_or(0);
    let now_s = now_unix();

    let v = map.entry(mmsi.clone()).or_insert_with(|| Vessel {
        mmsi: mmsi.clone(),
        country: mid_country(mid),
        name: String::new(),
        ship_type: String::new(),
        destination: String::new(),
        sog_kt: None,
        cog: None,
        lat: None,
        lon: None,
        dist_km: None,
        channel: ch,
        rssi,
        msgs: 0,
        last_seen: now_s,
    });
    v.msgs = v.msgs.saturating_add(1);
    v.last_seen = now_s;
    v.channel = ch;
    v.rssi = rssi;

    let nbits = payload.len() * 8;
    if matches!(msg_type, 1..=3) && nbits >= 168 {
        let sog = bits_uint(payload, 50, 10) as f32 / 10.0;
        let lon = bits_sint(payload, 61, 28) as f64 / 600_000.0;
        let lat = bits_sint(payload, 89, 27) as f64 / 600_000.0;
        let cog = bits_uint(payload, 116, 12) as f32 / 10.0;
        if sog < 102.3 {
            v.sog_kt = Some(sog);
        }
        if cog < 360.0 {
            v.cog = Some(cog);
        }
        if (-90.0..=90.0).contains(&lat) && (-180.0..=180.0).contains(&lon) && (lat.abs() > 0.01 || lon.abs() > 0.01) {
            v.lat = Some(lat);
            v.lon = Some(lon);
            v.dist_km = Some(haversine_km(DEFAULT_REF_LAT, DEFAULT_REF_LON, lat, lon) as f32);
        }
    } else if msg_type == 5 && nbits >= 424 {
        let name = bits_str6(payload, 112, 120);
        if !name.is_empty() {
            v.name = name;
        }
        let dest = bits_str6(payload, 302, 120);
        if !dest.is_empty() {
            v.destination = dest;
        }
        let st = bits_uint(payload, 232, 8);
        v.ship_type = match st {
            52 => "Tug".into(),
            50 => "Pilot".into(),
            60..=69 => "Passenger".into(),
            70..=79 => "Cargo".into(),
            80..=89 => "Tanker".into(),
            30 => "Fishing".into(),
            _ => format!("T{st}"),
        };
    } else if matches!(msg_type, 18 | 19) && nbits >= 168 {
        let sog = bits_uint(payload, 46, 10) as f32 / 10.0;
        let lon = bits_sint(payload, 57, 28) as f64 / 600_000.0;
        let lat = bits_sint(payload, 85, 27) as f64 / 600_000.0;
        let cog = bits_uint(payload, 112, 12) as f32 / 10.0;
        if sog < 102.3 {
            v.sog_kt = Some(sog);
        }
        if cog < 360.0 {
            v.cog = Some(cog);
        }
        if (-90.0..=90.0).contains(&lat) && (-180.0..=180.0).contains(&lon) && (lat.abs() > 0.01 || lon.abs() > 0.01) {
            v.lat = Some(lat);
            v.lon = Some(lon);
            v.dist_km = Some(haversine_km(DEFAULT_REF_LAT, DEFAULT_REF_LON, lat, lon) as f32);
        }
    } else if msg_type == 24 && nbits >= 160 && bits_uint(payload, 38, 2) == 0 {
        let name = bits_str6(payload, 40, 120);
        if !name.is_empty() {
            v.name = name;
        }
    }
    Some(mmsi)
}

fn extract_hdlc_ais(fm_48k: &[f32]) -> Vec<Vec<u8>> {
    let mut found: Vec<Vec<u8>> = Vec::new();
    for phase in 0..5usize {
        let mut raw_bits = Vec::with_capacity(fm_48k.len() / 5 + 1);
        let mut idx = phase;
        while idx < fm_48k.len() {
            raw_bits.push(if fm_48k[idx] > 0.0 { 1u8 } else { 0u8 });
            idx += 5;
        }
        if raw_bits.len() < 160 {
            continue;
        }
        let mut nrzi = Vec::with_capacity(raw_bits.len() - 1);
        for w in raw_bits.windows(2) {
            nrzi.push(if w[0] == w[1] { 1u8 } else { 0u8 });
        }
        let n = nrzi.len();
        let mut i = 0usize;
        let mut in_frame = false;
        let mut ones = 0u8;
        let mut buf: Vec<u8> = Vec::with_capacity(512);
        while i < n {
            let b = nrzi[i];
            i += 1;
            if !in_frame {
                if b == 0
                    && i + 6 < n
                    && nrzi[i] == 1
                    && nrzi[i + 1] == 1
                    && nrzi[i + 2] == 1
                    && nrzi[i + 3] == 1
                    && nrzi[i + 4] == 1
                    && nrzi[i + 5] == 1
                    && nrzi[i + 6] == 0
                {
                    in_frame = true;
                    ones = 0;
                    buf.clear();
                    i += 7;
                }
                continue;
            }
            if b == 1 {
                ones += 1;
                if ones == 6 {
                    if i < n && nrzi[i] == 0 && buf.len() >= 125 {
                        let flen = buf.len() - 5;
                        if (120..=1056).contains(&flen) && flen % 8 == 0 {
                            let nbytes = flen / 8;
                            let mut bs = vec![0u8; nbytes];
                            for (bi, dst) in bs.iter_mut().enumerate() {
                                let mut v = 0u8;
                                for k in 0..8 {
                                    if buf[bi * 8 + k] != 0 {
                                        v |= 1 << k;
                                    }
                                }
                                *dst = v;
                            }
                            if nbytes >= 18 {
                                let calc = crc16_ais(&bs[..nbytes - 2]);
                                let rx = (bs[nbytes - 2] as u16) | ((bs[nbytes - 1] as u16) << 8);
                                if calc == rx {
                                    let pl = bs[..nbytes - 2].to_vec();
                                    if !found.contains(&pl) {
                                        found.push(pl);
                                    }
                                }
                            }
                        }
                    }
                    in_frame = false;
                    ones = 0;
                    buf.clear();
                    if i < n && nrzi[i] == 0 {
                        i += 1;
                    }
                } else {
                    buf.push(1);
                }
            } else if ones == 5 {
                ones = 0;
            } else {
                ones = 0;
                buf.push(0);
            }
            if buf.len() > 1080 {
                in_frame = false;
                ones = 0;
                buf.clear();
            }
        }
    }
    found
}

fn spawn_ais_rtltcp() -> std::io::Result<(Child, TcpStream)> {
    let port = TcpListener::bind("127.0.0.1:0")?.local_addr()?.port();
    let mut child = Command::new("rtl_tcp")
        .args(["-a", "127.0.0.1", "-p", &port.to_string(), "-s", "240000", "-b", "8", "-n", "16"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    let addr = format!("127.0.0.1:{port}");
    let deadline = Instant::now() + Duration::from_millis(2500);
    loop {
        if let Ok(Some(st)) = child.try_wait() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("No RTL-SDR ({st})"),
            ));
        }
        match TcpStream::connect(&addr) {
            Ok(mut s) => {
                s.set_read_timeout(Some(Duration::from_secs(2))).ok();
                let mut hdr = [0u8; 12];
                s.read_exact(&mut hdr)?;
                // Tune to 162.000 MHz (center between 161.975 Ch A & 162.025 Ch B) + 42.1 dB gain
                for (cmd, val) in [(0x02u8, 240_000u32), (0x01, 162_000_000), (0x03, 1), (0x04, 421)] {
                    let mut pkt = [0u8; 5];
                    pkt[0] = cmd;
                    pkt[1..5].copy_from_slice(&val.to_be_bytes());
                    s.write_all(&pkt)?;
                }
                return Ok((child, s));
            }
            Err(_) if Instant::now() < deadline => thread::sleep(Duration::from_millis(40)),
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(e);
            }
        }
    }
}

fn run_ais_worker(
    data_dir: &Path,
    stop: Arc<AtomicBool>,
    child_pid: Arc<Mutex<Option<u32>>>,
    shared: Arc<Mutex<ReconSnapshot>>,
) {
    let (mut child, mut stream) = match spawn_ais_rtltcp() {
        Ok(x) => x,
        Err(e) => {
            if let Ok(mut g) = shared.lock() {
                g.seq += 1;
                g.running = false;
                g.status = format!("AIS SDR err: {e}");
            }
            return;
        }
    };
    if let Ok(mut p) = child_pid.lock() {
        *p = Some(child.id());
    }
    if let Ok(mut g) = shared.lock() {
        g.seq += 1;
        g.running = true;
        g.status = "AIS 161.975 & 162.025 MHz…".into();
    }

    // 25-tap LPF @ 8.5 kHz / 240 kHz
    const TAPS: usize = 25;
    let mut lpf = [0.0f32; TAPS];
    let fc = 8500.0f32 / 240_000.0;
    let mid = (TAPS - 1) as f32 * 0.5;
    let mut lsum = 0.0f32;
    for (i, c) in lpf.iter_mut().enumerate() {
        let x = i as f32 - mid;
        let sinc = if x.abs() < 1e-6 {
            2.0 * fc
        } else {
            (2.0 * PI * fc * x).sin() / (PI * x)
        };
        let win = 0.54 - 0.46 * (2.0 * PI * i as f32 / (TAPS - 1) as f32).cos();
        *c = sinc * win;
        lsum += *c;
    }
    for c in &mut lpf {
        *c /= lsum;
    }

    const CHUNK: usize = 32_768; // ~136 ms @ 240 kSPS
    const OVERLAP: usize = 4_096;
    let mut raw_u8 = vec![0u8; CHUNK * 2];
    let mut prev_tail = vec![(0.0f32, 0.0f32); OVERLAP];
    let mut iq = vec![(0.0f32, 0.0f32); OVERLAP + CHUNK];
    let mut fm_buf = Vec::with_capacity((OVERLAP + CHUNK) / 5);
    let mut map: HashMap<String, Vessel> = HashMap::new();
    let mut frames_rx = 0u32;

    // Precompute +/-25 kHz complex oscillator over 48-sample exact period (25/240 = 5/48)
    let mut osc_cos = [0.0f32; 48];
    let mut osc_sin = [0.0f32; 48];
    for i in 0..48 {
        let ph = 2.0 * PI * 5.0 * i as f32 / 48.0;
        osc_cos[i] = ph.cos();
        osc_sin[i] = ph.sin();
    }

    while !stop.load(Ordering::Relaxed) {
        if stream.read_exact(&mut raw_u8).is_err() {
            break;
        }
        iq[..OVERLAP].copy_from_slice(&prev_tail);
        for i in 0..CHUNK {
            let re = (raw_u8[i * 2] as f32 - 127.5) * (1.0 / 127.5);
            let im = (raw_u8[i * 2 + 1] as f32 - 127.5) * (1.0 / 127.5);
            iq[OVERLAP + i] = (re, im);
        }
        prev_tail.copy_from_slice(&iq[CHUNK..]);

        for (ch, sign) in [('A', 1.0f32), ('B', -1.0f32)] {
            fm_buf.clear();
            let mut prev_re = 1.0f32;
            let mut prev_im = 0.0f32;
            let mut pwr_acc = 0.0f32;
            let mut n_out = 0usize;
            let mut pos = TAPS;
            while pos < iq.len() {
                let mut fr = 0.0f32;
                let mut fi = 0.0f32;
                for t in 0..TAPS {
                    let s_idx = pos - t;
                    let (ir, ii) = iq[s_idx];
                    let oi = s_idx % 48;
                    let cr = osc_cos[oi];
                    let ci = sign * osc_sin[oi];
                    // (ir + j ii) * (cr + j ci)
                    let mr = ir * cr - ii * ci;
                    let mi = ir * ci + ii * cr;
                    let w = lpf[t];
                    fr += mr * w;
                    fi += mi * w;
                }
                pwr_acc += fr * fr + fi * fi;
                let cross = fi * prev_re - fr * prev_im;
                let dot = fr * prev_re + fi * prev_im;
                prev_re = fr;
                prev_im = fi;
                fm_buf.push(cross.atan2(dot));
                n_out += 1;
                pos += 5;
            }
            let pwr = pwr_acc / n_out.max(1) as f32;
            if pwr < 1e-6 {
                continue;
            }
            let rssi = 10.0 * pwr.max(1e-12).log10() - 35.0;
            for pl in extract_hdlc_ais(&fm_buf) {
                if let Some(mmsi) = apply_ais_payload(&pl, ch, rssi, &mut map) {
                    frames_rx = frames_rx.saturating_add(1);
                    if let Some(v) = map.get(&mmsi) {
                        let j = format!(
                            "{{\"mmsi\":\"{}\",\"country\":\"{}\",\"name\":\"{}\",\"ship_type\":\"{}\",\"destination\":\"{}\",\"sog_kt\":{},\"cog\":{},\"lat\":{},\"lon\":{},\"channel\":\"{}\",\"rssi\":{:.1},\"msgs\":{},\"last_seen\":{}}}",
                            v.mmsi,
                            v.country,
                            v.name,
                            v.ship_type,
                            v.destination,
                            v.sog_kt.map(|x| format!("{x:.1}")).unwrap_or_else(|| "null".into()),
                            v.cog.map(|x| format!("{x:.1}")).unwrap_or_else(|| "null".into()),
                            v.lat.map(|x| format!("{x:.5}")).unwrap_or_else(|| "null".into()),
                            v.lon.map(|x| format!("{x:.5}")).unwrap_or_else(|| "null".into()),
                            v.channel,
                            v.rssi,
                            v.msgs,
                            v.last_seen,
                        );
                        append_jsonl(data_dir, "ais_log.jsonl", &j);
                    }
                    let mut list: Vec<Vessel> = map.values().cloned().collect();
                    list.sort_by(|a, b| b.last_seen.cmp(&a.last_seen));
                    list.truncate(40);
                    if let Ok(mut g) = shared.lock() {
                        g.seq += 1;
                        g.frames_rx = frames_rx;
                        g.status = format!("AIS 162 · {} ships · {}f", list.len(), frames_rx);
                        g.vessels = list;
                    }
                }
            }
        }
    }
    let _ = child.kill();
    let _ = child.wait();
    if let Ok(mut g) = shared.lock() {
        g.seq += 1;
        g.running = false;
    }
}

fn run_demo_recon(
    mode: ReconMode,
    rtl433_freq_hz: u32,
    stop: Arc<AtomicBool>,
    shared: Arc<Mutex<ReconSnapshot>>,
) {
    let now_s = now_unix();
    if let Ok(mut g) = shared.lock() {
        g.seq += 1;
        g.running = true;
        g.frames_rx = 12;
        g.status = format!("DEMO {} active", mode.label());
        g.aircraft = vec![
            Aircraft {
                icao: "4840D6".into(),
                country: "NL",
                callsign: "KLM1023".into(),
                alt_ft: Some(18500),
                speed_kt: Some(362.0),
                heading: Some(215.0),
                vrate_fpm: Some(-960),
                lat: Some(51.32),
                lon: Some(4.52),
                dist_km: Some(13.8),
                msgs: 24,
                last_seen: now_s,
                cpr_e: None,
                cpr_o: None,
            },
            Aircraft {
                icao: "44CCCA".into(),
                country: "BE",
                callsign: "BEL241".into(),
                alt_ft: Some(4200),
                speed_kt: Some(210.0),
                heading: Some(68.0),
                vrate_fpm: Some(1280),
                lat: Some(50.96),
                lon: Some(4.32),
                dist_km: Some(29.4),
                msgs: 15,
                last_seen: now_s,
                cpr_e: None,
                cpr_o: None,
            },
        ];
        g.vessels = vec![Vessel {
            mmsi: "205123456".into(),
            country: "BE",
            name: "SCHELDE TUG".into(),
            ship_type: "Tug".into(),
            destination: "ANTWERPEN".into(),
            sog_kt: Some(9.4),
            cog: Some(132.0),
            lat: Some(51.27),
            lon: Some(4.34),
            dist_km: Some(7.1),
            channel: 'A',
            rssi: -62.0,
            msgs: 8,
            last_seen: now_s,
        }];
        g.devices = vec![Rtl433Device {
            key: "Schrader:1A2B3C".into(),
            id: "1A2B3C".into(),
            model: "Schrader TPMS".into(),
            is_tpms: true,
            summary: "2.35bar 23.0C".into(),
            rssi: -58.0,
            freq_mhz: rtl433_freq_hz as f32 / 1e6,
            hits: 3,
            last_seen: now_s,
        }];
        g.tpms_count = 1;
    }
    while !stop.load(Ordering::Relaxed) {
        thread::sleep(Duration::from_millis(200));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adsb_real_vectors() {
        let mut map = HashMap::new();
        assert!(apply_adsb_frame("*8D4840D6202CC371C32CE0576098;", &mut map).is_some());
        let ac = map.get("4840D6").unwrap();
        assert_eq!(ac.callsign, "KLM1023");
        assert_eq!(ac.country, "NL");

        assert!(apply_adsb_frame("*8D40621D58C382D690C8AC2863A7;", &mut map).is_some());
        assert!(apply_adsb_frame("*8D40621D58C386435CC412692AD6;", &mut map).is_some());
        let p = map.get("40621D").unwrap();
        assert_eq!(p.alt_ft, Some(38000));
        assert!((p.lat.unwrap() - 52.2572).abs() < 0.02);
        assert!((p.lon.unwrap() - 3.9194).abs() < 0.02);
    }

    #[test]
    fn rtl433_tpms_json_parse() {
        let line = r#"{"time":"2026-12-15","model":"Schrader","type":"TPMS","id":"3A8F12","pressure_kPa":235.0,"temperature_C":24.0,"rssi":-54.2}"#;
        let d = parse_rtl433_json(line, 433.92).unwrap();
        assert!(d.is_tpms);
        assert_eq!(d.model, "Schrader");
        assert_eq!(d.id, "3A8F12");
        assert!(d.summary.contains("2.35bar"));
    }
}
