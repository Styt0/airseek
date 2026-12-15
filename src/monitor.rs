//! Zone-based multi-band self-learning Monitor table, CONST/birdie detection,
//! automatic zone naming from dominant DB sites, and window-grouped fast hopping.

use crate::bandplan::Modulation;
use crate::freqdb::FreqDb;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Max frequency span covered by a single FFT hop window (at 1.024 MS/s).
pub const HOP_WINDOW_SPAN_HZ: u32 = 680_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MonitorStyle {
    LearnHop,
    HopOnly,
    SilentMap,
}

impl MonitorStyle {
    pub const fn label(self) -> &'static str {
        match self {
            Self::LearnHop => "Learn + Hop",
            Self::HopOnly => "Hop Only",
            Self::SilentMap => "Silent Map",
        }
    }

    pub const fn code(self) -> &'static str {
        match self {
            Self::LearnHop => "learn_hop",
            Self::HopOnly => "hop_only",
            Self::SilentMap => "silent_map",
        }
    }

    pub fn from_code(s: &str) -> Self {
        match s {
            "hop_only" => Self::HopOnly,
            "silent_map" => Self::SilentMap,
            _ => Self::LearnHop,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkipState {
    Auto = 0,
    Skipped = 1,
    ForceKeep = 2,
}

impl SkipState {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Skipped,
            2 => Self::ForceKeep,
            _ => Self::Auto,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ChannelEntry {
    pub band_id: String,
    pub freq_hz: u32,
    pub hits: u32,
    pub seen_sweeps: u32,
    pub age_sweeps: u32,
    pub recent_mask: u16,
    pub peak_snr: f32,
    pub last_seen: u64,
    pub skip_state: SkipState,
    pub constant: bool,
    pub label: String,
    pub site: String,
}

impl ChannelEntry {
    pub fn is_effectively_skipped(&self, auto_skip_const: bool) -> bool {
        match self.skip_state {
            SkipState::Skipped => true,
            SkipState::ForceKeep => false,
            SkipState::Auto => auto_skip_const && self.constant,
        }
    }
}

#[derive(Debug, Clone)]
pub struct HopWindow {
    pub center_hz: u32,
    pub freqs: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct ZoneSummary {
    pub id: String,
    pub name: String,
    #[allow(dead_code)]
    pub auto_name: bool,
    pub channel_count: usize,
    #[allow(dead_code)]
    pub total_sweeps: u32,
}

#[derive(Debug, Clone)]
pub struct ZoneData {
    pub id: String,
    pub name: String,
    pub auto_name: bool,
    pub total_sweeps: u32,
    /// Keyed by `(band_id, freq_hz)` so one physical Zone cleanly holds
    /// learned frequencies across all bands (Airband, 2m, 70cm, Marine, PMR, FM...).
    pub channels: BTreeMap<(String, u32), ChannelEntry>,
    pub dirty: bool,
}

impl ZoneData {
    pub fn new(id: String, name: String) -> Self {
        Self {
            id,
            name,
            auto_name: true,
            total_sweeps: 0,
            channels: BTreeMap::new(),
            dirty: true,
        }
    }

    pub fn get_channel(&self, band_id: &str, freq_hz: u32) -> Option<&ChannelEntry> {
        self.channels.get(&(band_id.to_string(), freq_hz))
    }

    pub fn site_weights(&self) -> HashMap<String, u32> {
        let mut map = HashMap::new();
        for ch in self.channels.values() {
            if !ch.site.is_empty()
                && !matches!(ch.site.as_str(), "INTL" | "PMR" | "MAR" | "HAM" | "CB" | "MIL" | "AIS" | "APRS" | "ISS")
                && ch.skip_state != SkipState::Skipped
            {
                *map.entry(ch.site.clone()).or_insert(0) += ch.hits.max(1);
            }
        }
        map
    }

    /// Re-compute automatic zone name from top 1–2 dominant known sites (e.g. "EBAW-EBBR").
    pub fn refresh_auto_name(&mut self) -> bool {
        if !self.auto_name {
            return false;
        }
        let weights = self.site_weights();
        if weights.is_empty() {
            return false;
        }
        let mut ranked: Vec<(String, u32)> = weights.into_iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let new_name = if ranked.len() >= 2 && ranked[1].1 * 3 >= ranked[0].1 {
            format!("{}-{}", ranked[0].0, ranked[1].0)
        } else {
            ranked[0].0.clone()
        };

        if new_name != self.name {
            self.name = new_name;
            self.dirty = true;
            true
        } else {
            false
        }
    }

    /// Record a full-band sweep's detected active channels `(freq_hz, snr_db)` for `band_id`.
    pub fn record_sweep(
        &mut self,
        band_id: &str,
        active_hits: &[(u32, f32)],
        db: &FreqDb,
        modulation: Modulation,
    ) {
        let now = unix_now();
        self.total_sweeps = self.total_sweeps.saturating_add(1);

        let mut hit_map: HashMap<u32, f32> = HashMap::with_capacity(active_hits.len());
        for &(f, snr) in active_hits {
            hit_map
                .entry(f)
                .and_modify(|v| *v = v.max(snr))
                .or_insert(snr);
        }

        // Advance sliding window on all existing channels in this band.
        for ((b, _), ch) in self.channels.iter_mut() {
            if b != band_id {
                continue;
            }
            ch.age_sweeps = ch.age_sweeps.saturating_add(1);
            let was_active = (ch.recent_mask & 1) != 0;
            ch.recent_mask <<= 1;
            if let Some(&snr) = hit_map.get(&ch.freq_hz) {
                ch.recent_mask |= 1;
                ch.seen_sweeps = ch.seen_sweeps.saturating_add(1);
                ch.peak_snr = ch.peak_snr.max(snr);
                ch.last_seen = now;
                if !was_active {
                    ch.hits = ch.hits.saturating_add(1);
                }
            }
            if ch.age_sweeps >= 8 && (ch.recent_mask & 0x00FF).count_ones() >= 7 {
                ch.constant = true;
            }
        }

        let weights = self.site_weights();
        for (&f, &snr) in &hit_map {
            let key = (band_id.to_string(), f);
            if !self.channels.contains_key(&key) {
                let (label, site, is_const) = match db.lookup(f, modulation, &weights) {
                    Some(e) => (
                        e.label.clone(),
                        e.site.clone(),
                        e.is_continuous_broadcast(),
                    ),
                    None => (String::new(), String::new(), false),
                };
                self.channels.insert(
                    key,
                    ChannelEntry {
                        band_id: band_id.to_string(),
                        freq_hz: f,
                        hits: 1,
                        seen_sweeps: 1,
                        age_sweeps: 1,
                        recent_mask: 1,
                        peak_snr: snr,
                        last_seen: now,
                        skip_state: SkipState::Auto,
                        constant: is_const,
                        label,
                        site,
                    },
                );
            }
        }

        if !hit_map.is_empty() {
            self.relabel_band(band_id, db, modulation);
            self.refresh_auto_name();
            self.dirty = true;
        }
    }

    pub fn record_rx_hit(
        &mut self,
        band_id: &str,
        freq_hz: u32,
        snr_db: f32,
        db: &FreqDb,
        modulation: Modulation,
    ) {
        let now = unix_now();
        let weights = self.site_weights();
        let key = (band_id.to_string(), freq_hz);
        let entry = self.channels.entry(key).or_insert_with(|| {
            let (label, site, is_const) = match db.lookup(freq_hz, modulation, &weights) {
                Some(e) => (
                    e.label.clone(),
                    e.site.clone(),
                    e.is_continuous_broadcast(),
                ),
                None => (String::new(), String::new(), false),
            };
            ChannelEntry {
                band_id: band_id.to_string(),
                freq_hz,
                hits: 0,
                seen_sweeps: 0,
                age_sweeps: 1,
                recent_mask: 0,
                peak_snr: snr_db,
                last_seen: now,
                skip_state: SkipState::Auto,
                constant: is_const,
                label,
                site,
            }
        });
        if entry.hits == 0 || now.saturating_sub(entry.last_seen) >= 3 {
            entry.hits = entry.hits.saturating_add(1);
        }
        entry.peak_snr = entry.peak_snr.max(snr_db);
        entry.last_seen = now;
        if entry.label.is_empty()
            && let Some(e) = db.lookup(freq_hz, modulation, &weights)
        {
            entry.label = e.label.clone();
            entry.site = e.site.clone();
            if e.is_continuous_broadcast() {
                entry.constant = true;
            }
        }
        self.refresh_auto_name();
        self.dirty = true;
    }

    pub fn relabel_band(&mut self, band_id: &str, db: &FreqDb, modulation: Modulation) {
        let weights = self.site_weights();
        for ((b, _), ch) in self.channels.iter_mut() {
            if b != band_id {
                continue;
            }
            if let Some(e) = db.lookup(ch.freq_hz, modulation, &weights) {
                ch.label = e.label.clone();
                ch.site = e.site.clone();
                if e.is_continuous_broadcast() {
                    ch.constant = true;
                }
            }
        }
    }

    pub fn set_skip(
        &mut self,
        band_id: &str,
        freq_hz: u32,
        state: SkipState,
        db: &FreqDb,
        modulation: Modulation,
    ) {
        let weights = self.site_weights();
        let key = (band_id.to_string(), freq_hz);
        let entry = self.channels.entry(key).or_insert_with(|| {
            let (label, site, is_const) = match db.lookup(freq_hz, modulation, &weights) {
                Some(e) => (
                    e.label.clone(),
                    e.site.clone(),
                    e.is_continuous_broadcast(),
                ),
                None => (String::new(), String::new(), false),
            };
            ChannelEntry {
                band_id: band_id.to_string(),
                freq_hz,
                hits: 0,
                seen_sweeps: 0,
                age_sweeps: 0,
                recent_mask: 0,
                peak_snr: 0.0,
                last_seen: unix_now(),
                skip_state: state,
                constant: is_const,
                label,
                site,
            }
        });
        entry.skip_state = state;
        self.dirty = true;
    }

    pub fn toggle_skip(&mut self, band_id: &str, freq_hz: u32, auto_skip_const: bool) -> SkipState {
        let key = (band_id.to_string(), freq_hz);
        if let Some(ch) = self.channels.get_mut(&key) {
            let next = if ch.is_effectively_skipped(auto_skip_const) {
                if ch.constant {
                    SkipState::ForceKeep
                } else {
                    SkipState::Auto
                }
            } else {
                SkipState::Skipped
            };
            ch.skip_state = next;
            self.dirty = true;
            next
        } else {
            SkipState::Auto
        }
    }

    /// Remove 1-hit non-skipped channels in `band_id` to clean up one-off noise spikes.
    pub fn prune_single_hits(&mut self, band_id: &str) -> usize {
        let before = self.channels.len();
        self.channels.retain(|(b, _), ch| {
            if b != band_id {
                return true;
            }
            ch.hits >= 2 || ch.skip_state == SkipState::Skipped || ch.constant
        });
        let removed = before.saturating_sub(self.channels.len());
        if removed > 0 {
            self.dirty = true;
        }
        removed
    }

    pub fn clear_band(&mut self, band_id: &str) {
        self.channels.retain(|(b, _), _| b != band_id);
        self.dirty = true;
    }

    pub fn band_count(&self, band_id: &str) -> usize {
        self.channels.keys().filter(|(b, _)| b == band_id).count()
    }

    pub fn eligible_count(&self, band_id: &str, min_hits: u32, auto_skip_const: bool) -> usize {
        self.channels
            .iter()
            .filter(|((b, _), c)| {
                b == band_id && c.hits >= min_hits && !c.is_effectively_skipped(auto_skip_const)
            })
            .count()
    }

    pub fn skip_count(&self, band_id: &str, auto_skip_const: bool) -> usize {
        self.channels
            .iter()
            .filter(|((b, _), c)| b == band_id && c.is_effectively_skipped(auto_skip_const))
            .count()
    }

    pub fn sorted_channels(&self, band_id: &str, auto_skip_const: bool) -> Vec<ChannelEntry> {
        let mut list: Vec<ChannelEntry> = self
            .channels
            .iter()
            .filter(|((b, _), _)| b == band_id)
            .map(|(_, c)| c.clone())
            .collect();
        list.sort_by(|a, b| {
            let a_skip = a.is_effectively_skipped(auto_skip_const);
            let b_skip = b.is_effectively_skipped(auto_skip_const);
            a_skip
                .cmp(&b_skip)
                .then_with(|| b.hits.cmp(&a.hits))
                .then_with(|| b.last_seen.cmp(&a.last_seen))
                .then_with(|| a.freq_hz.cmp(&b.freq_hz))
        });
        list
    }

    pub fn build_hop_windows(
        &self,
        band_id: &str,
        min_hits: u32,
        auto_skip_const: bool,
    ) -> Vec<HopWindow> {
        let freqs: Vec<u32> = self
            .channels
            .iter()
            .filter(|((b, _), c)| {
                b == band_id && c.hits >= min_hits && !c.is_effectively_skipped(auto_skip_const)
            })
            .map(|(_, c)| c.freq_hz)
            .collect();

        let mut windows = Vec::new();
        let mut i = 0;
        while i < freqs.len() {
            let start = freqs[i];
            let mut group = vec![start];
            let mut j = i + 1;
            while j < freqs.len() && freqs[j].saturating_sub(start) <= HOP_WINDOW_SPAN_HZ {
                group.push(freqs[j]);
                j += 1;
            }
            let min_f = group[0];
            let max_f = *group.last().unwrap();
            let mut center = min_f + (max_f - min_f) / 2;
            if group.iter().any(|&f| f.abs_diff(center) < 7_000) {
                for shift in [12_500i64, -12_500, 25_000, -25_000, 37_500, -37_500] {
                    let cand = (center as i64 + shift) as u32;
                    let in_span = group.iter().all(|&f| f.abs_diff(cand) <= 380_000);
                    let off_dc = group.iter().all(|&f| f.abs_diff(cand) >= 7_000);
                    if in_span && off_dc {
                        center = cand;
                        break;
                    }
                }
            }
            windows.push(HopWindow {
                center_hz: center,
                freqs: group,
            });
            i = j;
        }
        windows
    }
}

pub struct ZoneStore {
    dir: PathBuf,
}

impl ZoneStore {
    pub fn new(data_dir: &Path) -> Self {
        let dir = data_dir.join("zones");
        let _ = fs::create_dir_all(&dir);
        Self { dir }
    }

    fn path_for(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.tsv"))
    }

    pub fn list_zones(&self) -> Vec<ZoneSummary> {
        let mut out = Vec::new();
        if let Ok(rd) = fs::read_dir(&self.dir) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.extension().and_then(|s| s.to_str()) != Some("tsv") {
                    continue;
                }
                if let Some(stem) = p.file_stem().and_then(|s| s.to_str())
                    && let Some(z) = self.load_zone(stem)
                {
                    out.push(ZoneSummary {
                        id: z.id,
                        name: z.name,
                        auto_name: z.auto_name,
                        channel_count: z.channels.len(),
                        total_sweeps: z.total_sweeps,
                    });
                }
            }
        }
        out.sort_by(|a, b| a.id.cmp(&b.id));
        out
    }

    pub fn load_or_create(&self, id: &str) -> ZoneData {
        self.load_zone(id).unwrap_or_else(|| {
            let z = ZoneData::new(id.to_string(), "New Zone".to_string());
            let _ = self.save_zone(&z);
            z
        })
    }

    pub fn load_zone(&self, id: &str) -> Option<ZoneData> {
        let text = fs::read_to_string(self.path_for(id)).ok()?;
        let mut name = id.to_string();
        let mut auto_name = true;
        let mut default_band = "airband".to_string();
        let mut total_sweeps = 0u32;
        let mut channels = BTreeMap::new();

        for raw in text.lines() {
            let line = raw.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(meta) = line.strip_prefix('#') {
                let m = meta.trim();
                if let Some(v) = m.strip_prefix("name=") {
                    name = v.to_string();
                } else if let Some(v) = m.strip_prefix("auto_name=") {
                    auto_name = v == "1";
                } else if let Some(v) = m.strip_prefix("band=") {
                    default_band = v.to_string();
                } else if let Some(v) = m.strip_prefix("sweeps=") {
                    total_sweeps = v.parse().unwrap_or(0);
                }
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() < 8 {
                continue;
            }
            let Ok(freq_hz) = cols[0].parse::<u32>() else {
                continue;
            };
            let hits = cols[1].parse().unwrap_or(1);
            let seen_sweeps = cols[2].parse().unwrap_or(hits);
            let age_sweeps = cols[3].parse().unwrap_or(seen_sweeps);
            let peak_snr = cols[4].parse().unwrap_or(10.0);
            let last_seen = cols[5].parse().unwrap_or(0);
            let skip_state = SkipState::from_u8(cols[6].parse().unwrap_or(0));
            let constant = cols[7] == "1";
            let label = cols.get(8).copied().unwrap_or("").to_string();
            let site = cols.get(9).copied().unwrap_or("").to_string();
            // v0.3.0 adds col 10 (`band_id`); older v0.2.0 files seamlessly fall back to `default_band`.
            let band_id = cols
                .get(10)
                .copied()
                .filter(|s| !s.is_empty())
                .unwrap_or(&default_band)
                .to_string();
            channels.insert(
                (band_id.clone(), freq_hz),
                ChannelEntry {
                    band_id,
                    freq_hz,
                    hits,
                    seen_sweeps,
                    age_sweeps,
                    recent_mask: if constant { 0x00FF } else { 0 },
                    peak_snr,
                    last_seen,
                    skip_state,
                    constant,
                    label,
                    site,
                },
            );
        }

        Some(ZoneData {
            id: id.to_string(),
            name,
            auto_name,
            total_sweeps,
            channels,
            dirty: false,
        })
    }

    pub fn save_zone(&self, z: &ZoneData) -> std::io::Result<()> {
        fs::create_dir_all(&self.dir)?;
        let mut out = String::with_capacity(512 + z.channels.len() * 72);
        out.push_str(&format!("# name={}\n", sanitize_tsv(&z.name)));
        out.push_str(&format!("# auto_name={}\n", if z.auto_name { 1 } else { 0 }));
        out.push_str(&format!("# sweeps={}\n", z.total_sweeps));

        for ch in z.channels.values() {
            out.push_str(&format!(
                "{}\t{}\t{}\t{}\t{:.1}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                ch.freq_hz,
                ch.hits,
                ch.seen_sweeps,
                ch.age_sweeps,
                ch.peak_snr,
                ch.last_seen,
                ch.skip_state as u8,
                if ch.constant { 1 } else { 0 },
                sanitize_tsv(&ch.label),
                sanitize_tsv(&ch.site),
                sanitize_tsv(&ch.band_id),
            ));
        }

        let target = self.path_for(&z.id);
        let tmp = self.dir.join(format!(".{}.tmp", z.id));
        fs::write(&tmp, out)?;
        fs::rename(tmp, target)?;
        Ok(())
    }

    pub fn delete_zone(&self, id: &str) {
        let _ = fs::remove_file(self.path_for(id));
    }

    pub fn next_zone_id(&self) -> String {
        let existing = self.list_zones();
        for n in 1..=999 {
            let cand = format!("zone-{n}");
            if !existing.iter().any(|z| z.id == cand) {
                return cand;
            }
        }
        format!("zone-{}", unix_now())
    }
}

fn sanitize_tsv(s: &str) -> String {
    s.replace(['\t', '\r', '\n'], " ")
}

pub fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
