//! Extensible frequency database (built-in Benelux Airband + user `db/*.tsv`).
//!
//! Users can drop additional country or repeater `.tsv` files into
//! `~/.local/share/airseek/db/` and AirSeek loads them automatically at startup.

use crate::bandplan::Modulation;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

const BUILTIN_BENELUX_AIR: &str = include_str!("../data/benelux_airband.tsv");
const BUILTIN_BENELUX_RPT: &str = include_str!("../data/benelux_repeaters.tsv");
const BUILTIN_EU_MARINE_PMR: &str = include_str!("../data/eu_marine_pmr.tsv");

const BUILTIN_FILES: &[(&str, &str)] = &[
    ("benelux_airband.tsv", BUILTIN_BENELUX_AIR),
    ("benelux_repeaters.tsv", BUILTIN_BENELUX_RPT),
    ("eu_marine_pmr.tsv", BUILTIN_EU_MARINE_PMR),
];

#[derive(Debug, Clone)]
pub struct DbEntry {
    pub freq_hz: u32,
    pub modulation: Modulation,
    #[allow(dead_code)]
    pub country: String,
    pub site: String,
    pub service: String,
    pub label: String,
}

impl DbEntry {
    pub fn is_continuous_broadcast(&self) -> bool {
        matches!(self.service.as_str(), "ATIS" | "VOLMET")
    }
}

#[derive(Debug, Clone, Default)]
pub struct FreqDb {
    entries: Vec<DbEntry>,
    pub loaded_files: usize,
}

impl FreqDb {
    /// Load built-in Benelux database (ensuring `db/benelux_airband.tsv` exists
    /// so the user can edit or add sibling `.tsv` files for other countries/repeaters).
    pub fn load(data_dir: &Path) -> Self {
        let db_dir = data_dir.join("db");
        let _ = fs::create_dir_all(&db_dir);

        for &(fname, content) in BUILTIN_FILES {
            let p = db_dir.join(fname);
            if !p.exists() {
                let _ = fs::write(&p, content);
            }
        }

        let mut db = Self::default();
        if let Ok(read_dir) = fs::read_dir(&db_dir) {
            let mut paths: Vec<_> = read_dir
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("tsv"))
                .collect();
            paths.sort();
            for path in paths {
                if let Ok(content) = fs::read_to_string(&path) {
                    db.parse_tsv(&content);
                    db.loaded_files += 1;
                }
            }
        }

        // Fallback if sandbox/data_dir wasn't writable.
        if db.entries.is_empty() {
            for &(_, content) in BUILTIN_FILES {
                db.parse_tsv(content);
                db.loaded_files += 1;
            }
        }
        db
    }

    #[allow(dead_code)]
    pub fn from_builtin() -> Self {
        let mut db = Self::default();
        for &(_, content) in BUILTIN_FILES {
            db.parse_tsv(content);
            db.loaded_files += 1;
        }
        db
    }

    fn parse_tsv(&mut self, text: &str) {
        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() < 6 {
                continue;
            }
            let Ok(freq_hz) = cols[0].trim().parse::<u32>() else {
                continue;
            };
            let modulation = match cols[1].trim().to_ascii_uppercase().as_str() {
                "AM" => Modulation::Am,
                "NFM" | "FM" => Modulation::Nfm,
                "WFM" => Modulation::Wfm,
                _ => Modulation::Am,
            };
            self.entries.push(DbEntry {
                freq_hz,
                modulation,
                country: cols[2].trim().to_string(),
                site: cols[3].trim().to_string(),
                service: cols[4].trim().to_string(),
                label: cols[5].trim().to_string(),
            });
        }
    }

    /// Find best matching station within `±4.2 kHz` (handles both 25 kHz and 8.33 kHz grids).
    /// When multiple airports share a frequency (e.g. 121.800 GND), prefers a site
    /// already active in `site_weights`.
    pub fn lookup(
        &self,
        freq_hz: u32,
        modulation: Modulation,
        site_weights: &HashMap<String, u32>,
    ) -> Option<&DbEntry> {
        const TOLERANCE_HZ: u32 = 4_200;
        let mut best: Option<(&DbEntry, i64)> = None;

        for e in &self.entries {
            if e.modulation != modulation {
                continue;
            }
            let diff = e.freq_hz.abs_diff(freq_hz);
            if diff > TOLERANCE_HZ {
                continue;
            }
            let site_bonus = (*site_weights.get(&e.site).unwrap_or(&0) as i64) * 5_000;
            // Exact RF frequency gets higher score; dominant local site breaks ties cleanly.
            let score = site_bonus - (diff as i64);
            if best.is_none_or(|(_, bs)| score > bs) {
                best = Some((e, score));
            }
        }
        best.map(|(e, _)| e)
    }

    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_ebaw_and_ebbr() {
        let db = FreqDb::from_builtin();
        let weights = HashMap::new();
        let ebaw = db.lookup(135_200_000, Modulation::Am, &weights).unwrap();
        assert_eq!(ebaw.site, "EBAW");
        assert_eq!(ebaw.label, "EBAW TWR");

        let ebbr = db.lookup(118_600_000, Modulation::Am, &weights).unwrap();
        assert_eq!(ebbr.site, "EBBR");
        assert_eq!(ebbr.label, "EBBR TWR");

        let atis = db.lookup(132_475_000, Modulation::Am, &weights).unwrap();
        assert!(atis.is_continuous_broadcast());
    }
}
