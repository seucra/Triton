use rusqlite::{params, Connection, OptionalExtension};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use triton_core::{
    FileCategory, ImagePerceptualFingerprint, SimilarityAlgorithm, SimilarityAnalysisReport,
    SimilarityDomain, SimilarityGroup, SimilarityMember, TextSimHashFingerprint,
};
use xxhash_rust::xxh3::xxh3_64;

use crate::index::IndexStoreError;
use crate::semantic::SemanticAnalyzer;

/// Engine for computing image difference hash (dHash64) perceptual fingerprints.
pub struct ImageSimilarityEngine;

impl ImageSimilarityEngine {
    /// Computes 64-bit difference hash (dHash) over an image file.
    pub fn compute_dhash64(path: &Path) -> Result<ImagePerceptualFingerprint, String> {
        let img = image::open(path).map_err(|e| format!("Failed to open/decode image: {e}"))?;
        let luma = img.to_luma8();
        let resized = image::imageops::resize(&luma, 9, 8, image::imageops::FilterType::Triangle);

        let mut hash: u64 = 0;
        let mut bit_idx = 0;

        for y in 0..8 {
            for x in 0..8 {
                let left = resized.get_pixel(x, y)[0];
                let right = resized.get_pixel(x + 1, y)[0];
                if left < right {
                    hash |= 1u64 << bit_idx;
                }
                bit_idx += 1;
            }
        }

        Ok(ImagePerceptualFingerprint(hash))
    }
}

/// Engine for computing 64-bit SimHash locality-sensitive text fingerprints.
pub struct TextSimilarityEngine;

impl TextSimilarityEngine {
    /// Computes 64-bit SimHash fingerprint from text content or file.
    pub fn compute_simhash64_from_str(content: &str) -> TextSimHashFingerprint {
        if content.trim().is_empty() {
            return TextSimHashFingerprint(0);
        }

        // 1. Normalization: lowercase + replace non-alphanumeric & underscores with space
        let mut normalized = String::with_capacity(content.len());
        for ch in content.chars() {
            if (ch.is_alphanumeric() && ch != '_') || ch.is_whitespace() {
                normalized.push(ch.to_ascii_lowercase());
            } else {
                normalized.push(' ');
            }
        }

        // Collapse whitespace
        let words: Vec<&str> = normalized.split_whitespace().collect();
        if words.is_empty() {
            return TextSimHashFingerprint(0);
        }

        let clean_text = words.join(" ");
        if clean_text.len() < 3 {
            return TextSimHashFingerprint(0);
        }

        let mut v = [0i64; 64];

        // 2. Feature 1: Word tokens (Weight = 2)
        for w in &words {
            if w.len() >= 2 {
                let h = xxh3_64(w.as_bytes());
                for (bit, item) in v.iter_mut().enumerate() {
                    if (h >> bit) & 1 == 1 {
                        *item += 2;
                    } else {
                        *item -= 2;
                    }
                }
            }
        }

        // 3. Feature 2: 3-character shingles (Weight = 1)
        let char_vec: Vec<char> = clean_text.chars().collect();
        if char_vec.len() >= 3 {
            for i in 0..=char_vec.len() - 3 {
                let shingle: String = char_vec[i..i + 3].iter().collect();
                let h = xxh3_64(shingle.as_bytes());
                for (bit, item) in v.iter_mut().enumerate() {
                    if (h >> bit) & 1 == 1 {
                        *item += 1;
                    } else {
                        *item -= 1;
                    }
                }
            }
        }

        // 4. Final bit-vector construction
        let mut fingerprint: u64 = 0;
        for (bit, &val) in v.iter().enumerate() {
            if val > 0 {
                fingerprint |= 1u64 << bit;
            }
        }

        TextSimHashFingerprint(fingerprint)
    }

    /// Reads text file and computes SimHash64 fingerprint.
    pub fn compute_simhash64(path: &Path) -> Result<TextSimHashFingerprint, String> {
        let mut f = File::open(path).map_err(|e| format!("Failed to open file: {e}"))?;
        let mut buffer = String::new();
        // Limit text reading to first 1 MB to keep processing fast and predictable
        let mut handle = (&mut f).take(1024 * 1024);
        handle
            .read_to_string(&mut buffer)
            .map_err(|e| format!("Failed to read text file: {e}"))?;

        Ok(Self::compute_simhash64_from_str(&buffer))
    }
}

/// Compute Hamming distance (count of differing bits) between two 64-bit fingerprints.
pub fn hamming_distance_u64(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Core similarity analyzer module.
pub struct SimilarityAnalyzer;

impl SimilarityAnalyzer {
    /// Computes and persists similarity fingerprints into SQLite index for all eligible physical objects.
    pub fn compute_and_persist_similarity_fingerprints(
        conn: &Connection,
    ) -> Result<usize, IndexStoreError> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);

        let mut stmt = conn.prepare(
            "SELECT p.fs_object_id, p.raw_path, p.extension, p.filename, v.size, v.mtime_sec, v.mtime_nsec
             FROM file_paths p
             JOIN file_version_states v ON p.fs_object_id = v.fs_object_id
             WHERE v.is_file = 1",
        )?;

        let rows = stmt.query_map([], |row| {
            let fs_object_id: i64 = row.get(0)?;
            let raw_path: String = row.get(1)?;
            let ext: Option<String> = row.get(2)?;
            let filename: String = row.get(3)?;
            let size: i64 = row.get(4)?;
            let mtime_sec: i64 = row.get(5)?;
            let mtime_nsec: u32 = row.get::<_, i64>(6)? as u32;
            Ok((
                fs_object_id as u64,
                PathBuf::from(raw_path),
                ext,
                filename,
                size as u64,
                mtime_sec,
                mtime_nsec,
            ))
        })?;

        let mut candidate_objects: HashMap<u64, (PathBuf, FileCategory, u64, i64, u32)> =
            HashMap::new();

        for r_res in rows {
            let (fs_id, path, ext, filename, size, msec, mnsec) = r_res?;
            let (cat, _, _) =
                SemanticAnalyzer::classify_file_category(&path, &filename, ext.as_deref());
            candidate_objects
                .entry(fs_id)
                .or_insert((path, cat, size, msec, mnsec));
        }
        drop(stmt);

        let mut computed_count = 0;

        for (fs_id, (path, cat, size, msec, mnsec)) in candidate_objects {
            let (domain, algo) = match cat {
                FileCategory::Image => ("image", "dhash64"),
                FileCategory::Code | FileCategory::Document if size >= 32 => ("text", "simhash64"),
                _ => continue,
            };

            let existing_meta: Option<(u64, i64, i64)> = conn
                .query_row(
                    "SELECT size, mtime_sec, mtime_nsec FROM file_similarity_fingerprints WHERE fs_object_id = ?1 AND domain = ?2 AND algorithm = ?3",
                    params![fs_id as i64, domain, algo],
                    |row| {
                        let s: i64 = row.get(0)?;
                        let sec: i64 = row.get(1)?;
                        let nsec: i64 = row.get(2)?;
                        Ok((s as u64, sec, nsec))
                    },
                )
                .optional()?;

            if let Some((old_size, old_msec, _old_mnsec)) = existing_meta {
                if old_size == size && old_msec == msec {
                    continue;
                }
            }

            let fp_res = match (domain, algo) {
                ("image", "dhash64") => {
                    ImageSimilarityEngine::compute_dhash64(&path).map(|fp| fp.0)
                }
                ("text", "simhash64") => {
                    TextSimilarityEngine::compute_simhash64(&path).map(|fp| fp.0)
                }
                _ => continue,
            };

            if let Ok(fp_val) = fp_res {
                conn.execute(
                    "INSERT INTO file_similarity_fingerprints (fs_object_id, domain, algorithm, fingerprint, size, mtime_sec, mtime_nsec, updated_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
                     ON CONFLICT(fs_object_id, domain, algorithm) DO UPDATE SET
                     fingerprint = excluded.fingerprint, size = excluded.size, mtime_sec = excluded.mtime_sec, mtime_nsec = excluded.mtime_nsec, updated_at = excluded.updated_at",
                    params![fs_id as i64, domain, algo, fp_val.to_be_bytes().as_slice(), size as i64, msec, mnsec as i64, now],
                )?;
                computed_count += 1;
            }
        }

        Ok(computed_count)
    }

    /// Analyzes stored similarity fingerprints and performs representative-based deterministic clustering.
    pub fn analyze_similarity(
        conn: &Connection,
        domain: SimilarityDomain,
        threshold: u32,
        limit: usize,
    ) -> Result<SimilarityAnalysisReport, IndexStoreError> {
        let (domain_str, algo_str, algo_enum) = match domain {
            SimilarityDomain::Image => ("image", "dhash64", SimilarityAlgorithm::DHash64),
            SimilarityDomain::Text => ("text", "simhash64", SimilarityAlgorithm::SimHash64),
        };

        // Query valid fingerprints matching current version state
        let mut stmt = conn.prepare(
            "SELECT f.fs_object_id, f.fingerprint, f.size
             FROM file_similarity_fingerprints f
             JOIN file_version_states v ON f.fs_object_id = v.fs_object_id
             WHERE f.domain = ?1 AND f.algorithm = ?2
               AND f.size = v.size AND f.mtime_sec = v.mtime_sec AND f.mtime_nsec = v.mtime_nsec
               AND v.is_file = 1",
        )?;

        let raw_rows = stmt.query_map(params![domain_str, algo_str], |row| {
            let fs_object_id: i64 = row.get(0)?;
            let fp_bytes: Vec<u8> = row.get(1)?;
            let size: i64 = row.get(2)?;

            let mut arr = [0u8; 8];
            if fp_bytes.len() == 8 {
                arr.copy_from_slice(&fp_bytes);
            }
            let fingerprint = u64::from_be_bytes(arr);

            Ok((fs_object_id as u64, fingerprint, size as u64))
        })?;

        let mut raw_objects = Vec::new();
        for r in raw_rows {
            raw_objects.push(r?);
        }
        drop(stmt);

        struct ObjectFp {
            fs_object_id: u64,
            fingerprint: u64,
            size: u64,
            min_path: PathBuf,
            all_paths: Vec<PathBuf>,
        }

        let mut objects: Vec<ObjectFp> = Vec::new();

        for (fs_obj_id, fp, size) in raw_objects {
            let mut path_stmt = conn.prepare(
                "SELECT raw_path FROM file_paths WHERE fs_object_id = ?1 ORDER BY raw_path ASC",
            )?;
            let path_rows = path_stmt.query_map(params![fs_obj_id as i64], |r| r.get(0))?;
            let mut paths = Vec::new();
            for pr in path_rows {
                let p: String = pr?;
                paths.push(PathBuf::from(p));
            }
            drop(path_stmt);

            if let Some(min_p) = paths.first().cloned() {
                objects.push(ObjectFp {
                    fs_object_id: fs_obj_id,
                    fingerprint: fp,
                    size,
                    min_path: min_p,
                    all_paths: paths,
                });
            }
        }

        let total_eligible = objects.len();

        // Sort candidates deterministically by size DESC, min_path ASC, fs_object_id ASC
        objects.sort_by(|a, b| {
            b.size
                .cmp(&a.size)
                .then_with(|| a.min_path.cmp(&b.min_path))
                .then_with(|| a.fs_object_id.cmp(&b.fs_object_id))
        });

        // Representative-Based Deterministic Clustering
        let mut assigned: HashSet<u64> = HashSet::new();
        let mut groups: Vec<SimilarityGroup> = Vec::new();

        for i in 0..objects.len() {
            let rep = &objects[i];
            if assigned.contains(&rep.fs_object_id) {
                continue;
            }

            let mut cluster_members: Vec<&ObjectFp> = vec![rep];

            for candidate in objects.iter().skip(i + 1) {
                if assigned.contains(&candidate.fs_object_id) {
                    continue;
                }

                // Candidate Reduction Size-Proximity Window (Text Domain only)
                if domain == SimilarityDomain::Text {
                    let size_ratio = if rep.size > 0 {
                        candidate.size as f64 / rep.size as f64
                    } else {
                        1.0
                    };

                    if !(0.5..=2.0).contains(&size_ratio) {
                        continue;
                    }
                }

                let dist = hamming_distance_u64(rep.fingerprint, candidate.fingerprint);
                if dist <= threshold {
                    cluster_members.push(candidate);
                }
            }

            // Only form group if there are at least 2 physical objects
            if cluster_members.len() >= 2 {
                for m in &cluster_members {
                    assigned.insert(m.fs_object_id);
                }

                let group_id = format!("sim_grp_{:016x}", rep.fingerprint);
                let mut members = Vec::new();
                let mut max_dist = 0u32;
                let mut path_count = 0usize;

                for m in &cluster_members {
                    let dist = hamming_distance_u64(rep.fingerprint, m.fingerprint);
                    if dist > max_dist {
                        max_dist = dist;
                    }
                    path_count += m.all_paths.len();

                    for p in &m.all_paths {
                        members.push(SimilarityMember {
                            path: p.clone(),
                            fs_object_id: m.fs_object_id,
                            fingerprint: m.fingerprint,
                            hamming_distance: dist,
                        });
                    }
                }

                // Sort group members deterministically by distance ASC, path ASC
                members.sort_by(|a, b| {
                    a.hamming_distance
                        .cmp(&b.hamming_distance)
                        .then_with(|| a.path.cmp(&b.path))
                });

                groups.push(SimilarityGroup {
                    group_id,
                    domain,
                    algorithm: algo_enum,
                    representative_fingerprint: rep.fingerprint,
                    physical_object_count: cluster_members.len(),
                    path_count,
                    max_hamming_distance: max_dist,
                    threshold,
                    members,
                });
            }
        }

        let similarity_group_count = groups.len();

        // Sort groups deterministically by physical_object_count DESC, representative_fingerprint ASC
        groups.sort_by(|a, b| {
            b.physical_object_count
                .cmp(&a.physical_object_count)
                .then_with(|| {
                    a.representative_fingerprint
                        .cmp(&b.representative_fingerprint)
                })
        });

        groups.truncate(limit);

        Ok(SimilarityAnalysisReport {
            domain,
            algorithm: algo_enum,
            threshold,
            total_eligible_objects: total_eligible,
            fingerprints_computed: total_eligible,
            similarity_group_count,
            groups,
        })
    }
}
