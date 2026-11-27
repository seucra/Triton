use blake3::Hasher as Blake3Hasher;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use triton_core::{
    ContentFingerprint, FileFingerprintBundle, FileMetadataExt, PlatformFileIdentity,
    QuickFingerprint, SampledFingerprint, TritonCoreError,
};
use xxhash_rust::xxh3::xxh3_64;

/// Pipeline diagnostic and analysis metrics for progressive candidate reduction.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PipelineStats {
    pub total_objects_evaluated: usize,
    pub eligible_candidates: usize,
    pub size_filtered_singletons: usize,
    pub quick_hashes_computed: usize,
    pub quick_filtered_singletons: usize,
    pub sampled_hashes_computed: usize,
    pub sampled_filtered_singletons: usize,
    pub full_blake3_computed: usize,
    pub final_duplicate_groups: usize,
    pub hash_failures: usize,
}

/// Domain record representing a candidate physical object for identity evaluation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateFsObject {
    pub fs_object_id: i64,
    pub path: PathBuf,
    pub size: u64,
    pub identity: PlatformFileIdentity,
    pub is_file: bool,
}

/// Progressive Content Identity Engine responsible for candidate-reduction fingerprinting.
pub struct ContentIdentityEngine;

type QuickGroupKey = (u64, QuickFingerprint);
type QuickGroupItem = (CandidateFsObject, QuickFingerprint);
type SampledGroupKey = (u64, QuickFingerprint, SampledFingerprint);
type SampledGroupItem = (CandidateFsObject, QuickFingerprint, SampledFingerprint);

impl ContentIdentityEngine {
    /// Computes deterministic Quick Fingerprint (8 KiB head + 8 KiB tail xxHash3).
    pub fn compute_quick_fingerprint(
        path: &Path,
        size: u64,
    ) -> Result<QuickFingerprint, TritonCoreError> {
        let meta_before = fs::metadata(path).map_err(|e| TritonCoreError::IoError {
            path: path.to_path_buf(),
            source: e,
        })?;
        let id_before = meta_before.extract_identity();
        if meta_before.len() != size {
            return Err(TritonCoreError::FileModifiedDuringHash(path.to_path_buf()));
        }

        let mut file = File::open(path).map_err(|e| TritonCoreError::IoError {
            path: path.to_path_buf(),
            source: e,
        })?;

        let hash_val = if size == 0 {
            xxh3_64(b"")
        } else if size < 16384 {
            let mut buf = Vec::with_capacity(size as usize);
            file.read_to_end(&mut buf)
                .map_err(|e| TritonCoreError::IoError {
                    path: path.to_path_buf(),
                    source: e,
                })?;
            xxh3_64(&buf)
        } else {
            let mut head_buf = [0u8; 8192];
            file.read_exact(&mut head_buf)
                .map_err(|e| TritonCoreError::IoError {
                    path: path.to_path_buf(),
                    source: e,
                })?;

            file.seek(SeekFrom::Start(size - 8192))
                .map_err(|e| TritonCoreError::IoError {
                    path: path.to_path_buf(),
                    source: e,
                })?;

            let mut tail_buf = [0u8; 8192];
            file.read_exact(&mut tail_buf)
                .map_err(|e| TritonCoreError::IoError {
                    path: path.to_path_buf(),
                    source: e,
                })?;

            let mut combined = Vec::with_capacity(16384);
            combined.extend_from_slice(&head_buf);
            combined.extend_from_slice(&tail_buf);
            xxh3_64(&combined)
        };

        // TOCTOU Metadata Consistency Check
        Self::verify_consistency(path, &id_before, meta_before.len())?;
        Ok(QuickFingerprint(hash_val))
    }

    /// Computes deterministic Sampled Fingerprint (64 KiB bounded middle region xxHash3).
    pub fn compute_sampled_fingerprint(
        path: &Path,
        size: u64,
    ) -> Result<SampledFingerprint, TritonCoreError> {
        let meta_before = fs::metadata(path).map_err(|e| TritonCoreError::IoError {
            path: path.to_path_buf(),
            source: e,
        })?;
        let id_before = meta_before.extract_identity();
        if meta_before.len() != size {
            return Err(TritonCoreError::FileModifiedDuringHash(path.to_path_buf()));
        }

        let mut file = File::open(path).map_err(|e| TritonCoreError::IoError {
            path: path.to_path_buf(),
            source: e,
        })?;

        let hash_val = if size < 65536 {
            let mut buf = Vec::with_capacity(size as usize);
            file.read_to_end(&mut buf)
                .map_err(|e| TritonCoreError::IoError {
                    path: path.to_path_buf(),
                    source: e,
                })?;
            xxh3_64(&buf)
        } else {
            let offset = (size - 65536) / 2;
            file.seek(SeekFrom::Start(offset))
                .map_err(|e| TritonCoreError::IoError {
                    path: path.to_path_buf(),
                    source: e,
                })?;

            let mut sample_buf = vec![0u8; 65536];
            file.read_exact(&mut sample_buf)
                .map_err(|e| TritonCoreError::IoError {
                    path: path.to_path_buf(),
                    source: e,
                })?;
            xxh3_64(&sample_buf)
        };

        Self::verify_consistency(path, &id_before, meta_before.len())?;
        Ok(SampledFingerprint(hash_val))
    }

    /// Computes complete BLAKE3 256-bit cryptographic content digest.
    pub fn compute_full_fingerprint(path: &Path) -> Result<ContentFingerprint, TritonCoreError> {
        let meta_before = fs::metadata(path).map_err(|e| TritonCoreError::IoError {
            path: path.to_path_buf(),
            source: e,
        })?;
        let id_before = meta_before.extract_identity();

        let mut file = File::open(path).map_err(|e| TritonCoreError::IoError {
            path: path.to_path_buf(),
            source: e,
        })?;

        let mut hasher = Blake3Hasher::new();
        let mut buf = [0u8; 65536]; // 64 KiB read buffer

        loop {
            let n = file.read(&mut buf).map_err(|e| TritonCoreError::IoError {
                path: path.to_path_buf(),
                source: e,
            })?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }

        let hash_bytes: [u8; 32] = hasher.finalize().into();
        Self::verify_consistency(path, &id_before, meta_before.len())?;
        Ok(ContentFingerprint::new(hash_bytes))
    }

    /// Computes the complete progressive fingerprint bundle for a file.
    pub fn compute_bundle(
        path: &Path,
        size: u64,
    ) -> Result<FileFingerprintBundle, TritonCoreError> {
        let quick = Self::compute_quick_fingerprint(path, size)?;
        let sampled = Self::compute_sampled_fingerprint(path, size)?;
        let full = Self::compute_full_fingerprint(path)?;
        Ok(FileFingerprintBundle {
            quick,
            sampled,
            full,
        })
    }

    /// Verifies TOCTOU metadata consistency before and after hashing.
    fn verify_consistency(
        path: &Path,
        id_before: &PlatformFileIdentity,
        len_before: u64,
    ) -> Result<(), TritonCoreError> {
        let meta_after = fs::metadata(path).map_err(|e| TritonCoreError::IoError {
            path: path.to_path_buf(),
            source: e,
        })?;
        let id_after = meta_after.extract_identity();

        if id_before.device_id != id_after.device_id
            || id_before.inode_id != id_after.inode_id
            || id_before.mtime_sec != id_after.mtime_sec
            || id_before.mtime_nsec != id_after.mtime_nsec
            || len_before != meta_after.len()
        {
            return Err(TritonCoreError::FileModifiedDuringHash(path.to_path_buf()));
        }
        Ok(())
    }

    /// Executes progressive candidate reduction across a set of physical filesystem objects.
    pub fn evaluate_candidates(
        candidates: Vec<CandidateFsObject>,
    ) -> (HashMap<i64, FileFingerprintBundle>, PipelineStats) {
        let mut stats = PipelineStats {
            total_objects_evaluated: candidates.len(),
            ..Default::default()
        };

        let eligible: Vec<CandidateFsObject> =
            candidates.into_iter().filter(|c| c.is_file).collect();
        stats.eligible_candidates = eligible.len();

        // Stage 1: Candidate Grouping by Exact File Size
        let mut size_groups: HashMap<u64, Vec<CandidateFsObject>> = HashMap::new();
        for candidate in eligible {
            size_groups
                .entry(candidate.size)
                .or_default()
                .push(candidate);
        }

        let mut quick_candidates: Vec<CandidateFsObject> = Vec::new();
        for (_size, group) in size_groups {
            if group.len() == 1 {
                stats.size_filtered_singletons += 1;
            } else {
                quick_candidates.extend(group);
            }
        }

        // Stage 2: Quick xxHash3 Fingerprint
        let mut quick_groups: HashMap<QuickGroupKey, Vec<QuickGroupItem>> = HashMap::new();

        for cand in quick_candidates {
            match Self::compute_quick_fingerprint(&cand.path, cand.size) {
                Ok(q_hash) => {
                    stats.quick_hashes_computed += 1;
                    quick_groups
                        .entry((cand.size, q_hash))
                        .or_default()
                        .push((cand, q_hash));
                }
                Err(_) => {
                    stats.hash_failures += 1;
                }
            }
        }

        let mut results: HashMap<i64, FileFingerprintBundle> = HashMap::new();

        let mut sampled_candidates: Vec<QuickGroupItem> = Vec::new();
        for (_key, group) in quick_groups {
            if group.len() == 1 {
                stats.quick_filtered_singletons += 1;
                let (cand, q_hash) = &group[0];
                results.insert(
                    cand.fs_object_id,
                    FileFingerprintBundle {
                        quick: *q_hash,
                        sampled: SampledFingerprint(0),
                        full: ContentFingerprint([0u8; 32]),
                    },
                );
            } else {
                sampled_candidates.extend(group);
            }
        }

        // Stage 3: Sampled xxHash3 Fingerprint
        let mut sampled_groups: HashMap<SampledGroupKey, Vec<SampledGroupItem>> = HashMap::new();

        for (cand, q_hash) in sampled_candidates {
            match Self::compute_sampled_fingerprint(&cand.path, cand.size) {
                Ok(s_hash) => {
                    stats.sampled_hashes_computed += 1;
                    sampled_groups
                        .entry((cand.size, q_hash, s_hash))
                        .or_default()
                        .push((cand, q_hash, s_hash));
                }
                Err(_) => {
                    stats.hash_failures += 1;
                }
            }
        }

        let mut full_candidates: Vec<SampledGroupItem> = Vec::new();
        for (_key, group) in sampled_groups {
            if group.len() == 1 {
                stats.sampled_filtered_singletons += 1;
                let (cand, q_hash, s_hash) = &group[0];
                results.insert(
                    cand.fs_object_id,
                    FileFingerprintBundle {
                        quick: *q_hash,
                        sampled: *s_hash,
                        full: ContentFingerprint([0u8; 32]),
                    },
                );
            } else {
                full_candidates.extend(group);
            }
        }

        // Stage 4: Full BLAKE3 Fingerprint
        let mut blake3_groups: HashMap<ContentFingerprint, usize> = HashMap::new();

        for (cand, q_hash, s_hash) in full_candidates {
            match Self::compute_full_fingerprint(&cand.path) {
                Ok(full_hash) => {
                    stats.full_blake3_computed += 1;
                    *blake3_groups.entry(full_hash).or_default() += 1;
                    results.insert(
                        cand.fs_object_id,
                        FileFingerprintBundle {
                            quick: q_hash,
                            sampled: s_hash,
                            full: full_hash,
                        },
                    );
                }
                Err(_) => {
                    stats.hash_failures += 1;
                }
            }
        }

        stats.final_duplicate_groups = blake3_groups.values().filter(|&&count| count > 1).count();
        (results, stats)
    }
}
