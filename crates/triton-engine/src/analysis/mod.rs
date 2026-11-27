use crate::index::IndexStoreError;
use rusqlite::Connection;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use triton_core::{ContentFingerprint, DuplicateAnalysisReport, DuplicateGroup, DuplicateMember};

/// Analysis engine for building derived duplicate content groups and storage accounting reports.
pub struct DuplicateAnalyzer;

#[derive(Debug)]
struct IndexedFactRow {
    fs_object_id: i64,
    raw_path: String,
    blake3_bytes: [u8; 32],
    size: u64,
}

impl DuplicateAnalyzer {
    /// Executes duplicate analysis against an open SQLite database connection.
    pub fn analyze(conn: &Connection) -> Result<DuplicateAnalysisReport, IndexStoreError> {
        // Step 1: Query ALL current physical file objects and paths for overall totals
        let mut total_stmt = conn.prepare(
            "SELECT v.fs_object_id, p.raw_path, v.size
             FROM file_version_states v
             JOIN file_paths p ON v.fs_object_id = p.fs_object_id
             WHERE v.is_file = 1",
        )?;

        let mut total_paths = 0usize;
        let mut logical_path_bytes = 0u64;
        let mut all_physical_objects: HashMap<i64, u64> = HashMap::new();

        let total_rows = total_stmt.query_map([], |row| {
            let fs_obj_id: i64 = row.get(0)?;
            let raw_path: String = row.get(1)?;
            let size: i64 = row.get(2)?;
            Ok((fs_obj_id, raw_path, size as u64))
        })?;

        for row_res in total_rows {
            let (fs_obj_id, _raw_path, size) = row_res?;
            total_paths += 1;
            logical_path_bytes += size;
            all_physical_objects.entry(fs_obj_id).or_insert(size);
        }

        let total_physical_objects = all_physical_objects.len();
        let total_physical_bytes: u64 = all_physical_objects.values().sum();

        // Step 2: Query verified, non-stale fingerprints for candidate duplicate grouping
        let mut fp_stmt = conn.prepare(
            "SELECT f.fs_object_id, p.raw_path, f.blake3_hash, f.size
             FROM file_fingerprints f
             JOIN file_paths p ON f.fs_object_id = p.fs_object_id
             JOIN file_version_states v ON f.fs_object_id = v.fs_object_id
             WHERE f.size = v.size
               AND f.mtime_sec = v.mtime_sec
               AND f.mtime_nsec = v.mtime_nsec
               AND v.is_file = 1
               AND f.blake3_hash != zeroblob(32)",
        )?;

        let fact_rows = fp_stmt.query_map([], |row| {
            let fs_object_id: i64 = row.get(0)?;
            let raw_path: String = row.get(1)?;
            let blake3_blob: Vec<u8> = row.get(2)?;
            let size: i64 = row.get(3)?;

            let mut blake3_bytes = [0u8; 32];
            if blake3_blob.len() == 32 {
                blake3_bytes.copy_from_slice(&blake3_blob);
            }

            Ok(IndexedFactRow {
                fs_object_id,
                raw_path,
                blake3_bytes,
                size: size as u64,
            })
        })?;

        let mut facts_by_fingerprint: HashMap<[u8; 32], Vec<IndexedFactRow>> = HashMap::new();
        for fact_res in fact_rows {
            let fact = fact_res?;
            facts_by_fingerprint
                .entry(fact.blake3_bytes)
                .or_default()
                .push(fact);
        }

        let mut groups = Vec::new();
        let mut total_reclaimable_bytes = 0u64;
        let mut physical_objects_in_groups: HashSet<i64> = HashSet::new();

        for (blake3_bytes, facts) in facts_by_fingerprint {
            let content_size = facts.first().map(|f| f.size).unwrap_or(0);

            // Group facts by physical fs_object_id
            let mut paths_by_object: HashMap<i64, Vec<String>> = HashMap::new();
            for f in facts {
                paths_by_object
                    .entry(f.fs_object_id)
                    .or_default()
                    .push(f.raw_path);
            }

            let physical_object_count = paths_by_object.len();

            // N < 2 physical objects -> Not a duplicate group
            if physical_object_count < 2 {
                continue;
            }

            // Duplicate Group (N >= 2 physical objects)
            for &fs_obj_id in paths_by_object.keys() {
                physical_objects_in_groups.insert(fs_obj_id);
            }

            let path_count: usize = paths_by_object.values().map(|v| v.len()).sum();
            let physical_bytes = (physical_object_count as u64) * content_size;
            let reclaimable_bytes = ((physical_object_count - 1) as u64) * content_size;

            let mut members = Vec::new();
            for (fs_obj_id, path_list) in paths_by_object {
                let is_hardlink = path_list.len() > 1;
                for p in path_list {
                    members.push(DuplicateMember {
                        path: PathBuf::from(p),
                        fs_object_id: fs_obj_id as u64,
                        is_hardlink,
                    });
                }
            }

            // Sort members deterministically by normalized path string
            members.sort_by(|a, b| a.path.cmp(&b.path));

            total_reclaimable_bytes += reclaimable_bytes;

            groups.push(DuplicateGroup {
                content_fingerprint: ContentFingerprint::new(blake3_bytes),
                content_size,
                physical_object_count,
                path_count,
                physical_bytes,
                reclaimable_bytes,
                members,
            });
        }

        // Sort duplicate groups deterministically by reclaimable_bytes DESC, content_fingerprint ASC
        groups.sort_by(|a, b| {
            b.reclaimable_bytes.cmp(&a.reclaimable_bytes).then_with(|| {
                a.content_fingerprint
                    .to_hex()
                    .cmp(&b.content_fingerprint.to_hex())
            })
        });

        let duplicate_group_count = groups.len();

        // Unique content count = count of physical objects with non-duplicated content payload
        let unique_content_count = total_physical_objects - physical_objects_in_groups.len();

        Ok(DuplicateAnalysisReport {
            groups,
            unique_content_count,
            duplicate_group_count,
            total_physical_objects,
            total_paths,
            logical_path_bytes,
            total_physical_bytes,
            total_reclaimable_bytes,
        })
    }
}
