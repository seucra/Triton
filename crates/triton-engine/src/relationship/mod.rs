use crate::index::IndexStoreError;
use rusqlite::{params, Connection};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use triton_core::{normalize_path, FileRelationship, RelationshipKind, RelationshipQueryReport};

/// Deterministic, read-only Relationship Query Subsystem.
pub struct RelationshipEngine;

impl RelationshipEngine {
    fn kind_rank(kind: RelationshipKind) -> usize {
        match kind {
            RelationshipKind::ParentDirectory => 1,
            RelationshipKind::SameDirectory => 2,
            RelationshipKind::SameExtension => 3,
            RelationshipKind::SameCategory => 4,
            RelationshipKind::ExactDuplicate => 5,
            RelationshipKind::NearDuplicate => 6,
            RelationshipKind::GeneratedArtifact => 7,
            RelationshipKind::Hardlink => 8,
        }
    }

    /// Queries all derived relationships for a target path without mutating the database.
    pub fn query_relationships(
        conn: &Connection,
        target_path: &Path,
    ) -> Result<RelationshipQueryReport, IndexStoreError> {
        Self::query_relationships_filtered(conn, target_path, None)
    }

    /// Queries relationships for a target physical object ID without mutating the database.
    pub fn query_relationships_for_object(
        conn: &Connection,
        fs_object_id: u64,
    ) -> Result<RelationshipQueryReport, IndexStoreError> {
        let sample_path_res: Result<String, rusqlite::Error> = conn.query_row(
            "SELECT MIN(raw_path) FROM file_paths WHERE fs_object_id = ?",
            params![fs_object_id as i64],
            |row| row.get(0),
        );

        match sample_path_res {
            Ok(raw_path) => Self::query_relationships(conn, Path::new(&raw_path)),
            Err(_) => Ok(RelationshipQueryReport {
                target_path: PathBuf::new(),
                fs_object_id,
                relationships: Vec::new(),
            }),
        }
    }

    /// Queries derived relationships filtered optionally by a set of `RelationshipKind`s.
    pub fn query_relationships_filtered(
        conn: &Connection,
        target_path: &Path,
        filter_kinds: Option<&[RelationshipKind]>,
    ) -> Result<RelationshipQueryReport, IndexStoreError> {
        let norm_target = normalize_path(target_path);
        let target_str = norm_target.to_string_lossy().to_string();

        // 1. Resolve source entity from database
        let mut source_stmt = conn.prepare(
            "SELECT p.fs_object_id, p.raw_path, p.parent_dir, p.extension
             FROM file_paths p
             WHERE p.raw_path = ? OR p.normalized_path = ?
             LIMIT 1",
        )?;

        let source_row = source_stmt.query_row(params![target_str, target_str], |row| {
            let fs_object_id: i64 = row.get(0)?;
            let raw_path: String = row.get(1)?;
            let parent_dir: String = row.get(2)?;
            let extension: Option<String> = row.get(3)?;

            Ok((
                fs_object_id as u64,
                PathBuf::from(raw_path),
                PathBuf::from(parent_dir),
                extension,
            ))
        });

        let (source_fs_object_id, source_path, parent_dir, extension) = match source_row {
            Ok(tuple) => tuple,
            Err(rusqlite::Error::QueryReturnedNoRows) => {
                return Ok(RelationshipQueryReport {
                    target_path: norm_target,
                    fs_object_id: 0,
                    relationships: Vec::new(),
                });
            }
            Err(e) => return Err(IndexStoreError::SqlError(e)),
        };

        let mut relationships: Vec<FileRelationship> = Vec::new();
        let allowed_kinds: Option<HashSet<RelationshipKind>> =
            filter_kinds.map(|kinds| kinds.iter().copied().collect());

        let wants_kind = |kind: RelationshipKind| -> bool {
            match &allowed_kinds {
                Some(set) => set.contains(&kind),
                None => true,
            }
        };

        // 2. ParentDirectory relationship
        if wants_kind(RelationshipKind::ParentDirectory) {
            if let Some(parent_path) = source_path.parent() {
                if !parent_path.as_os_str().is_empty() {
                    let parent_str = parent_path.to_string_lossy().to_string();
                    let parent_obj_id: Option<u64> = conn
                        .query_row(
                            "SELECT fs_object_id FROM file_paths WHERE raw_path = ? OR normalized_path = ? LIMIT 1",
                            params![parent_str, parent_str],
                            |r| r.get::<_, i64>(0).map(|id| id as u64),
                        )
                        .ok();

                    relationships.push(FileRelationship {
                        source_fs_object_id,
                        source_path: source_path.clone(),
                        target_fs_object_id: parent_obj_id,
                        target_path: Some(parent_path.to_path_buf()),
                        kind: RelationshipKind::ParentDirectory,
                        evidence_rule: "path_hierarchy_parent".to_string(),
                    });
                }
            }
        }

        // 3. SameDirectory relationships
        if wants_kind(RelationshipKind::SameDirectory) {
            let parent_str = parent_dir.to_string_lossy().to_string();
            let mut stmt = conn.prepare(
                "SELECT p.fs_object_id, p.raw_path
                 FROM file_paths p
                 WHERE p.parent_dir = ? AND p.raw_path != ?
                 ORDER BY p.raw_path ASC, p.fs_object_id ASC",
            )?;

            let rows = stmt.query_map(params![parent_str, target_str], |row| {
                let fs_obj_id: i64 = row.get(0)?;
                let raw_p: String = row.get(1)?;
                Ok((fs_obj_id as u64, PathBuf::from(raw_p)))
            })?;

            for r in rows {
                let (target_id, target_p) = r?;
                relationships.push(FileRelationship {
                    source_fs_object_id,
                    source_path: source_path.clone(),
                    target_fs_object_id: Some(target_id),
                    target_path: Some(target_p),
                    kind: RelationshipKind::SameDirectory,
                    evidence_rule: "same_parent_directory".to_string(),
                });
            }
        }

        // 4. SameExtension relationships
        if wants_kind(RelationshipKind::SameExtension) {
            if let Some(ref ext) = extension {
                if !ext.is_empty() {
                    let mut stmt = conn.prepare(
                        "SELECT p.fs_object_id, p.raw_path
                         FROM file_paths p
                         WHERE LOWER(p.extension) = LOWER(?) AND p.raw_path != ? AND p.fs_object_id != ?
                         ORDER BY p.raw_path ASC, p.fs_object_id ASC",
                    )?;

                    let rows = stmt.query_map(
                        params![ext, target_str, source_fs_object_id as i64],
                        |row| {
                            let fs_obj_id: i64 = row.get(0)?;
                            let raw_p: String = row.get(1)?;
                            Ok((fs_obj_id as u64, PathBuf::from(raw_p)))
                        },
                    )?;

                    for r in rows {
                        let (target_id, target_p) = r?;
                        relationships.push(FileRelationship {
                            source_fs_object_id,
                            source_path: source_path.clone(),
                            target_fs_object_id: Some(target_id),
                            target_path: Some(target_p),
                            kind: RelationshipKind::SameExtension,
                            evidence_rule: "same_normalized_extension".to_string(),
                        });
                    }
                }
            }
        }

        // 5. SameCategory relationships
        if wants_kind(RelationshipKind::SameCategory) {
            // Check if source has artifact classification
            let artifact_cat: Option<String> = conn
                .query_row(
                    "SELECT category FROM file_artifact_classifications WHERE fs_object_id = ?",
                    params![source_fs_object_id as i64],
                    |r| r.get(0),
                )
                .ok();

            if let Some(ref cat) = artifact_cat {
                let mut stmt = conn.prepare(
                    "SELECT c.fs_object_id, p.raw_path
                     FROM file_artifact_classifications c
                     JOIN (
                         SELECT fs_object_id, MIN(raw_path) as raw_path
                         FROM file_paths
                         GROUP BY fs_object_id
                     ) p ON c.fs_object_id = p.fs_object_id
                     WHERE c.category = ? AND c.fs_object_id != ?
                     ORDER BY p.raw_path ASC, c.fs_object_id ASC",
                )?;

                let rows = stmt.query_map(params![cat, source_fs_object_id as i64], |row| {
                    let fs_obj_id: i64 = row.get(0)?;
                    let raw_p: String = row.get(1)?;
                    Ok((fs_obj_id as u64, PathBuf::from(raw_p)))
                })?;

                for r in rows {
                    let (target_id, target_p) = r?;
                    relationships.push(FileRelationship {
                        source_fs_object_id,
                        source_path: source_path.clone(),
                        target_fs_object_id: Some(target_id),
                        target_path: Some(target_p),
                        kind: RelationshipKind::SameCategory,
                        evidence_rule: "same_artifact_category".to_string(),
                    });
                }
            }
        }

        // 6. ExactDuplicate relationships (reuse existing BLAKE3 fingerprints; no rehashing)
        if wants_kind(RelationshipKind::ExactDuplicate) {
            let blake3_res: Result<Vec<u8>, rusqlite::Error> = conn.query_row(
                "SELECT blake3_hash FROM file_fingerprints WHERE fs_object_id = ? AND blake3_hash != zeroblob(32)",
                params![source_fs_object_id as i64],
                |r| r.get(0),
            );

            if let Ok(blake3_blob) = blake3_res {
                let mut stmt = conn.prepare(
                    "SELECT f.fs_object_id, p.raw_path
                     FROM file_fingerprints f
                     JOIN (
                         SELECT fs_object_id, MIN(raw_path) as raw_path
                         FROM file_paths
                         GROUP BY fs_object_id
                     ) p ON f.fs_object_id = p.fs_object_id
                     JOIN file_version_states v ON f.fs_object_id = v.fs_object_id
                     WHERE f.blake3_hash = ?
                       AND f.fs_object_id != ?
                       AND f.size = v.size
                       AND f.mtime_sec = v.mtime_sec
                       AND f.mtime_nsec = v.mtime_nsec
                     ORDER BY p.raw_path ASC, f.fs_object_id ASC",
                )?;

                let rows =
                    stmt.query_map(params![blake3_blob, source_fs_object_id as i64], |row| {
                        let fs_obj_id: i64 = row.get(0)?;
                        let raw_p: String = row.get(1)?;
                        Ok((fs_obj_id as u64, PathBuf::from(raw_p)))
                    })?;

                for r in rows {
                    let (target_id, target_p) = r?;
                    relationships.push(FileRelationship {
                        source_fs_object_id,
                        source_path: source_path.clone(),
                        target_fs_object_id: Some(target_id),
                        target_path: Some(target_p),
                        kind: RelationshipKind::ExactDuplicate,
                        evidence_rule: "identical_blake3_content".to_string(),
                    });
                }
            }
        }

        // 7. NearDuplicate relationships (reuse existing Phase 2G fingerprints; no recomputing)
        if wants_kind(RelationshipKind::NearDuplicate) {
            let mut fp_stmt = conn.prepare(
                "SELECT domain, algorithm, fingerprint
                 FROM file_similarity_fingerprints
                 WHERE fs_object_id = ?",
            )?;

            let fp_rows = fp_stmt.query_map(params![source_fs_object_id as i64], |row| {
                let domain_str: String = row.get(0)?;
                let algo_str: String = row.get(1)?;
                let fp_blob: Vec<u8> = row.get(2)?;

                let mut fp_val = 0u64;
                if fp_blob.len() == 8 {
                    let mut b = [0u8; 8];
                    b.copy_from_slice(&fp_blob);
                    fp_val = u64::from_be_bytes(b);
                }

                Ok((domain_str, algo_str, fp_val))
            })?;

            for fp_res in fp_rows {
                let (domain_str, algo_str, source_fp) = fp_res?;
                let threshold: u32 = if domain_str == "image" { 10 } else { 3 };

                let mut sim_stmt = conn.prepare(
                    "SELECT s.fs_object_id, p.raw_path, s.fingerprint
                     FROM file_similarity_fingerprints s
                     JOIN (
                         SELECT fs_object_id, MIN(raw_path) as raw_path
                         FROM file_paths
                         GROUP BY fs_object_id
                     ) p ON s.fs_object_id = p.fs_object_id
                     JOIN file_version_states v ON s.fs_object_id = v.fs_object_id
                     WHERE s.domain = ?
                       AND s.algorithm = ?
                       AND s.fs_object_id != ?
                       AND s.size = v.size
                       AND s.mtime_sec = v.mtime_sec
                       AND s.mtime_nsec = v.mtime_nsec
                     ORDER BY p.raw_path ASC, s.fs_object_id ASC",
                )?;

                let sim_rows = sim_stmt.query_map(
                    params![domain_str, algo_str, source_fs_object_id as i64],
                    |row| {
                        let fs_obj_id: i64 = row.get(0)?;
                        let raw_p: String = row.get(1)?;
                        let fp_blob: Vec<u8> = row.get(2)?;

                        let mut target_fp = 0u64;
                        if fp_blob.len() == 8 {
                            let mut b = [0u8; 8];
                            b.copy_from_slice(&fp_blob);
                            target_fp = u64::from_be_bytes(b);
                        }

                        Ok((fs_obj_id as u64, PathBuf::from(raw_p), target_fp))
                    },
                )?;

                for s_row in sim_rows {
                    let (target_id, target_p, target_fp) = s_row?;
                    let dist = (source_fp ^ target_fp).count_ones();
                    if dist <= threshold {
                        relationships.push(FileRelationship {
                            source_fs_object_id,
                            source_path: source_path.clone(),
                            target_fs_object_id: Some(target_id),
                            target_path: Some(target_p),
                            kind: RelationshipKind::NearDuplicate,
                            evidence_rule: format!("{}_similarity_dist_{}", domain_str, dist),
                        });
                    }
                }
            }
        }

        // 8. GeneratedArtifact relationships (derived from project context and artifact classifications)
        if wants_kind(RelationshipKind::GeneratedArtifact) {
            // Case A: Source is a source/member file in a project -> find project's generated artifacts
            let project_ids: Vec<i64> = {
                let mut p_stmt =
                    conn.prepare("SELECT project_id FROM project_members WHERE fs_object_id = ?")?;
                let p_rows = p_stmt.query_map(params![source_fs_object_id as i64], |r| r.get(0))?;
                let mut ids = Vec::new();
                for pid in p_rows {
                    ids.push(pid?);
                }
                ids
            };

            for proj_id in project_ids {
                let mut art_stmt = conn.prepare(
                    "SELECT c.fs_object_id, p.raw_path, c.evidence_rule
                     FROM file_artifact_classifications c
                     JOIN project_members pm ON c.fs_object_id = pm.fs_object_id
                     JOIN (
                         SELECT fs_object_id, MIN(raw_path) as raw_path
                         FROM file_paths
                         GROUP BY fs_object_id
                     ) p ON c.fs_object_id = p.fs_object_id
                     WHERE pm.project_id = ? AND c.fs_object_id != ?
                     ORDER BY p.raw_path ASC, c.fs_object_id ASC",
                )?;

                let art_rows =
                    art_stmt.query_map(params![proj_id, source_fs_object_id as i64], |row| {
                        let fs_obj_id: i64 = row.get(0)?;
                        let raw_p: String = row.get(1)?;
                        let rule: String = row.get(2)?;
                        Ok((fs_obj_id as u64, PathBuf::from(raw_p), rule))
                    })?;

                for a_res in art_rows {
                    let (target_id, target_p, rule) = a_res?;
                    relationships.push(FileRelationship {
                        source_fs_object_id,
                        source_path: source_path.clone(),
                        target_fs_object_id: Some(target_id),
                        target_path: Some(target_p),
                        kind: RelationshipKind::GeneratedArtifact,
                        evidence_rule: format!("project_artifact_{}", rule),
                    });
                }
            }

            // Case B: Source itself is a generated artifact -> link to project source context
            let is_source_artifact: bool = conn
                .query_row(
                    "SELECT 1 FROM file_artifact_classifications WHERE fs_object_id = ?",
                    params![source_fs_object_id as i64],
                    |_| Ok(true),
                )
                .unwrap_or(false);

            if is_source_artifact {
                let mut src_stmt = conn.prepare(
                    "SELECT pm.fs_object_id, p.raw_path
                     FROM project_members pm
                     JOIN (
                         SELECT fs_object_id, MIN(raw_path) as raw_path
                         FROM file_paths
                         GROUP BY fs_object_id
                     ) p ON pm.fs_object_id = p.fs_object_id
                     WHERE pm.project_id IN (
                         SELECT project_id FROM project_members WHERE fs_object_id = ?
                     )
                     AND pm.role = 'source'
                     AND pm.fs_object_id != ?
                     ORDER BY p.raw_path ASC, pm.fs_object_id ASC",
                )?;

                let src_rows = src_stmt.query_map(
                    params![source_fs_object_id as i64, source_fs_object_id as i64],
                    |row| {
                        let fs_obj_id: i64 = row.get(0)?;
                        let raw_p: String = row.get(1)?;
                        Ok((fs_obj_id as u64, PathBuf::from(raw_p)))
                    },
                )?;

                for s_res in src_rows {
                    let (target_id, target_p) = s_res?;
                    relationships.push(FileRelationship {
                        source_fs_object_id,
                        source_path: source_path.clone(),
                        target_fs_object_id: Some(target_id),
                        target_path: Some(target_p),
                        kind: RelationshipKind::GeneratedArtifact,
                        evidence_rule: "artifact_source_context".to_string(),
                    });
                }
            }
        }

        // 9. Deterministic Ordering:
        // Rank by (kind_rank, target_path ASC, target_fs_object_id ASC, evidence_rule ASC)
        relationships.sort_by(|a, b| {
            let rank_a = Self::kind_rank(a.kind);
            let rank_b = Self::kind_rank(b.kind);

            rank_a
                .cmp(&rank_b)
                .then_with(|| a.target_path.cmp(&b.target_path))
                .then_with(|| a.target_fs_object_id.cmp(&b.target_fs_object_id))
                .then_with(|| a.evidence_rule.cmp(&b.evidence_rule))
        });

        // Deduplicate any exact identical duplicate relationship tuples
        relationships.dedup();

        Ok(RelationshipQueryReport {
            target_path: source_path,
            fs_object_id: source_fs_object_id,
            relationships,
        })
    }
}
