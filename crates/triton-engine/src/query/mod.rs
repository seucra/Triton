use crate::analysis::DuplicateAnalyzer;
use crate::index::IndexStoreError;
use rusqlite::Connection;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use triton_core::{
    ArtifactClassificationReport, DirectoryStatisticsReport, DirectorySubtreeStat,
    DuplicateAnalysisReport, ExtensionStat, ExtensionStatisticsReport, FileRelationship,
    HardlinkAnalysisReport, HardlinkObject, LargestFileEntry, LargestFilesReport,
    ProjectDetectionReport, ProjectMember, RelationshipKind, RelationshipQueryReport,
    ScanChangeSummaryReport, SimilarityAnalysisReport, SimilarityDomain, StorageSummary,
};

/// Storage Intelligence & Query Engine for executing read-only analytical queries.
pub struct QueryEngine;

impl QueryEngine {
    /// Computes high-level storage summary metrics across the indexed database.
    pub fn storage_summary(conn: &Connection) -> Result<StorageSummary, IndexStoreError> {
        let total_files: usize = conn.query_row(
            "SELECT COUNT(*) FROM file_version_states WHERE is_file = 1",
            [],
            |r| r.get(0),
        )?;

        let total_directories: usize = conn.query_row(
            "SELECT COUNT(*) FROM file_version_states WHERE is_dir = 1",
            [],
            |r| r.get(0),
        )?;

        let total_paths: usize = conn.query_row(
            "SELECT COUNT(*) FROM file_paths p JOIN file_version_states v ON p.fs_object_id = v.fs_object_id WHERE v.is_file = 1",
            [],
            |r| r.get(0),
        )?;

        let logical_path_bytes: i64 = conn.query_row(
            "SELECT COALESCE(SUM(v.size), 0) FROM file_paths p JOIN file_version_states v ON p.fs_object_id = v.fs_object_id WHERE v.is_file = 1",
            [],
            |r| r.get(0),
        )?;

        let total_physical_bytes: i64 = conn.query_row(
            "SELECT COALESCE(SUM(size), 0) FROM file_version_states WHERE is_file = 1",
            [],
            |r| r.get(0),
        )?;

        let dup_report = DuplicateAnalyzer::analyze(conn)?;
        let duplicate_physical_bytes: u64 =
            dup_report.groups.iter().map(|g| g.physical_bytes).sum();
        let reclaimable_bytes = dup_report.total_reclaimable_bytes;
        let total_phys = total_physical_bytes as u64;
        let unique_content_bytes = total_phys.saturating_sub(duplicate_physical_bytes);

        Ok(StorageSummary {
            total_files,
            total_directories,
            total_paths,
            logical_path_bytes: logical_path_bytes as u64,
            total_physical_bytes: total_phys,
            unique_content_bytes,
            duplicate_physical_bytes,
            reclaimable_bytes,
        })
    }

    /// Queries largest regular files ordered by size DESC, path ASC.
    pub fn largest_files(
        conn: &Connection,
        limit: usize,
    ) -> Result<LargestFilesReport, IndexStoreError> {
        let mut stmt = conn.prepare(
            "SELECT p.raw_path, p.fs_object_id, v.size, v.mtime_sec
             FROM file_paths p
             JOIN file_version_states v ON p.fs_object_id = v.fs_object_id
             WHERE v.is_file = 1
             ORDER BY v.size DESC, p.raw_path ASC
             LIMIT ?",
        )?;

        let rows = stmt.query_map(rusqlite::params![limit as i64], |row| {
            let path_str: String = row.get(0)?;
            let fs_object_id: i64 = row.get(1)?;
            let size: i64 = row.get(2)?;
            let mtime_sec: i64 = row.get(3)?;

            Ok(LargestFileEntry {
                path: PathBuf::from(path_str),
                fs_object_id: fs_object_id as u64,
                size: size as u64,
                mtime_sec,
            })
        })?;

        let mut files = Vec::new();
        for r in rows {
            files.push(r?);
        }

        Ok(LargestFilesReport { limit, files })
    }

    /// Queries largest duplicate content groups ordered by reclaimable_bytes DESC, content_fingerprint ASC.
    pub fn largest_duplicates(
        conn: &Connection,
        limit: usize,
    ) -> Result<DuplicateAnalysisReport, IndexStoreError> {
        let mut full_report = DuplicateAnalyzer::analyze(conn)?;
        full_report.groups.truncate(limit);
        Ok(full_report)
    }

    /// Computes aggregated recursive directory storage metrics across the index.
    pub fn directory_statistics(
        conn: &Connection,
        limit: usize,
    ) -> Result<DirectoryStatisticsReport, IndexStoreError> {
        let mut stmt = conn.prepare(
            "SELECT p.parent_dir, p.fs_object_id, v.size
             FROM file_paths p
             JOIN file_version_states v ON p.fs_object_id = v.fs_object_id
             WHERE v.is_file = 1",
        )?;

        struct DirAcc {
            file_count: usize,
            logical_bytes: u64,
            physical_objects: HashMap<u64, u64>,
        }

        let rows = stmt.query_map([], |row| {
            let parent_dir: String = row.get(0)?;
            let fs_object_id: i64 = row.get(1)?;
            let size: i64 = row.get(2)?;
            Ok((PathBuf::from(parent_dir), fs_object_id as u64, size as u64))
        })?;

        let mut dir_map: HashMap<PathBuf, DirAcc> = HashMap::new();

        for r in rows {
            let (parent_dir, fs_obj_id, size) = r?;
            let mut current = Some(parent_dir.as_path());

            while let Some(d) = current {
                if d.as_os_str().is_empty() {
                    break;
                }

                let acc = dir_map.entry(d.to_path_buf()).or_insert_with(|| DirAcc {
                    file_count: 0,
                    logical_bytes: 0,
                    physical_objects: HashMap::new(),
                });

                acc.file_count += 1;
                acc.logical_bytes += size;
                acc.physical_objects.entry(fs_obj_id).or_insert(size);

                current = d.parent();
            }
        }

        let mut directories = Vec::new();
        for (directory, acc) in dir_map {
            let physical_bytes: u64 = acc.physical_objects.values().sum();
            directories.push(DirectorySubtreeStat {
                directory,
                file_count: acc.file_count,
                logical_path_bytes: acc.logical_bytes,
                physical_bytes,
            });
        }

        // Sort deterministically by physical_bytes DESC, directory path ASC
        directories.sort_by(|a, b| {
            b.physical_bytes
                .cmp(&a.physical_bytes)
                .then_with(|| a.directory.cmp(&b.directory))
        });
        directories.truncate(limit);

        Ok(DirectoryStatisticsReport { limit, directories })
    }

    /// Aggregates storage consumption by lowercase file extension across active files.
    pub fn extension_statistics(
        conn: &Connection,
        limit: usize,
    ) -> Result<ExtensionStatisticsReport, IndexStoreError> {
        let mut stmt = conn.prepare(
            "SELECT p.extension, p.fs_object_id, v.size
             FROM file_paths p
             JOIN file_version_states v ON p.fs_object_id = v.fs_object_id
             WHERE v.is_file = 1",
        )?;

        struct ExtAcc {
            file_count: usize,
            logical_bytes: u64,
            physical_objects: HashMap<u64, u64>,
        }

        let rows = stmt.query_map([], |row| {
            let ext_opt: Option<String> = row.get(0)?;
            let fs_object_id: i64 = row.get(1)?;
            let size: i64 = row.get(2)?;
            Ok((
                ext_opt
                    .map(|e| e.to_lowercase())
                    .unwrap_or_else(|| "(no extension)".to_string()),
                fs_object_id as u64,
                size as u64,
            ))
        })?;

        let mut ext_map: HashMap<String, ExtAcc> = HashMap::new();

        for r in rows {
            let (ext, fs_obj_id, size) = r?;
            let key = if ext.starts_with('.') || ext == "(no extension)" {
                ext
            } else {
                format!(".{ext}")
            };

            let acc = ext_map.entry(key).or_insert_with(|| ExtAcc {
                file_count: 0,
                logical_bytes: 0,
                physical_objects: HashMap::new(),
            });

            acc.file_count += 1;
            acc.logical_bytes += size;
            acc.physical_objects.entry(fs_obj_id).or_insert(size);
        }

        let mut extensions = Vec::new();
        for (extension, acc) in ext_map {
            let physical_bytes: u64 = acc.physical_objects.values().sum();
            extensions.push(ExtensionStat {
                extension,
                file_count: acc.file_count,
                logical_path_bytes: acc.logical_bytes,
                physical_bytes,
            });
        }

        // Sort deterministically by physical_bytes DESC, extension ASC
        extensions.sort_by(|a, b| {
            b.physical_bytes
                .cmp(&a.physical_bytes)
                .then_with(|| a.extension.cmp(&b.extension))
        });
        extensions.truncate(limit);

        Ok(ExtensionStatisticsReport { limit, extensions })
    }

    /// Queries physical objects with multiple path references (hardlink analysis).
    pub fn hardlink_analysis(
        conn: &Connection,
        limit: usize,
    ) -> Result<HardlinkAnalysisReport, IndexStoreError> {
        let mut stmt = conn.prepare(
            "SELECT p.fs_object_id, v.size, p.raw_path
             FROM file_paths p
             JOIN file_version_states v ON p.fs_object_id = v.fs_object_id
             WHERE v.is_file = 1
             ORDER BY p.fs_object_id ASC, p.raw_path ASC",
        )?;

        struct ObjAcc {
            size: u64,
            paths: Vec<PathBuf>,
        }

        let rows = stmt.query_map([], |row| {
            let fs_object_id: i64 = row.get(0)?;
            let size: i64 = row.get(1)?;
            let raw_path: String = row.get(2)?;
            Ok((fs_object_id as u64, size as u64, PathBuf::from(raw_path)))
        })?;

        let mut map: HashMap<u64, ObjAcc> = HashMap::new();

        for r in rows {
            let (fs_obj_id, size, path) = r?;
            let acc = map.entry(fs_obj_id).or_insert_with(|| ObjAcc {
                size,
                paths: Vec::new(),
            });
            acc.paths.push(path);
        }

        let mut objects = Vec::new();

        for (fs_obj_id, acc) in map {
            if acc.paths.len() >= 2 {
                objects.push(HardlinkObject {
                    fs_object_id: fs_obj_id,
                    size: acc.size,
                    path_count: acc.paths.len(),
                    paths: acc.paths,
                });
            }
        }

        let hardlink_object_count = objects.len();

        // Sort deterministically by path_count DESC, size DESC, fs_object_id ASC
        objects.sort_by(|a, b| {
            b.path_count
                .cmp(&a.path_count)
                .then_with(|| b.size.cmp(&a.size))
                .then_with(|| a.fs_object_id.cmp(&b.fs_object_id))
        });
        objects.truncate(limit);

        Ok(HardlinkAnalysisReport {
            limit,
            hardlink_object_count,
            objects,
        })
    }

    /// Queries the change summary of the most recent completed scan (or specified scan_id).
    pub fn recent_changes(
        conn: &Connection,
        scan_id_opt: Option<&str>,
    ) -> Result<ScanChangeSummaryReport, IndexStoreError> {
        let (scan_id, target_path_str) = if let Some(sid) = scan_id_opt {
            let target: String = conn.query_row(
                "SELECT target_path FROM scans WHERE id = ?",
                rusqlite::params![sid],
                |r| r.get(0),
            )?;
            (sid.to_string(), target)
        } else {
            let (sid, target): (String, String) = conn.query_row(
                "SELECT id, target_path FROM scans ORDER BY completed_at DESC, started_at DESC LIMIT 1",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )?;
            (sid, target)
        };

        let target_path = PathBuf::from(&target_path_str);

        let delta_row = conn.query_row(
            "SELECT baseline_scan_id, unchanged_objects, new_objects, modified_objects, removed_objects, moved_paths, added_paths, removed_paths
             FROM scan_deltas WHERE scan_id = ?",
            rusqlite::params![scan_id],
            |row| {
                let baseline_scan_id: Option<String> = row.get(0)?;
                let u: i64 = row.get(1)?;
                let n: i64 = row.get(2)?;
                let m: i64 = row.get(3)?;
                let r: i64 = row.get(4)?;
                let mv: i64 = row.get(5)?;
                let a: i64 = row.get(6)?;
                let rm_p: i64 = row.get(7)?;

                Ok((
                    baseline_scan_id,
                    triton_core::DeltaSummary {
                        unchanged_objects: u as usize,
                        new_objects: n as usize,
                        modified_objects: m as usize,
                        removed_objects: r as usize,
                        moved_paths: mv as usize,
                        added_paths: a as usize,
                        removed_paths: rm_p as usize,
                    },
                ))
            },
        );

        let (baseline_scan_id, summary) = match delta_row {
            Ok((base, sum)) => (base, sum),
            Err(_) => (None, triton_core::DeltaSummary::default()),
        };

        Ok(ScanChangeSummaryReport {
            scan_id,
            target_path,
            baseline_scan_id,
            summary,
        })
    }

    /// Queries near-duplicate image similarity clusters over pre-computed valid SQLite fingerprints. (Read-Only)
    pub fn image_similarity(
        conn: &Connection,
        threshold: u32,
        limit: usize,
    ) -> Result<SimilarityAnalysisReport, IndexStoreError> {
        crate::similarity::SimilarityAnalyzer::analyze_similarity(
            conn,
            SimilarityDomain::Image,
            threshold,
            limit,
        )
    }

    /// Queries near-duplicate text similarity clusters over pre-computed valid SQLite fingerprints. (Read-Only)
    pub fn text_similarity(
        conn: &Connection,
        threshold: u32,
        limit: usize,
    ) -> Result<SimilarityAnalysisReport, IndexStoreError> {
        crate::similarity::SimilarityAnalyzer::analyze_similarity(
            conn,
            SimilarityDomain::Text,
            threshold,
            limit,
        )
    }

    /// Queries detected projects across indexed database. (Read-Only)
    pub fn projects(conn: &Connection) -> Result<ProjectDetectionReport, IndexStoreError> {
        crate::project::ProjectAnalyzer::get_projects(conn)
    }

    /// Queries members belonging to a project. (Read-Only)
    pub fn project_members(
        conn: &Connection,
        project_id: i64,
    ) -> Result<Vec<ProjectMember>, IndexStoreError> {
        crate::project::ProjectAnalyzer::get_project_members(conn, project_id)
    }

    /// Queries classified generated and build artifacts. (Read-Only)
    pub fn artifact_classifications(
        conn: &Connection,
    ) -> Result<ArtifactClassificationReport, IndexStoreError> {
        crate::project::ProjectAnalyzer::get_artifact_classifications(conn)
    }

    /// Queries derived relationships for a target path. (Read-Only)
    pub fn relationships(
        conn: &Connection,
        target_path: &Path,
    ) -> Result<RelationshipQueryReport, IndexStoreError> {
        crate::relationship::RelationshipEngine::query_relationships(conn, target_path)
    }

    /// Queries derived relationships for a physical object ID. (Read-Only)
    pub fn relationships_for_object(
        conn: &Connection,
        fs_object_id: u64,
    ) -> Result<RelationshipQueryReport, IndexStoreError> {
        crate::relationship::RelationshipEngine::query_relationships_for_object(conn, fs_object_id)
    }

    /// Queries derived relationships filtered by specific RelationshipKinds. (Read-Only)
    pub fn relationships_by_kind(
        conn: &Connection,
        target_path: &Path,
        kinds: &[RelationshipKind],
    ) -> Result<RelationshipQueryReport, IndexStoreError> {
        crate::relationship::RelationshipEngine::query_relationships_filtered(
            conn,
            target_path,
            Some(kinds),
        )
    }

    /// Queries exact duplicate relationships for a target path. (Read-Only)
    pub fn exact_duplicates_for_path(
        conn: &Connection,
        path: &Path,
    ) -> Result<Vec<FileRelationship>, IndexStoreError> {
        let report = crate::relationship::RelationshipEngine::query_relationships_filtered(
            conn,
            path,
            Some(&[RelationshipKind::ExactDuplicate]),
        )?;
        Ok(report.relationships)
    }

    /// Queries near duplicate relationships for a target path. (Read-Only)
    pub fn near_duplicates_for_path(
        conn: &Connection,
        path: &Path,
    ) -> Result<Vec<FileRelationship>, IndexStoreError> {
        let report = crate::relationship::RelationshipEngine::query_relationships_filtered(
            conn,
            path,
            Some(&[RelationshipKind::NearDuplicate]),
        )?;
        Ok(report.relationships)
    }

    /// Queries same directory relationships for a target path. (Read-Only)
    pub fn same_directory_files(
        conn: &Connection,
        path: &Path,
    ) -> Result<Vec<FileRelationship>, IndexStoreError> {
        let report = crate::relationship::RelationshipEngine::query_relationships_filtered(
            conn,
            path,
            Some(&[RelationshipKind::SameDirectory]),
        )?;
        Ok(report.relationships)
    }

    /// Queries same extension relationships for a target path. (Read-Only)
    pub fn same_extension_files(
        conn: &Connection,
        path: &Path,
    ) -> Result<Vec<FileRelationship>, IndexStoreError> {
        let report = crate::relationship::RelationshipEngine::query_relationships_filtered(
            conn,
            path,
            Some(&[RelationshipKind::SameExtension]),
        )?;
        Ok(report.relationships)
    }

    /// Queries same category relationships for a target path. (Read-Only)
    pub fn same_category_files(
        conn: &Connection,
        path: &Path,
    ) -> Result<Vec<FileRelationship>, IndexStoreError> {
        let report = crate::relationship::RelationshipEngine::query_relationships_filtered(
            conn,
            path,
            Some(&[RelationshipKind::SameCategory]),
        )?;
        Ok(report.relationships)
    }

    /// Queries generated artifacts for a target project/source context. (Read-Only)
    pub fn generated_artifacts_for_context(
        conn: &Connection,
        path: &Path,
    ) -> Result<Vec<FileRelationship>, IndexStoreError> {
        let report = crate::relationship::RelationshipEngine::query_relationships_filtered(
            conn,
            path,
            Some(&[RelationshipKind::GeneratedArtifact]),
        )?;
        Ok(report.relationships)
    }

    /// Natural language AI reasoning query orchestration. (Read-Only)
    pub fn ai_query(
        conn: &Connection,
        prompt: &str,
    ) -> Result<crate::ai::AiQueryResult, crate::ai::AiReasoningError> {
        let engine = crate::ai::AiReasoningEngine::with_default_provider();
        engine.query(conn, prompt)
    }

    /// Generates recommendations from indexed facts. (Phase 2J - Read-Only)
    pub fn recommendations(
        conn: &Connection,
        filter: Option<&triton_core::RecommendationFilter>,
    ) -> Result<triton_core::RecommendationReport, IndexStoreError> {
        crate::recommendation::RecommendationEngine::generate_recommendations(conn, filter)
    }

    /// Generates recommendations for an optional scope path. (Phase 2J - Read-Only)
    pub fn recommendations_for_scope(
        conn: &Connection,
        scope: Option<&Path>,
    ) -> Result<triton_core::RecommendationReport, IndexStoreError> {
        crate::recommendation::RecommendationEngine::recommendations_for_scope(conn, scope)
    }
}
