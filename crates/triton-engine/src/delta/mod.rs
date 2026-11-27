use crate::index::IndexStoreError;
use rusqlite::Connection;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use triton_core::{
    normalize_path, DeltaReport, DeltaSummary, FsObjectDelta, ObjectDeltaKind, PathDelta,
    PathDeltaKind, PlatformFileIdentity, ScanReport,
};

/// Delta Analysis Engine responsible for comparing scan reports against previous index state.
pub struct DeltaAnalyzer;

#[derive(Debug)]
struct BaselineObject {
    fs_object_id: i64,
    device_id: u64,
    inode_id: u64,
    size: u64,
    mtime_sec: i64,
    mtime_nsec: u32,
    paths: HashSet<PathBuf>,
}

#[derive(Debug)]
struct CurrentObject {
    device_id: u64,
    inode_id: u64,
    size: u64,
    mtime_sec: i64,
    mtime_nsec: u32,
    paths: HashSet<PathBuf>,
}

impl DeltaAnalyzer {
    /// Discovers the most recent completed scan for the specified target path scope.
    pub fn find_baseline_scan_id(
        conn: &Connection,
        target_path: &Path,
    ) -> Result<Option<String>, IndexStoreError> {
        Self::find_baseline_scan_id_before(conn, target_path, None)
    }

    /// Discovers the most recent completed scan for the specified target path scope before `current_scan_id`.
    pub fn find_baseline_scan_id_before(
        conn: &Connection,
        target_path: &Path,
        current_scan_id: Option<&str>,
    ) -> Result<Option<String>, IndexStoreError> {
        let norm_target = normalize_path(target_path).to_string_lossy().to_string();
        if let Some(curr_id) = current_scan_id {
            let mut stmt = conn.prepare(
                "SELECT id FROM scans WHERE target_path = ? AND id != ? ORDER BY completed_at DESC, started_at DESC LIMIT 1",
            )?;
            let mut rows = stmt.query(rusqlite::params![norm_target, curr_id])?;
            if let Some(row) = rows.next()? {
                let scan_id: String = row.get(0)?;
                Ok(Some(scan_id))
            } else {
                Ok(None)
            }
        } else {
            let mut stmt = conn.prepare(
                "SELECT id FROM scans WHERE target_path = ? ORDER BY completed_at DESC, started_at DESC LIMIT 1",
            )?;
            let mut rows = stmt.query(rusqlite::params![norm_target])?;
            if let Some(row) = rows.next()? {
                let scan_id: String = row.get(0)?;
                Ok(Some(scan_id))
            } else {
                Ok(None)
            }
        }
    }

    /// Compares a current `ScanReport` against a baseline scan ID (or None for first scan).
    pub fn compare(
        conn: &Connection,
        current_scan_id: &str,
        baseline_scan_id: Option<&str>,
        current_report: &ScanReport,
    ) -> Result<DeltaReport, IndexStoreError> {
        // Group current report entries by physical object (device_id, inode_id)
        let mut current_objects: HashMap<(u64, u64), CurrentObject> = HashMap::new();
        for entry in &current_report.entries {
            if entry.is_file {
                if let Some(id) = entry.identity {
                    let key = (id.device_id, id.inode_id);
                    let norm_p = normalize_path(&entry.path);
                    current_objects
                        .entry(key)
                        .and_modify(|obj| {
                            obj.paths.insert(norm_p.clone());
                        })
                        .or_insert_with(|| {
                            let mut paths = HashSet::new();
                            paths.insert(norm_p);
                            CurrentObject {
                                device_id: id.device_id,
                                inode_id: id.inode_id,
                                size: entry.size,
                                mtime_sec: id.mtime_sec,
                                mtime_nsec: id.mtime_nsec,
                                paths,
                            }
                        });
                }
            }
        }

        // If no baseline scan exists, classify everything as New / Added
        let baseline_id_opt = baseline_scan_id.map(|s| s.to_string());
        if baseline_scan_id.is_none() {
            let mut object_deltas = Vec::new();
            let mut summary = DeltaSummary::default();

            for ((dev, ino), curr) in current_objects {
                summary.new_objects += 1;
                let mut path_deltas = Vec::new();

                for p in curr.paths {
                    summary.added_paths += 1;
                    path_deltas.push(PathDelta {
                        path: p,
                        fs_object_id: 0,
                        kind: PathDeltaKind::Added,
                        old_path: None,
                    });
                }
                path_deltas.sort_by(|a, b| a.path.cmp(&b.path));

                object_deltas.push(FsObjectDelta {
                    fs_object_id: 0,
                    identity: PlatformFileIdentity::new(dev, ino, curr.mtime_sec, curr.mtime_nsec),
                    kind: ObjectDeltaKind::New,
                    size: curr.size,
                    mtime_sec: curr.mtime_sec,
                    mtime_nsec: curr.mtime_nsec,
                    path_deltas,
                });
            }

            object_deltas.sort_by(|a, b| {
                (a.identity.device_id, a.identity.inode_id)
                    .cmp(&(b.identity.device_id, b.identity.inode_id))
            });

            return Ok(DeltaReport {
                scan_id: current_scan_id.to_string(),
                baseline_scan_id: None,
                summary,
                object_deltas,
            });
        }

        let base_id = baseline_scan_id.unwrap();

        // Load baseline observations for base_id
        let mut stmt = conn.prepare(
            "SELECT f.id, f.device_id, f.inode_id, v.size, v.mtime_sec, v.mtime_nsec, p.raw_path
             FROM scan_observations o
             JOIN fs_objects f ON o.fs_object_id = f.id
             JOIN file_version_states v ON o.fs_object_id = v.fs_object_id
             JOIN file_paths p ON o.path_id = p.id
             WHERE o.scan_id = ? AND v.is_file = 1",
        )?;

        let rows = stmt.query_map(rusqlite::params![base_id], |r| {
            let fs_object_id: i64 = r.get(0)?;
            let device_id: i64 = r.get(1)?;
            let inode_id: i64 = r.get(2)?;
            let size: i64 = r.get(3)?;
            let mtime_sec: i64 = r.get(4)?;
            let mtime_nsec: i64 = r.get(5)?;
            let raw_path: String = r.get(6)?;

            Ok((
                fs_object_id,
                device_id as u64,
                inode_id as u64,
                size as u64,
                mtime_sec,
                mtime_nsec as u32,
                PathBuf::from(raw_path),
            ))
        })?;

        let mut baseline_objects: HashMap<(u64, u64), BaselineObject> = HashMap::new();
        for r_res in rows {
            let (fs_obj_id, dev, ino, size, mtime_sec, mtime_nsec, path) = r_res?;
            let key = (dev, ino);
            let norm_p = normalize_path(&path);
            baseline_objects
                .entry(key)
                .and_modify(|b| {
                    b.paths.insert(norm_p.clone());
                })
                .or_insert_with(|| {
                    let mut paths = HashSet::new();
                    paths.insert(norm_p);
                    BaselineObject {
                        fs_object_id: fs_obj_id,
                        device_id: dev,
                        inode_id: ino,
                        size,
                        mtime_sec,
                        mtime_nsec,
                        paths,
                    }
                });
        }

        let mut summary = DeltaSummary::default();
        let mut object_deltas = Vec::new();

        // 1. Evaluate current objects against baseline
        for (key, curr) in &current_objects {
            if let Some(base) = baseline_objects.get(key) {
                // Object exists in baseline
                let obj_kind = if curr.size == base.size
                    && curr.mtime_sec == base.mtime_sec
                    && (curr.mtime_nsec as i64 - base.mtime_nsec as i64).abs() <= 1_000_000
                {
                    summary.unchanged_objects += 1;
                    ObjectDeltaKind::Unchanged
                } else {
                    summary.modified_objects += 1;
                    ObjectDeltaKind::Modified
                };

                // Evaluate path changes for this existing physical object
                let mut path_deltas = Vec::new();

                let added_paths_set: HashSet<&PathBuf> =
                    curr.paths.difference(&base.paths).collect();
                let removed_paths_set: HashSet<&PathBuf> =
                    base.paths.difference(&curr.paths).collect();
                let common_paths_set: HashSet<&PathBuf> =
                    curr.paths.intersection(&base.paths).collect();

                // Unchanged paths
                for p in common_paths_set {
                    path_deltas.push(PathDelta {
                        path: p.clone(),
                        fs_object_id: base.fs_object_id as u64,
                        kind: PathDeltaKind::Unchanged,
                        old_path: None,
                    });
                }

                // Check 1-to-1 move/rename optimization
                if added_paths_set.len() == 1 && removed_paths_set.len() == 1 {
                    let added_p = added_paths_set.iter().next().unwrap();
                    let removed_p = removed_paths_set.iter().next().unwrap();

                    summary.moved_paths += 1;
                    path_deltas.push(PathDelta {
                        path: (*added_p).clone(),
                        fs_object_id: base.fs_object_id as u64,
                        kind: PathDeltaKind::Moved,
                        old_path: Some((*removed_p).clone()),
                    });
                } else {
                    for p in added_paths_set {
                        summary.added_paths += 1;
                        path_deltas.push(PathDelta {
                            path: p.clone(),
                            fs_object_id: base.fs_object_id as u64,
                            kind: PathDeltaKind::Added,
                            old_path: None,
                        });
                    }
                    for p in removed_paths_set {
                        summary.removed_paths += 1;
                        path_deltas.push(PathDelta {
                            path: p.clone(),
                            fs_object_id: base.fs_object_id as u64,
                            kind: PathDeltaKind::Removed,
                            old_path: None,
                        });
                    }
                }

                path_deltas.sort_by(|a, b| a.path.cmp(&b.path));

                object_deltas.push(FsObjectDelta {
                    fs_object_id: base.fs_object_id as u64,
                    identity: PlatformFileIdentity::new(
                        curr.device_id,
                        curr.inode_id,
                        curr.mtime_sec,
                        curr.mtime_nsec,
                    ),
                    kind: obj_kind,
                    size: curr.size,
                    mtime_sec: curr.mtime_sec,
                    mtime_nsec: curr.mtime_nsec,
                    path_deltas,
                });
            } else {
                // New physical object
                summary.new_objects += 1;
                let mut path_deltas = Vec::new();

                for p in &curr.paths {
                    summary.added_paths += 1;
                    path_deltas.push(PathDelta {
                        path: p.clone(),
                        fs_object_id: 0,
                        kind: PathDeltaKind::Added,
                        old_path: None,
                    });
                }
                path_deltas.sort_by(|a, b| a.path.cmp(&b.path));

                object_deltas.push(FsObjectDelta {
                    fs_object_id: 0,
                    identity: PlatformFileIdentity::new(
                        curr.device_id,
                        curr.inode_id,
                        curr.mtime_sec,
                        curr.mtime_nsec,
                    ),
                    kind: ObjectDeltaKind::New,
                    size: curr.size,
                    mtime_sec: curr.mtime_sec,
                    mtime_nsec: curr.mtime_nsec,
                    path_deltas,
                });
            }
        }

        // 2. Evaluate removed physical objects (present in baseline, missing in current)
        for (key, base) in &baseline_objects {
            if !current_objects.contains_key(key) {
                summary.removed_objects += 1;
                let mut path_deltas = Vec::new();

                for p in &base.paths {
                    summary.removed_paths += 1;
                    path_deltas.push(PathDelta {
                        path: p.clone(),
                        fs_object_id: base.fs_object_id as u64,
                        kind: PathDeltaKind::Removed,
                        old_path: None,
                    });
                }
                path_deltas.sort_by(|a, b| a.path.cmp(&b.path));

                object_deltas.push(FsObjectDelta {
                    fs_object_id: base.fs_object_id as u64,
                    identity: PlatformFileIdentity::new(
                        base.device_id,
                        base.inode_id,
                        base.mtime_sec,
                        base.mtime_nsec,
                    ),
                    kind: ObjectDeltaKind::Removed,
                    size: base.size,
                    mtime_sec: base.mtime_sec,
                    mtime_nsec: base.mtime_nsec,
                    path_deltas,
                });
            }
        }

        object_deltas.sort_by(|a, b| {
            (a.identity.device_id, a.identity.inode_id)
                .cmp(&(b.identity.device_id, b.identity.inode_id))
        });

        Ok(DeltaReport {
            scan_id: current_scan_id.to_string(),
            baseline_scan_id: baseline_id_opt,
            summary,
            object_deltas,
        })
    }
}
