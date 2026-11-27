use crate::index::IndexStoreError;
use rusqlite::{params, Connection, Transaction};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use triton_core::{
    normalize_path, ScanReport, TemporalEvent, TemporalEventType, TemporalHistoryReport,
};

/// Temporal Intelligence Subsystem responsible for tracking filesystem object state transitions across complete scans.
pub struct TemporalAnalyzer;

#[derive(Debug, Clone)]
struct ScanMeta {
    id: String,
    target_path: String,
    started_at: i64,
    completed_at: Option<i64>,
    is_complete: bool,
    _error_count: usize,
}

#[derive(Debug, Clone)]
struct ObservedObjectState {
    fs_object_id: u64,
    _device_id: u64,
    _inode_id: u64,
    size: u64,
    mtime_sec: i64,
    mtime_nsec: u32,
    paths: HashSet<PathBuf>,
    min_path: PathBuf,
}

impl TemporalAnalyzer {
    /// Discovers the most recent completed scan for the specified target path scope.
    pub fn find_complete_baseline_scan_id(
        conn: &Connection,
        target_path: &Path,
        current_scan_id: Option<&str>,
    ) -> Result<Option<String>, IndexStoreError> {
        let norm_target = normalize_path(target_path).to_string_lossy().to_string();
        if let Some(curr_id) = current_scan_id {
            let mut stmt = conn.prepare(
                "SELECT id FROM scans WHERE target_path = ? AND id != ? AND is_complete = 1 ORDER BY completed_at DESC, started_at DESC LIMIT 1",
            )?;
            let mut rows = stmt.query(params![norm_target, curr_id])?;
            if let Some(row) = rows.next()? {
                let scan_id: String = row.get(0)?;
                Ok(Some(scan_id))
            } else {
                Ok(None)
            }
        } else {
            let mut stmt = conn.prepare(
                "SELECT id FROM scans WHERE target_path = ? AND is_complete = 1 ORDER BY completed_at DESC, started_at DESC LIMIT 1",
            )?;
            let mut rows = stmt.query(params![norm_target])?;
            if let Some(row) = rows.next()? {
                let scan_id: String = row.get(0)?;
                Ok(Some(scan_id))
            } else {
                Ok(None)
            }
        }
    }

    /// Evaluates temporal transitions between scans and transactionally persists events into `filesystem_events`.
    pub fn evaluate_and_persist_events(
        conn: &mut Connection,
        scan_id: &str,
        baseline_scan_id: Option<&str>,
    ) -> Result<usize, IndexStoreError> {
        let tx = conn.transaction()?;
        let count = Self::evaluate_and_persist_events_tx(&tx, scan_id, baseline_scan_id, None)?;
        tx.commit()?;
        Ok(count)
    }

    /// Evaluates temporal transitions within an existing transaction.
    pub fn evaluate_and_persist_events_tx(
        tx: &Transaction,
        scan_id: &str,
        baseline_scan_id: Option<&str>,
        current_report: Option<&ScanReport>,
    ) -> Result<usize, IndexStoreError> {
        let events = Self::evaluate_events_internal(tx, scan_id, baseline_scan_id, current_report)?;
        let count = events.len();

        tx.execute(
            "DELETE FROM filesystem_events WHERE scan_id = ?",
            params![scan_id],
        )?;

        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as i64;

        for ev in &events {
            let event_type_str = ev.event_type.to_string();
            let path_str = ev.path.to_string_lossy().to_string();
            let old_path_str = ev
                .old_path
                .as_ref()
                .map(|p| p.to_string_lossy().to_string());

            tx.execute(
                "INSERT INTO filesystem_events (scan_id, baseline_scan_id, fs_object_id, event_type, path, old_path, size, mtime_sec, mtime_nsec, created_at)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                params![
                    ev.scan_id,
                    ev.baseline_scan_id.as_deref(),
                    ev.fs_object_id as i64,
                    event_type_str,
                    path_str,
                    old_path_str,
                    ev.size as i64,
                    ev.mtime_sec,
                    ev.mtime_nsec as i64,
                    now,
                ],
            )?;
        }

        Ok(count)
    }

    /// Evaluates temporal transitions without mutating the database.
    pub fn evaluate_events(
        conn: &Connection,
        scan_id: &str,
        baseline_scan_id: Option<&str>,
    ) -> Result<Vec<TemporalEvent>, IndexStoreError> {
        Self::evaluate_events_internal(conn, scan_id, baseline_scan_id, None)
    }

    fn evaluate_events_internal(
        conn: &Connection,
        scan_id: &str,
        baseline_scan_id: Option<&str>,
        current_report: Option<&ScanReport>,
    ) -> Result<Vec<TemporalEvent>, IndexStoreError> {
        let curr_scan = match Self::get_scan_meta(conn, scan_id)? {
            Some(s) => s,
            None => return Ok(Vec::new()),
        };

        let effective_baseline_id = match baseline_scan_id {
            Some(id) => Some(id.to_string()),
            None => Self::find_complete_baseline_scan_id(
                conn,
                Path::new(&curr_scan.target_path),
                Some(scan_id),
            )?,
        };

        let base_scan = if let Some(ref b_id) = effective_baseline_id {
            Self::get_scan_meta(conn, b_id)?
        } else {
            None
        };

        let curr_objects = if let Some(rep) = current_report {
            Self::load_report_objects(conn, rep)
        } else {
            Self::load_scan_objects(conn, scan_id)?
        };

        let base_objects = if let Some(ref b_meta) = base_scan {
            Self::load_scan_objects(conn, &b_meta.id)?
        } else {
            HashMap::new()
        };

        let mut events: Vec<TemporalEvent> = Vec::new();

        // 1. Evaluate Current Objects (Created, Modified, Moved, Reappeared)
        for (dev_ino, curr_obj) in &curr_objects {
            if let Some(base_obj) = base_objects.get(dev_ino) {
                // Object existed in baseline
                let mut is_modified = false;
                if curr_obj.size != base_obj.size
                    || curr_obj.mtime_sec != base_obj.mtime_sec
                    || (curr_obj.mtime_nsec as i64 - base_obj.mtime_nsec as i64).abs() > 1_000_000
                {
                    is_modified = true;
                }

                let old_only: HashSet<&PathBuf> =
                    base_obj.paths.difference(&curr_obj.paths).collect();
                let new_only: HashSet<&PathBuf> =
                    curr_obj.paths.difference(&base_obj.paths).collect();

                let is_moved = !old_only.is_empty() && !new_only.is_empty();

                if is_moved {
                    let mut old_sorted: Vec<&&PathBuf> = old_only.iter().collect();
                    old_sorted.sort();
                    let mut new_sorted: Vec<&&PathBuf> = new_only.iter().collect();
                    new_sorted.sort();

                    events.push(TemporalEvent {
                        id: 0,
                        scan_id: scan_id.to_string(),
                        baseline_scan_id: effective_baseline_id.clone(),
                        fs_object_id: curr_obj.fs_object_id,
                        event_type: TemporalEventType::Moved,
                        path: (*new_sorted[0]).clone(),
                        old_path: Some((*old_sorted[0]).clone()),
                        size: curr_obj.size,
                        mtime_sec: curr_obj.mtime_sec,
                        mtime_nsec: curr_obj.mtime_nsec,
                        timestamp: curr_scan.completed_at.unwrap_or(curr_scan.started_at),
                    });
                } else if is_modified {
                    events.push(TemporalEvent {
                        id: 0,
                        scan_id: scan_id.to_string(),
                        baseline_scan_id: effective_baseline_id.clone(),
                        fs_object_id: curr_obj.fs_object_id,
                        event_type: TemporalEventType::Modified,
                        path: curr_obj.min_path.clone(),
                        old_path: None,
                        size: curr_obj.size,
                        mtime_sec: curr_obj.mtime_sec,
                        mtime_nsec: curr_obj.mtime_nsec,
                        timestamp: curr_scan.completed_at.unwrap_or(curr_scan.started_at),
                    });
                }
            } else {
                // Object NOT in baseline scan
                let last_complete_scan = Self::find_last_complete_scan_with_object(
                    conn,
                    &curr_scan.target_path,
                    effective_baseline_id.as_deref(),
                    scan_id,
                    dev_ino.0,
                    dev_ino.1,
                )?;

                if let Some((prev_scan_id, prev_path)) = last_complete_scan {
                    // Reappeared!
                    events.push(TemporalEvent {
                        id: 0,
                        scan_id: scan_id.to_string(),
                        baseline_scan_id: Some(prev_scan_id),
                        fs_object_id: curr_obj.fs_object_id,
                        event_type: TemporalEventType::Reappeared,
                        path: curr_obj.min_path.clone(),
                        old_path: Some(prev_path),
                        size: curr_obj.size,
                        mtime_sec: curr_obj.mtime_sec,
                        mtime_nsec: curr_obj.mtime_nsec,
                        timestamp: curr_scan.completed_at.unwrap_or(curr_scan.started_at),
                    });
                } else {
                    // Created!
                    events.push(TemporalEvent {
                        id: 0,
                        scan_id: scan_id.to_string(),
                        baseline_scan_id: effective_baseline_id.clone(),
                        fs_object_id: curr_obj.fs_object_id,
                        event_type: TemporalEventType::Created,
                        path: curr_obj.min_path.clone(),
                        old_path: None,
                        size: curr_obj.size,
                        mtime_sec: curr_obj.mtime_sec,
                        mtime_nsec: curr_obj.mtime_nsec,
                        timestamp: curr_scan.completed_at.unwrap_or(curr_scan.started_at),
                    });
                }
            }
        }

        // 2. Evaluate Baseline Objects Missing in Current Scan (Removed)
        let curr_is_complete = curr_scan.is_complete;
        let base_is_complete = base_scan.as_ref().map(|s| s.is_complete).unwrap_or(false);

        if curr_is_complete && base_is_complete {
            for (dev_ino, base_obj) in &base_objects {
                if !curr_objects.contains_key(dev_ino) {
                    events.push(TemporalEvent {
                        id: 0,
                        scan_id: scan_id.to_string(),
                        baseline_scan_id: effective_baseline_id.clone(),
                        fs_object_id: base_obj.fs_object_id,
                        event_type: TemporalEventType::Removed,
                        path: base_obj.min_path.clone(),
                        old_path: None,
                        size: base_obj.size,
                        mtime_sec: base_obj.mtime_sec,
                        mtime_nsec: base_obj.mtime_nsec,
                        timestamp: curr_scan.completed_at.unwrap_or(curr_scan.started_at),
                    });
                }
            }
        }

        // Sort deterministically
        events.sort_by(|a, b| {
            let type_order_a = Self::event_type_order(a.event_type);
            let type_order_b = Self::event_type_order(b.event_type);

            type_order_a
                .cmp(&type_order_b)
                .then_with(|| a.fs_object_id.cmp(&b.fs_object_id))
                .then_with(|| a.path.cmp(&b.path))
                .then_with(|| a.old_path.cmp(&b.old_path))
        });

        Ok(events)
    }

    /// Fetches persisted temporal history report.
    pub fn get_temporal_history(
        conn: &Connection,
        scan_id_filter: Option<&str>,
        limit: usize,
    ) -> Result<TemporalHistoryReport, IndexStoreError> {
        let total_events: usize = if let Some(sid) = scan_id_filter {
            conn.query_row(
                "SELECT COUNT(*) FROM filesystem_events WHERE scan_id = ?1",
                params![sid],
                |r| r.get(0),
            )?
        } else {
            conn.query_row("SELECT COUNT(*) FROM filesystem_events", [], |r| r.get(0))?
        };

        let mut stmt = if scan_id_filter.is_some() {
            conn.prepare(
                "SELECT id, scan_id, baseline_scan_id, fs_object_id, event_type, path, old_path, size, mtime_sec, mtime_nsec, created_at
                 FROM filesystem_events WHERE scan_id = ?1 ORDER BY id ASC LIMIT ?2",
            )?
        } else {
            conn.prepare(
                "SELECT id, scan_id, baseline_scan_id, fs_object_id, event_type, path, old_path, size, mtime_sec, mtime_nsec, created_at
                 FROM filesystem_events ORDER BY id ASC LIMIT ?1",
            )?
        };

        let map_row = |row: &rusqlite::Row<'_>| -> rusqlite::Result<TemporalEvent> {
            let id: i64 = row.get(0)?;
            let scan_id: String = row.get(1)?;
            let baseline_scan_id: Option<String> = row.get(2)?;
            let fs_obj_id: i64 = row.get(3)?;
            let event_type_str: String = row.get(4)?;
            let path_str: String = row.get(5)?;
            let old_path_str: Option<String> = row.get(6)?;
            let size: i64 = row.get(7)?;
            let msec: i64 = row.get(8)?;
            let mnsec: i64 = row.get(9)?;
            let created_at: i64 = row.get(10)?;

            let event_type = match event_type_str.as_str() {
                "created" => TemporalEventType::Created,
                "modified" => TemporalEventType::Modified,
                "moved" => TemporalEventType::Moved,
                "removed" => TemporalEventType::Removed,
                "reappeared" => TemporalEventType::Reappeared,
                _ => TemporalEventType::Created,
            };

            Ok(TemporalEvent {
                id,
                scan_id,
                baseline_scan_id,
                fs_object_id: fs_obj_id as u64,
                event_type,
                path: PathBuf::from(path_str),
                old_path: old_path_str.map(PathBuf::from),
                size: size as u64,
                mtime_sec: msec,
                mtime_nsec: mnsec as u32,
                timestamp: created_at,
            })
        };

        let rows = if let Some(sid) = scan_id_filter {
            stmt.query_map(params![sid, limit as i64], map_row)?
        } else {
            stmt.query_map(params![limit as i64], map_row)?
        };

        let mut events = Vec::new();
        for r in rows {
            events.push(r?);
        }

        Ok(TemporalHistoryReport {
            limit,
            total_events,
            events,
        })
    }

    fn event_type_order(kind: TemporalEventType) -> u8 {
        match kind {
            TemporalEventType::Created => 1,
            TemporalEventType::Modified => 2,
            TemporalEventType::Moved => 3,
            TemporalEventType::Removed => 4,
            TemporalEventType::Reappeared => 5,
        }
    }

    fn get_scan_meta(
        conn: &Connection,
        scan_id: &str,
    ) -> Result<Option<ScanMeta>, IndexStoreError> {
        let mut stmt = conn.prepare(
            "SELECT id, target_path, started_at, completed_at, is_complete, error_count FROM scans WHERE id = ?",
        )?;
        let mut rows = stmt.query(params![scan_id])?;
        if let Some(row) = rows.next()? {
            let id: String = row.get(0)?;
            let target_path: String = row.get(1)?;
            let started_at: i64 = row.get(2)?;
            let completed_at: Option<i64> = row.get(3)?;
            let is_comp: i64 = row.get(4)?;
            let err_cnt: i64 = row.get(5)?;
            Ok(Some(ScanMeta {
                id,
                target_path,
                started_at,
                completed_at,
                is_complete: is_comp == 1,
                _error_count: err_cnt as usize,
            }))
        } else {
            Ok(None)
        }
    }

    fn load_report_objects(
        conn: &Connection,
        report: &ScanReport,
    ) -> HashMap<(u64, u64), ObservedObjectState> {
        let mut objects: HashMap<(u64, u64), ObservedObjectState> = HashMap::new();

        for entry in &report.entries {
            if entry.is_file {
                if let Some(id) = entry.identity {
                    let key = (id.device_id, id.inode_id);
                    let norm_p = normalize_path(&entry.path);

                    let existing_fs_id: u64 = conn
                        .query_row(
                            "SELECT id FROM fs_objects WHERE device_id = ? AND inode_id = ?",
                            params![id.device_id as i64, id.inode_id as i64],
                            |r| r.get(0),
                        )
                        .unwrap_or(0);

                    objects
                        .entry(key)
                        .and_modify(|obj| {
                            obj.paths.insert(norm_p.clone());
                            if norm_p < obj.min_path {
                                obj.min_path = norm_p.clone();
                            }
                        })
                        .or_insert_with(|| {
                            let mut paths = HashSet::new();
                            paths.insert(norm_p.clone());
                            ObservedObjectState {
                                fs_object_id: existing_fs_id,
                                _device_id: id.device_id,
                                _inode_id: id.inode_id,
                                size: entry.size,
                                mtime_sec: id.mtime_sec,
                                mtime_nsec: id.mtime_nsec,
                                paths,
                                min_path: norm_p,
                            }
                        });
                }
            }
        }

        objects
    }

    fn load_scan_objects(
        conn: &Connection,
        scan_id: &str,
    ) -> Result<HashMap<(u64, u64), ObservedObjectState>, IndexStoreError> {
        let mut stmt = conn.prepare(
            "SELECT o.fs_object_id, fo.device_id, fo.inode_id, p.raw_path,
                    COALESCE(
                        (SELECT e.size FROM filesystem_events e JOIN scans s ON e.scan_id = s.id
                         WHERE e.fs_object_id = o.fs_object_id AND s.completed_at <= cur_s.completed_at
                         ORDER BY s.completed_at DESC, e.id DESC LIMIT 1),
                        v.size
                    ) as size,
                    COALESCE(
                        (SELECT e.mtime_sec FROM filesystem_events e JOIN scans s ON e.scan_id = s.id
                         WHERE e.fs_object_id = o.fs_object_id AND s.completed_at <= cur_s.completed_at
                         ORDER BY s.completed_at DESC, e.id DESC LIMIT 1),
                        v.mtime_sec
                    ) as mtime_sec,
                    COALESCE(
                        (SELECT e.mtime_nsec FROM filesystem_events e JOIN scans s ON e.scan_id = s.id
                         WHERE e.fs_object_id = o.fs_object_id AND s.completed_at <= cur_s.completed_at
                         ORDER BY s.completed_at DESC, e.id DESC LIMIT 1),
                        v.mtime_nsec
                    ) as mtime_nsec
             FROM scan_observations o
             JOIN scans cur_s ON cur_s.id = ?1
             JOIN file_paths p ON o.path_id = p.id
             JOIN fs_objects fo ON o.fs_object_id = fo.id
             JOIN file_version_states v ON o.fs_object_id = v.fs_object_id
             WHERE o.scan_id = ?1",
        )?;

        let rows = stmt.query_map(params![scan_id], |row| {
            let fs_obj_id: i64 = row.get(0)?;
            let dev_id: i64 = row.get(1)?;
            let ino_id: i64 = row.get(2)?;
            let raw_path: String = row.get(3)?;
            let size: i64 = row.get(4)?;
            let msec: i64 = row.get(5)?;
            let mnsec: i64 = row.get(6)?;
            Ok((
                fs_obj_id as u64,
                dev_id as u64,
                ino_id as u64,
                PathBuf::from(raw_path),
                size as u64,
                msec,
                mnsec as u32,
            ))
        })?;

        let mut objects: HashMap<(u64, u64), ObservedObjectState> = HashMap::new();

        for r_res in rows {
            let (fs_id, dev, ino, path, size, msec, mnsec) = r_res?;
            let key = (dev, ino);
            objects
                .entry(key)
                .and_modify(|obj| {
                    obj.paths.insert(path.clone());
                    if path < obj.min_path {
                        obj.min_path = path.clone();
                    }
                })
                .or_insert_with(|| {
                    let mut paths = HashSet::new();
                    paths.insert(path.clone());
                    ObservedObjectState {
                        fs_object_id: fs_id,
                        _device_id: dev,
                        _inode_id: ino,
                        size,
                        mtime_sec: msec,
                        mtime_nsec: mnsec,
                        paths,
                        min_path: path,
                    }
                });
        }

        Ok(objects)
    }

    fn find_last_complete_scan_with_object(
        conn: &Connection,
        target_path: &str,
        before_scan_id: Option<&str>,
        current_scan_id: &str,
        dev_id: u64,
        ino_id: u64,
    ) -> Result<Option<(String, PathBuf)>, IndexStoreError> {
        let mut sql = String::from(
            "SELECT s.id, p.raw_path
             FROM scan_observations o
             JOIN scans s ON o.scan_id = s.id
             JOIN fs_objects fo ON o.fs_object_id = fo.id
             JOIN file_paths p ON o.path_id = p.id
             WHERE s.target_path = ? AND s.is_complete = 1 AND s.id != ? AND fo.device_id = ? AND fo.inode_id = ?",
        );

        if before_scan_id.is_some() {
            sql.push_str(" AND s.completed_at < (SELECT completed_at FROM scans WHERE id = ?)");
        }

        sql.push_str(" ORDER BY s.completed_at DESC, s.started_at DESC LIMIT 1");

        let mut stmt = conn.prepare(&sql)?;

        let mut rows = if let Some(b_id) = before_scan_id {
            stmt.query(params![
                target_path,
                current_scan_id,
                dev_id as i64,
                ino_id as i64,
                b_id
            ])?
        } else {
            stmt.query(params![
                target_path,
                current_scan_id,
                dev_id as i64,
                ino_id as i64
            ])?
        };

        if let Some(row) = rows.next()? {
            let scan_id: String = row.get(0)?;
            let raw_path: String = row.get(1)?;
            Ok(Some((scan_id, PathBuf::from(raw_path))))
        } else {
            Ok(None)
        }
    }
}
