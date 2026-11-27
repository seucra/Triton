use crate::identity::ContentIdentityEngine;
use crate::index::IndexStoreError;
use crate::scanner::SingleThreadedScanner;
use rusqlite::{params, Connection};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::time::Instant;
use triton_core::{normalize_path, FileMetadataExt, FsChangeEvent, RealTimeSyncStats, WatchConfig};

/// Pending lifecycle state for a path during event debouncing.
#[derive(Debug, Clone, PartialEq, Eq)]
enum PendingPathState {
    Created,
    Modified,
    Removed,
    RenamedFrom(PathBuf),
}

/// Event debouncer and coalescing buffer for rapid filesystem notifications.
#[derive(Debug, Default)]
pub struct EventDebouncer {
    pending: BTreeMap<PathBuf, PendingPathState>,
    total_received: usize,
}

impl EventDebouncer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Pushes an incoming filesystem event into the debouncing buffer, coalescing consecutive events.
    pub fn push(&mut self, event: FsChangeEvent) {
        self.total_received += 1;
        match event {
            FsChangeEvent::Created(path) => {
                let norm = normalize_path(&path);
                match self.pending.get(&norm) {
                    Some(PendingPathState::Removed) => {
                        self.pending.insert(norm, PendingPathState::Modified);
                    }
                    _ => {
                        self.pending.insert(norm, PendingPathState::Created);
                    }
                }
            }

            FsChangeEvent::Modified(path) => {
                let norm = normalize_path(&path);
                match self.pending.get(&norm) {
                    Some(PendingPathState::Created) => {
                        // Keep as Created
                    }
                    _ => {
                        self.pending.insert(norm, PendingPathState::Modified);
                    }
                }
            }

            FsChangeEvent::Removed(path) => {
                let norm = normalize_path(&path);
                match self.pending.remove(&norm) {
                    Some(PendingPathState::Created) => {
                        // Created and removed in the same debounce window -> cancel out!
                    }
                    Some(PendingPathState::RenamedFrom(orig)) => {
                        self.pending.insert(orig, PendingPathState::Removed);
                    }
                    _ => {
                        self.pending.insert(norm, PendingPathState::Removed);
                    }
                }
            }

            FsChangeEvent::Renamed { from, to } => {
                let norm_from = normalize_path(&from);
                let norm_to = normalize_path(&to);

                match self.pending.remove(&norm_from) {
                    Some(PendingPathState::Created) => {
                        self.pending.insert(norm_to, PendingPathState::Created);
                    }
                    Some(PendingPathState::RenamedFrom(orig)) => {
                        self.pending
                            .insert(norm_to, PendingPathState::RenamedFrom(orig));
                    }
                    _ => {
                        self.pending
                            .insert(norm_to, PendingPathState::RenamedFrom(norm_from));
                    }
                }
            }
        }
    }

    /// Drains all coalesced events from the buffer.
    pub fn drain(&mut self) -> (usize, Vec<FsChangeEvent>) {
        let raw_count = self.total_received;
        self.total_received = 0;

        let mut events = Vec::new();
        for (path, state) in std::mem::take(&mut self.pending) {
            match state {
                PendingPathState::Created => events.push(FsChangeEvent::Created(path)),
                PendingPathState::Modified => events.push(FsChangeEvent::Modified(path)),
                PendingPathState::Removed => events.push(FsChangeEvent::Removed(path)),
                PendingPathState::RenamedFrom(from) => {
                    events.push(FsChangeEvent::Renamed { from, to: path })
                }
            }
        }

        // Sort events deterministically: primary_path ASC
        events.sort_by(|a, b| a.primary_path().cmp(b.primary_path()));

        (raw_count, events)
    }

    /// Returns the number of currently buffered unique paths.
    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }
}

/// Real-time Index Synchronizer.
///
/// Applies coalesced filesystem changes incrementally directly to SQLite tables.
pub struct RealTimeIndexer;

impl RealTimeIndexer {
    /// Applies a batch of filesystem change events incrementally to the SQLite index.
    pub fn apply_changes(
        conn: &mut Connection,
        changes: &[FsChangeEvent],
        recompute_fingerprints: bool,
    ) -> Result<RealTimeSyncStats, IndexStoreError> {
        let start = Instant::now();
        let mut stats = RealTimeSyncStats {
            events_received: changes.len(),
            events_coalesced: changes.len(),
            ..Default::default()
        };

        let now_ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);

        let tx = conn.transaction()?;

        // Ensure the synthetic scan entry exists for foreign-key integrity in filesystem_events
        tx.execute(
            "INSERT INTO scans (id, target_path, started_at, completed_at, is_complete, error_count)
             VALUES ('realtime-watch', 'realtime://fs-watch', ?1, ?1, 1, 0)
             ON CONFLICT(id) DO UPDATE SET completed_at = excluded.completed_at",
            params![now_ts],
        )?;

        for change in changes {
            match change {
                FsChangeEvent::Created(path) => {
                    if let Ok(meta) = fs::symlink_metadata(path) {
                        if meta.is_file() {
                            let identity = meta.extract_identity();
                            let mode = meta.extract_mode();
                            let size = meta.len() as i64;
                            let norm_path = normalize_path(path);
                            let raw_str = norm_path.to_string_lossy().to_string();

                            // 1. Upsert fs_objects
                            tx.execute(
                                "INSERT INTO fs_objects (device_id, inode_id) VALUES (?, ?)
                                 ON CONFLICT(device_id, inode_id) DO NOTHING",
                                params![identity.device_id as i64, identity.inode_id as i64],
                            )?;

                            let fs_obj_id: i64 = tx.query_row(
                                "SELECT id FROM fs_objects WHERE device_id = ? AND inode_id = ?",
                                params![identity.device_id as i64, identity.inode_id as i64],
                                |r| r.get(0),
                            )?;

                            // 2. Upsert file_paths
                            let parent_dir = norm_path
                                .parent()
                                .map(|p| p.to_string_lossy().to_string())
                                .unwrap_or_default();
                            let filename = norm_path
                                .file_name()
                                .map(|f| f.to_string_lossy().to_string())
                                .unwrap_or_default();
                            let extension = norm_path
                                .extension()
                                .map(|e| e.to_string_lossy().to_string());

                            tx.execute(
                                "INSERT INTO file_paths (fs_object_id, raw_path, normalized_path, parent_dir, filename, extension, is_symlink)
                                 VALUES (?, ?, ?, ?, ?, ?, 0)
                                 ON CONFLICT(raw_path) DO UPDATE SET fs_object_id = excluded.fs_object_id",
                                params![fs_obj_id, raw_str, raw_str, parent_dir, filename, extension],
                            )?;

                            // 3. Upsert file_version_states
                            tx.execute(
                                "INSERT INTO file_version_states (fs_object_id, size, mtime_sec, mtime_nsec, mode, is_file, is_dir, is_symlink, updated_at)
                                 VALUES (?, ?, ?, ?, ?, 1, 0, 0, ?)
                                 ON CONFLICT(fs_object_id) DO UPDATE SET
                                    size = excluded.size,
                                    mtime_sec = excluded.mtime_sec,
                                    mtime_nsec = excluded.mtime_nsec,
                                    mode = excluded.mode,
                                    updated_at = excluded.updated_at",
                                params![
                                    fs_obj_id,
                                    size,
                                    identity.mtime_sec,
                                    identity.mtime_nsec as i64,
                                    mode as i64,
                                    now_ts
                                ],
                            )?;

                            // 4. Compute & persist fingerprints if enabled
                            if recompute_fingerprints && size >= 0 {
                                if let Ok(bundle) =
                                    ContentIdentityEngine::compute_bundle(path, size as u64)
                                {
                                    tx.execute(
                                        "INSERT INTO file_fingerprints (fs_object_id, quick_hash, sampled_hash, blake3_hash, size, mtime_sec, mtime_nsec, updated_at)
                                         VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                                         ON CONFLICT(fs_object_id) DO UPDATE SET
                                            quick_hash = excluded.quick_hash,
                                            sampled_hash = excluded.sampled_hash,
                                            blake3_hash = excluded.blake3_hash,
                                            size = excluded.size,
                                            mtime_sec = excluded.mtime_sec,
                                            mtime_nsec = excluded.mtime_nsec,
                                            updated_at = excluded.updated_at",
                                        params![
                                            fs_obj_id,
                                            bundle.quick.0.to_be_bytes().as_slice(),
                                            bundle.sampled.0.to_be_bytes().as_slice(),
                                            bundle.full.as_bytes().as_slice(),
                                            size,
                                            identity.mtime_sec,
                                            identity.mtime_nsec as i64,
                                            now_ts
                                        ],
                                    )?;
                                    stats.fingerprints_updated += 1;
                                }
                            }

                            // 5. Log temporal event
                            tx.execute(
                                "INSERT INTO filesystem_events (scan_id, fs_object_id, event_type, path, size, mtime_sec, mtime_nsec, created_at)
                                 VALUES ('realtime-watch', ?, 'created', ?, ?, ?, ?, ?)",
                                params![
                                    fs_obj_id,
                                    raw_str,
                                    size,
                                    identity.mtime_sec,
                                    identity.mtime_nsec as i64,
                                    now_ts
                                ],
                            )?;

                            stats.files_created += 1;
                        }
                    }
                }

                FsChangeEvent::Modified(path) => {
                    let norm_path = normalize_path(path);
                    let raw_str = norm_path.to_string_lossy().to_string();

                    if let Ok(meta) = fs::symlink_metadata(path) {
                        if meta.is_file() {
                            let identity = meta.extract_identity();
                            let mode = meta.extract_mode();
                            let size = meta.len() as i64;

                            let fs_obj_id: Option<i64> = tx
                                .query_row(
                                    "SELECT fs_object_id FROM file_paths WHERE raw_path = ?1",
                                    params![raw_str],
                                    |r| r.get(0),
                                )
                                .ok();

                            if let Some(obj_id) = fs_obj_id {
                                tx.execute(
                                    "UPDATE file_version_states SET size = ?, mtime_sec = ?, mtime_nsec = ?, mode = ?, updated_at = ?
                                     WHERE fs_object_id = ?",
                                    params![
                                        size,
                                        identity.mtime_sec,
                                        identity.mtime_nsec as i64,
                                        mode as i64,
                                        now_ts,
                                        obj_id
                                    ],
                                )?;

                                // Invalidate artifact / similarity caches
                                tx.execute(
                                    "DELETE FROM file_artifact_classifications WHERE fs_object_id = ?",
                                    params![obj_id],
                                )?;
                                tx.execute(
                                    "DELETE FROM file_similarity_fingerprints WHERE fs_object_id = ?",
                                    params![obj_id],
                                )?;

                                if recompute_fingerprints {
                                    if let Ok(bundle) =
                                        ContentIdentityEngine::compute_bundle(path, size as u64)
                                    {
                                        tx.execute(
                                            "INSERT INTO file_fingerprints (fs_object_id, quick_hash, sampled_hash, blake3_hash, size, mtime_sec, mtime_nsec, updated_at)
                                             VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                                             ON CONFLICT(fs_object_id) DO UPDATE SET
                                                quick_hash = excluded.quick_hash,
                                                sampled_hash = excluded.sampled_hash,
                                                blake3_hash = excluded.blake3_hash,
                                                size = excluded.size,
                                                mtime_sec = excluded.mtime_sec,
                                                mtime_nsec = excluded.mtime_nsec,
                                                updated_at = excluded.updated_at",
                                            params![
                                                obj_id,
                                                bundle.quick.0.to_be_bytes().as_slice(),
                                                bundle.sampled.0.to_be_bytes().as_slice(),
                                                bundle.full.as_bytes().as_slice(),
                                                size,
                                                identity.mtime_sec,
                                                identity.mtime_nsec as i64,
                                                now_ts
                                            ],
                                        )?;
                                        stats.fingerprints_updated += 1;
                                    }
                                }

                                tx.execute(
                                    "INSERT INTO filesystem_events (scan_id, fs_object_id, event_type, path, size, mtime_sec, mtime_nsec, created_at)
                                     VALUES ('realtime-watch', ?, 'modified', ?, ?, ?, ?, ?)",
                                    params![
                                        obj_id,
                                        raw_str,
                                        size,
                                        identity.mtime_sec,
                                        identity.mtime_nsec as i64,
                                        now_ts
                                    ],
                                )?;

                                stats.files_modified += 1;
                            }
                        }
                    }
                }

                FsChangeEvent::Removed(path) => {
                    let norm_path = normalize_path(path);
                    let raw_str = norm_path.to_string_lossy().to_string();

                    let found_info: Option<(i64, i64, i64, i64, i64)> = tx
                        .query_row(
                            "SELECT p.id, p.fs_object_id, v.size, v.mtime_sec, v.mtime_nsec
                             FROM file_paths p
                             JOIN file_version_states v ON p.fs_object_id = v.fs_object_id
                             WHERE p.raw_path = ?1",
                            params![raw_str],
                            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
                        )
                        .ok();

                    if let Some((path_id, fs_obj_id, size, mtime_sec, mtime_nsec)) = found_info {
                        tx.execute("DELETE FROM file_paths WHERE id = ?", params![path_id])?;

                        // Check remaining links for fs_object_id
                        let remaining_links: i64 = tx.query_row(
                            "SELECT COUNT(*) FROM file_paths WHERE fs_object_id = ?",
                            params![fs_obj_id],
                            |r| r.get(0),
                        )?;

                        if remaining_links == 0 {
                            tx.execute(
                                "DELETE FROM file_version_states WHERE fs_object_id = ?",
                                params![fs_obj_id],
                            )?;
                            tx.execute(
                                "DELETE FROM file_fingerprints WHERE fs_object_id = ?",
                                params![fs_obj_id],
                            )?;
                            tx.execute(
                                "DELETE FROM file_artifact_classifications WHERE fs_object_id = ?",
                                params![fs_obj_id],
                            )?;
                            tx.execute(
                                "DELETE FROM file_similarity_fingerprints WHERE fs_object_id = ?",
                                params![fs_obj_id],
                            )?;
                            tx.execute(
                                "DELETE FROM project_members WHERE fs_object_id = ?",
                                params![fs_obj_id],
                            )?;
                        }

                        tx.execute(
                            "INSERT INTO filesystem_events (scan_id, fs_object_id, event_type, path, size, mtime_sec, mtime_nsec, created_at)
                             VALUES ('realtime-watch', ?, 'removed', ?, ?, ?, ?, ?)",
                            params![fs_obj_id, raw_str, size, mtime_sec, mtime_nsec, now_ts],
                        )?;

                        stats.files_removed += 1;
                    }
                }

                FsChangeEvent::Renamed { from, to } => {
                    let norm_from = normalize_path(from);
                    let norm_to = normalize_path(to);
                    let from_str = norm_from.to_string_lossy().to_string();
                    let to_str = norm_to.to_string_lossy().to_string();

                    let found_info: Option<(i64, i64, i64, i64, i64)> = tx
                        .query_row(
                            "SELECT p.id, p.fs_object_id, v.size, v.mtime_sec, v.mtime_nsec
                             FROM file_paths p
                             JOIN file_version_states v ON p.fs_object_id = v.fs_object_id
                             WHERE p.raw_path = ?1",
                            params![from_str],
                            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
                        )
                        .ok();

                    if let Some((path_id, fs_obj_id, size, mtime_sec, mtime_nsec)) = found_info {
                        let parent_dir = norm_to
                            .parent()
                            .map(|p| p.to_string_lossy().to_string())
                            .unwrap_or_default();
                        let filename = norm_to
                            .file_name()
                            .map(|f| f.to_string_lossy().to_string())
                            .unwrap_or_default();
                        let extension =
                            norm_to.extension().map(|e| e.to_string_lossy().to_string());

                        tx.execute(
                            "UPDATE file_paths SET raw_path = ?, normalized_path = ?, parent_dir = ?, filename = ?, extension = ?
                             WHERE id = ?",
                            params![to_str, to_str, parent_dir, filename, extension, path_id],
                        )?;

                        tx.execute(
                            "INSERT INTO filesystem_events (scan_id, fs_object_id, event_type, path, old_path, size, mtime_sec, mtime_nsec, created_at)
                             VALUES ('realtime-watch', ?, 'moved', ?, ?, ?, ?, ?, ?)",
                            params![
                                fs_obj_id,
                                to_str,
                                from_str,
                                size,
                                mtime_sec,
                                mtime_nsec,
                                now_ts
                            ],
                        )?;

                        stats.files_renamed += 1;
                    }
                }
            }
        }

        tx.commit()?;
        stats.elapsed_millis = start.elapsed().as_millis() as u64;
        Ok(stats)
    }
}

/// Real-Time Watch Engine controller managing debounce buffer, filesystem scanning, and incremental index synchronization.
pub struct WatchEngine {
    config: WatchConfig,
    debouncer: EventDebouncer,
}

impl WatchEngine {
    /// Constructs a new WatchEngine with the given configuration.
    pub fn new(config: WatchConfig) -> Self {
        Self {
            config,
            debouncer: EventDebouncer::new(),
        }
    }

    /// Returns a reference to the active configuration.
    pub fn config(&self) -> &WatchConfig {
        &self.config
    }

    /// Queues an individual change event into the debouncing buffer.
    pub fn queue_change(&mut self, event: FsChangeEvent) {
        self.debouncer.push(event);
    }

    /// Flushes all debounced changes and synchronizes them to the SQLite index.
    pub fn flush_sync(
        &mut self,
        conn: &mut Connection,
    ) -> Result<RealTimeSyncStats, IndexStoreError> {
        let (raw_count, coalesced) = self.debouncer.drain();
        if coalesced.is_empty() {
            return Ok(RealTimeSyncStats::default());
        }

        let mut stats =
            RealTimeIndexer::apply_changes(conn, &coalesced, self.config.recompute_fingerprints)?;
        stats.events_received = raw_count;
        stats.events_coalesced = coalesced.len();
        Ok(stats)
    }

    /// Performs an efficient metadata-based scan of the watched root path, detecting created, modified,
    /// and deleted files without full re-scans, and synchronizes changes to SQLite.
    pub fn scan_and_sync(
        &mut self,
        conn: &mut Connection,
    ) -> Result<RealTimeSyncStats, IndexStoreError> {
        let root = &self.config.root_path;
        if !root.exists() {
            return Ok(RealTimeSyncStats::default());
        }

        // 1. Query indexed paths and version states under root
        let root_norm = normalize_path(root);
        let _root_str = root_norm.to_string_lossy().to_string();

        let mut stmt = conn.prepare(
            "SELECT p.raw_path, v.size, v.mtime_sec, v.mtime_nsec
             FROM file_paths p
             JOIN file_version_states v ON p.fs_object_id = v.fs_object_id
             WHERE v.is_file = 1",
        )?;

        let db_rows = stmt.query_map([], |r| {
            let path_str: String = r.get(0)?;
            let size: i64 = r.get(1)?;
            let mtime_sec: i64 = r.get(2)?;
            let mtime_nsec: i64 = r.get(3)?;
            Ok((
                PathBuf::from(path_str),
                (size as u64, mtime_sec, mtime_nsec as u32),
            ))
        })?;

        let mut indexed_files: HashMap<PathBuf, (u64, i64, u32)> = HashMap::new();
        for r in db_rows {
            let (path, meta) = r?;
            if path.starts_with(&root_norm) {
                indexed_files.insert(path, meta);
            }
        }
        drop(stmt);

        // 2. Scan disk files (metadata stat traversal)
        let disk_report =
            SingleThreadedScanner::scan_report(root).map_err(|e| IndexStoreError::OpenFailed {
                path: root.to_path_buf(),
                source: rusqlite::Error::ToSqlConversionFailure(Box::new(e)),
            })?;

        let mut seen_on_disk: HashSet<PathBuf> = HashSet::new();

        for entry in disk_report.entries {
            if entry.is_file {
                let norm = normalize_path(&entry.path);
                seen_on_disk.insert(norm.clone());

                if let Some(id) = entry.identity {
                    match indexed_files.get(&norm) {
                        Some(&(db_size, db_msec, db_mnsec)) => {
                            if entry.size != db_size
                                || id.mtime_sec != db_msec
                                || id.mtime_nsec != db_mnsec
                            {
                                self.debouncer.push(FsChangeEvent::Modified(entry.path));
                            }
                        }
                        None => {
                            self.debouncer.push(FsChangeEvent::Created(entry.path));
                        }
                    }
                }
            }
        }

        // 3. Detect removed files (in DB but not on disk)
        for db_path in indexed_files.keys() {
            if !seen_on_disk.contains(db_path) {
                self.debouncer.push(FsChangeEvent::Removed(db_path.clone()));
            }
        }

        // 4. Flush and apply detected changes
        self.flush_sync(conn)
    }

    /// Executes a single synchronization step.
    pub fn step(&mut self, conn: &mut Connection) -> Result<RealTimeSyncStats, IndexStoreError> {
        self.scan_and_sync(conn)
    }
}
