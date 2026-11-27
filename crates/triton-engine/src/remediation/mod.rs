use crate::index::IndexStoreError;
use crate::recommendation::RecommendationEngine;
use rusqlite::{params, Connection};
use std::collections::HashSet;
use std::fs::{self, FileTimes};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{Duration, UNIX_EPOCH};
use thiserror::Error;
use triton_core::{
    normalize_path, BlockedActionItem, DecisionRisk, Recommendation, RecommendationConfidence,
    RemediationActionItem, RemediationActionKind, RemediationExecutionReport,
    RemediationJournalEntry, RemediationPlan, RemediationStatus, RestoreReport,
};

/// Error types for remediation and restore operations.
#[derive(Error, Debug)]
pub enum RemediationError {
    #[error("Unconfirmed execution: remediation plan '{0}' requires explicit confirmation")]
    UnconfirmedExecution(String),

    #[error("Action blocked for '{path}': file is protected with risk '{risk:?}' ({reason})")]
    ActionBlocked {
        path: PathBuf,
        risk: DecisionRisk,
        reason: String,
    },

    #[error("Target file missing at '{0}'")]
    TargetMissing(PathBuf),

    #[error("File modified concurrently at '{0}' (hash mismatch)")]
    ConcurrentModification(PathBuf),

    #[error("Restore collision at '{0}': destination file already exists")]
    RestoreCollision(PathBuf),

    #[error("Quarantine file missing at '{0}'")]
    QuarantineFileMissing(PathBuf),

    #[error("Integrity check failed for '{path}': expected hash {expected}, got {actual}")]
    IntegrityCheckFailed {
        path: PathBuf,
        expected: String,
        actual: String,
    },

    #[error("Operation '{0}' not found in journal")]
    OperationNotFound(String),

    #[error("I/O error at '{path}': {source}")]
    IoError {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("Database error: {0}")]
    DatabaseError(#[from] rusqlite::Error),

    #[error("Index store error: {0}")]
    IndexStoreError(#[from] IndexStoreError),
}

/// Safe Remediation, Quarantine, and Restore Engine.
pub struct RemediationEngine;

impl RemediationEngine {
    /// Creates a deterministic, dry-run remediation plan from recommendations without mutating filesystem state.
    pub fn create_plan(
        _conn: &Connection,
        quarantine_dir: &Path,
        recommendations: &[Recommendation],
        default_action: RemediationActionKind,
    ) -> Result<RemediationPlan, RemediationError> {
        let plan_id = uuid::Uuid::new_v4().to_string();
        let now_ts = std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);

        let mut proposed_actions = Vec::new();
        let mut blocked_actions = Vec::new();
        let mut accounted_fs_objects = HashSet::new();
        let mut total_reclaimable_bytes = 0u64;

        for rec in recommendations {
            let normalized_target = normalize_path(&rec.target);

            // Safety Guard 1: Never touch DO_NOT_TOUCH items
            if rec.risk == DecisionRisk::DoNotTouch {
                blocked_actions.push(BlockedActionItem {
                    target_path: normalized_target,
                    reason: format!("File has risk DO_NOT_TOUCH: {}", rec.reason),
                    risk: DecisionRisk::DoNotTouch,
                });
                continue;
            }

            // Safety Guard 2: Never touch sensitive files
            if RecommendationEngine::is_sensitive_path(&rec.target) {
                blocked_actions.push(BlockedActionItem {
                    target_path: normalized_target,
                    reason: "File is a sensitive project or version control path".to_string(),
                    risk: DecisionRisk::DoNotTouch,
                });
                continue;
            }

            // Safety Guard 3: Verify target exists as a regular non-symlink file on disk
            match fs::symlink_metadata(&rec.target) {
                Ok(m) if m.is_file() && !m.file_type().is_symlink() => {}
                Ok(_) => {
                    blocked_actions.push(BlockedActionItem {
                        target_path: normalized_target,
                        reason: "Target is a symlink or non-regular file".to_string(),
                        risk: rec.risk,
                    });
                    continue;
                }
                Err(_) => {
                    blocked_actions.push(BlockedActionItem {
                        target_path: normalized_target,
                        reason: "Target file does not exist on disk".to_string(),
                        risk: rec.risk,
                    });
                    continue;
                }
            }

            // Action selection: if candidate is exact duplicate with preserved path and DeduplicateHardlink is selected
            let action_kind = match default_action {
                RemediationActionKind::DeduplicateHardlink => {
                    if rec.evidence.preserved_path.is_some() {
                        RemediationActionKind::DeduplicateHardlink
                    } else {
                        RemediationActionKind::Quarantine
                    }
                }
                other => other,
            };

            // Deduplicate reclaimable bytes by physical object
            if !accounted_fs_objects.contains(&rec.evidence.fs_object_id) {
                accounted_fs_objects.insert(rec.evidence.fs_object_id);
                total_reclaimable_bytes += rec.estimated_reclaimable_bytes;
            }

            proposed_actions.push(RemediationActionItem {
                target_path: normalized_target,
                fs_object_id: rec.evidence.fs_object_id,
                action_kind,
                estimated_reclaimable_bytes: rec.estimated_reclaimable_bytes,
                risk: rec.risk,
                confidence: rec.confidence,
                reason: rec.reason.clone(),
                target_preserved_path: rec.evidence.preserved_path.clone(),
            });
        }

        // Sort proposed actions deterministically by target path ASC
        proposed_actions.sort_by(|a, b| a.target_path.cmp(&b.target_path));
        blocked_actions.sort_by(|a, b| a.target_path.cmp(&b.target_path));

        let total_proposed_files = proposed_actions.len();
        let total_blocked_files = blocked_actions.len();

        Ok(RemediationPlan {
            plan_id,
            created_at: now_ts,
            quarantine_directory: normalize_path(quarantine_dir),
            proposed_actions,
            blocked_actions,
            total_proposed_files,
            total_blocked_files,
            total_reclaimable_bytes,
            is_dry_run: true,
        })
    }

    /// Creates a remediation plan for a list of target paths.
    pub fn create_plan_for_paths(
        conn: &Connection,
        quarantine_dir: &Path,
        paths: &[PathBuf],
        default_action: RemediationActionKind,
    ) -> Result<RemediationPlan, RemediationError> {
        let mut recs = Vec::new();
        for path in paths {
            let normalized = normalize_path(path);
            let filter = triton_core::RecommendationFilter {
                scope_path: Some(normalized.clone()),
                ..Default::default()
            };
            let rep = RecommendationEngine::generate_recommendations(conn, Some(&filter))?;
            if let Some(r) = rep
                .recommendations
                .into_iter()
                .find(|r| r.target == normalized)
            {
                recs.push(r);
            } else {
                // Synthesize fallback recommendation for explicitly requested path
                let fs_obj_id: u64 = conn
                    .query_row(
                        "SELECT p.fs_object_id FROM file_paths p WHERE p.raw_path = ?1",
                        params![path.to_string_lossy().to_string()],
                        |row| row.get::<_, i64>(0).map(|id| id as u64),
                    )
                    .unwrap_or(0);

                let is_sensitive = RecommendationEngine::is_sensitive_path(path);
                recs.push(Recommendation {
                    target: normalized,
                    category: triton_core::RecommendationCategory::ImportantFile,
                    reason: "User specified target path".to_string(),
                    evidence: triton_core::RecommendationEvidence {
                        fs_object_id: fs_obj_id,
                        file_size: path.metadata().map(|m| m.len()).unwrap_or(0),
                        is_hardlink: false,
                        facts: vec!["Path explicitly submitted by user".to_string()],
                        ..Default::default()
                    },
                    estimated_reclaimable_bytes: path.metadata().map(|m| m.len()).unwrap_or(0),
                    confidence: RecommendationConfidence::Medium,
                    risk: if is_sensitive {
                        DecisionRisk::DoNotTouch
                    } else {
                        DecisionRisk::ReviewRequired
                    },
                });
            }
        }

        Self::create_plan(conn, quarantine_dir, &recs, default_action)
    }

    /// Executes an approved remediation plan with explicit user confirmation.
    pub fn execute_plan(
        conn: &mut Connection,
        plan: &RemediationPlan,
        confirmed: bool,
    ) -> Result<RemediationExecutionReport, RemediationError> {
        if !confirmed {
            return Err(RemediationError::UnconfirmedExecution(plan.plan_id.clone()));
        }

        let operation_id = plan.plan_id.clone();
        let op_quarantine_dir = plan.quarantine_directory.join(&operation_id);

        let now_ts = std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);

        let mut successful_actions = 0;
        let mut failed_actions = 0;
        let mut reclaimed_bytes = 0u64;
        let mut journal_entries = Vec::new();

        let tx = conn.transaction()?;

        for action in &plan.proposed_actions {
            // Strict Invariant: DO_NOT_TOUCH or sensitive files must never be modified
            if action.risk == DecisionRisk::DoNotTouch
                || RecommendationEngine::is_sensitive_path(&action.target_path)
            {
                failed_actions += 1;
                continue;
            }

            // Extract file metadata without following symlinks (prevents symlink TOCTOU attacks)
            let meta = match fs::symlink_metadata(&action.target_path) {
                Ok(m) if m.is_file() && !m.file_type().is_symlink() => m,
                Ok(_) | Err(_) => {
                    failed_actions += 1;
                    continue;
                }
            };

            let file_size = meta.len();
            let mode = {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::MetadataExt;
                    meta.mode()
                }
                #[cfg(not(unix))]
                {
                    0o644
                }
            };

            let (mtime_sec, mtime_nsec) = match meta.modified() {
                Ok(t) => {
                    let d = t.duration_since(UNIX_EPOCH).unwrap_or_default();
                    (d.as_secs() as i64, d.subsec_nanos())
                }
                Err(_) => (0i64, 0u32),
            };

            let content_hash = match Self::hash_file(&action.target_path) {
                Ok(h) => h,
                Err(_) => {
                    failed_actions += 1;
                    continue;
                }
            };

            let mut quarantine_path = None;
            let mut status = RemediationStatus::Failed;
            let mut error_msg = None;

            match action.action_kind {
                RemediationActionKind::Quarantine => {
                    let filename = format!(
                        "{}_{}",
                        action.fs_object_id,
                        action
                            .target_path
                            .file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                    );
                    let q_dst = op_quarantine_dir.join(&filename);

                    match Self::move_file_safely(&action.target_path, &q_dst) {
                        Ok(()) => {
                            quarantine_path = Some(q_dst);
                            status = RemediationStatus::Quarantined;
                            successful_actions += 1;
                            reclaimed_bytes += action.estimated_reclaimable_bytes;
                        }
                        Err(e) => {
                            failed_actions += 1;
                            error_msg = Some(e.to_string());
                        }
                    }
                }

                RemediationActionKind::DeduplicateHardlink => {
                    if let Some(ref preserved) = action.target_preserved_path {
                        let filename = format!(
                            "dedup_{}_{}",
                            action.fs_object_id,
                            action
                                .target_path
                                .file_name()
                                .unwrap_or_default()
                                .to_string_lossy()
                        );
                        let q_dst = op_quarantine_dir.join(&filename);

                        // Move original copy to quarantine first (safe rollback)
                        match Self::move_file_safely(&action.target_path, &q_dst) {
                            Ok(()) => {
                                // Create hardlink to preserved canonical file
                                match fs::hard_link(preserved, &action.target_path) {
                                    Ok(()) => {
                                        quarantine_path = Some(q_dst);
                                        status = RemediationStatus::Deduplicated;
                                        successful_actions += 1;
                                        reclaimed_bytes += action.estimated_reclaimable_bytes;
                                    }
                                    Err(e) => {
                                        // Rollback move
                                        let _ = Self::move_file_safely(&q_dst, &action.target_path);
                                        failed_actions += 1;
                                        error_msg = Some(e.to_string());
                                    }
                                }
                            }
                            Err(e) => {
                                failed_actions += 1;
                                error_msg = Some(e.to_string());
                            }
                        }
                    } else {
                        failed_actions += 1;
                        error_msg = Some(
                            "No preserved path available for hardlink deduplication".to_string(),
                        );
                    }
                }

                RemediationActionKind::HardDelete => match fs::remove_file(&action.target_path) {
                    Ok(()) => {
                        status = RemediationStatus::Deleted;
                        successful_actions += 1;
                        reclaimed_bytes += action.estimated_reclaimable_bytes;
                    }
                    Err(e) => {
                        failed_actions += 1;
                        error_msg = Some(e.to_string());
                    }
                },

                RemediationActionKind::Restore => {
                    failed_actions += 1;
                    error_msg =
                        Some("Restore action must be executed through restore API".to_string());
                }
            }

            let q_str = quarantine_path
                .as_ref()
                .map(|p| p.to_string_lossy().to_string());

            tx.execute(
                "INSERT INTO remediation_journal (
                    operation_id, action_type, fs_object_id, original_path, quarantine_path,
                    file_size, content_hash, mode, mtime_sec, mtime_nsec, status, error_message, created_at
                 ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                params![
                    operation_id,
                    action.action_kind.to_string(),
                    action.fs_object_id as i64,
                    action.target_path.to_string_lossy().to_string(),
                    q_str,
                    file_size as i64,
                    content_hash,
                    mode as i64,
                    mtime_sec,
                    mtime_nsec as i64,
                    status.to_string(),
                    error_msg,
                    now_ts
                ],
            )?;

            let entry_id = tx.last_insert_rowid();

            journal_entries.push(RemediationJournalEntry {
                id: entry_id,
                operation_id: operation_id.clone(),
                action_kind: action.action_kind,
                fs_object_id: action.fs_object_id,
                original_path: action.target_path.clone(),
                quarantine_path,
                file_size,
                content_hash,
                mode,
                mtime_sec,
                mtime_nsec,
                status,
                error_message: error_msg,
                created_at: now_ts,
                restored_at: None,
            });
        }

        tx.commit()?;

        Ok(RemediationExecutionReport {
            operation_id,
            plan_id: plan.plan_id.clone(),
            executed_at: now_ts,
            successful_actions,
            failed_actions,
            reclaimed_bytes,
            entries: journal_entries,
        })
    }

    /// Restores all quarantined files belonging to a specific operation ID.
    pub fn restore_operation(
        conn: &mut Connection,
        operation_id: &str,
    ) -> Result<RestoreReport, RemediationError> {
        let mut stmt = conn.prepare(
            "SELECT id, action_type, fs_object_id, original_path, quarantine_path, file_size, content_hash, mode, mtime_sec, mtime_nsec
             FROM remediation_journal
             WHERE operation_id = ?1 AND status IN ('QUARANTINED', 'DEDUPLICATED')",
        )?;

        let rows = stmt.query_map(params![operation_id], |row| {
            let id: i64 = row.get(0)?;
            let action_type_str: String = row.get(1)?;
            let fs_object_id: i64 = row.get(2)?;
            let original_path: String = row.get(3)?;
            let quarantine_path: Option<String> = row.get(4)?;
            let file_size: i64 = row.get(5)?;
            let content_hash: String = row.get(6)?;
            let mode: i64 = row.get(7)?;
            let mtime_sec: i64 = row.get(8)?;
            let mtime_nsec: i64 = row.get(9)?;

            Ok((
                id,
                action_type_str,
                fs_object_id as u64,
                PathBuf::from(original_path),
                quarantine_path.map(PathBuf::from),
                file_size as u64,
                content_hash,
                mode as u32,
                mtime_sec,
                mtime_nsec as u32,
            ))
        })?;

        let mut items = Vec::new();
        for r in rows {
            items.push(r?);
        }
        drop(stmt);

        if items.is_empty() {
            return Err(RemediationError::OperationNotFound(
                operation_id.to_string(),
            ));
        }

        let now_ts = std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);

        let mut restored_count = 0;
        let mut failed_count = 0;
        let mut restored_paths = Vec::new();
        let mut errors = Vec::new();

        let tx = conn.transaction()?;

        for (
            id,
            action_type,
            _fs_id,
            orig_path,
            q_path_opt,
            _size,
            expected_hash,
            mode,
            mtime_sec,
            mtime_nsec,
        ) in items
        {
            let q_path = match q_path_opt {
                Some(p) => p,
                None => {
                    failed_count += 1;
                    errors.push(format!(
                        "No quarantine path recorded for '{}'",
                        orig_path.display()
                    ));
                    continue;
                }
            };

            if !q_path.exists() {
                failed_count += 1;
                errors.push(format!("Quarantine file missing at '{}'", q_path.display()));
                continue;
            }

            // Integrity check
            match Self::hash_file(&q_path) {
                Ok(actual_hash) => {
                    if actual_hash != expected_hash {
                        failed_count += 1;
                        errors.push(format!(
                            "Integrity check failed for '{}': expected {}, got {}",
                            orig_path.display(),
                            expected_hash,
                            actual_hash
                        ));
                        continue;
                    }
                }
                Err(e) => {
                    failed_count += 1;
                    errors.push(format!(
                        "Failed to hash quarantine file '{}': {}",
                        q_path.display(),
                        e
                    ));
                    continue;
                }
            }

            // Destination collision check
            if orig_path.exists() {
                if action_type == "DEDUPLICATE_HARDLINK" {
                    // For deduplicated hardlinks, unlink the created hardlink before moving back original
                    let _ = fs::remove_file(&orig_path);
                } else {
                    failed_count += 1;
                    errors.push(format!(
                        "Destination collision: file already exists at '{}'",
                        orig_path.display()
                    ));
                    continue;
                }
            }

            // Move file back from quarantine to original path
            if let Err(e) = Self::move_file_safely(&q_path, &orig_path) {
                failed_count += 1;
                errors.push(format!(
                    "Failed to restore file '{}': {}",
                    orig_path.display(),
                    e
                ));
                continue;
            }

            // Restore original metadata
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(&orig_path, fs::Permissions::from_mode(mode));
            }

            let times = FileTimes::new()
                .set_modified(UNIX_EPOCH + Duration::new(mtime_sec.max(0) as u64, mtime_nsec));
            if let Ok(f) = fs::File::options().write(true).open(&orig_path) {
                let _ = f.set_times(times);
            }

            // Update journal record
            tx.execute(
                "UPDATE remediation_journal SET status = 'RESTORED', restored_at = ? WHERE id = ?",
                params![now_ts, id],
            )?;

            restored_count += 1;
            restored_paths.push(orig_path);
        }

        tx.commit()?;

        Ok(RestoreReport {
            operation_id: operation_id.to_string(),
            restored_count,
            failed_count,
            restored_paths,
            errors,
        })
    }

    /// Queries remediation journal entries ordered deterministically by `created_at DESC, id DESC`.
    pub fn get_journal_history(
        conn: &Connection,
        limit: Option<usize>,
    ) -> Result<Vec<RemediationJournalEntry>, RemediationError> {
        let limit_val = limit.unwrap_or(100);
        let mut stmt = conn.prepare(
            "SELECT id, operation_id, action_type, fs_object_id, original_path, quarantine_path,
                    file_size, content_hash, mode, mtime_sec, mtime_nsec, status, error_message,
                    created_at, restored_at
             FROM remediation_journal
             ORDER BY created_at DESC, id DESC
             LIMIT ?1",
        )?;

        let rows = stmt.query_map(params![limit_val as i64], |row| {
            let id: i64 = row.get(0)?;
            let operation_id: String = row.get(1)?;
            let action_type_str: String = row.get(2)?;
            let fs_object_id: i64 = row.get(3)?;
            let original_path: String = row.get(4)?;
            let quarantine_path: Option<String> = row.get(5)?;
            let file_size: i64 = row.get(6)?;
            let content_hash: String = row.get(7)?;
            let mode: i64 = row.get(8)?;
            let mtime_sec: i64 = row.get(9)?;
            let mtime_nsec: i64 = row.get(10)?;
            let status_str: String = row.get(11)?;
            let error_message: Option<String> = row.get(12)?;
            let created_at: i64 = row.get(13)?;
            let restored_at: Option<i64> = row.get(14)?;

            let action_kind = match action_type_str.as_str() {
                "QUARANTINE" => RemediationActionKind::Quarantine,
                "HARD_DELETE" => RemediationActionKind::HardDelete,
                "DEDUPLICATE_HARDLINK" => RemediationActionKind::DeduplicateHardlink,
                "RESTORE" => RemediationActionKind::Restore,
                _ => RemediationActionKind::Quarantine,
            };

            let status = match status_str.as_str() {
                "QUARANTINED" => RemediationStatus::Quarantined,
                "RESTORED" => RemediationStatus::Restored,
                "DELETED" => RemediationStatus::Deleted,
                "DEDUPLICATED" => RemediationStatus::Deduplicated,
                _ => RemediationStatus::Failed,
            };

            Ok(RemediationJournalEntry {
                id,
                operation_id,
                action_kind,
                fs_object_id: fs_object_id as u64,
                original_path: PathBuf::from(original_path),
                quarantine_path: quarantine_path.map(PathBuf::from),
                file_size: file_size as u64,
                content_hash,
                mode: mode as u32,
                mtime_sec,
                mtime_nsec: mtime_nsec as u32,
                status,
                error_message,
                created_at,
                restored_at,
            })
        })?;

        let mut entries = Vec::new();
        for r in rows {
            entries.push(r?);
        }

        Ok(entries)
    }

    /// Computes the Blake3 hash of a file by streaming bytes in 64 KB chunks.
    pub fn hash_file(path: &Path) -> Result<String, RemediationError> {
        let mut file = fs::File::open(path).map_err(|e| RemediationError::IoError {
            path: path.to_path_buf(),
            source: e,
        })?;

        let mut hasher = blake3::Hasher::new();
        let mut buf = [0u8; 65536];
        loop {
            let n = file.read(&mut buf).map_err(|e| RemediationError::IoError {
                path: path.to_path_buf(),
                source: e,
            })?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }

        Ok(hasher.finalize().to_hex().to_string())
    }

    /// Moves a file safely, creating parent directories and falling back to copy+remove across filesystem boundaries.
    pub fn move_file_safely(src: &Path, dst: &Path) -> Result<(), RemediationError> {
        if let Some(parent) = dst.parent() {
            if !parent.exists() {
                fs::create_dir_all(parent).map_err(|e| RemediationError::IoError {
                    path: parent.to_path_buf(),
                    source: e,
                })?;
            }
        }

        if let Err(e) = fs::rename(src, dst) {
            // Fallback for cross-device moves (EXDEV error 18 or CrossesDevices kind)
            let is_cross_device =
                e.raw_os_error() == Some(18) || e.kind() == std::io::ErrorKind::CrossesDevices;

            if is_cross_device {
                fs::copy(src, dst).map_err(|err| RemediationError::IoError {
                    path: dst.to_path_buf(),
                    source: err,
                })?;
                fs::remove_file(src).map_err(|err| RemediationError::IoError {
                    path: src.to_path_buf(),
                    source: err,
                })?;
            } else {
                return Err(RemediationError::IoError {
                    path: src.to_path_buf(),
                    source: e,
                });
            }
        }

        Ok(())
    }
}
