use crate::identity::{CandidateFsObject, ContentIdentityEngine, PipelineStats};
use rusqlite::{params, Connection, Transaction};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use thiserror::Error;
use triton_core::{
    DeltaReport, DuplicateAnalysisReport, FileEntry, ObjectDeltaKind, PlatformFileIdentity,
    ScanReport, SimilarityAnalysisReport, SimilarityDomain,
};

/// Error types for indexing and database persistence operations.
#[derive(Error, Debug)]
pub enum IndexStoreError {
    #[error("Database open error for path '{path}': {source}")]
    OpenFailed {
        path: PathBuf,
        #[source]
        source: rusqlite::Error,
    },

    #[error("Database query or transaction error: {0}")]
    SqlError(#[from] rusqlite::Error),

    #[error("Failed to create parent directory for database '{path}': {source}")]
    ParentDirCreationFailed {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

/// SQLite index store manager encapsulating connection ownership and transaction safety.
pub struct IndexStore {
    conn: Connection,
    db_path: Option<PathBuf>,
}

impl IndexStore {
    /// Opens or creates a persistent SQLite database connection at target file path.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, IndexStoreError> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() && !parent.exists() {
                fs::create_dir_all(parent).map_err(|source| {
                    IndexStoreError::ParentDirCreationFailed {
                        path: parent.to_path_buf(),
                        source,
                    }
                })?;
            }
        }

        let conn = Connection::open(&path).map_err(|source| IndexStoreError::OpenFailed {
            path: path.clone(),
            source,
        })?;

        let mut store = Self {
            conn,
            db_path: Some(path),
        };

        store.initialize_schema()?;
        Ok(store)
    }

    /// Opens an in-memory SQLite database connection (for fast unit/integration testing).
    pub fn open_in_memory() -> Result<Self, IndexStoreError> {
        let conn = Connection::open_in_memory()?;
        let mut store = Self {
            conn,
            db_path: None,
        };
        store.initialize_schema()?;
        Ok(store)
    }

    /// Returns reference to the database path if persistent file-backed, or None if in-memory.
    pub fn db_path(&self) -> Option<&Path> {
        self.db_path.as_deref()
    }

    /// Enforces pragmas and initializes relational database schema idempotently.
    pub fn initialize_schema(&mut self) -> Result<(), IndexStoreError> {
        // Enforce SQLite Foreign Key constraints & WAL journal mode
        self.conn.execute_batch(
            "
            PRAGMA foreign_keys = ON;
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            ",
        )?;

        // Execute DDL schema creation
        self.conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS scans (
                id TEXT PRIMARY KEY,
                target_path TEXT NOT NULL,
                started_at INTEGER NOT NULL,
                completed_at INTEGER,
                is_complete INTEGER NOT NULL DEFAULT 1,
                error_count INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS fs_objects (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                device_id INTEGER NOT NULL,
                inode_id INTEGER NOT NULL,
                UNIQUE(device_id, inode_id)
            );

            CREATE TABLE IF NOT EXISTS file_paths (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fs_object_id INTEGER NOT NULL,
                raw_path TEXT NOT NULL UNIQUE,
                normalized_path TEXT,
                parent_dir TEXT NOT NULL,
                filename TEXT NOT NULL,
                extension TEXT,
                is_symlink INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY(fs_object_id) REFERENCES fs_objects(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_paths_parent ON file_paths(parent_dir);

            CREATE TABLE IF NOT EXISTS file_version_states (
                fs_object_id INTEGER PRIMARY KEY,
                size INTEGER NOT NULL,
                mtime_sec INTEGER NOT NULL,
                mtime_nsec INTEGER NOT NULL,
                mode INTEGER NOT NULL,
                is_file INTEGER NOT NULL,
                is_dir INTEGER NOT NULL,
                is_symlink INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                FOREIGN KEY(fs_object_id) REFERENCES fs_objects(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_version_size ON file_version_states(size);

            CREATE TABLE IF NOT EXISTS scan_observations (
                scan_id TEXT NOT NULL,
                fs_object_id INTEGER NOT NULL,
                path_id INTEGER NOT NULL,
                PRIMARY KEY(scan_id, path_id),
                FOREIGN KEY(scan_id) REFERENCES scans(id) ON DELETE CASCADE,
                FOREIGN KEY(fs_object_id) REFERENCES fs_objects(id) ON DELETE CASCADE,
                FOREIGN KEY(path_id) REFERENCES file_paths(id) ON DELETE CASCADE
            );

            -- Phase 2B: Progressive Content Fingerprints Table (8-byte BLOB for u64 xxHash3 hashes)
            CREATE TABLE IF NOT EXISTS file_fingerprints (
                fs_object_id INTEGER PRIMARY KEY,
                quick_hash BLOB NOT NULL,
                sampled_hash BLOB NOT NULL,
                blake3_hash BLOB NOT NULL,
                size INTEGER NOT NULL,
                mtime_sec INTEGER NOT NULL,
                mtime_nsec INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                FOREIGN KEY(fs_object_id) REFERENCES fs_objects(id) ON DELETE CASCADE
            );

            -- Phase 2D: Performance Lookup Indexes
            CREATE INDEX IF NOT EXISTS idx_scans_target_completed ON scans(target_path, completed_at);
            CREATE INDEX IF NOT EXISTS idx_fs_objects_dev_ino ON fs_objects(device_id, inode_id);
            CREATE INDEX IF NOT EXISTS idx_observations_scan_id ON scan_observations(scan_id);
            CREATE INDEX IF NOT EXISTS idx_fingerprints_lookup ON file_fingerprints(fs_object_id, size, mtime_sec, mtime_nsec);

            -- Phase 2E: Scan Change Summary Table
            CREATE TABLE IF NOT EXISTS scan_deltas (
                scan_id TEXT PRIMARY KEY,
                baseline_scan_id TEXT,
                unchanged_objects INTEGER NOT NULL,
                new_objects INTEGER NOT NULL,
                modified_objects INTEGER NOT NULL,
                removed_objects INTEGER NOT NULL,
                moved_paths INTEGER NOT NULL,
                added_paths INTEGER NOT NULL,
                removed_paths INTEGER NOT NULL,
                FOREIGN KEY(scan_id) REFERENCES scans(id) ON DELETE CASCADE
            );

            -- Phase 2G: Near-Duplicate Similarity Fingerprints Table
            CREATE TABLE IF NOT EXISTS file_similarity_fingerprints (
                fs_object_id INTEGER NOT NULL,
                domain TEXT NOT NULL,
                algorithm TEXT NOT NULL,
                fingerprint BLOB NOT NULL,
                size INTEGER NOT NULL,
                mtime_sec INTEGER NOT NULL,
                mtime_nsec INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                PRIMARY KEY(fs_object_id, domain, algorithm),
                FOREIGN KEY(fs_object_id) REFERENCES fs_objects(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_similarity_lookup ON file_similarity_fingerprints(fs_object_id, size, mtime_sec, mtime_nsec);

            -- Phase 2H: Filesystem Events Table
            CREATE TABLE IF NOT EXISTS filesystem_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scan_id TEXT NOT NULL,
                baseline_scan_id TEXT,
                fs_object_id INTEGER NOT NULL,
                event_type TEXT NOT NULL,
                path TEXT NOT NULL,
                old_path TEXT,
                size INTEGER NOT NULL,
                mtime_sec INTEGER NOT NULL,
                mtime_nsec INTEGER NOT NULL,
                created_at INTEGER NOT NULL,
                FOREIGN KEY(scan_id) REFERENCES scans(id) ON DELETE CASCADE,
                FOREIGN KEY(fs_object_id) REFERENCES fs_objects(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_events_scan ON filesystem_events(scan_id, event_type);
            CREATE INDEX IF NOT EXISTS idx_events_object ON filesystem_events(fs_object_id);

            -- Phase 2H: Projects Table
            CREATE TABLE IF NOT EXISTS projects (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                root_path TEXT NOT NULL UNIQUE,
                project_type TEXT NOT NULL,
                marker_file TEXT NOT NULL,
                detected_at_scan_id TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                FOREIGN KEY(detected_at_scan_id) REFERENCES scans(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_projects_type ON projects(project_type);

            -- Phase 2H: Project Members Table
            CREATE TABLE IF NOT EXISTS project_members (
                project_id INTEGER NOT NULL,
                fs_object_id INTEGER NOT NULL,
                path_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                PRIMARY KEY(project_id, fs_object_id, path_id),
                FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE,
                FOREIGN KEY(fs_object_id) REFERENCES fs_objects(id) ON DELETE CASCADE,
                FOREIGN KEY(path_id) REFERENCES file_paths(id) ON DELETE CASCADE
            );

            -- Phase 2H: File Artifact Classifications Table
            CREATE TABLE IF NOT EXISTS file_artifact_classifications (
                fs_object_id INTEGER PRIMARY KEY,
                category TEXT NOT NULL,
                evidence_rule TEXT NOT NULL,
                reason TEXT NOT NULL,
                detected_at_scan_id TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                FOREIGN KEY(fs_object_id) REFERENCES fs_objects(id) ON DELETE CASCADE,
                FOREIGN KEY(detected_at_scan_id) REFERENCES scans(id) ON DELETE CASCADE
            );

            -- Phase 2K: Remediation Operations & Journal
            CREATE TABLE IF NOT EXISTS remediation_journal (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                operation_id TEXT NOT NULL,
                action_type TEXT NOT NULL,
                fs_object_id INTEGER NOT NULL,
                original_path TEXT NOT NULL,
                quarantine_path TEXT,
                file_size INTEGER NOT NULL,
                content_hash TEXT NOT NULL,
                mode INTEGER NOT NULL,
                mtime_sec INTEGER NOT NULL,
                mtime_nsec INTEGER NOT NULL,
                status TEXT NOT NULL,
                error_message TEXT,
                created_at INTEGER NOT NULL,
                restored_at INTEGER
            );
            CREATE INDEX IF NOT EXISTS idx_remediation_op ON remediation_journal(operation_id);
            CREATE INDEX IF NOT EXISTS idx_remediation_orig_path ON remediation_journal(original_path);
            CREATE INDEX IF NOT EXISTS idx_remediation_status ON remediation_journal(status);
            ",
        )?;

        // Migration check for pre-Phase-2H `scans` table missing `is_complete` / `error_count`
        let has_is_complete: bool = {
            let mut stmt = self.conn.prepare("PRAGMA table_info(scans)")?;
            let mut rows = stmt.query([])?;
            let mut found = false;
            while let Some(row) = rows.next()? {
                let name: String = row.get(1)?;
                if name == "is_complete" {
                    found = true;
                    break;
                }
            }
            found
        };

        if !has_is_complete {
            self.conn.execute(
                "ALTER TABLE scans ADD COLUMN is_complete INTEGER NOT NULL DEFAULT 1",
                [],
            )?;
            self.conn.execute(
                "ALTER TABLE scans ADD COLUMN error_count INTEGER NOT NULL DEFAULT 0",
                [],
            )?;
        }

        Ok(())
    }

    /// Transactionally persists a complete `ScanReport` to SQLite.
    pub fn persist_scan_report(
        &mut self,
        scan_id: &str,
        target_path: &Path,
        started_at: i64,
        completed_at: i64,
        report: &ScanReport,
    ) -> Result<(), IndexStoreError> {
        let tx = self.conn.transaction()?;

        let is_complete = if report.summary.is_complete { 1 } else { 0 };
        let error_count = report.summary.error_count as i64;

        tx.execute(
            "INSERT INTO scans (id, target_path, started_at, completed_at, is_complete, error_count) VALUES (?, ?, ?, ?, ?, ?)",
            params![
                scan_id,
                target_path.to_string_lossy(),
                started_at,
                completed_at,
                is_complete,
                error_count,
            ],
        )?;

        for entry in &report.entries {
            Self::insert_entry_tx(&tx, scan_id, entry, started_at)?;
        }

        tx.commit()?;
        Ok(())
    }

    /// Incremental scan report persistence with delta classification.
    pub fn persist_scan_report_incremental(
        &mut self,
        scan_id: &str,
        target_path: &Path,
        started_at: i64,
        completed_at: i64,
        report: &ScanReport,
    ) -> Result<(DeltaReport, PipelineStats), IndexStoreError> {
        let baseline_id =
            crate::delta::DeltaAnalyzer::find_baseline_scan_id(&self.conn, target_path)?;
        let delta_report = crate::delta::DeltaAnalyzer::compare(
            &self.conn,
            scan_id,
            baseline_id.as_deref(),
            report,
        )?;

        let tx = self.conn.transaction()?;

        let is_complete = if report.summary.is_complete { 1 } else { 0 };
        let error_count = report.summary.error_count as i64;

        tx.execute(
            "INSERT INTO scans (id, target_path, started_at, completed_at, is_complete, error_count) VALUES (?, ?, ?, ?, ?, ?)",
            params![
                scan_id,
                target_path.to_string_lossy(),
                started_at,
                completed_at,
                is_complete,
                error_count,
            ],
        )?;

        for entry in &report.entries {
            Self::insert_entry_tx(&tx, scan_id, entry, started_at)?;
        }

        // Evaluate temporal transition events after fs_objects and scan_observations are populated
        crate::temporal::TemporalAnalyzer::evaluate_and_persist_events_tx(
            &tx,
            scan_id,
            baseline_id.as_deref(),
            Some(report),
        )?;

        // Invalidate stale content fingerprints and similarity fingerprints for modified objects
        for obj_delta in &delta_report.object_deltas {
            if obj_delta.kind == ObjectDeltaKind::Modified {
                tx.execute(
                    "DELETE FROM file_fingerprints WHERE fs_object_id = ?",
                    params![obj_delta.fs_object_id as i64],
                )?;
                tx.execute(
                    "DELETE FROM file_similarity_fingerprints WHERE fs_object_id = ?",
                    params![obj_delta.fs_object_id as i64],
                )?;
            }
        }

        // Store scan change summary stats
        tx.execute(
            "INSERT INTO scan_deltas (scan_id, baseline_scan_id, unchanged_objects, new_objects, modified_objects, removed_objects, moved_paths, added_paths, removed_paths)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            params![
                scan_id,
                delta_report.baseline_scan_id.as_deref(),
                delta_report.summary.unchanged_objects as i64,
                delta_report.summary.new_objects as i64,
                delta_report.summary.modified_objects as i64,
                delta_report.summary.removed_objects as i64,
                delta_report.summary.moved_paths as i64,
                delta_report.summary.added_paths as i64,
                delta_report.summary.removed_paths as i64,
            ],
        )?;

        tx.commit()?;

        // Compute missing/modified BLAKE3 content identities
        let stats = self.compute_and_persist_content_identities(scan_id)?;

        Ok((delta_report, stats))
    }

    /// Evaluates progressive content identity for all observed candidates in a scan and persists fingerprints transactionally.
    pub fn compute_and_persist_content_identities(
        &mut self,
        scan_id: &str,
    ) -> Result<PipelineStats, IndexStoreError> {
        let mut stmt = self.conn.prepare(
            "SELECT f.id, MIN(p.raw_path), v.size, f.device_id, f.inode_id, v.mtime_sec, v.mtime_nsec, v.is_file
             FROM scan_observations o
             JOIN fs_objects f ON o.fs_object_id = f.id
             JOIN file_paths p ON o.path_id = p.id
             JOIN file_version_states v ON f.id = v.fs_object_id
             LEFT JOIN file_fingerprints fp ON f.id = fp.fs_object_id AND fp.size = v.size AND fp.mtime_sec = v.mtime_sec AND fp.mtime_nsec = v.mtime_nsec
             WHERE o.scan_id = ? AND fp.fs_object_id IS NULL
             GROUP BY f.id",
        )?;

        let candidate_rows = stmt.query_map(params![scan_id], |row| {
            let fs_object_id: i64 = row.get(0)?;
            let raw_path_str: String = row.get(1)?;
            let size: i64 = row.get(2)?;
            let device_id: u64 = row.get::<_, i64>(3)? as u64;
            let inode_id: u64 = row.get::<_, i64>(4)? as u64;
            let mtime_sec: i64 = row.get(5)?;
            let mtime_nsec: u32 = row.get::<_, i64>(6)? as u32;
            let is_file_int: i64 = row.get(7)?;

            Ok(CandidateFsObject {
                fs_object_id,
                path: PathBuf::from(raw_path_str),
                size: size as u64,
                identity: PlatformFileIdentity::new(device_id, inode_id, mtime_sec, mtime_nsec),
                is_file: is_file_int == 1,
            })
        })?;

        let mut candidates = Vec::new();
        for res in candidate_rows {
            candidates.push(res?);
        }
        drop(stmt);

        let cand_map: HashMap<i64, CandidateFsObject> = candidates
            .into_iter()
            .map(|c| (c.fs_object_id, c))
            .collect();

        let (fingerprints, stats) =
            ContentIdentityEngine::evaluate_candidates(cand_map.values().cloned().collect());

        let now_ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);

        let tx = self.conn.transaction()?;
        for (fs_obj_id, bundle) in fingerprints {
            if let Some(cand) = cand_map.get(&fs_obj_id) {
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
                        cand.fs_object_id,
                        bundle.quick.0.to_be_bytes().as_slice(),
                        bundle.sampled.0.to_be_bytes().as_slice(),
                        bundle.full.as_bytes().as_slice(),
                        cand.size as i64,
                        cand.identity.mtime_sec,
                        cand.identity.mtime_nsec as i64,
                        now_ts
                    ],
                )?;
            }
        }

        tx.commit()?;
        Ok(stats)
    }

    /// Evaluates duplicate content clusters across indexed database.
    pub fn analyze_duplicates(&self) -> Result<DuplicateAnalysisReport, IndexStoreError> {
        crate::analysis::DuplicateAnalyzer::analyze(&self.conn)
    }

    /// Evaluates and computes near-duplicate similarity clusters across indexed database.
    pub fn analyze_similarity(
        &mut self,
        domain: SimilarityDomain,
        threshold: u32,
        limit: usize,
    ) -> Result<SimilarityAnalysisReport, IndexStoreError> {
        // First compute & persist missing/stale similarity fingerprints (Analysis/Indexing path)
        crate::similarity::SimilarityAnalyzer::compute_and_persist_similarity_fingerprints(
            &self.conn,
        )?;
        // Then perform read-only representative clustering over valid persisted fingerprints
        crate::similarity::SimilarityAnalyzer::analyze_similarity(
            &self.conn, domain, threshold, limit,
        )
    }

    /// Evaluates and persists project roots, project members, and artifact classifications for a scan.
    pub fn analyze_projects(
        &mut self,
        scan_id: &str,
    ) -> Result<triton_core::ProjectDetectionReport, IndexStoreError> {
        crate::project::ProjectAnalyzer::analyze_and_persist(&mut self.conn, scan_id)?;
        crate::project::ProjectAnalyzer::get_projects(&self.conn)
    }

    /// Queries detected projects and member counts.
    pub fn get_projects(&self) -> Result<triton_core::ProjectDetectionReport, IndexStoreError> {
        crate::project::ProjectAnalyzer::get_projects(&self.conn)
    }

    /// Queries members for a specific project ID.
    pub fn get_project_members(
        &self,
        project_id: i64,
    ) -> Result<Vec<triton_core::ProjectMember>, IndexStoreError> {
        crate::project::ProjectAnalyzer::get_project_members(&self.conn, project_id)
    }

    /// Queries classified build/generated artifacts.
    pub fn get_artifact_classifications(
        &self,
    ) -> Result<triton_core::ArtifactClassificationReport, IndexStoreError> {
        crate::project::ProjectAnalyzer::get_artifact_classifications(&self.conn)
    }

    /// Queries derived relationships for a target path.
    pub fn query_relationships(
        &self,
        target_path: &Path,
    ) -> Result<triton_core::RelationshipQueryReport, IndexStoreError> {
        crate::relationship::RelationshipEngine::query_relationships(&self.conn, target_path)
    }

    /// Queries derived relationships for a physical object ID.
    pub fn query_relationships_for_object(
        &self,
        fs_object_id: u64,
    ) -> Result<triton_core::RelationshipQueryReport, IndexStoreError> {
        crate::relationship::RelationshipEngine::query_relationships_for_object(
            &self.conn,
            fs_object_id,
        )
    }

    /// Natural language AI reasoning query orchestration.
    pub fn ai_query(
        &self,
        prompt: &str,
    ) -> Result<crate::ai::AiQueryResult, crate::ai::AiReasoningError> {
        let engine = crate::ai::AiReasoningEngine::with_default_provider();
        engine.query(&self.conn, prompt)
    }

    /// Generates recommendations from indexed facts. (Phase 2J - Read-Only)
    pub fn recommendations(
        &self,
        filter: Option<&triton_core::RecommendationFilter>,
    ) -> Result<triton_core::RecommendationReport, IndexStoreError> {
        crate::recommendation::RecommendationEngine::generate_recommendations(&self.conn, filter)
    }

    /// Generates recommendations for an optional scope path. (Phase 2J - Read-Only)
    pub fn recommendations_for_scope(
        &self,
        scope: Option<&Path>,
    ) -> Result<triton_core::RecommendationReport, IndexStoreError> {
        crate::recommendation::RecommendationEngine::recommendations_for_scope(&self.conn, scope)
    }

    /// Creates a dry-run remediation plan from recommendations. (Phase 2K)
    pub fn create_remediation_plan(
        &self,
        quarantine_dir: &Path,
        recommendations: &[triton_core::Recommendation],
        default_action: triton_core::RemediationActionKind,
    ) -> Result<triton_core::RemediationPlan, crate::remediation::RemediationError> {
        crate::remediation::RemediationEngine::create_plan(
            &self.conn,
            quarantine_dir,
            recommendations,
            default_action,
        )
    }

    /// Executes an approved remediation plan with explicit user confirmation. (Phase 2K)
    pub fn execute_remediation(
        &mut self,
        plan: &triton_core::RemediationPlan,
        confirmed: bool,
    ) -> Result<triton_core::RemediationExecutionReport, crate::remediation::RemediationError> {
        crate::remediation::RemediationEngine::execute_plan(&mut self.conn, plan, confirmed)
    }

    /// Restores all quarantined files for an operation ID. (Phase 2K)
    pub fn restore_remediation(
        &mut self,
        operation_id: &str,
    ) -> Result<triton_core::RestoreReport, crate::remediation::RemediationError> {
        crate::remediation::RemediationEngine::restore_operation(&mut self.conn, operation_id)
    }

    /// Queries the audit history of remediation operations from the journal. (Phase 2K)
    pub fn get_remediation_history(
        &self,
        limit: Option<usize>,
    ) -> Result<Vec<triton_core::RemediationJournalEntry>, crate::remediation::RemediationError>
    {
        crate::remediation::RemediationEngine::get_journal_history(&self.conn, limit)
    }

    /// Incrementally applies a batch of real-time filesystem change events to the index. (Phase 2L)
    pub fn sync_realtime_changes(
        &mut self,
        changes: &[triton_core::FsChangeEvent],
        recompute_fingerprints: bool,
    ) -> Result<triton_core::RealTimeSyncStats, IndexStoreError> {
        crate::watch::RealTimeIndexer::apply_changes(
            &mut self.conn,
            changes,
            recompute_fingerprints,
        )
    }

    /// Creates a WatchEngine instance configured to monitor a root directory. (Phase 2L)
    pub fn create_watch_engine(
        &self,
        config: triton_core::WatchConfig,
    ) -> crate::watch::WatchEngine {
        crate::watch::WatchEngine::new(config)
    }

    /// Evaluates recommendations and generates a safe remediation proposal. (Phase 2M)
    pub fn ai_propose_remediation(
        &self,
        intent: &triton_core::AiRemediationIntent,
    ) -> Result<triton_core::AiRemediationProposal, crate::ai::AiReasoningError> {
        crate::ai_remediation::AiRemediationEngine::propose(&self.conn, intent)
    }

    /// Executes a previously proposed remediation plan after confirmation token verification. (Phase 2M)
    pub fn ai_execute_remediation(
        &mut self,
        proposal: &triton_core::AiRemediationProposal,
        confirmation_token: &str,
    ) -> Result<triton_core::AiRemediationReport, crate::ai::AiReasoningError> {
        crate::ai_remediation::AiRemediationEngine::execute(
            &mut self.conn,
            proposal,
            confirmation_token,
        )
    }

    /// End-to-end natural-language remediation workflow. (Phase 2M)
    pub fn ai_remediation_workflow(
        &mut self,
        prompt: &str,
        confirmed: bool,
        confirmation_token: Option<&str>,
        quarantine_dir: Option<std::path::PathBuf>,
    ) -> Result<crate::ai_remediation::AiRemediationWorkflowResult, crate::ai::AiReasoningError>
    {
        crate::ai_remediation::AiRemediationEngine::workflow(
            &mut self.conn,
            prompt,
            confirmed,
            confirmation_token,
            quarantine_dir,
        )
    }

    /// Helper to insert/upsert a file entry within an active database transaction.
    fn insert_entry_tx(
        tx: &Transaction,
        scan_id: &str,
        entry: &FileEntry,
        now_ts: i64,
    ) -> Result<(), IndexStoreError> {
        let identity = match entry.identity {
            Some(id) => id,
            None => {
                return Err(IndexStoreError::SqlError(
                    rusqlite::Error::QueryReturnedNoRows,
                ))
            }
        };

        let fs_object_id: i64 = tx
            .query_row(
                "SELECT id FROM fs_objects WHERE device_id = ? AND inode_id = ?",
                params![identity.device_id as i64, identity.inode_id as i64],
                |row| row.get(0),
            )
            .unwrap_or(0);

        let fs_object_id = if fs_object_id > 0 {
            fs_object_id
        } else {
            tx.execute(
                "INSERT INTO fs_objects (device_id, inode_id) VALUES (?, ?)",
                params![identity.device_id as i64, identity.inode_id as i64],
            )?;
            tx.last_insert_rowid()
        };

        let raw_path_str = entry.path.to_string_lossy();
        let parent_dir_str = entry
            .path
            .parent()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        let filename_str = entry
            .path
            .file_name()
            .map(|f| f.to_string_lossy().into_owned())
            .unwrap_or_default();
        let extension_str = entry
            .path
            .extension()
            .map(|e| e.to_string_lossy().into_owned());

        let path_id: i64 = tx
            .query_row(
                "SELECT id FROM file_paths WHERE raw_path = ?",
                params![raw_path_str],
                |row| row.get(0),
            )
            .unwrap_or(0);

        let path_id = if path_id > 0 {
            path_id
        } else {
            tx.execute(
                "INSERT INTO file_paths (fs_object_id, raw_path, normalized_path, parent_dir, filename, extension, is_symlink)
                 VALUES (?, ?, ?, ?, ?, ?, ?)",
                params![
                    fs_object_id,
                    raw_path_str,
                    raw_path_str,
                    parent_dir_str,
                    filename_str,
                    extension_str,
                    if entry.is_symlink { 1 } else { 0 }
                ],
            )?;
            tx.last_insert_rowid()
        };

        tx.execute(
            "INSERT INTO file_version_states (fs_object_id, size, mtime_sec, mtime_nsec, mode, is_file, is_dir, is_symlink, updated_at)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
             ON CONFLICT(fs_object_id) DO UPDATE SET
                size = excluded.size,
                mtime_sec = excluded.mtime_sec,
                mtime_nsec = excluded.mtime_nsec,
                mode = excluded.mode,
                is_file = excluded.is_file,
                is_dir = excluded.is_dir,
                is_symlink = excluded.is_symlink,
                updated_at = excluded.updated_at",
            params![
                fs_object_id,
                entry.size as i64,
                identity.mtime_sec,
                identity.mtime_nsec as i64,
                entry.mode as i64,
                if entry.is_file { 1 } else { 0 },
                if entry.is_dir { 1 } else { 0 },
                if entry.is_symlink { 1 } else { 0 },
                now_ts
            ],
        )?;

        tx.execute(
            "INSERT INTO scan_observations (scan_id, fs_object_id, path_id) VALUES (?, ?, ?)
             ON CONFLICT(scan_id, path_id) DO NOTHING",
            params![scan_id, fs_object_id, path_id],
        )?;

        Ok(())
    }

    /// Exposes raw underlying Rusqlite Connection reference.
    pub fn raw_connection(&self) -> &Connection {
        &self.conn
    }

    /// Exposes raw mutable underlying Rusqlite Connection reference.
    pub fn raw_connection_mut(&mut self) -> &mut Connection {
        &mut self.conn
    }
}
