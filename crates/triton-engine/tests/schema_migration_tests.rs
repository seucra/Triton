use rusqlite::Connection;
use std::fs::File;
use tempfile::tempdir;
use triton_core::{FileEntry, PlatformFileIdentity, ScanReport, ScanSummary};
use triton_engine::IndexStore;

#[test]
fn test_fresh_database_schema_creation() {
    let store = IndexStore::open_in_memory().unwrap();
    let conn = store.raw_connection();

    // Verify all Phase 2H tables exist
    let tables: Vec<String> = conn
        .prepare("SELECT name FROM sqlite_master WHERE type='table'")
        .unwrap()
        .query_map([], |row| row.get(0))
        .unwrap()
        .map(|r| r.unwrap())
        .collect();

    assert!(tables.contains(&"scans".to_string()));
    assert!(tables.contains(&"filesystem_events".to_string()));
    assert!(tables.contains(&"projects".to_string()));
    assert!(tables.contains(&"project_members".to_string()));
    assert!(tables.contains(&"file_artifact_classifications".to_string()));

    // Verify scans columns include is_complete and error_count
    let scan_cols: Vec<String> = conn
        .prepare("PRAGMA table_info(scans)")
        .unwrap()
        .query_map([], |row| row.get(1))
        .unwrap()
        .map(|r| r.unwrap())
        .collect();

    assert!(scan_cols.contains(&"is_complete".to_string()));
    assert!(scan_cols.contains(&"error_count".to_string()));
}

#[test]
fn test_migration_of_legacy_scans_table() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("legacy.db");

    // Manually create a Phase 2A-style database with old scans table schema
    {
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "
            CREATE TABLE scans (
                id TEXT PRIMARY KEY,
                target_path TEXT NOT NULL,
                started_at INTEGER NOT NULL,
                completed_at INTEGER
            );
            INSERT INTO scans (id, target_path, started_at, completed_at)
            VALUES ('legacy-scan-1', '/tmp/legacy', 1000, 1005);
            ",
        )
        .unwrap();
    }

    // Now open with IndexStore (which runs initialize_schema)
    let store = IndexStore::open(&db_path).unwrap();
    let conn = store.raw_connection();

    // Check migration added columns and populated defaults on legacy row
    let (is_complete, error_count): (i64, i64) = conn
        .query_row(
            "SELECT is_complete, error_count FROM scans WHERE id = 'legacy-scan-1'",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();

    assert_eq!(is_complete, 1);
    assert_eq!(error_count, 0);
}

#[test]
fn test_persistence_of_complete_and_incomplete_scans() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("test.txt")).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();

    // 1. Persist Complete Scan
    let mut complete_summary = ScanSummary::default();
    complete_summary.add_file(100);
    let complete_report = ScanReport::new(
        complete_summary,
        vec![FileEntry::new(
            root.join("test.txt"),
            100,
            Some(PlatformFileIdentity::new(1, 1, 100, 0)),
            0o644,
            true,
            false,
            false,
        )],
    );

    store
        .persist_scan_report("scan-complete", root, 100, 105, &complete_report)
        .unwrap();

    let (comp_flag, comp_err): (i64, i64) = store
        .raw_connection()
        .query_row(
            "SELECT is_complete, error_count FROM scans WHERE id = 'scan-complete'",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap();

    assert_eq!(comp_flag, 1);
    assert_eq!(comp_err, 0);

    // 2. Persist Incomplete Scan with error_count
    let mut incomplete_summary = ScanSummary::default();
    incomplete_summary.add_file(100);
    incomplete_summary.add_error();
    incomplete_summary.add_error();
    assert!(!incomplete_summary.is_complete);
    assert_eq!(incomplete_summary.error_count, 2);

    let incomplete_report = ScanReport::new(
        incomplete_summary,
        vec![FileEntry::new(
            root.join("test.txt"),
            100,
            Some(PlatformFileIdentity::new(1, 1, 100, 0)),
            0o644,
            true,
            false,
            false,
        )],
    );

    store
        .persist_scan_report_incremental("scan-incomplete", root, 110, 115, &incomplete_report)
        .unwrap();

    let (incomp_flag, incomp_err): (i64, i64) = store
        .raw_connection()
        .query_row(
            "SELECT is_complete, error_count FROM scans WHERE id = 'scan-incomplete'",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap();

    assert_eq!(incomp_flag, 0);
    assert_eq!(incomp_err, 2);
}

#[test]
fn test_idempotent_schema_initialization() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("idempotent.db");

    // Open once
    {
        let _store = IndexStore::open(&db_path).unwrap();
    }
    // Open twice
    {
        let _store = IndexStore::open(&db_path).unwrap();
    }
    // Open thrice
    {
        let _store = IndexStore::open(&db_path).unwrap();
    }
}
