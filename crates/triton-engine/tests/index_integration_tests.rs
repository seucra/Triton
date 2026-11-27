use rusqlite::params;
use std::fs::{self, File};
use std::io::Write;
use tempfile::tempdir;
use triton_core::{FileEntry, PlatformFileIdentity, ScanReport, ScanSummary};
use triton_engine::{IndexStore, SingleThreadedScanner};

#[test]
fn test_a_database_creation_creates_file_and_schema() {
    let dir = tempdir().expect("tempdir failed");
    let db_path = dir.path().join("sub_folder").join("triton_test.db");

    assert!(!db_path.exists());
    let store = IndexStore::open(&db_path).expect("open failed");
    assert!(db_path.exists());

    let conn = store.raw_connection();
    let table_count: i64 = conn
        .query_row(
            "SELECT count(*) FROM sqlite_master WHERE type='table' AND name IN ('scans', 'fs_objects', 'file_paths', 'file_version_states', 'scan_observations')",
            [],
            |r| r.get(0),
        )
        .expect("table count query failed");

    assert_eq!(table_count, 5);
}

#[test]
fn test_b_idempotent_initialization() {
    let dir = tempdir().expect("tempdir failed");
    let db_path = dir.path().join("idempotent.db");

    // Open first time
    let mut store1 = IndexStore::open(&db_path).expect("open 1 failed");
    store1.initialize_schema().expect("init 1 failed");

    // Open second time on existing DB
    let mut store2 = IndexStore::open(&db_path).expect("open 2 failed");
    store2.initialize_schema().expect("init 2 failed");

    let conn = store2.raw_connection();
    let table_count: i64 = conn
        .query_row(
            "SELECT count(*) FROM sqlite_master WHERE type='table' AND name IN ('scans', 'fs_objects', 'file_paths', 'file_version_states', 'scan_observations')",
            [],
            |r| r.get(0),
        )
        .expect("table count query failed");

    assert_eq!(table_count, 5);
}

#[test]
fn test_c_basic_scan_persistence() {
    let dir = tempdir().expect("tempdir failed");
    let root = dir.path();

    let f1 = root.join("file1.txt");
    File::create(&f1)
        .unwrap()
        .write_all(b"File 1 content")
        .unwrap();

    let report = SingleThreadedScanner::scan_report(root).unwrap();

    let mut store = IndexStore::open_in_memory().expect("in memory store failed");
    let scan_id = "scan-uuid-12345";
    store
        .persist_scan_report(scan_id, root, 1000, 1005, &report)
        .expect("persistence failed");

    let conn = store.raw_connection();

    // Verify scans record
    let scan_count: i64 = conn
        .query_row(
            "SELECT count(*) FROM scans WHERE id = ?",
            params![scan_id],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(scan_count, 1);

    // Verify fs_objects record
    let obj_count: i64 = conn
        .query_row("SELECT count(*) FROM fs_objects", [], |r| r.get(0))
        .unwrap();
    assert_eq!(obj_count, 1);

    // Verify file_paths record
    let path_count: i64 = conn
        .query_row("SELECT count(*) FROM file_paths", [], |r| r.get(0))
        .unwrap();
    assert_eq!(path_count, 1);

    // Verify file_version_states record
    let version_size: i64 = conn
        .query_row("SELECT size FROM file_version_states", [], |r| r.get(0))
        .unwrap();
    assert_eq!(version_size, 14);

    // Verify scan_observations record
    let obs_count: i64 = conn
        .query_row(
            "SELECT count(*) FROM scan_observations WHERE scan_id = ?",
            params![scan_id],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(obs_count, 1);
}

#[test]
fn test_d_hardlink_persistence_maps_multiple_paths_to_one_fs_object() {
    let dir = tempdir().expect("tempdir failed");
    let root = dir.path();

    let file_a = root.join("file_a.txt");
    File::create(&file_a)
        .unwrap()
        .write_all(b"Shared payload")
        .unwrap();

    let file_b = root.join("file_b_hardlink.txt");
    fs::hard_link(&file_a, &file_b).expect("hard_link failed");

    let report = SingleThreadedScanner::scan_report(root).unwrap();
    assert_eq!(report.entries.len(), 2);

    let mut store = IndexStore::open_in_memory().unwrap();
    store
        .persist_scan_report("scan-hardlink-1", root, 100, 105, &report)
        .unwrap();

    let conn = store.raw_connection();

    // Invariant: 2 hardlink paths MUST produce exactly 1 fs_objects row and 2 file_paths rows!
    let obj_count: i64 = conn
        .query_row("SELECT count(*) FROM fs_objects", [], |r| r.get(0))
        .unwrap();
    assert_eq!(
        obj_count, 1,
        "Hardlinks must resolve to exactly 1 fs_objects row"
    );

    let path_count: i64 = conn
        .query_row("SELECT count(*) FROM file_paths", [], |r| r.get(0))
        .unwrap();
    assert_eq!(path_count, 2, "Hardlinks must create 2 file_paths rows");

    let distinct_fs_obj_ids_for_paths: i64 = conn
        .query_row(
            "SELECT count(DISTINCT fs_object_id) FROM file_paths",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(
        distinct_fs_obj_ids_for_paths, 1,
        "Both file_paths rows must point to the same fs_object_id"
    );
}

#[test]
fn test_e_distinct_physical_files_produce_distinct_fs_objects() {
    let dir = tempdir().expect("tempdir failed");
    let root = dir.path();

    let file1 = root.join("file1.txt");
    File::create(&file1).unwrap().write_all(b"Hello").unwrap();

    let file2 = root.join("file2.txt");
    File::create(&file2).unwrap().write_all(b"Hello").unwrap(); // Same bytes, distinct physical files

    let report = SingleThreadedScanner::scan_report(root).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    store
        .persist_scan_report("scan-distinct-1", root, 200, 205, &report)
        .unwrap();

    let conn = store.raw_connection();

    let obj_count: i64 = conn
        .query_row("SELECT count(*) FROM fs_objects", [], |r| r.get(0))
        .unwrap();
    assert_eq!(
        obj_count, 2,
        "Distinct files must produce 2 fs_objects rows"
    );

    let path_count: i64 = conn
        .query_row("SELECT count(*) FROM file_paths", [], |r| r.get(0))
        .unwrap();
    assert_eq!(path_count, 2);
}

#[test]
fn test_f_transaction_rollback_on_error() {
    let mut store = IndexStore::open_in_memory().unwrap();

    // Construct a report with a valid entry and an invalid entry (missing identity metadata)
    let valid_entry = FileEntry::new(
        std::path::PathBuf::from("/valid/file.txt"),
        100,
        Some(PlatformFileIdentity::new(1, 100, 1000, 0)),
        0o644,
        true,
        false,
        false,
    );

    let invalid_entry = FileEntry::new(
        std::path::PathBuf::from("/invalid/file.txt"),
        100,
        None, // Missing identity!
        0o644,
        true,
        false,
        false,
    );

    let report = ScanReport::new(
        ScanSummary {
            files_scanned: 2,
            directories_scanned: 1,
            total_bytes: 200,
            is_complete: true,
            error_count: 0,
        },
        vec![valid_entry, invalid_entry],
    );

    let result = store.persist_scan_report(
        "scan-rollback",
        std::path::Path::new("/"),
        300,
        305,
        &report,
    );
    assert!(
        result.is_err(),
        "Persistence should fail when identity is missing"
    );

    let conn = store.raw_connection();
    let scan_count: i64 = conn
        .query_row("SELECT count(*) FROM scans", [], |r| r.get(0))
        .unwrap();
    assert_eq!(
        scan_count, 0,
        "Transaction must rollback cleanly leaving scans empty"
    );

    let obj_count: i64 = conn
        .query_row("SELECT count(*) FROM fs_objects", [], |r| r.get(0))
        .unwrap();
    assert_eq!(
        obj_count, 0,
        "Transaction must rollback cleanly leaving fs_objects empty"
    );
}

#[test]
fn test_g_repeated_scan_does_not_duplicate_fs_objects_or_paths() {
    let dir = tempdir().expect("tempdir failed");
    let root = dir.path();

    let f1 = root.join("file1.txt");
    File::create(&f1).unwrap().write_all(b"Payload").unwrap();

    let report1 = SingleThreadedScanner::scan_report(root).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();

    // First scan persistence
    store
        .persist_scan_report("scan-1", root, 100, 105, &report1)
        .unwrap();

    // Second scan persistence of same unchanged filesystem state
    let report2 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report("scan-2", root, 200, 205, &report2)
        .unwrap();

    let conn = store.raw_connection();

    let scans_count: i64 = conn
        .query_row("SELECT count(*) FROM scans", [], |r| r.get(0))
        .unwrap();
    assert_eq!(scans_count, 2, "There must be 2 scan records");

    let obj_count: i64 = conn
        .query_row("SELECT count(*) FROM fs_objects", [], |r| r.get(0))
        .unwrap();
    assert_eq!(
        obj_count, 1,
        "Repeated scan must NOT duplicate fs_objects rows"
    );

    let path_count: i64 = conn
        .query_row("SELECT count(*) FROM file_paths", [], |r| r.get(0))
        .unwrap();
    assert_eq!(
        path_count, 1,
        "Repeated scan must NOT duplicate file_paths rows"
    );

    let obs_count: i64 = conn
        .query_row("SELECT count(*) FROM scan_observations", [], |r| r.get(0))
        .unwrap();
    assert_eq!(
        obs_count, 2,
        "Scan observations must record observations for both scan-1 and scan-2"
    );
}

#[test]
fn test_h_foreign_key_enforcement() {
    let store = IndexStore::open_in_memory().unwrap();
    let conn = store.raw_connection();

    // Attempt to insert file_paths with a non-existent fs_object_id (e.g. 999999)
    let result = conn.execute(
        "INSERT INTO file_paths (fs_object_id, raw_path, parent_dir, filename, is_symlink) VALUES (?, ?, ?, ?, ?)",
        params![999999, "/bad/path.txt", "/bad", "path.txt", 0],
    );

    assert!(
        result.is_err(),
        "SQLite MUST reject invalid foreign key references"
    );
    let err_msg = result.unwrap_err().to_string();
    assert!(
        err_msg.contains("FOREIGN KEY") || err_msg.contains("foreign key"),
        "Error message should mention foreign key violation: {}",
        err_msg
    );
}
