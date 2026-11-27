use std::fs::{self, File};
use std::io::Write;

use tempfile::tempdir;
use triton_engine::{IndexStore, QueryEngine, SingleThreadedScanner};

#[test]
fn test_a_storage_summary() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let f1 = root.join("f1.txt");
    let f2 = root.join("f2.txt");
    File::create(&f1)
        .unwrap()
        .write_all(b"Payload 100")
        .unwrap();
    File::create(&f2)
        .unwrap()
        .write_all(b"Payload 100")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let summary = QueryEngine::storage_summary(store.raw_connection()).unwrap();
    assert_eq!(summary.total_files, 2);
    assert_eq!(summary.total_paths, 2);
    assert_eq!(summary.logical_path_bytes, 22);
    assert_eq!(summary.total_physical_bytes, 22);
    assert_eq!(summary.duplicate_physical_bytes, 22);
    assert_eq!(summary.reclaimable_bytes, 11);
    assert_eq!(summary.unique_content_bytes, 0);
}

#[test]
fn test_b_largest_files_ordering_and_limits() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("small.txt"))
        .unwrap()
        .write_all(b"123")
        .unwrap();
    File::create(root.join("medium.txt"))
        .unwrap()
        .write_all(b"123456")
        .unwrap();
    File::create(root.join("large.txt"))
        .unwrap()
        .write_all(b"1234567890")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let res = QueryEngine::largest_files(store.raw_connection(), 2).unwrap();
    assert_eq!(res.files.len(), 2);
    assert_eq!(res.files[0].path, root.join("large.txt"));
    assert_eq!(res.files[0].size, 10);
    assert_eq!(res.files[1].path, root.join("medium.txt"));
    assert_eq!(res.files[1].size, 6);
}

#[test]
fn test_c_duplicate_ranking_ordering() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    // Group 1: 3 files of size 10 bytes -> reclaimable = 20
    File::create(root.join("g1_a.bin"))
        .unwrap()
        .write_all(b"1234567890")
        .unwrap();
    File::create(root.join("g1_b.bin"))
        .unwrap()
        .write_all(b"1234567890")
        .unwrap();
    File::create(root.join("g1_c.bin"))
        .unwrap()
        .write_all(b"1234567890")
        .unwrap();

    // Group 2: 2 files of size 5 bytes -> reclaimable = 5
    File::create(root.join("g2_a.bin"))
        .unwrap()
        .write_all(b"12345")
        .unwrap();
    File::create(root.join("g2_b.bin"))
        .unwrap()
        .write_all(b"12345")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let res = QueryEngine::largest_duplicates(store.raw_connection(), 10).unwrap();
    assert_eq!(res.groups.len(), 2);
    assert_eq!(res.groups[0].reclaimable_bytes, 20);
    assert_eq!(res.groups[1].reclaimable_bytes, 5);
}

#[test]
fn test_d_directory_subtree_aggregation() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let sub = root.join("sub");
    fs::create_dir_all(&sub).unwrap();

    File::create(root.join("root_f.txt"))
        .unwrap()
        .write_all(b"100")
        .unwrap();
    File::create(sub.join("sub_f.txt"))
        .unwrap()
        .write_all(b"20000")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let res = QueryEngine::directory_statistics(store.raw_connection(), 10).unwrap();
    let sub_stat = res.directories.iter().find(|d| d.directory == sub).unwrap();
    assert_eq!(sub_stat.file_count, 1);
    assert_eq!(sub_stat.physical_bytes, 5);
}

#[test]
fn test_e_extension_aggregation() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("doc.pdf"))
        .unwrap()
        .write_all(b"PDF")
        .unwrap();
    File::create(root.join("code.rs"))
        .unwrap()
        .write_all(b"Rust")
        .unwrap();
    File::create(root.join("no_ext"))
        .unwrap()
        .write_all(b"NoExt")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let res = QueryEngine::extension_statistics(store.raw_connection(), 10).unwrap();
    assert_eq!(res.extensions.len(), 3);
    assert!(res.extensions.iter().any(|e| e.extension == ".pdf"));
    assert!(res.extensions.iter().any(|e| e.extension == ".rs"));
    assert!(res
        .extensions
        .iter()
        .any(|e| e.extension == "(no extension)"));
}

#[test]
fn test_f_hardlink_statistics() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let f1 = root.join("source.txt");
    let f2 = root.join("link1.txt");
    File::create(&f1)
        .unwrap()
        .write_all(b"Hardlink payload")
        .unwrap();
    fs::hard_link(&f1, &f2).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let res = QueryEngine::hardlink_analysis(store.raw_connection(), 10).unwrap();
    assert_eq!(res.hardlink_object_count, 1);
    assert_eq!(res.objects[0].path_count, 2);
}

#[test]
fn test_g_stale_fingerprint_exclusion() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let f1 = root.join("f1.txt");
    let f2 = root.join("f2.txt");
    File::create(&f1)
        .unwrap()
        .write_all(b"Same payload 100")
        .unwrap();
    File::create(&f2)
        .unwrap()
        .write_all(b"Same payload 100")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();

    let dups_before = QueryEngine::largest_duplicates(store.raw_connection(), 10).unwrap();
    assert_eq!(dups_before.groups.len(), 1);

    // Modify f1
    std::thread::sleep(std::time::Duration::from_millis(10));
    File::create(&f1)
        .unwrap()
        .write_all(b"MODIFIED payload completely different")
        .unwrap();

    let report2 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-2", root, 110, 115, &report2)
        .unwrap();

    let dups_after = QueryEngine::largest_duplicates(store.raw_connection(), 10).unwrap();
    assert_eq!(dups_after.groups.len(), 0);
}

#[test]
fn test_h_empty_database_returns_valid_reports() {
    let store = IndexStore::open_in_memory().unwrap();
    let conn = store.raw_connection();

    let summary = QueryEngine::storage_summary(conn).unwrap();
    assert_eq!(summary.total_files, 0);

    let files = QueryEngine::largest_files(conn, 10).unwrap();
    assert!(files.files.is_empty());

    let dups = QueryEngine::largest_duplicates(conn, 10).unwrap();
    assert!(dups.groups.is_empty());

    let dirs = QueryEngine::directory_statistics(conn, 10).unwrap();
    assert!(dirs.directories.is_empty());

    let exts = QueryEngine::extension_statistics(conn, 10).unwrap();
    assert!(exts.extensions.is_empty());

    let links = QueryEngine::hardlink_analysis(conn, 10).unwrap();
    assert!(links.objects.is_empty());
}

#[test]
fn test_i_determinism_repeated_queries() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("f1.txt"))
        .unwrap()
        .write_all(b"100")
        .unwrap();
    File::create(root.join("f2.txt"))
        .unwrap()
        .write_all(b"2000")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let conn = store.raw_connection();
    let r1 = QueryEngine::largest_files(conn, 10)
        .unwrap()
        .to_json()
        .unwrap();
    let r2 = QueryEngine::largest_files(conn, 10)
        .unwrap()
        .to_json()
        .unwrap();
    assert_eq!(r1, r2);
}

#[test]
fn test_j_query_limits_enforced() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    for i in 0..10 {
        File::create(root.join(format!("f_{i}.txt")))
            .unwrap()
            .write_all(b"Payload")
            .unwrap();
    }

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let res = QueryEngine::largest_files(store.raw_connection(), 3).unwrap();
    assert_eq!(res.files.len(), 3);
}

#[test]
fn test_k_path_vs_physical_accounting_hardlinks() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let f1 = root.join("f1.bin");
    let f2 = root.join("f1_hardlink.bin");
    File::create(&f1).unwrap().write_all(b"1234567890").unwrap();
    fs::hard_link(&f1, &f2).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let summary = QueryEngine::storage_summary(store.raw_connection()).unwrap();
    assert_eq!(summary.total_files, 1, "Hardlinks count as 1 physical file");
    assert_eq!(summary.total_paths, 2, "2 logical path representations");
    assert_eq!(summary.logical_path_bytes, 20);
    assert_eq!(
        summary.total_physical_bytes, 10,
        "Physical bytes is exactly 10"
    );
}

#[test]
fn test_l_change_summary() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("f1.txt"))
        .unwrap()
        .write_all(b"A")
        .unwrap();
    File::create(root.join("f2.txt"))
        .unwrap()
        .write_all(b"B")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();

    // Modify 1 file
    std::thread::sleep(std::time::Duration::from_millis(10));
    File::create(root.join("f1.txt"))
        .unwrap()
        .write_all(b"A_MOD")
        .unwrap();

    let report2 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-2", root, 110, 115, &report2)
        .unwrap();

    let changes = QueryEngine::recent_changes(store.raw_connection(), None).unwrap();
    assert_eq!(changes.scan_id, "scan-2");
    assert_eq!(changes.summary.modified_objects, 1);
    assert_eq!(changes.summary.unchanged_objects, 1);
}

#[test]
fn test_m_read_only_guarantee() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("f1.txt"))
        .unwrap()
        .write_all(b"Payload")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let conn = store.raw_connection();
    let count_before: i64 = conn
        .query_row("SELECT COUNT(*) FROM file_fingerprints", [], |r| r.get(0))
        .unwrap();

    let _s = QueryEngine::storage_summary(conn).unwrap();
    let _l = QueryEngine::largest_files(conn, 10).unwrap();
    let _d = QueryEngine::largest_duplicates(conn, 10).unwrap();
    let _dir = QueryEngine::directory_statistics(conn, 10).unwrap();
    let _ext = QueryEngine::extension_statistics(conn, 10).unwrap();
    let _h = QueryEngine::hardlink_analysis(conn, 10).unwrap();

    let count_after: i64 = conn
        .query_row("SELECT COUNT(*) FROM file_fingerprints", [], |r| r.get(0))
        .unwrap();
    assert_eq!(
        count_before, count_after,
        "Query operations must not mutate database tables"
    );
}

#[test]
fn test_n_root_isolation() {
    let dir = tempdir().unwrap();
    let root_a = dir.path().join("root_a");
    let root_b = dir.path().join("root_b");
    fs::create_dir_all(&root_a).unwrap();
    fs::create_dir_all(&root_b).unwrap();

    File::create(root_a.join("f1.txt"))
        .unwrap()
        .write_all(b"A")
        .unwrap();
    File::create(root_b.join("f2.txt"))
        .unwrap()
        .write_all(b"B")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();

    let report_a = SingleThreadedScanner::scan_report(&root_a).unwrap();
    store
        .persist_scan_report_incremental("scan-a", &root_a, 100, 105, &report_a)
        .unwrap();

    let report_b = SingleThreadedScanner::scan_report(&root_b).unwrap();
    store
        .persist_scan_report_incremental("scan-b", &root_b, 110, 115, &report_b)
        .unwrap();

    let changes_b = QueryEngine::recent_changes(store.raw_connection(), Some("scan-b")).unwrap();
    assert_eq!(changes_b.scan_id, "scan-b");
    assert!(
        changes_b.baseline_scan_id.is_none(),
        "Root B scan must not use Root A baseline"
    );
}
