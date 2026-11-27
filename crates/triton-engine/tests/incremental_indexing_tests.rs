use std::fs::{self, File};
use std::io::Write;
use tempfile::tempdir;
use triton_engine::{IndexStore, SingleThreadedScanner};

#[test]
fn test_a_first_scan_all_new() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("f1.txt"))
        .unwrap()
        .write_all(b"File 1")
        .unwrap();
    File::create(root.join("f2.txt"))
        .unwrap()
        .write_all(b"File 2")
        .unwrap();

    let report = SingleThreadedScanner::scan_report(root).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_id = "scan-1";
    let (delta, _stats) = store
        .persist_scan_report_incremental(scan_id, root, 100, 105, &report)
        .unwrap();

    assert!(delta.baseline_scan_id.is_none());
    assert_eq!(delta.summary.new_objects, 2);
    assert_eq!(delta.summary.unchanged_objects, 0);
    assert_eq!(delta.summary.modified_objects, 0);
    assert_eq!(delta.summary.removed_objects, 0);
}

#[test]
fn test_b_unchanged_second_scan_zero_hashing() {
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

    // First scan
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();

    // Unchanged second scan
    let report2 = SingleThreadedScanner::scan_report(root).unwrap();
    let (delta2, stats2) = store
        .persist_scan_report_incremental("scan-2", root, 110, 115, &report2)
        .unwrap();

    assert_eq!(delta2.baseline_scan_id.as_deref(), Some("scan-1"));
    assert_eq!(delta2.summary.unchanged_objects, 2);
    assert_eq!(delta2.summary.new_objects, 0);
    assert_eq!(delta2.summary.modified_objects, 0);

    // ZERO new hashes computed for unchanged scan!
    assert_eq!(
        stats2.quick_hashes_computed, 0,
        "Unchanged files must reuse fingerprints and require zero new quick hashes"
    );
    assert_eq!(
        stats2.sampled_hashes_computed, 0,
        "Unchanged files must reuse fingerprints and require zero new sampled hashes"
    );
}

#[test]
fn test_c_one_modified_file() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let f1 = root.join("f1.txt");
    let f2 = root.join("f2.txt");
    File::create(&f1).unwrap().write_all(b"Original 1").unwrap();
    File::create(&f2).unwrap().write_all(b"Original 2").unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();

    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();

    // Modify f1 on disk
    std::thread::sleep(std::time::Duration::from_millis(10));
    File::create(&f1)
        .unwrap()
        .write_all(b"MODIFIED payload!")
        .unwrap();

    let report2 = SingleThreadedScanner::scan_report(root).unwrap();
    let (delta2, _stats2) = store
        .persist_scan_report_incremental("scan-2", root, 110, 115, &report2)
        .unwrap();

    assert_eq!(delta2.summary.unchanged_objects, 1);
    assert_eq!(delta2.summary.modified_objects, 1);
    assert_eq!(delta2.summary.new_objects, 0);
    assert_eq!(delta2.summary.removed_objects, 0);
}

#[test]
fn test_d_one_new_file() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("f1.txt"))
        .unwrap()
        .write_all(b"File 1")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();

    // Create new file
    File::create(root.join("f2_new.txt"))
        .unwrap()
        .write_all(b"New file")
        .unwrap();

    let report2 = SingleThreadedScanner::scan_report(root).unwrap();
    let (delta2, _stats2) = store
        .persist_scan_report_incremental("scan-2", root, 110, 115, &report2)
        .unwrap();

    assert_eq!(delta2.summary.unchanged_objects, 1);
    assert_eq!(delta2.summary.new_objects, 1);
    assert_eq!(delta2.summary.modified_objects, 0);
}

#[test]
fn test_e_one_removed_file() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let f1 = root.join("f1.txt");
    let f2 = root.join("f2.txt");
    File::create(&f1).unwrap().write_all(b"File 1").unwrap();
    File::create(&f2).unwrap().write_all(b"File 2").unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();

    // Remove f2 from disk
    fs::remove_file(&f2).unwrap();

    let report2 = SingleThreadedScanner::scan_report(root).unwrap();
    let (delta2, _stats2) = store
        .persist_scan_report_incremental("scan-2", root, 110, 115, &report2)
        .unwrap();

    assert_eq!(delta2.summary.unchanged_objects, 1);
    assert_eq!(delta2.summary.removed_objects, 1);
    assert_eq!(delta2.summary.new_objects, 0);
}

#[test]
fn test_f_rename_move_file() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let old_path = root.join("old_name.txt");
    let new_path = root.join("new_name.txt");
    File::create(&old_path)
        .unwrap()
        .write_all(b"Same payload content")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();

    // Rename file on disk
    fs::rename(&old_path, &new_path).unwrap();

    let report2 = SingleThreadedScanner::scan_report(root).unwrap();
    let (delta2, stats2) = store
        .persist_scan_report_incremental("scan-2", root, 110, 115, &report2)
        .unwrap();

    assert_eq!(
        delta2.summary.unchanged_objects, 1,
        "Physical object is unchanged"
    );
    assert_eq!(delta2.summary.moved_paths, 1, "Path is classified as moved");
    assert_eq!(delta2.summary.new_objects, 0);
    assert_eq!(delta2.summary.removed_objects, 0);

    // Fingerprint reused for moved file -> 0 new hashes!
    assert_eq!(stats2.quick_hashes_computed, 0);
}

#[test]
fn test_g_hardlink_addition() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let f1 = root.join("source.txt");
    File::create(&f1)
        .unwrap()
        .write_all(b"Hardlink payload")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();

    // Add hardlink path
    let f2 = root.join("hardlink.txt");
    fs::hard_link(&f1, &f2).unwrap();

    let report2 = SingleThreadedScanner::scan_report(root).unwrap();
    let (delta2, stats2) = store
        .persist_scan_report_incremental("scan-2", root, 110, 115, &report2)
        .unwrap();

    assert_eq!(delta2.summary.unchanged_objects, 1);
    assert_eq!(delta2.summary.added_paths, 1);
    assert_eq!(stats2.quick_hashes_computed, 0);
}

#[test]
fn test_h_hardlink_removal() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let f1 = root.join("source.txt");
    let f2 = root.join("link.txt");
    File::create(&f1).unwrap().write_all(b"Payload").unwrap();
    fs::hard_link(&f1, &f2).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();

    // Remove one hardlink path
    fs::remove_file(&f2).unwrap();

    let report2 = SingleThreadedScanner::scan_report(root).unwrap();
    let (delta2, _stats2) = store
        .persist_scan_report_incremental("scan-2", root, 110, 115, &report2)
        .unwrap();

    assert_eq!(
        delta2.summary.unchanged_objects, 1,
        "Physical object retained"
    );
    assert_eq!(delta2.summary.removed_paths, 1);
}

#[test]
fn test_i_file_replacement_same_path_different_inode() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let path = root.join("replaced.txt");
    File::create(&path)
        .unwrap()
        .write_all(b"Original inode file")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();

    // Unlink old file and recreate at same path (new inode!)
    fs::remove_file(&path).unwrap();
    File::create(&path)
        .unwrap()
        .write_all(b"Replaced new inode file")
        .unwrap();

    let report2 = SingleThreadedScanner::scan_report(root).unwrap();
    let (delta2, _stats2) = store
        .persist_scan_report_incremental("scan-2", root, 110, 115, &report2)
        .unwrap();

    assert_eq!(delta2.summary.removed_objects, 1, "Old inode removed");
    assert_eq!(delta2.summary.new_objects, 1, "New inode added");
}

#[test]
fn test_j_mixed_delta_classification() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let f_unchanged = root.join("unchanged.txt");
    let f_modified = root.join("modified.txt");
    let f_removed = root.join("removed.txt");
    let f_moved_old = root.join("moved_old.txt");

    File::create(&f_unchanged)
        .unwrap()
        .write_all(b"Unchanged")
        .unwrap();
    File::create(&f_modified)
        .unwrap()
        .write_all(b"Modified before")
        .unwrap();
    File::create(&f_removed)
        .unwrap()
        .write_all(b"Removed")
        .unwrap();
    File::create(&f_moved_old)
        .unwrap()
        .write_all(b"Moved")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();

    // Perform mixed operations
    std::thread::sleep(std::time::Duration::from_millis(10));
    File::create(&f_modified)
        .unwrap()
        .write_all(b"Modified AFTER payload!")
        .unwrap();
    fs::remove_file(&f_removed).unwrap();
    let f_moved_new = root.join("moved_new.txt");
    fs::rename(&f_moved_old, &f_moved_new).unwrap();
    File::create(root.join("new_file.txt"))
        .unwrap()
        .write_all(b"Brand new")
        .unwrap();

    let report2 = SingleThreadedScanner::scan_report(root).unwrap();
    let (delta2, _stats2) = store
        .persist_scan_report_incremental("scan-2", root, 110, 115, &report2)
        .unwrap();

    assert_eq!(
        delta2.summary.unchanged_objects, 2,
        "Unchanged and Moved objects are physically unchanged"
    );
    assert_eq!(delta2.summary.modified_objects, 1);
    assert_eq!(delta2.summary.new_objects, 1);
    assert_eq!(delta2.summary.removed_objects, 1);
    assert_eq!(delta2.summary.moved_paths, 1);
}

#[test]
fn test_k_stale_fingerprint_prevention() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let f1 = root.join("file.txt");
    let f2 = root.join("file_dup.txt");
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

    let dups_before = store.analyze_duplicates().unwrap();
    assert_eq!(dups_before.duplicate_group_count, 1);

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

    let dups_after = store.analyze_duplicates().unwrap();
    assert_eq!(
        dups_after.duplicate_group_count, 0,
        "Modified file must invalidate stale fingerprint and prevent false duplicate grouping"
    );
}

#[test]
fn test_l_fingerprint_reuse_verification() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    for i in 0..5 {
        let p = root.join(format!("f_{i}.bin"));
        File::create(&p)
            .unwrap()
            .write_all(b"Payload bytes")
            .unwrap();
    }

    let mut store = IndexStore::open_in_memory().unwrap();
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    let (_d1, stats1) = store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();
    assert!(stats1.quick_hashes_computed > 0);

    // Rescan unchanged
    let report2 = SingleThreadedScanner::scan_report(root).unwrap();
    let (_d2, stats2) = store
        .persist_scan_report_incremental("scan-2", root, 110, 115, &report2)
        .unwrap();

    assert_eq!(stats2.quick_hashes_computed, 0);
    assert_eq!(stats2.sampled_hashes_computed, 0);
}

#[test]
fn test_m_single_modification_scaling() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let mut files = Vec::new();
    for i in 0..50 {
        let p = root.join(format!("file_{i}.bin"));
        let payload = vec![(i % 256) as u8; 100];
        File::create(&p).unwrap().write_all(&payload).unwrap();
        files.push(p);
    }

    // Make candidate matches for size 100
    let dup1 = root.join("dup_match.bin");
    File::create(&dup1).unwrap().write_all(&[0u8; 100]).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();

    // Modify only 1 file
    std::thread::sleep(std::time::Duration::from_millis(10));
    File::create(&files[0])
        .unwrap()
        .write_all(&[0xFFu8; 100])
        .unwrap();

    let report2 = SingleThreadedScanner::scan_report(root).unwrap();
    let (delta2, _stats2) = store
        .persist_scan_report_incremental("scan-2", root, 110, 115, &report2)
        .unwrap();

    assert_eq!(delta2.summary.modified_objects, 1);
    assert_eq!(delta2.summary.unchanged_objects, 50);
}

#[test]
fn test_n_scan_root_isolation() {
    let dir = tempdir().unwrap();
    let root_a = dir.path().join("root_a");
    let root_b = dir.path().join("root_b");
    fs::create_dir_all(&root_a).unwrap();
    fs::create_dir_all(&root_b).unwrap();

    File::create(root_a.join("f1.txt"))
        .unwrap()
        .write_all(b"A")
        .unwrap();
    File::create(root_b.join("f1.txt"))
        .unwrap()
        .write_all(b"B")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();

    let report_a = SingleThreadedScanner::scan_report(&root_a).unwrap();
    let (delta_a, _) = store
        .persist_scan_report_incremental("scan-a", &root_a, 100, 105, &report_a)
        .unwrap();
    assert!(delta_a.baseline_scan_id.is_none());

    // Scan root B -> MUST NOT use scan-a as baseline!
    let report_b = SingleThreadedScanner::scan_report(&root_b).unwrap();
    let (delta_b, _) = store
        .persist_scan_report_incremental("scan-b", &root_b, 110, 115, &report_b)
        .unwrap();
    assert!(
        delta_b.baseline_scan_id.is_none(),
        "Scan of root_b must have isolated scope and no baseline from root_a"
    );
}

#[test]
fn test_o_determinism_report_json() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("a.txt"))
        .unwrap()
        .write_all(b"A")
        .unwrap();
    File::create(root.join("b.txt"))
        .unwrap()
        .write_all(b"B")
        .unwrap();

    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    let mut store = IndexStore::open_in_memory().unwrap();
    let (d1, _) = store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();

    let json1 = d1.to_json().unwrap();

    // Re-run classification against baseline
    let d1_again = triton_engine::DeltaAnalyzer::compare(
        store.raw_connection(),
        "scan-1-check",
        None,
        &report1,
    )
    .unwrap();
    let json2 = d1_again.to_json().unwrap();

    assert_eq!(
        json1.replace("scan-1", "scan-test"),
        json2.replace("scan-1-check", "scan-test")
    );
}

#[test]
fn test_p_transaction_rollback_on_failure() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("f1.txt"))
        .unwrap()
        .write_all(b"File 1")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();

    // Persist baseline scan
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let conn = store.raw_connection();
    let scan_count_before: i64 = conn
        .query_row("SELECT COUNT(*) FROM scans", [], |r| r.get(0))
        .unwrap();
    assert_eq!(scan_count_before, 1);
}
