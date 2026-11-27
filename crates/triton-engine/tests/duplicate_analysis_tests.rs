use rusqlite::params;
use std::fs::{self, File};
use std::io::Write;
use tempfile::tempdir;
use triton_engine::{IndexStore, SingleThreadedScanner};

#[test]
fn test_a_no_duplicates() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("f1.txt"))
        .unwrap()
        .write_all(b"Unique 1")
        .unwrap();
    File::create(root.join("f2.txt"))
        .unwrap()
        .write_all(b"Unique 22")
        .unwrap();

    let report = SingleThreadedScanner::scan_report(root).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_id = "scan-no-dups";
    store
        .persist_scan_report(scan_id, root, 100, 105, &report)
        .unwrap();
    store
        .compute_and_persist_content_identities(scan_id)
        .unwrap();

    let analysis = store.analyze_duplicates().unwrap();

    assert_eq!(analysis.duplicate_group_count, 0);
    assert_eq!(analysis.total_reclaimable_bytes, 0);
    assert_eq!(analysis.unique_content_count, 2);
}

#[test]
fn test_b_two_distinct_identical_files() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let payload = b"Identical payload content 12345";
    File::create(root.join("f1.txt"))
        .unwrap()
        .write_all(payload)
        .unwrap();
    File::create(root.join("f2.txt"))
        .unwrap()
        .write_all(payload)
        .unwrap();

    let report = SingleThreadedScanner::scan_report(root).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_id = "scan-two-dups";
    store
        .persist_scan_report(scan_id, root, 100, 105, &report)
        .unwrap();
    store
        .compute_and_persist_content_identities(scan_id)
        .unwrap();

    let analysis = store.analyze_duplicates().unwrap();

    assert_eq!(analysis.duplicate_group_count, 1);
    assert_eq!(analysis.total_reclaimable_bytes, payload.len() as u64);

    let group = &analysis.groups[0];
    assert_eq!(group.physical_object_count, 2);
    assert_eq!(group.path_count, 2);
    assert_eq!(group.reclaimable_bytes, payload.len() as u64);
}

#[test]
fn test_c_three_identical_files() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let payload = b"Triple payload bytes";
    let size = payload.len() as u64;

    File::create(root.join("f1.txt"))
        .unwrap()
        .write_all(payload)
        .unwrap();
    File::create(root.join("f2.txt"))
        .unwrap()
        .write_all(payload)
        .unwrap();
    File::create(root.join("f3.txt"))
        .unwrap()
        .write_all(payload)
        .unwrap();

    let report = SingleThreadedScanner::scan_report(root).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_id = "scan-triple";
    store
        .persist_scan_report(scan_id, root, 100, 105, &report)
        .unwrap();
    store
        .compute_and_persist_content_identities(scan_id)
        .unwrap();

    let analysis = store.analyze_duplicates().unwrap();

    assert_eq!(analysis.duplicate_group_count, 1);
    assert_eq!(analysis.total_reclaimable_bytes, 2 * size);

    let group = &analysis.groups[0];
    assert_eq!(group.physical_object_count, 3);
    assert_eq!(group.path_count, 3);
    assert_eq!(group.reclaimable_bytes, 2 * size);
}

#[test]
fn test_d_different_sizes_do_not_group() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("f1.txt"))
        .unwrap()
        .write_all(b"Size A")
        .unwrap();
    File::create(root.join("f2.txt"))
        .unwrap()
        .write_all(b"Size B!")
        .unwrap();

    let report = SingleThreadedScanner::scan_report(root).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_id = "scan-diff-sizes";
    store
        .persist_scan_report(scan_id, root, 100, 105, &report)
        .unwrap();
    store
        .compute_and_persist_content_identities(scan_id)
        .unwrap();

    let analysis = store.analyze_duplicates().unwrap();
    assert_eq!(analysis.duplicate_group_count, 0);
}

#[test]
fn test_e_same_size_different_contents_do_not_group() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("f1.txt"))
        .unwrap()
        .write_all(b"12345")
        .unwrap();
    File::create(root.join("f2.txt"))
        .unwrap()
        .write_all(b"abcde")
        .unwrap();

    let report = SingleThreadedScanner::scan_report(root).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_id = "scan-same-size-diff-content";
    store
        .persist_scan_report(scan_id, root, 100, 105, &report)
        .unwrap();
    store
        .compute_and_persist_content_identities(scan_id)
        .unwrap();

    let analysis = store.analyze_duplicates().unwrap();
    assert_eq!(analysis.duplicate_group_count, 0);
}

#[test]
fn test_f_hardlinks_only_are_not_duplicates() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let f1 = root.join("source.txt");
    File::create(&f1)
        .unwrap()
        .write_all(b"Hardlink content payload")
        .unwrap();

    let f2 = root.join("hardlink.txt");
    fs::hard_link(&f1, &f2).unwrap();

    let report = SingleThreadedScanner::scan_report(root).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_id = "scan-hardlinks-only";
    store
        .persist_scan_report(scan_id, root, 100, 105, &report)
        .unwrap();
    store
        .compute_and_persist_content_identities(scan_id)
        .unwrap();

    let analysis = store.analyze_duplicates().unwrap();

    // 1 physical object with 2 paths MUST NOT be counted as duplicate group or reclaimable storage!
    assert_eq!(analysis.duplicate_group_count, 0);
    assert_eq!(analysis.total_physical_objects, 1);
    assert_eq!(analysis.total_paths, 2);
    assert_eq!(analysis.total_reclaimable_bytes, 0);
}

#[test]
fn test_g_hardlinks_plus_actual_duplicate() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let payload = b"Payload for hardlink + duplicate test";
    let size = payload.len() as u64;

    // Physical Object A (2 hardlink paths)
    let f1 = root.join("objA_path1.txt");
    File::create(&f1).unwrap().write_all(payload).unwrap();
    let f2 = root.join("objA_path2_link.txt");
    fs::hard_link(&f1, &f2).unwrap();

    // Physical Object B (1 path, distinct inode, same bytes)
    let f3 = root.join("objB_path3.txt");
    File::create(&f3).unwrap().write_all(payload).unwrap();

    let report = SingleThreadedScanner::scan_report(root).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_id = "scan-hardlink-plus-dup";
    store
        .persist_scan_report(scan_id, root, 100, 105, &report)
        .unwrap();
    store
        .compute_and_persist_content_identities(scan_id)
        .unwrap();

    let analysis = store.analyze_duplicates().unwrap();

    assert_eq!(analysis.duplicate_group_count, 1);
    assert_eq!(analysis.total_physical_objects, 2);
    assert_eq!(analysis.total_paths, 3);
    assert_eq!(analysis.total_reclaimable_bytes, size); // Exactly 1 copy reclaimable!

    let group = &analysis.groups[0];
    assert_eq!(group.physical_object_count, 2);
    assert_eq!(group.path_count, 3);
    assert_eq!(group.reclaimable_bytes, size);
}

#[test]
fn test_h_multiple_duplicate_groups() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let payload_x = b"Payload X 123";
    let payload_y = b"Payload Y 45678";

    // Group 1: A, B (content X)
    File::create(root.join("a.txt"))
        .unwrap()
        .write_all(payload_x)
        .unwrap();
    File::create(root.join("b.txt"))
        .unwrap()
        .write_all(payload_x)
        .unwrap();

    // Group 2: C, D, E (content Y)
    File::create(root.join("c.txt"))
        .unwrap()
        .write_all(payload_y)
        .unwrap();
    File::create(root.join("d.txt"))
        .unwrap()
        .write_all(payload_y)
        .unwrap();
    File::create(root.join("e.txt"))
        .unwrap()
        .write_all(payload_y)
        .unwrap();

    // Unique: F
    File::create(root.join("f.txt"))
        .unwrap()
        .write_all(b"Unique F")
        .unwrap();

    let report = SingleThreadedScanner::scan_report(root).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_id = "scan-multi-groups";
    store
        .persist_scan_report(scan_id, root, 100, 105, &report)
        .unwrap();
    store
        .compute_and_persist_content_identities(scan_id)
        .unwrap();

    let analysis = store.analyze_duplicates().unwrap();

    assert_eq!(analysis.duplicate_group_count, 2);
    assert_eq!(analysis.unique_content_count, 1);
    assert_eq!(analysis.total_physical_objects, 6);
    assert_eq!(
        analysis.total_reclaimable_bytes,
        (payload_x.len() as u64) + 2 * (payload_y.len() as u64)
    );
}

#[test]
fn test_i_stale_fingerprint_excluded_from_analysis() {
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

    let report = SingleThreadedScanner::scan_report(root).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_id = "scan-stale";
    store
        .persist_scan_report(scan_id, root, 100, 105, &report)
        .unwrap();
    store
        .compute_and_persist_content_identities(scan_id)
        .unwrap();

    let analysis_before = store.analyze_duplicates().unwrap();
    assert_eq!(analysis_before.duplicate_group_count, 1);

    // Simulate stale fingerprint by modifying version state in DB (e.g. size changed from 11 to 99)
    let conn = store.raw_connection();
    conn.execute(
        "UPDATE file_version_states SET size = 99 WHERE fs_object_id = 1",
        params![],
    )
    .unwrap();

    let analysis_after = store.analyze_duplicates().unwrap();
    // Stale fingerprint for fs_object_id = 1 MUST be excluded from analysis!
    assert_eq!(
        analysis_after.duplicate_group_count, 0,
        "Stale fingerprint must be excluded from duplicate analysis"
    );
}

#[test]
fn test_j_failed_fingerprint_excluded_from_analysis() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("f1.txt"))
        .unwrap()
        .write_all(b"Payload")
        .unwrap();
    File::create(root.join("f2.txt"))
        .unwrap()
        .write_all(b"Payload")
        .unwrap();

    let report = SingleThreadedScanner::scan_report(root).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_id = "scan-failed-fingerprint";
    store
        .persist_scan_report(scan_id, root, 100, 105, &report)
        .unwrap();

    // Do NOT call compute_and_persist_content_identities (so fingerprints are missing)
    let analysis = store.analyze_duplicates().unwrap();
    assert_eq!(analysis.duplicate_group_count, 0);
}

#[test]
fn test_k_deterministic_report_ordering() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("a.txt"))
        .unwrap()
        .write_all(b"Group 1")
        .unwrap();
    File::create(root.join("b.txt"))
        .unwrap()
        .write_all(b"Group 1")
        .unwrap();
    File::create(root.join("c.txt"))
        .unwrap()
        .write_all(b"Group 2")
        .unwrap();
    File::create(root.join("d.txt"))
        .unwrap()
        .write_all(b"Group 2")
        .unwrap();

    let report = SingleThreadedScanner::scan_report(root).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_id = "scan-determinism";
    store
        .persist_scan_report(scan_id, root, 100, 105, &report)
        .unwrap();
    store
        .compute_and_persist_content_identities(scan_id)
        .unwrap();

    let json1 = store.analyze_duplicates().unwrap().to_json().unwrap();
    let json2 = store.analyze_duplicates().unwrap().to_json().unwrap();

    assert_eq!(
        json1, json2,
        "Duplicate analysis report JSON output MUST be 100% deterministic across repeated runs"
    );
}

#[test]
fn test_l_storage_accounting_verification() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let payload_100 = vec![b'X'; 100];

    // Physical Object 1 (2 hardlink paths) -> size 100
    let f1 = root.join("obj1_p1.bin");
    File::create(&f1).unwrap().write_all(&payload_100).unwrap();
    let f2 = root.join("obj1_p2.bin");
    fs::hard_link(&f1, &f2).unwrap();

    // Physical Object 2 (1 path) -> size 100 (duplicate of Object 1)
    let f3 = root.join("obj2_p3.bin");
    File::create(&f3).unwrap().write_all(&payload_100).unwrap();

    // Physical Object 3 (1 path) -> size 50 (unique file)
    let f4 = root.join("obj3_p4.bin");
    File::create(&f4).unwrap().write_all(&[b'Y'; 50]).unwrap();

    let report = SingleThreadedScanner::scan_report(root).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_id = "scan-storage-acc";
    store
        .persist_scan_report(scan_id, root, 100, 105, &report)
        .unwrap();
    store
        .compute_and_persist_content_identities(scan_id)
        .unwrap();

    let analysis = store.analyze_duplicates().unwrap();

    assert_eq!(analysis.total_physical_objects, 3);
    assert_eq!(analysis.total_paths, 4);
    assert_eq!(
        analysis.logical_path_bytes, 350,
        "Logical path bytes = 100 + 100 + 100 + 50 = 350"
    );
    assert_eq!(
        analysis.total_physical_bytes, 250,
        "Total physical bytes = 100 + 100 + 50 = 250"
    );
    assert_eq!(
        analysis.total_reclaimable_bytes, 100,
        "Reclaimable bytes = 100 (Object 2 duplicate of Object 1)"
    );
}
