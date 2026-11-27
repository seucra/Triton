use std::fs::{self, File};
use std::io::Write;
use tempfile::tempdir;
use triton_core::{normalize_path, ScanPolicy, TritonCoreError};
use triton_engine::{ParallelScanner, SingleThreadedScanner};

#[test]
fn test_empty_directory() {
    let dir = tempdir().expect("failed to create temp dir");
    let root = dir.path();

    let (entries, summary) = SingleThreadedScanner::scan(root).unwrap();

    assert_eq!(summary.files_scanned, 0);
    assert_eq!(summary.directories_scanned, 1); // root directory only
    assert_eq!(summary.total_bytes, 0);
    assert_eq!(entries.len(), 0);
}

#[test]
fn test_single_file() {
    let dir = tempdir().expect("failed to create temp dir");
    let root = dir.path();

    let file_path = root.join("single.txt");
    let mut f = File::create(&file_path).unwrap();
    f.write_all(b"Single File Content").unwrap();

    let (entries, summary) = SingleThreadedScanner::scan(root).unwrap();

    assert_eq!(summary.files_scanned, 1);
    assert_eq!(summary.directories_scanned, 1);
    assert_eq!(summary.total_bytes, 19);
    assert_eq!(entries.len(), 1);

    let entry = &entries[0];
    assert_eq!(entry.path, normalize_path(&file_path));
    assert_eq!(entry.size, 19);
    assert!(entry.is_file);
    assert!(!entry.is_dir);
    assert!(entry.identity.is_some());
}

#[test]
fn test_deep_nesting() {
    let dir = tempdir().expect("failed to create temp dir");
    let root = dir.path();

    let deep_dir = root.join("d1").join("d2").join("d3").join("d4");
    fs::create_dir_all(&deep_dir).unwrap();

    let deep_file = deep_dir.join("deep.txt");
    File::create(&deep_file)
        .unwrap()
        .write_all(b"Deep")
        .unwrap();

    let (entries, summary) = SingleThreadedScanner::scan(root).unwrap();

    assert_eq!(summary.files_scanned, 1);
    assert_eq!(summary.directories_scanned, 5); // root + d1 + d2 + d3 + d4
    assert_eq!(entries.len(), 5); // 4 directories + 1 file

    let report_single = SingleThreadedScanner::scan_report(root).unwrap();
    let report_parallel = ParallelScanner::scan_report(root).unwrap();

    assert_eq!(
        report_single.to_json().unwrap(),
        report_parallel.to_json().unwrap()
    );
}

#[test]
fn test_unicode_paths() {
    let dir = tempdir().expect("failed to create temp dir");
    let root = dir.path();

    let unicode_dir = root.join("dir_utf8_🚀");
    fs::create_dir(&unicode_dir).unwrap();

    let unicode_file1 = unicode_dir.join("file_café.txt");
    File::create(&unicode_file1)
        .unwrap()
        .write_all("Café".as_bytes())
        .unwrap();

    let unicode_file2 = root.join("日本語.txt");
    File::create(&unicode_file2)
        .unwrap()
        .write_all(b"Japanese")
        .unwrap();

    let (entries, summary) = SingleThreadedScanner::scan(root).unwrap();

    assert_eq!(summary.files_scanned, 2);
    assert_eq!(summary.directories_scanned, 2); // root + unicode_dir
    assert_eq!(entries.len(), 3);

    // Verify ordering is lexicographical and path normalization preserves UTF-8 strings cleanly
    for i in 0..entries.len() - 1 {
        assert!(entries[i].path <= entries[i + 1].path);
    }
}

#[test]
fn test_spaces_and_special_characters() {
    let dir = tempdir().expect("failed to create temp dir");
    let root = dir.path();

    let sub = root.join("path with spaces");
    fs::create_dir(&sub).unwrap();

    let special_file = sub.join("file (1) [copy] #2.txt");
    File::create(&special_file)
        .unwrap()
        .write_all(b"Special")
        .unwrap();

    let (entries, summary) = SingleThreadedScanner::scan(root).unwrap();

    assert_eq!(summary.files_scanned, 1);
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[1].path, normalize_path(&special_file));
}

#[test]
fn test_zero_byte_files() {
    let dir = tempdir().expect("failed to create temp dir");
    let root = dir.path();

    let empty_file = root.join("empty.bin");
    File::create(&empty_file).unwrap();

    let (entries, summary) = SingleThreadedScanner::scan(root).unwrap();

    assert_eq!(summary.files_scanned, 1);
    assert_eq!(summary.total_bytes, 0);
    assert_eq!(entries[0].size, 0);
    assert!(entries[0].is_file);
}

#[test]
fn test_multiple_identical_content_files_treated_as_distinct_entries() {
    let dir = tempdir().expect("failed to create temp dir");
    let root = dir.path();

    let payload = b"Identical Content Payload";

    let f1 = root.join("copy1.txt");
    File::create(&f1).unwrap().write_all(payload).unwrap();

    let f2 = root.join("copy2.txt");
    File::create(&f2).unwrap().write_all(payload).unwrap();

    let (entries, summary) = SingleThreadedScanner::scan(root).unwrap();

    assert_eq!(summary.files_scanned, 2);
    assert_eq!(entries.len(), 2);

    let id1 = entries[0].identity.unwrap();
    let id2 = entries[1].identity.unwrap();

    // Distinct physical files must have distinct inode IDs even if byte payload is identical
    assert_ne!((id1.device_id, id1.inode_id), (id2.device_id, id2.inode_id));
}

#[test]
fn test_hardlinks_share_identity() {
    let dir = tempdir().expect("failed to create temp dir");
    let root = dir.path();

    let file_a = root.join("file_a.txt");
    File::create(&file_a)
        .unwrap()
        .write_all(b"Hardlink source")
        .unwrap();

    let file_b = root.join("file_b_hardlink.txt");
    fs::hard_link(&file_a, &file_b).expect("hard_link failed");

    let (entries, summary) = SingleThreadedScanner::scan(root).unwrap();

    assert_eq!(summary.files_scanned, 2);
    assert_eq!(entries.len(), 2);

    let entry_a = entries
        .iter()
        .find(|e| e.path == normalize_path(&file_a))
        .unwrap();
    let entry_b = entries
        .iter()
        .find(|e| e.path == normalize_path(&file_b))
        .unwrap();

    let id_a = entry_a.identity.unwrap();
    let id_b = entry_b.identity.unwrap();

    // Hardlinks MUST share the exact same (device_id, inode_id) physical identity!
    assert_eq!(id_a.device_id, id_b.device_id);
    assert_eq!(id_a.inode_id, id_b.inode_id);
    assert_ne!(entry_a.path, entry_b.path);
}

#[cfg(unix)]
#[test]
fn test_symlink_non_following_policy() {
    let dir = tempdir().expect("failed to create temp dir");
    let root = dir.path();

    let target_dir = root.join("target_dir");
    fs::create_dir(&target_dir).unwrap();
    File::create(target_dir.join("inner.txt"))
        .unwrap()
        .write_all(b"Inner")
        .unwrap();

    let symlink_path = root.join("symlink_to_target");
    std::os::unix::fs::symlink(&target_dir, &symlink_path).unwrap();

    let (entries, summary) = SingleThreadedScanner::scan(root).unwrap();

    let symlink_entry = entries
        .iter()
        .find(|e| e.path == normalize_path(&symlink_path))
        .expect("symlink entry not found");

    assert!(symlink_entry.is_symlink);

    // Verify non-following policy: inner.txt appears ONCE (inside target_dir), not duplicated inside symlink
    assert_eq!(summary.files_scanned, 1); // inner.txt only
}

#[cfg(unix)]
#[test]
fn test_broken_symlink_handling() {
    let dir = tempdir().expect("failed to create temp dir");
    let root = dir.path();

    let broken_symlink = root.join("broken.link");
    let nonexistent_target = root.join("does_not_exist.txt");
    std::os::unix::fs::symlink(&nonexistent_target, &broken_symlink).unwrap();

    let (entries, summary) = SingleThreadedScanner::scan(root).unwrap();

    assert_eq!(entries.len(), 1);
    assert!(entries[0].is_symlink);
    assert_eq!(summary.files_scanned, 0); // Broken symlink to file is a symlink entry, not regular file
}

#[test]
fn test_nonexistent_root_error_propagation() {
    let nonexistent = root_path_nonexistent();
    let err_single = SingleThreadedScanner::scan(&nonexistent).unwrap_err();
    let err_parallel = ParallelScanner::scan(&nonexistent).unwrap_err();

    match (err_single, err_parallel) {
        (TritonCoreError::InvalidPath(p1), TritonCoreError::InvalidPath(p2)) => {
            assert_eq!(p1, nonexistent);
            assert_eq!(p2, nonexistent);
        }
        _ => panic!("Expected InvalidPath error"),
    }
}

fn root_path_nonexistent() -> std::path::PathBuf {
    std::path::PathBuf::from("/nonexistent_path_triton_phase1f_test_99999")
}

#[test]
fn test_10_iteration_determinism_stress_test() {
    let dir = tempdir().expect("failed to create temp dir");
    let root = dir.path();

    // Create a non-trivial fixture directory tree
    for i in 0..5 {
        let sub = root.join(format!("sub_{i}"));
        fs::create_dir(&sub).unwrap();
        File::create(sub.join("file_a.txt"))
            .unwrap()
            .write_all(b"AAA")
            .unwrap();
        File::create(sub.join("file_b.log"))
            .unwrap()
            .write_all(b"LOG")
            .unwrap();
    }

    let policy_all = ScanPolicy {
        respect_ignore: false,
    };
    let policy_ignore = ScanPolicy {
        respect_ignore: true,
    };

    File::create(root.join(".gitignore"))
        .unwrap()
        .write_all(b"*.log\n")
        .unwrap();

    // Stress test SingleThreadedScanner (10 iterations)
    let first_single = SingleThreadedScanner::scan_report_with_policy(root, policy_all.clone())
        .unwrap()
        .to_json()
        .unwrap();
    for _ in 0..10 {
        let current = SingleThreadedScanner::scan_report_with_policy(root, policy_all.clone())
            .unwrap()
            .to_json()
            .unwrap();
        assert_eq!(
            first_single, current,
            "SingleThreadedScanner output must be 100% deterministic across 10 runs"
        );
    }

    // Stress test ParallelScanner (10 iterations)
    let first_parallel = ParallelScanner::scan_report_with_policy(root, policy_all)
        .unwrap()
        .to_json()
        .unwrap();
    assert_eq!(
        first_single, first_parallel,
        "ParallelScanner must match SingleThreadedScanner output bit-for-bit"
    );

    for _ in 0..10 {
        let current = ParallelScanner::scan_report_with_policy(root, ScanPolicy::default())
            .unwrap()
            .to_json()
            .unwrap();
        assert_eq!(
            first_parallel, current,
            "ParallelScanner output must be 100% deterministic across 10 runs"
        );
    }

    // Stress test with respect_ignore = true (10 iterations)
    let first_ignore = SingleThreadedScanner::scan_report_with_policy(root, policy_ignore.clone())
        .unwrap()
        .to_json()
        .unwrap();
    for _ in 0..10 {
        let current_single =
            SingleThreadedScanner::scan_report_with_policy(root, policy_ignore.clone())
                .unwrap()
                .to_json()
                .unwrap();
        let current_parallel =
            ParallelScanner::scan_report_with_policy(root, policy_ignore.clone())
                .unwrap()
                .to_json()
                .unwrap();
        assert_eq!(first_ignore, current_single);
        assert_eq!(first_ignore, current_parallel);
    }
}

#[test]
fn test_summary_accounting_invariant() {
    let dir = tempdir().expect("failed to create temp dir");
    let root = dir.path();

    let sub = root.join("sub_dir");
    fs::create_dir(&sub).unwrap();
    File::create(sub.join("file1.txt"))
        .unwrap()
        .write_all(b"F1")
        .unwrap();
    File::create(sub.join("file2.txt"))
        .unwrap()
        .write_all(b"F2")
        .unwrap();

    let (entries, summary) = SingleThreadedScanner::scan(root).unwrap();

    // Summary accounting invariant: entries.len() == files_scanned + (directories_scanned - 1)
    assert_eq!(summary.files_scanned, 2);
    assert_eq!(summary.directories_scanned, 2); // root + sub_dir
    assert_eq!(
        entries.len(),
        (summary.files_scanned + summary.directories_scanned - 1) as usize
    );
}
