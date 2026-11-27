use std::fs::{self, File};
use std::io::Write;
use std::process::Command;
use tempfile::tempdir;

fn get_triton_bin() -> std::path::PathBuf {
    let mut path = std::env::current_exe().unwrap();
    path.pop(); // drop test binary name
    if path.ends_with("deps") {
        path.pop();
    }
    path.join(format!("triton{}", std::env::consts::EXE_SUFFIX))
}

#[test]
fn test_01_cli_scan_and_dashboard() {
    let dir = tempdir().unwrap();
    let root = dir.path().join("scan_target");
    fs::create_dir_all(&root).unwrap();

    let f1 = root.join("file1.txt");
    let f2 = root.join("file2.txt");
    File::create(&f1)
        .unwrap()
        .write_all(b"sample data content")
        .unwrap();
    File::create(&f2)
        .unwrap()
        .write_all(b"sample data content")
        .unwrap();

    let db = dir.path().join("triton_test.db");
    let bin = get_triton_bin();

    // 1. Scan
    let scan_status = Command::new(&bin)
        .arg("scan")
        .arg(&root)
        .arg("--db")
        .arg(&db)
        .status()
        .expect("Failed to execute scan");
    assert!(scan_status.success());

    // 2. Query Summary
    let summary_output = Command::new(&bin)
        .arg("query")
        .arg("--db")
        .arg(&db)
        .arg("summary")
        .arg("--json")
        .output()
        .expect("Failed to execute query summary");
    assert!(summary_output.status.success());
    let summary_str = String::from_utf8_lossy(&summary_output.stdout);
    assert!(summary_str.contains("total_files"));

    // 3. TUI Dashboard
    let tui_output = Command::new(&bin)
        .arg("tui")
        .arg("--db")
        .arg(&db)
        .output()
        .expect("Failed to execute tui");
    assert!(tui_output.status.success());
    let tui_str = String::from_utf8_lossy(&tui_output.stdout);
    assert!(tui_str.contains("TRITON"));
    assert!(tui_str.contains("Storage & Deduplication Overview"));
}

#[test]
fn test_02_cli_recommendations_and_ai_query() {
    let dir = tempdir().unwrap();
    let root = dir.path().join("rec_target");
    fs::create_dir_all(&root).unwrap();

    let f1 = root.join("doc1.pdf");
    let f2 = root.join("doc2.pdf");
    File::create(&f1)
        .unwrap()
        .write_all(b"pdf identical bytes")
        .unwrap();
    File::create(&f2)
        .unwrap()
        .write_all(b"pdf identical bytes")
        .unwrap();

    let db = dir.path().join("rec_test.db");
    let bin = get_triton_bin();

    Command::new(&bin)
        .arg("scan")
        .arg(&root)
        .arg("--db")
        .arg(&db)
        .status()
        .unwrap();

    // Recommend command
    let rec_output = Command::new(&bin)
        .arg("recommend")
        .arg("--db")
        .arg(&db)
        .output()
        .unwrap();
    assert!(rec_output.status.success());
    let rec_str = String::from_utf8_lossy(&rec_output.stdout);
    assert!(rec_str.contains("Candidates"));

    // AI Query command
    let ask_output = Command::new(&bin)
        .arg("ask")
        .arg("show storage summary")
        .arg("--db")
        .arg(&db)
        .arg("--json")
        .output()
        .unwrap();
    assert!(ask_output.status.success());
    let ask_str = String::from_utf8_lossy(&ask_output.stdout);
    assert!(ask_str.contains("StorageSummary"));
}

#[test]
fn test_03_cli_clean_dry_run_and_confirmation() {
    let dir = tempdir().unwrap();
    let root = dir.path().join("clean_target");
    fs::create_dir_all(&root).unwrap();

    let f1 = root.join("orig.txt");
    let f2 = root.join("orig_copy.txt");
    File::create(&f1)
        .unwrap()
        .write_all(b"cleanup test data")
        .unwrap();
    File::create(&f2)
        .unwrap()
        .write_all(b"cleanup test data")
        .unwrap();

    let db = dir.path().join("clean_test.db");
    let bin = get_triton_bin();

    Command::new(&bin)
        .arg("scan")
        .arg(&root)
        .arg("--db")
        .arg(&db)
        .status()
        .unwrap();

    // 1. Dry run preview via clean --json
    let preview_output = Command::new(&bin)
        .arg("clean")
        .arg("--db")
        .arg(&db)
        .arg("--json")
        .output()
        .unwrap();
    assert!(preview_output.status.success());
    let prev_str = String::from_utf8_lossy(&preview_output.stdout);
    assert!(prev_str.contains("confirmation_token"));

    // Both files must still exist (no mutation on dry run)
    assert!(f1.exists());
    assert!(f2.exists());

    // 2. Confirmed cleanup via clean --confirm
    let clean_output = Command::new(&bin)
        .arg("clean")
        .arg("--db")
        .arg(&db)
        .arg("--confirm")
        .arg("--json")
        .output()
        .unwrap();
    assert!(clean_output.status.success());
    let clean_str = String::from_utf8_lossy(&clean_output.stdout);
    assert!(clean_str.contains("operation_id"));

    // Exactly one file quarantined
    assert_ne!(f1.exists(), f2.exists());
}

#[test]
fn test_04_cli_restore_reverses_quarantine() {
    let dir = tempdir().unwrap();
    let root = dir.path().join("restore_target");
    fs::create_dir_all(&root).unwrap();

    let f1 = root.join("data_main.txt");
    let f2 = root.join("data_main_copy.txt");
    let payload = b"critical data that was accidentally cleaned";
    File::create(&f1).unwrap().write_all(payload).unwrap();
    File::create(&f2).unwrap().write_all(payload).unwrap();

    let db = dir.path().join("restore_test.db");
    let bin = get_triton_bin();

    Command::new(&bin)
        .arg("scan")
        .arg(&root)
        .arg("--db")
        .arg(&db)
        .status()
        .unwrap();

    // Clean with confirmation
    let clean_output = Command::new(&bin)
        .arg("clean")
        .arg("--db")
        .arg(&db)
        .arg("--confirm")
        .arg("--json")
        .output()
        .unwrap();
    assert!(clean_output.status.success());
    let clean_str = String::from_utf8_lossy(&clean_output.stdout);

    // Extract operation_id
    let parsed: serde_json::Value = serde_json::from_str(&clean_str).unwrap();
    let op_id = parsed["execution_report"]["operation_id"]
        .as_str()
        .expect("Must have operation_id in execution_report");

    // Exactly one file should exist now
    assert_ne!(f1.exists(), f2.exists());

    // Now execute restore command
    let restore_output = Command::new(&bin)
        .arg("restore")
        .arg(op_id)
        .arg("--db")
        .arg(&db)
        .arg("--confirm")
        .arg("--json")
        .output()
        .unwrap();
    assert!(restore_output.status.success());

    // Both files must be restored and content must be bit-for-bit identical
    assert!(f1.exists());
    assert!(f2.exists());
    assert_eq!(fs::read(&f1).unwrap(), payload);
    assert_eq!(fs::read(&f2).unwrap(), payload);
}

#[test]
fn test_05_cli_watch_once_synchronizes_new_files() {
    let dir = tempdir().unwrap();
    let root = dir.path().join("watch_target");
    fs::create_dir_all(&root).unwrap();

    let f1 = root.join("initial.txt");
    File::create(&f1)
        .unwrap()
        .write_all(b"initial file")
        .unwrap();

    let db = dir.path().join("watch_test.db");
    let bin = get_triton_bin();

    Command::new(&bin)
        .arg("scan")
        .arg(&root)
        .arg("--db")
        .arg(&db)
        .status()
        .unwrap();

    // Create a new file on disk without running a full scan
    let f2 = root.join("newly_created.txt");
    File::create(&f2)
        .unwrap()
        .write_all(b"realtime watched file")
        .unwrap();

    // Run watch once
    let watch_output = Command::new(&bin)
        .arg("watch")
        .arg(&root)
        .arg("--db")
        .arg(&db)
        .arg("--once")
        .output()
        .unwrap();
    assert!(watch_output.status.success());
    let watch_str = String::from_utf8_lossy(&watch_output.stdout);
    assert!(watch_str.contains("Watch sync complete"));

    // Verify database now indexes 2 files via query summary
    let summary_output = Command::new(&bin)
        .arg("query")
        .arg("--db")
        .arg(&db)
        .arg("summary")
        .arg("--json")
        .output()
        .unwrap();
    let summary_str = String::from_utf8_lossy(&summary_output.stdout);
    let parsed: serde_json::Value = serde_json::from_str(&summary_str).unwrap();
    assert_eq!(parsed["total_files"], 2);
}

#[test]
fn test_06_cli_deduplicate_hardlink_via_clean() {
    let dir = tempdir().unwrap();
    let root = dir.path().join("dedup_target");
    fs::create_dir_all(&root).unwrap();

    let f1 = root.join("source.txt");
    let f2 = root.join("duplicate.txt");
    let content = b"data for hardlink deduplication test";
    File::create(&f1).unwrap().write_all(content).unwrap();
    File::create(&f2).unwrap().write_all(content).unwrap();

    let db = dir.path().join("dedup_test.db");
    let bin = get_triton_bin();

    Command::new(&bin)
        .arg("scan")
        .arg(&root)
        .arg("--db")
        .arg(&db)
        .status()
        .unwrap();

    // Run clean with action = deduplicate and risk = review-required
    let clean_output = Command::new(&bin)
        .arg("clean")
        .arg("--db")
        .arg(&db)
        .arg("--action")
        .arg("deduplicate")
        .arg("--risk")
        .arg("review-required")
        .arg("--confirm")
        .arg("--json")
        .output()
        .unwrap();
    assert!(clean_output.status.success());

    // Both files must exist on disk and share the exact same inode on unix
    assert!(f1.exists());
    assert!(f2.exists());

    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let ino1 = fs::metadata(&f1).unwrap().ino();
        let ino2 = fs::metadata(&f2).unwrap().ino();
        assert_eq!(
            ino1, ino2,
            "Files must share same inode after hardlink deduplication"
        );
    }
}

#[test]
fn test_07_cli_analytical_query_suite() {
    let dir = tempdir().unwrap();
    let root = dir.path().join("query_target");
    let sub = root.join("subfolder");
    fs::create_dir_all(&sub).unwrap();

    File::create(root.join("Cargo.toml"))
        .unwrap()
        .write_all(b"[package]\nname = \"demo\"\n")
        .unwrap();
    File::create(sub.join("large_binary.bin"))
        .unwrap()
        .write_all(&vec![0xAA; 5000])
        .unwrap();

    let db = dir.path().join("query_test.db");
    let bin = get_triton_bin();

    Command::new(&bin)
        .arg("scan")
        .arg(&root)
        .arg("--db")
        .arg(&db)
        .status()
        .unwrap();

    // 1. Largest files query
    let largest = Command::new(&bin)
        .arg("query")
        .arg("--db")
        .arg(&db)
        .arg("largest")
        .arg("--json")
        .output()
        .unwrap();
    assert!(largest.status.success());
    let largest_str = String::from_utf8_lossy(&largest.stdout);
    assert!(largest_str.contains("large_binary.bin"));

    // 2. Directories query
    let dirs = Command::new(&bin)
        .arg("query")
        .arg("--db")
        .arg(&db)
        .arg("directories")
        .arg("--json")
        .output()
        .unwrap();
    assert!(dirs.status.success());
    let dirs_str = String::from_utf8_lossy(&dirs.stdout);
    assert!(dirs_str.contains("subfolder"));

    // 3. Extensions query
    let exts = Command::new(&bin)
        .arg("query")
        .arg("--db")
        .arg(&db)
        .arg("extensions")
        .arg("--json")
        .output()
        .unwrap();
    assert!(exts.status.success());
    let exts_str = String::from_utf8_lossy(&exts.stdout);
    assert!(exts_str.contains("bin"));
    assert!(exts_str.contains("toml"));

    // 4. Projects query
    let projs = Command::new(&bin)
        .arg("query")
        .arg("--db")
        .arg(&db)
        .arg("projects")
        .arg("--json")
        .output()
        .unwrap();
    assert!(projs.status.success());
    let projs_str = String::from_utf8_lossy(&projs.stdout);
    assert!(projs_str.contains("Cargo") || projs_str.contains("Rust"));
}

#[test]
fn test_08_cli_duplicates_command() {
    let dir = tempdir().unwrap();
    let root = dir.path().join("dup_target");
    fs::create_dir_all(&root).unwrap();

    let content = b"exact duplicate content payload";
    File::create(root.join("dup_a.txt"))
        .unwrap()
        .write_all(content)
        .unwrap();
    File::create(root.join("dup_b.txt"))
        .unwrap()
        .write_all(content)
        .unwrap();

    let db = dir.path().join("dup_test.db");
    let bin = get_triton_bin();

    Command::new(&bin)
        .arg("scan")
        .arg(&root)
        .arg("--db")
        .arg(&db)
        .status()
        .unwrap();

    let dup_output = Command::new(&bin)
        .arg("duplicates")
        .arg("--db")
        .arg(&db)
        .arg("--json")
        .output()
        .unwrap();
    assert!(dup_output.status.success());
    let dup_str = String::from_utf8_lossy(&dup_output.stdout);
    assert!(dup_str.contains("duplicate_group_count"));
    let parsed: serde_json::Value = serde_json::from_str(&dup_str).unwrap();
    assert_eq!(parsed["duplicate_group_count"], 1);
}

#[test]
fn test_09_cli_clean_unconfirmed_does_not_mutate() {
    let dir = tempdir().unwrap();
    let root = dir.path().join("safe_target");
    fs::create_dir_all(&root).unwrap();

    let f1 = root.join("file_1.txt");
    let f2 = root.join("file_1_copy.txt");
    File::create(&f1).unwrap().write_all(b"preserved").unwrap();
    File::create(&f2).unwrap().write_all(b"preserved").unwrap();

    let db = dir.path().join("safe_test.db");
    let bin = get_triton_bin();

    Command::new(&bin)
        .arg("scan")
        .arg(&root)
        .arg("--db")
        .arg(&db)
        .status()
        .unwrap();

    // Call clean without --confirm
    let clean_output = Command::new(&bin)
        .arg("clean")
        .arg("--db")
        .arg(&db)
        .arg("--json")
        .output()
        .unwrap();
    assert!(clean_output.status.success());
    let out_str = String::from_utf8_lossy(&clean_output.stdout);

    // Output must be a preview proposal with confirmation_token
    let parsed: serde_json::Value = serde_json::from_str(&out_str).unwrap();
    assert!(parsed.get("confirmation_token").is_some());
    assert!(parsed.get("execution_report").is_none());
    assert_eq!(parsed["requires_confirmation"], true);

    // Both files MUST still exist on disk!
    assert!(f1.exists());
    assert!(f2.exists());
}
