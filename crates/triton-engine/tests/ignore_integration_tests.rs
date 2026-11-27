use std::fs::{self, File};
use std::io::Write;
use tempfile::tempdir;
use triton_core::{normalize_path, ScanPolicy};
use triton_engine::SingleThreadedScanner;

fn create_fixture_filesystem() -> tempfile::TempDir {
    let dir = tempdir().expect("failed to create temp dir");
    let root = dir.path();

    // Create fixture directory structure:
    // root/
    // ├── .gitignore
    // ├── included.txt
    // ├── ignored.tmp
    // ├── src/
    // │   ├── main.rs
    // │   └── debug.log
    // └── node_modules/
    //     └── dependency.txt

    let gitignore_content = "*.tmp\n*.log\nnode_modules/\n";
    File::create(root.join(".gitignore"))
        .unwrap()
        .write_all(gitignore_content.as_bytes())
        .unwrap();

    File::create(root.join("included.txt"))
        .unwrap()
        .write_all(b"Included file")
        .unwrap();

    File::create(root.join("ignored.tmp"))
        .unwrap()
        .write_all(b"Temporary file")
        .unwrap();

    let src_dir = root.join("src");
    fs::create_dir(&src_dir).unwrap();

    File::create(src_dir.join("main.rs"))
        .unwrap()
        .write_all(b"fn main() {}")
        .unwrap();

    File::create(src_dir.join("debug.log"))
        .unwrap()
        .write_all(b"Log output")
        .unwrap();

    let node_modules = root.join("node_modules");
    fs::create_dir(&node_modules).unwrap();

    File::create(node_modules.join("dependency.txt"))
        .unwrap()
        .write_all(b"Dep payload")
        .unwrap();

    dir
}

#[test]
fn test_a_default_behavior_scans_everything() {
    let dir = create_fixture_filesystem();
    let root = dir.path();

    let policy = ScanPolicy {
        respect_ignore: false,
    };
    let (entries, summary) = SingleThreadedScanner::scan_with_policy(root, policy).unwrap();

    // respect_ignore = false should find ALL files including .gitignore, *.tmp, *.log, node_modules/
    assert_eq!(summary.files_scanned, 6); // .gitignore, included.txt, ignored.tmp, main.rs, debug.log, dependency.txt

    let paths: Vec<String> = entries
        .iter()
        .map(|e| e.path.to_string_lossy().into_owned())
        .collect();

    assert!(paths.iter().any(|p| p.ends_with("ignored.tmp")));
    assert!(paths.iter().any(|p| p.ends_with("debug.log")));
    assert!(paths.iter().any(|p| p.ends_with("dependency.txt")));
}

#[test]
fn test_b_ignore_filtering_excludes_ignored_patterns() {
    let dir = create_fixture_filesystem();
    let root = dir.path();

    let policy = ScanPolicy {
        respect_ignore: true,
    };
    let (entries, summary) = SingleThreadedScanner::scan_with_policy(root, policy).unwrap();

    let paths: Vec<String> = entries
        .iter()
        .map(|e| e.path.to_string_lossy().into_owned())
        .collect();

    // Verify ignored patterns are excluded
    assert!(!paths.iter().any(|p| p.ends_with("ignored.tmp")));
    assert!(!paths.iter().any(|p| p.ends_with("debug.log")));
    assert!(!paths.iter().any(|p| p.contains("node_modules")));

    // Verify included files remain
    assert!(paths.iter().any(|p| p.ends_with("included.txt")));
    assert!(paths.iter().any(|p| p.ends_with("main.rs")));
    assert!(summary.files_scanned >= 2);
}

#[test]
fn test_c_dot_ignore_file_rules_honored() {
    let dir = tempdir().expect("failed to create temp dir");
    let root = dir.path();

    File::create(root.join(".ignore"))
        .unwrap()
        .write_all(b"custom_ignored_folder/\n*.secret\n")
        .unwrap();

    File::create(root.join("keep.txt"))
        .unwrap()
        .write_all(b"Keep me")
        .unwrap();

    File::create(root.join("pass.secret"))
        .unwrap()
        .write_all(b"Secret")
        .unwrap();

    let custom_dir = root.join("custom_ignored_folder");
    fs::create_dir(&custom_dir).unwrap();
    File::create(custom_dir.join("data.txt"))
        .unwrap()
        .write_all(b"Ignored data")
        .unwrap();

    let policy = ScanPolicy {
        respect_ignore: true,
    };
    let (entries, _summary) = SingleThreadedScanner::scan_with_policy(root, policy).unwrap();

    let paths: Vec<String> = entries
        .iter()
        .map(|e| e.path.to_string_lossy().into_owned())
        .collect();

    assert!(paths.iter().any(|p| p.ends_with("keep.txt")));
    assert!(!paths.iter().any(|p| p.ends_with("pass.secret")));
    assert!(!paths.iter().any(|p| p.contains("custom_ignored_folder")));
}

#[test]
fn test_d_nested_ignore_rules_scoped_correctly() {
    let dir = tempdir().expect("failed to create temp dir");
    let root = dir.path();

    let sub_a = root.join("sub_a");
    fs::create_dir(&sub_a).unwrap();
    File::create(sub_a.join(".gitignore"))
        .unwrap()
        .write_all(b"*.notes\n")
        .unwrap();
    File::create(sub_a.join("doc.notes"))
        .unwrap()
        .write_all(b"Sub A notes")
        .unwrap();

    let sub_b = root.join("sub_b");
    fs::create_dir(&sub_b).unwrap();
    File::create(sub_b.join("doc.notes"))
        .unwrap()
        .write_all(b"Sub B notes")
        .unwrap();

    let policy = ScanPolicy {
        respect_ignore: true,
    };
    let (entries, _summary) = SingleThreadedScanner::scan_with_policy(root, policy).unwrap();

    let paths: Vec<String> = entries
        .iter()
        .map(|e| e.path.to_string_lossy().into_owned())
        .collect();

    // doc.notes in sub_a is ignored by sub_a/.gitignore
    assert!(!paths
        .iter()
        .any(|p| p.ends_with("sub_a/doc.notes") || p.ends_with("sub_a\\doc.notes")));

    // doc.notes in sub_b is NOT ignored (sub_a/.gitignore is scoped to sub_a)
    assert!(paths
        .iter()
        .any(|p| p.ends_with("sub_b/doc.notes") || p.ends_with("sub_b\\doc.notes")));
}

#[test]
fn test_e_determinism_preserved_with_ignore_filtering() {
    let dir = create_fixture_filesystem();
    let root = dir.path();

    let policy = ScanPolicy {
        respect_ignore: true,
    };

    let report_a = SingleThreadedScanner::scan_report_with_policy(root, policy.clone()).unwrap();
    let json_a = report_a.to_json().unwrap();

    let report_b = SingleThreadedScanner::scan_report_with_policy(root, policy).unwrap();
    let json_b = report_b.to_json().unwrap();

    assert_eq!(json_a, json_b);
}

#[test]
fn test_f_metadata_preserved_on_surviving_entries() {
    let dir = create_fixture_filesystem();
    let root = dir.path();

    let policy = ScanPolicy {
        respect_ignore: true,
    };
    let (entries, _summary) = SingleThreadedScanner::scan_with_policy(root, policy).unwrap();

    let main_rs_path = normalize_path(root.join("src").join("main.rs"));
    let entry = entries
        .into_iter()
        .find(|e| e.path == main_rs_path)
        .expect("main.rs entry not found");

    let identity = entry.identity.expect("identity must be present");
    assert!(identity.device_id > 0);
    assert!(identity.inode_id > 0);
    assert!(entry.mode > 0);
    assert_eq!(entry.size, 12);
}
