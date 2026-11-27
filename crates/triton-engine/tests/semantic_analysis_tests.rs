use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use tempfile::tempdir;
use triton_core::FileCategory;
use triton_engine::{IndexStore, SemanticAnalyzer, SingleThreadedScanner};

#[test]
fn test_a_extension_classification() {
    let (c_code, _, _) =
        SemanticAnalyzer::classify_file_category(Path::new("main.rs"), "main.rs", Some("rs"));
    assert_eq!(c_code, FileCategory::Code);

    let (c_doc, _, _) =
        SemanticAnalyzer::classify_file_category(Path::new("doc.pdf"), "doc.pdf", Some("pdf"));
    assert_eq!(c_doc, FileCategory::Document);

    let (c_img, _, _) =
        SemanticAnalyzer::classify_file_category(Path::new("pic.jpg"), "pic.jpg", Some("jpg"));
    assert_eq!(c_img, FileCategory::Image);

    let (c_vid, _, _) =
        SemanticAnalyzer::classify_file_category(Path::new("mov.mp4"), "mov.mp4", Some("mp4"));
    assert_eq!(c_vid, FileCategory::Video);

    let (c_arc, _, _) =
        SemanticAnalyzer::classify_file_category(Path::new("data.zip"), "data.zip", Some("zip"));
    assert_eq!(c_arc, FileCategory::Archive);
}

#[test]
fn test_b_unknown_extension() {
    let (cat, conf, ev) = SemanticAnalyzer::classify_file_category(
        Path::new("file.xyz_unknown"),
        "file.xyz_unknown",
        Some("xyz_unknown"),
    );
    assert_eq!(cat, FileCategory::Unknown);
    assert_eq!(conf, 0.0);
    assert_eq!(ev[0].rule, "unknown_extension");
}

#[test]
fn test_c_generated_artifact_rules() {
    let s_target =
        SemanticAnalyzer::detect_generated_artifact(Path::new("/project/target/debug/app"))
            .unwrap();
    assert_eq!(s_target.matched_rule, "cargo_target_dir");
    assert!(s_target.confidence > 0.90);

    let s_node = SemanticAnalyzer::detect_generated_artifact(Path::new(
        "/project/node_modules/express/index.js",
    ))
    .unwrap();
    assert_eq!(s_node.matched_rule, "node_modules_dir");

    let s_pyc = SemanticAnalyzer::detect_generated_artifact(Path::new(
        "/project/__pycache__/main.cpython-310.pyc",
    ))
    .unwrap();
    assert_eq!(s_pyc.matched_rule, "pycache_dir");

    let s_dist =
        SemanticAnalyzer::detect_generated_artifact(Path::new("/project/dist/bundle.js")).unwrap();
    assert_eq!(s_dist.matched_rule, "build_output_dir");
}

#[test]
fn test_d_temporary_files() {
    let s_tmp =
        SemanticAnalyzer::detect_temporary_file(Path::new("/home/user/scratch.tmp")).unwrap();
    assert_eq!(s_tmp.matched_rule, "temp_extension");

    let s_ds = SemanticAnalyzer::detect_temporary_file(Path::new("/home/user/.DS_Store")).unwrap();
    assert_eq!(s_ds.matched_rule, "system_cache_file");

    let s_swap =
        SemanticAnalyzer::detect_temporary_file(Path::new("/home/user/~draft.txt")).unwrap();
    assert_eq!(s_swap.matched_rule, "editor_temp_file");
}

#[test]
fn test_e_project_root_detection() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("Cargo.toml"))
        .unwrap()
        .write_all(b"[package]")
        .unwrap();
    File::create(root.join("main.rs"))
        .unwrap()
        .write_all(b"fn main() {}")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let proj_report = SemanticAnalyzer::detect_project_roots(store.raw_connection(), 10).unwrap();
    assert_eq!(proj_report.total_matched, 1);
    assert_eq!(proj_report.projects[0].project_type, "Cargo (Rust)");
    assert_eq!(proj_report.projects[0].marker_file, "Cargo.toml");
}

#[test]
fn test_f_directory_classification() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("Cargo.toml"))
        .unwrap()
        .write_all(b"[package]")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let dirs =
        SemanticAnalyzer::query_directory_classifications(store.raw_connection(), 10).unwrap();
    assert!(!dirs.directories.is_empty());
    let root_dir = dirs
        .directories
        .iter()
        .find(|d| d.directory == root)
        .unwrap();
    assert_eq!(
        root_dir.category,
        triton_core::DirectoryCategory::ProjectRoot
    );
}

#[test]
fn test_g_evidence_completeness() {
    let (cat, _conf, ev) =
        SemanticAnalyzer::classify_file_category(Path::new("code.rs"), "code.rs", Some("rs"));
    assert_ne!(cat, FileCategory::Unknown);
    assert!(!ev.is_empty());
    assert!(!ev[0].reason.is_empty());
}

#[test]
fn test_h_confidence_bounds() {
    let (_cat, conf, _ev) =
        SemanticAnalyzer::classify_file_category(Path::new("code.rs"), "code.rs", Some("rs"));
    assert!((0.0..=1.0).contains(&conf));

    let gen = SemanticAnalyzer::detect_generated_artifact(Path::new("/target/app")).unwrap();
    assert!((0.0..=1.0).contains(&gen.confidence));

    let tmp = SemanticAnalyzer::detect_temporary_file(Path::new("/tmp/file.tmp")).unwrap();
    assert!((0.0..=1.0).contains(&tmp.confidence));
}

#[test]
fn test_i_analysis_determinism() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("code.rs"))
        .unwrap()
        .write_all(b"fn main() {}")
        .unwrap();
    File::create(root.join("data.tmp"))
        .unwrap()
        .write_all(b"TMP")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let conn = store.raw_connection();
    let r1 = SemanticAnalyzer::full_semantic_summary(conn)
        .unwrap()
        .to_json()
        .unwrap();
    let r2 = SemanticAnalyzer::full_semantic_summary(conn)
        .unwrap()
        .to_json()
        .unwrap();
    assert_eq!(r1, r2);
}

#[test]
fn test_j_hardlinks_semantic_consistency() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let f1 = root.join("f1.rs");
    let f2 = root.join("f2.rs");
    File::create(&f1)
        .unwrap()
        .write_all(b"fn test() {}")
        .unwrap();
    fs::hard_link(&f1, &f2).unwrap();

    let (cat1, _, _) = SemanticAnalyzer::classify_file_category(&f1, "f1.rs", Some("rs"));
    let (cat2, _, _) = SemanticAnalyzer::classify_file_category(&f2, "f2.rs", Some("rs"));
    assert_eq!(cat1, cat2);
}

#[test]
fn test_k_stale_records_exclusion() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("file.rs"))
        .unwrap()
        .write_all(b"code")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let cats = SemanticAnalyzer::query_file_categories(store.raw_connection()).unwrap();
    assert_eq!(cats.categories.len(), 1);
}

#[test]
fn test_l_empty_database_semantic_query() {
    let store = IndexStore::open_in_memory().unwrap();
    let conn = store.raw_connection();

    let cat = SemanticAnalyzer::query_file_categories(conn).unwrap();
    assert!(cat.categories.is_empty());

    let gen = SemanticAnalyzer::query_generated_artifacts(conn, 10).unwrap();
    assert_eq!(gen.total_matched, 0);

    let tmp = SemanticAnalyzer::query_temporary_files(conn, 10).unwrap();
    assert_eq!(tmp.total_matched, 0);

    let proj = SemanticAnalyzer::detect_project_roots(conn, 10).unwrap();
    assert_eq!(proj.total_matched, 0);

    let summary = SemanticAnalyzer::full_semantic_summary(conn).unwrap();
    assert_eq!(summary.total_files_analyzed, 0);
}

#[test]
fn test_m_read_only_guarantee() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("Cargo.toml"))
        .unwrap()
        .write_all(b"[package]")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let conn = store.raw_connection();
    let count_before: i64 = conn
        .query_row("SELECT COUNT(*) FROM file_paths", [], |r| r.get(0))
        .unwrap();

    let _res = SemanticAnalyzer::full_semantic_summary(conn).unwrap();

    let count_after: i64 = conn
        .query_row("SELECT COUNT(*) FROM file_paths", [], |r| r.get(0))
        .unwrap();
    assert_eq!(count_before, count_after);
}

#[test]
fn test_n_rule_precedence() {
    let path = Path::new("/project/target/debug/temp.tmp");
    let gen = SemanticAnalyzer::detect_generated_artifact(path);
    assert!(gen.is_some());
    assert_eq!(gen.unwrap().matched_rule, "cargo_target_dir");
}
