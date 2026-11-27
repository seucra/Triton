use image::{ImageBuffer, Rgb};
use std::fs::{self, File};
use std::io::Write;
use tempfile::tempdir;
use triton_core::{RelationshipKind, SimilarityDomain};
use triton_engine::{IndexStore, QueryEngine, SingleThreadedScanner};

fn create_test_rgb_image(
    width: u32,
    height: u32,
    color: (u8, u8, u8),
) -> ImageBuffer<Rgb<u8>, Vec<u8>> {
    ImageBuffer::from_fn(width, height, |x, y| {
        if (x + y) % 2 == 0 {
            Rgb([color.0, color.1, color.2])
        } else {
            Rgb([color.0 / 2, color.1 / 2, color.2 / 2])
        }
    })
}

#[test]
fn test_parent_directory_relationships() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    fs::create_dir_all(root.join("src")).unwrap();
    File::create(root.join("src/main.rs"))
        .unwrap()
        .write_all(b"fn main() {}")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let file_path = root.join("src/main.rs");
    let rel_report = store.query_relationships(&file_path).unwrap();

    let parent_rels: Vec<_> = rel_report
        .relationships
        .iter()
        .filter(|r| r.kind == RelationshipKind::ParentDirectory)
        .collect();

    assert_eq!(parent_rels.len(), 1);
    assert_eq!(
        parent_rels[0].target_path.as_deref().unwrap(),
        root.join("src")
    );
    assert_eq!(parent_rels[0].evidence_rule, "path_hierarchy_parent");
}

#[test]
fn test_same_directory_relationships() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    fs::create_dir_all(root.join("src")).unwrap();
    File::create(root.join("src/a.rs"))
        .unwrap()
        .write_all(b"// a")
        .unwrap();
    File::create(root.join("src/b.rs"))
        .unwrap()
        .write_all(b"// b")
        .unwrap();
    File::create(root.join("src/c.txt"))
        .unwrap()
        .write_all(b"// c")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let a_path = root.join("src/a.rs");
    let same_dir = QueryEngine::same_directory_files(store.raw_connection(), &a_path).unwrap();

    let target_paths: Vec<_> = same_dir
        .iter()
        .map(|r| {
            r.target_path
                .as_ref()
                .unwrap()
                .to_string_lossy()
                .to_string()
        })
        .collect();

    assert!(target_paths.iter().any(|p| p.ends_with("src/b.rs")));
    assert!(target_paths.iter().any(|p| p.ends_with("src/c.txt")));
    assert!(!target_paths.iter().any(|p| p.ends_with("src/a.rs")));
}

#[test]
fn test_same_extension_relationships() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    fs::create_dir_all(root.join("src")).unwrap();
    fs::create_dir_all(root.join("tests")).unwrap();
    File::create(root.join("src/main.rs"))
        .unwrap()
        .write_all(b"fn main() {}")
        .unwrap();
    File::create(root.join("tests/test_main.rs"))
        .unwrap()
        .write_all(b"#[test] fn t() {}")
        .unwrap();
    File::create(root.join("README.md"))
        .unwrap()
        .write_all(b"# Readme")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let main_path = root.join("src/main.rs");
    let same_ext = QueryEngine::same_extension_files(store.raw_connection(), &main_path).unwrap();

    let target_paths: Vec<_> = same_ext
        .iter()
        .map(|r| {
            r.target_path
                .as_ref()
                .unwrap()
                .to_string_lossy()
                .to_string()
        })
        .collect();

    assert!(target_paths
        .iter()
        .any(|p| p.ends_with("tests/test_main.rs")));
    assert!(!target_paths.iter().any(|p| p.ends_with("README.md")));
    assert!(!target_paths.iter().any(|p| p.ends_with("src/main.rs")));
}

#[test]
fn test_same_category_relationships() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("Cargo.toml"))
        .unwrap()
        .write_all(b"[package]\nname = \"p\"\n")
        .unwrap();
    fs::create_dir_all(root.join("target/debug")).unwrap();
    File::create(root.join("target/debug/bin1"))
        .unwrap()
        .write_all(b"bin1 payload")
        .unwrap();
    File::create(root.join("target/debug/bin2"))
        .unwrap()
        .write_all(b"bin2 payload")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();
    store.analyze_projects("scan-1").unwrap();

    let bin1_path = root.join("target/debug/bin1");
    let same_cat = QueryEngine::same_category_files(store.raw_connection(), &bin1_path).unwrap();

    assert_eq!(same_cat.len(), 1);
    assert_eq!(same_cat[0].kind, RelationshipKind::SameCategory);
    assert_eq!(
        same_cat[0].target_path.as_deref().unwrap(),
        root.join("target/debug/bin2")
    );
    assert_eq!(same_cat[0].evidence_rule, "same_artifact_category");
}

#[test]
fn test_exact_duplicate_reuse() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let content = b"identical duplicate content payload 12345";
    File::create(root.join("original.txt"))
        .unwrap()
        .write_all(content)
        .unwrap();
    File::create(root.join("copy.txt"))
        .unwrap()
        .write_all(content)
        .unwrap();
    File::create(root.join("different.txt"))
        .unwrap()
        .write_all(b"different content")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let orig_path = root.join("original.txt");
    let dups = QueryEngine::exact_duplicates_for_path(store.raw_connection(), &orig_path).unwrap();

    assert_eq!(dups.len(), 1);
    assert_eq!(dups[0].kind, RelationshipKind::ExactDuplicate);
    assert_eq!(
        dups[0].target_path.as_deref().unwrap(),
        root.join("copy.txt")
    );
    assert_eq!(dups[0].evidence_rule, "identical_blake3_content");
}

#[test]
fn test_near_duplicate_reuse() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let img = create_test_rgb_image(100, 100, (100, 150, 220));
    let img_unrelated = create_test_rgb_image(100, 100, (10, 20, 200));

    let png_path = root.join("photo.png");
    let jpg_path = root.join("photo.jpg");
    let unrelated_path = root.join("unrelated.png");

    img.save(&png_path).unwrap();
    img.save(&jpg_path).unwrap();
    img_unrelated.save(&unrelated_path).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    // Compute similarity fingerprints
    store
        .analyze_similarity(SimilarityDomain::Image, 10, 10)
        .unwrap();

    let near_dups =
        QueryEngine::near_duplicates_for_path(store.raw_connection(), &png_path).unwrap();

    assert_eq!(near_dups.len(), 1);
    assert_eq!(near_dups[0].kind, RelationshipKind::NearDuplicate);
    assert_eq!(near_dups[0].target_path.as_deref().unwrap(), jpg_path);
}

#[test]
fn test_generated_artifact_relationships() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("Cargo.toml"))
        .unwrap()
        .write_all(b"[package]\nname = \"my_pkg\"\n")
        .unwrap();
    fs::create_dir_all(root.join("src")).unwrap();
    File::create(root.join("src/main.rs"))
        .unwrap()
        .write_all(b"fn main() {}")
        .unwrap();
    fs::create_dir_all(root.join("target/debug")).unwrap();
    File::create(root.join("target/debug/my_pkg"))
        .unwrap()
        .write_all(b"ELF binary payload")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();
    store.analyze_projects("scan-1").unwrap();

    let main_path = root.join("src/main.rs");
    let artifacts =
        QueryEngine::generated_artifacts_for_context(store.raw_connection(), &main_path).unwrap();

    assert_eq!(artifacts.len(), 1);
    assert_eq!(artifacts[0].kind, RelationshipKind::GeneratedArtifact);
    assert_eq!(
        artifacts[0].target_path.as_deref().unwrap(),
        root.join("target/debug/my_pkg")
    );

    // Also query from artifact to source context
    let art_path = root.join("target/debug/my_pkg");
    let rel_report = store.query_relationships(&art_path).unwrap();
    let gen_rels: Vec<_> = rel_report
        .relationships
        .iter()
        .filter(|r| r.kind == RelationshipKind::GeneratedArtifact)
        .collect();
    assert!(!gen_rels.is_empty());
    assert!(gen_rels
        .iter()
        .any(|r| r.target_path.as_deref().unwrap().ends_with("src/main.rs")));
}

#[test]
fn test_hardlinks_not_represented_as_separate_duplicates() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let file_a = root.join("file_a.txt");
    File::create(&file_a)
        .unwrap()
        .write_all(b"hardlink shared content")
        .unwrap();
    let file_b = root.join("file_b.txt");
    fs::hard_link(&file_a, &file_b).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let dups = QueryEngine::exact_duplicates_for_path(store.raw_connection(), &file_a).unwrap();
    // Hardlinks point to the SAME fs_object_id, so they must NOT be returned as an ExactDuplicate
    assert_eq!(dups.len(), 0);
}

#[test]
fn test_project_membership_not_duplicated_as_graph_edges() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("Cargo.toml"))
        .unwrap()
        .write_all(b"[package]\nname = \"p\"\n")
        .unwrap();
    fs::create_dir_all(root.join("src")).unwrap();
    File::create(root.join("src/lib.rs"))
        .unwrap()
        .write_all(b"pub fn f() {}")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();
    store.analyze_projects("scan-1").unwrap();

    let lib_path = root.join("src/lib.rs");
    let rel_report = store.query_relationships(&lib_path).unwrap();

    // Verify no generic "ProjectMember" edge is present in relationships
    for r in &rel_report.relationships {
        assert_ne!(r.kind.to_string(), "project_member");
        assert_ne!(r.kind.to_string(), "hardlink");
    }
}

#[test]
fn test_empty_no_result_queries() {
    let store = IndexStore::open_in_memory().unwrap();
    let nonexistent = std::path::Path::new("/nonexistent/path/foo.rs");
    let report = store.query_relationships(nonexistent).unwrap();

    assert_eq!(report.fs_object_id, 0);
    assert_eq!(report.relationships.len(), 0);

    let obj_report = store.query_relationships_for_object(99999).unwrap();
    assert_eq!(obj_report.fs_object_id, 99999);
    assert_eq!(obj_report.relationships.len(), 0);
}

#[test]
fn test_deterministic_ordering() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    fs::create_dir_all(root.join("src")).unwrap();
    File::create(root.join("src/a.rs"))
        .unwrap()
        .write_all(b"fn a() {}")
        .unwrap();
    File::create(root.join("src/b.rs"))
        .unwrap()
        .write_all(b"fn b() {}")
        .unwrap();
    File::create(root.join("src/c.rs"))
        .unwrap()
        .write_all(b"fn c() {}")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let a_path = root.join("src/a.rs");
    let report1 = store.query_relationships(&a_path).unwrap();
    let json1 = report1.to_json().unwrap();

    let report2 = store.query_relationships(&a_path).unwrap();
    let json2 = report2.to_json().unwrap();

    assert_eq!(report1, report2);
    assert_eq!(json1, json2);

    // Verify ordering: ParentDirectory -> SameDirectory -> SameExtension
    let kinds: Vec<_> = report1.relationships.iter().map(|r| r.kind).collect();
    let mut sorted_kinds = kinds.clone();
    sorted_kinds.sort_by_key(|&k| match k {
        RelationshipKind::ParentDirectory => 1,
        RelationshipKind::SameDirectory => 2,
        RelationshipKind::SameExtension => 3,
        RelationshipKind::SameCategory => 4,
        RelationshipKind::ExactDuplicate => 5,
        RelationshipKind::NearDuplicate => 6,
        RelationshipKind::GeneratedArtifact => 7,
        RelationshipKind::Hardlink => 8,
    });
    assert_eq!(kinds, sorted_kinds);
}

#[test]
fn test_read_only_query_behavior() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    fs::create_dir_all(root.join("src")).unwrap();
    File::create(root.join("src/main.rs"))
        .unwrap()
        .write_all(b"fn main() {}")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let count_before: usize = store
        .raw_connection()
        .query_row("SELECT COUNT(*) FROM file_paths", [], |r| r.get(0))
        .unwrap();

    // Perform queries
    let file_path = root.join("src/main.rs");
    let _ = QueryEngine::relationships(store.raw_connection(), &file_path).unwrap();
    let _ = QueryEngine::same_directory_files(store.raw_connection(), &file_path).unwrap();
    let _ = QueryEngine::exact_duplicates_for_path(store.raw_connection(), &file_path).unwrap();

    let count_after: usize = store
        .raw_connection()
        .query_row("SELECT COUNT(*) FROM file_paths", [], |r| r.get(0))
        .unwrap();

    assert_eq!(count_before, count_after);
}

#[test]
fn test_cross_project_behavior() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let proj1 = root.join("proj1");
    let proj2 = root.join("proj2");
    fs::create_dir_all(proj1.join("src")).unwrap();
    fs::create_dir_all(proj2.join("src")).unwrap();

    File::create(proj1.join("Cargo.toml"))
        .unwrap()
        .write_all(b"[package]\nname = \"p1\"\n")
        .unwrap();
    File::create(proj2.join("Cargo.toml"))
        .unwrap()
        .write_all(b"[package]\nname = \"p2\"\n")
        .unwrap();

    let shared_content = b"shared utility function code 98765";
    File::create(proj1.join("src/util.rs"))
        .unwrap()
        .write_all(shared_content)
        .unwrap();
    File::create(proj2.join("src/util.rs"))
        .unwrap()
        .write_all(shared_content)
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();
    store.analyze_projects("scan-1").unwrap();

    let p1_util = proj1.join("src/util.rs");
    let dups = QueryEngine::exact_duplicates_for_path(store.raw_connection(), &p1_util).unwrap();

    // Exact duplicate works across project boundaries
    assert_eq!(dups.len(), 1);
    assert_eq!(
        dups[0].target_path.as_deref().unwrap(),
        proj2.join("src/util.rs")
    );
}

#[test]
fn test_multiple_relationships_between_same_objects() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    fs::create_dir_all(root.join("src")).unwrap();
    let content = b"duplicate rs code";
    File::create(root.join("src/file1.rs"))
        .unwrap()
        .write_all(content)
        .unwrap();
    File::create(root.join("src/file2.rs"))
        .unwrap()
        .write_all(content)
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let f1_path = root.join("src/file1.rs");
    let rel_report = store.query_relationships(&f1_path).unwrap();

    let rels_to_f2: Vec<_> = rel_report
        .relationships
        .iter()
        .filter(|r| {
            r.target_path
                .as_ref()
                .map(|p| p.ends_with("src/file2.rs"))
                .unwrap_or(false)
        })
        .collect();

    // file2.rs is in SameDirectory, SameExtension, and ExactDuplicate with file1.rs
    let kinds: Vec<_> = rels_to_f2.iter().map(|r| r.kind).collect();
    assert!(kinds.contains(&RelationshipKind::SameDirectory));
    assert!(kinds.contains(&RelationshipKind::SameExtension));
    assert!(kinds.contains(&RelationshipKind::ExactDuplicate));
}
