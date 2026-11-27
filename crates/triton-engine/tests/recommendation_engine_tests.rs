use image::{ImageBuffer, Rgb};
use rusqlite::params;
use std::fs::{self, File};
use std::io::Write;
use tempfile::tempdir;
use triton_core::{
    normalize_path, DecisionRisk, RecommendationCategory, RecommendationConfidence,
    SimilarityDomain,
};
use triton_engine::{IndexStore, QueryEngine, RecommendationEngine, SingleThreadedScanner};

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
fn test_01_exact_duplicate_recommendation() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let content = b"exact duplicate payload 1234567890";
    File::create(root.join("original.txt"))
        .unwrap()
        .write_all(content)
        .unwrap();
    File::create(root.join("duplicate.txt"))
        .unwrap()
        .write_all(content)
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();
    store
        .compute_and_persist_content_identities("scan-1")
        .unwrap();

    let rec_report = store.recommendations(None).unwrap();
    assert!(rec_report.total_recommendations >= 1);

    let dup_rec = rec_report
        .recommendations
        .iter()
        .find(|r| r.category == RecommendationCategory::ExactDuplicate)
        .expect("Should produce exact duplicate recommendation");

    assert_eq!(dup_rec.estimated_reclaimable_bytes, content.len() as u64);
    assert!(dup_rec.evidence.duplicate_hash.is_some());
    assert_eq!(dup_rec.evidence.duplicate_copies, Some(2));
    assert!(dup_rec.evidence.preserved_path.is_some());
}

#[test]
fn test_02_duplicate_group_with_hardlinks() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let content = b"hardlink and duplicate test payload ABCDEF";
    let f1_path = root.join("file1.txt");
    let link_path = root.join("file1_hardlink.txt");
    let f2_path = root.join("file2.txt");

    File::create(&f1_path).unwrap().write_all(content).unwrap();
    fs::hard_link(&f1_path, &link_path).unwrap();
    File::create(&f2_path).unwrap().write_all(content).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();
    store
        .compute_and_persist_content_identities("scan-1")
        .unwrap();

    let rec_report = store.recommendations(None).unwrap();

    // Check hardlink recommendation accounting:
    // If a hardlink is listed as duplicate candidate of the same physical object,
    // its reclaimable bytes must be 0!
    for r in &rec_report.recommendations {
        if r.evidence.is_hardlink && r.category == RecommendationCategory::ExactDuplicate {
            assert_eq!(
                r.estimated_reclaimable_bytes, 0,
                "Hardlink removal alone does not free physical disk blocks"
            );
        }
    }

    // Only the distinct physical object should be reclaimable (1 * content.len())
    assert_eq!(
        rec_report.total_reclaimable_bytes,
        content.len() as u64,
        "Total reclaimable bytes must account for physical deduplication only"
    );
}

#[test]
fn test_03_generated_artifact_recommendation() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("Cargo.toml"))
        .unwrap()
        .write_all(b"[package]\nname = \"art_test\"\n")
        .unwrap();
    fs::create_dir_all(root.join("src")).unwrap();
    File::create(root.join("src/main.rs"))
        .unwrap()
        .write_all(b"fn main() {}")
        .unwrap();

    fs::create_dir_all(root.join("target/debug")).unwrap();
    File::create(root.join("target/debug/output.o"))
        .unwrap()
        .write_all(b"compiled machine bytes 010101")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();
    store.analyze_projects("scan-1").unwrap();

    let rec_report = store.recommendations(None).unwrap();
    let art_rec = rec_report
        .recommendations
        .iter()
        .find(|r| r.category == RecommendationCategory::GeneratedArtifact)
        .expect("Should produce generated artifact recommendation");

    assert!(
        art_rec.risk == DecisionRisk::LikelySafe || art_rec.risk == DecisionRisk::SafeCandidate
    );
    assert_eq!(art_rec.confidence, RecommendationConfidence::High);
    assert_eq!(
        art_rec.evidence.artifact_category.as_deref(),
        Some("cargo_target")
    );
    assert!(art_rec.estimated_reclaimable_bytes > 0);
}

#[test]
fn test_04_near_duplicate_review_required() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let img1 = create_test_rgb_image(64, 64, (200, 100, 50));
    let img2 = create_test_rgb_image(64, 64, (202, 101, 52)); // minor variation
    img1.save(root.join("img1.png")).unwrap();
    img2.save(root.join("img2.png")).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();
    store
        .analyze_similarity(SimilarityDomain::Image, 10, 10)
        .unwrap();

    let rec_report = store.recommendations(None).unwrap();
    let near_rec = rec_report
        .recommendations
        .iter()
        .find(|r| r.category == RecommendationCategory::NearDuplicate)
        .expect("Should produce near duplicate recommendation");

    assert_eq!(
        near_rec.risk,
        DecisionRisk::ReviewRequired,
        "Near-duplicates must always be REVIEW_REQUIRED"
    );
    assert_eq!(
        near_rec.estimated_reclaimable_bytes, 0,
        "Cannot reliably estimate reclaimable space for near-duplicates"
    );
    assert!(near_rec.evidence.similarity_group_id.is_some());
}

#[test]
fn test_05_large_file_alone_does_not_become_safe_candidate() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let big_path = root.join("big_file.bin");
    let f = File::create(&big_path).unwrap();
    // 55 MB file (sparse/set_len)
    f.set_len(55 * 1024 * 1024).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();

    let rec_report = store.recommendations(None).unwrap();
    let big_rec = rec_report
        .recommendations
        .iter()
        .find(|r| r.target == normalize_path(&big_path))
        .expect("Should evaluate large file");

    assert_ne!(
        big_rec.risk,
        DecisionRisk::SafeCandidate,
        "Large file alone must NEVER be marked SAFE_CANDIDATE"
    );
    assert_ne!(
        big_rec.risk,
        DecisionRisk::LikelySafe,
        "Large file alone must NEVER be marked LIKELY_SAFE"
    );
    assert_eq!(big_rec.risk, DecisionRisk::DoNotTouch);
    assert_eq!(big_rec.estimated_reclaimable_bytes, 0);
}

#[test]
fn test_06_old_file_alone_does_not_become_safe_candidate() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let old_path = root.join("legacy_doc.pdf");
    File::create(&old_path)
        .unwrap()
        .write_all(b"legacy content")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();

    // Set mtime to 2 years ago in the database
    let two_years_ago = 1000000000i64;
    store
        .raw_connection()
        .execute(
            "UPDATE file_version_states SET mtime_sec = ?",
            params![two_years_ago],
        )
        .unwrap();

    let rec_report = store.recommendations(None).unwrap();
    let old_rec = rec_report
        .recommendations
        .iter()
        .find(|r| r.target == normalize_path(&old_path))
        .expect("Should evaluate old file");

    assert_ne!(
        old_rec.risk,
        DecisionRisk::SafeCandidate,
        "Old file alone must NEVER be marked SAFE_CANDIDATE"
    );
    assert_ne!(
        old_rec.risk,
        DecisionRisk::LikelySafe,
        "Old file alone must NEVER be marked LIKELY_SAFE"
    );
    assert_eq!(old_rec.risk, DecisionRisk::DoNotTouch);
    assert_eq!(old_rec.estimated_reclaimable_bytes, 0);
}

#[test]
fn test_07_project_context_effects() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let proj_dir = root.join("my_project");
    fs::create_dir_all(proj_dir.join("src")).unwrap();
    File::create(proj_dir.join("Cargo.toml"))
        .unwrap()
        .write_all(b"[package]\nname = \"ctx_test\"\n")
        .unwrap();
    let src_main = proj_dir.join("src/main.rs");
    let content = b"fn main() { println!(\"test\"); }";
    File::create(&src_main).unwrap().write_all(content).unwrap();

    // Exact duplicate outside project in Downloads
    let dl_dir = root.join("Downloads");
    fs::create_dir_all(&dl_dir).unwrap();
    let dl_main = dl_dir.join("main_backup.rs");
    File::create(&dl_main).unwrap().write_all(content).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();
    store
        .compute_and_persist_content_identities("scan-1")
        .unwrap();
    store.analyze_projects("scan-1").unwrap();

    let rec_report = store.recommendations(None).unwrap();

    // The download copy outside the project should be recommended as cleanup candidate
    let cand_rec = rec_report
        .recommendations
        .iter()
        .find(|r| r.target == normalize_path(&dl_main))
        .expect("Downloads duplicate should be cleanup candidate");

    assert_eq!(cand_rec.category, RecommendationCategory::ExactDuplicate);
    assert!(
        cand_rec.risk == DecisionRisk::LikelySafe || cand_rec.risk == DecisionRisk::SafeCandidate
    );
    assert_eq!(
        cand_rec.evidence.preserved_path,
        Some(normalize_path(&src_main))
    );

    // The src/main.rs file should be preserved
    let src_rec = rec_report
        .recommendations
        .iter()
        .find(|r| r.target == normalize_path(&src_main));
    if let Some(r) = src_rec {
        assert_eq!(r.risk, DecisionRisk::DoNotTouch);
    }
}

#[test]
fn test_08_do_not_touch_classification() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    fs::create_dir_all(root.join(".git")).unwrap();
    let git_config = root.join(".git/config");
    File::create(&git_config)
        .unwrap()
        .write_all(b"[core]\nrepositoryformatversion = 0\n")
        .unwrap();

    let cargo_toml = root.join("Cargo.toml");
    File::create(&cargo_toml)
        .unwrap()
        .write_all(b"[package]\nname = \"protected\"\n")
        .unwrap();

    let key_file = root.join("secret.key");
    File::create(&key_file)
        .unwrap()
        .write_all(b"-----BEGIN PRIVATE KEY-----")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();
    store.analyze_projects("scan-1").unwrap();

    let rec_report = store.recommendations(None).unwrap();

    for path in [&git_config, &cargo_toml, &key_file] {
        let rec = rec_report
            .recommendations
            .iter()
            .find(|r| r.target == normalize_path(path))
            .unwrap_or_else(|| panic!("Should evaluate protected file {}", path.display()));

        assert_eq!(
            rec.risk,
            DecisionRisk::DoNotTouch,
            "File {} must be classified DO_NOT_TOUCH",
            path.display()
        );
        assert_eq!(rec.estimated_reclaimable_bytes, 0);
    }
}

#[test]
fn test_09_confidence_risk_separation() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    // 1. Sensitive file: High confidence, DoNotTouch
    fs::create_dir_all(root.join(".git")).unwrap();
    File::create(root.join(".git/config"))
        .unwrap()
        .write_all(b"[core]\n")
        .unwrap();

    // 2. Build artifact: High confidence, LikelySafe / SafeCandidate
    File::create(root.join("Cargo.toml"))
        .unwrap()
        .write_all(b"[package]\nname = \"conf_test\"\n")
        .unwrap();
    fs::create_dir_all(root.join("target/debug")).unwrap();
    File::create(root.join("target/debug/app.o"))
        .unwrap()
        .write_all(b"binary bytes")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();
    store.analyze_projects("scan-1").unwrap();

    let rec_report = store.recommendations(None).unwrap();

    let do_not_touch = rec_report
        .recommendations
        .iter()
        .find(|r| r.risk == DecisionRisk::DoNotTouch)
        .expect("Should have DoNotTouch recommendation");
    assert_eq!(do_not_touch.confidence, RecommendationConfidence::High);

    let likely_safe = rec_report
        .recommendations
        .iter()
        .find(|r| r.risk == DecisionRisk::LikelySafe || r.risk == DecisionRisk::SafeCandidate)
        .expect("Should have LikelySafe/SafeCandidate recommendation");
    assert_eq!(likely_safe.confidence, RecommendationConfidence::High);

    // Assert confidence and risk do not collapse into a single variable
    assert_eq!(do_not_touch.confidence, likely_safe.confidence);
    assert_ne!(do_not_touch.risk, likely_safe.risk);
}

#[test]
fn test_10_reclaimable_byte_calculation() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let size = 2048;
    let payload = vec![0x42u8; size];

    File::create(root.join("f1.bin"))
        .unwrap()
        .write_all(&payload)
        .unwrap();
    File::create(root.join("f2.bin"))
        .unwrap()
        .write_all(&payload)
        .unwrap();
    File::create(root.join("f3.bin"))
        .unwrap()
        .write_all(&payload)
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();
    store
        .compute_and_persist_content_identities("scan-1")
        .unwrap();

    let rec_report = store.recommendations(None).unwrap();

    // With 3 copies and 1 preserved:
    // Exactly 2 duplicate candidates should be recommended
    let dup_recs: Vec<_> = rec_report
        .recommendations
        .iter()
        .filter(|r| r.category == RecommendationCategory::ExactDuplicate)
        .collect();
    assert_eq!(dup_recs.len(), 2);
    for r in &dup_recs {
        assert_eq!(r.estimated_reclaimable_bytes, size as u64);
    }
}

#[test]
fn test_11_no_double_counting() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("Cargo.toml"))
        .unwrap()
        .write_all(b"[package]\nname = \"ndc_test\"\n")
        .unwrap();
    fs::create_dir_all(root.join("target/debug")).unwrap();

    let content = b"duplicate build artifact bytes 9999";
    let art1 = root.join("target/debug/out1.o");
    let art2 = root.join("target/debug/out2.o");
    File::create(&art1).unwrap().write_all(content).unwrap();
    File::create(&art2).unwrap().write_all(content).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();
    store
        .compute_and_persist_content_identities("scan-1")
        .unwrap();
    store.analyze_projects("scan-1").unwrap();

    let rec_report = store.recommendations(None).unwrap();

    // Reclaimable bytes must strictly account each physical object at most once
    // Even if out2.o is both a duplicate and in target/, its bytes are only added once
    assert_eq!(
        rec_report.total_reclaimable_bytes,
        (content.len() * 2) as u64,
        "Reclaimable bytes must equal sum of distinct reclaimable physical objects without double-counting"
    );
}

#[test]
fn test_12_empty_scope() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("file.txt"))
        .unwrap()
        .write_all(b"data")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();

    let non_existent = root.join("non_existent_subdir");
    let report = store
        .recommendations_for_scope(Some(&non_existent))
        .unwrap();

    assert_eq!(report.total_recommendations, 0);
    assert_eq!(report.total_reclaimable_bytes, 0);
    assert!(report.recommendations.is_empty());
}

#[test]
fn test_13_deterministic_ordering() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("Cargo.toml"))
        .unwrap()
        .write_all(b"[package]\nname = \"det_test\"\n")
        .unwrap();
    fs::create_dir_all(root.join("target/debug")).unwrap();
    File::create(root.join("target/debug/a.o"))
        .unwrap()
        .write_all(b"bytes a")
        .unwrap();
    File::create(root.join("target/debug/b.o"))
        .unwrap()
        .write_all(b"bytes b longer")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();
    store.analyze_projects("scan-1").unwrap();

    let rep1 = store.recommendations(None).unwrap();
    let rep2 = store.recommendations(None).unwrap();

    assert_eq!(rep1.total_recommendations, rep2.total_recommendations);
    assert_eq!(rep1.recommendations, rep2.recommendations);
    assert_eq!(rep1.to_json().unwrap(), rep2.to_json().unwrap());
}

#[test]
fn test_14_multiple_recommendation_categories() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    // 1. Important / Protected file
    File::create(root.join("Cargo.toml"))
        .unwrap()
        .write_all(b"[package]\nname = \"multi\"\n")
        .unwrap();

    // 2. Generated Artifact
    fs::create_dir_all(root.join("target/debug")).unwrap();
    File::create(root.join("target/debug/app.o"))
        .unwrap()
        .write_all(b"obj")
        .unwrap();

    // 3. Exact Duplicate
    let dup_bytes = b"identical content across files";
    File::create(root.join("dup1.txt"))
        .unwrap()
        .write_all(dup_bytes)
        .unwrap();
    File::create(root.join("dup2.txt"))
        .unwrap()
        .write_all(dup_bytes)
        .unwrap();

    // 4. Near Duplicate
    let img1 = create_test_rgb_image(64, 64, (150, 150, 150));
    let img2 = create_test_rgb_image(64, 64, (152, 152, 152));
    img1.save(root.join("img_a.png")).unwrap();
    img2.save(root.join("img_b.png")).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();
    store
        .compute_and_persist_content_identities("scan-1")
        .unwrap();
    store.analyze_projects("scan-1").unwrap();
    store
        .analyze_similarity(SimilarityDomain::Image, 10, 10)
        .unwrap();

    let rec_report = store.recommendations(None).unwrap();

    let categories: Vec<RecommendationCategory> = rec_report
        .recommendations
        .iter()
        .map(|r| r.category)
        .collect();

    assert!(categories.contains(&RecommendationCategory::ImportantFile));
    assert!(categories.contains(&RecommendationCategory::GeneratedArtifact));
    assert!(categories.contains(&RecommendationCategory::ExactDuplicate));
    assert!(categories.contains(&RecommendationCategory::NearDuplicate));
}

#[test]
fn test_15_read_only_behavior() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("a.txt"))
        .unwrap()
        .write_all(b"sample")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();

    let conn = store.raw_connection();
    let path_count_before: i64 = conn
        .query_row("SELECT COUNT(*) FROM file_paths", [], |r| r.get(0))
        .unwrap();
    let scan_count_before: i64 = conn
        .query_row("SELECT COUNT(*) FROM scans", [], |r| r.get(0))
        .unwrap();

    let _ = RecommendationEngine::generate_recommendations(conn, None).unwrap();

    let path_count_after: i64 = conn
        .query_row("SELECT COUNT(*) FROM file_paths", [], |r| r.get(0))
        .unwrap();
    let scan_count_after: i64 = conn
        .query_row("SELECT COUNT(*) FROM scans", [], |r| r.get(0))
        .unwrap();

    assert_eq!(path_count_before, path_count_after);
    assert_eq!(scan_count_before, scan_count_after);
}

#[test]
fn test_16_recommendations_never_mutate_filesystem_state() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let file_path = root.join("untouched.txt");
    let content = b"must not be changed or deleted";
    File::create(&file_path)
        .unwrap()
        .write_all(content)
        .unwrap();

    let meta_before = fs::metadata(&file_path).unwrap();
    let mtime_before = meta_before.modified().unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();

    // Run recommendations
    let _ = store.recommendations(None).unwrap();

    assert!(file_path.exists());
    let meta_after = fs::metadata(&file_path).unwrap();
    assert_eq!(meta_after.len(), content.len() as u64);
    assert_eq!(meta_after.modified().unwrap(), mtime_before);
}

#[test]
fn test_17_recommendations_reuse_existing_indexed_facts() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("f1.txt"))
        .unwrap()
        .write_all(b"reuse facts")
        .unwrap();
    File::create(root.join("f2.txt"))
        .unwrap()
        .write_all(b"reuse facts")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();
    store
        .compute_and_persist_content_identities("scan-1")
        .unwrap();

    // Read-only QueryEngine invocation
    let rep = QueryEngine::recommendations(store.raw_connection(), None).unwrap();
    assert!(rep.total_recommendations >= 1);
    assert!(rep
        .recommendations
        .iter()
        .any(|r| r.category == RecommendationCategory::ExactDuplicate));
}

#[test]
fn test_18_unsupported_insufficient_evidence_handling() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    // 0-byte file without fingerprints
    File::create(root.join("empty.txt")).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();

    let rep = store.recommendations(None).unwrap();

    // 0-byte file with no duplicate or artifact matches should NOT produce phantom safe candidates
    for r in &rep.recommendations {
        if r.target == normalize_path(root.join("empty.txt")) {
            assert_ne!(
                r.risk,
                DecisionRisk::SafeCandidate,
                "0-byte empty file must not be declared safe candidate without evidence"
            );
            assert_eq!(r.estimated_reclaimable_bytes, 0);
        }
    }
}
