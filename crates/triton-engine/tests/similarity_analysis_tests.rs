use image::{ImageBuffer, Rgb};
use std::fs::{self, File};
use std::io::Write;
use tempfile::tempdir;
use triton_core::SimilarityDomain;
use triton_engine::{IndexStore, QueryEngine, SimilarityAnalyzer, SingleThreadedScanner};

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
fn test_a_identical_images() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let img = create_test_rgb_image(64, 64, (200, 100, 50));
    let img1_path = root.join("img1.png");
    let img2_path = root.join("img2.png");
    img.save(&img1_path).unwrap();
    img.save(&img2_path).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let report = store
        .analyze_similarity(SimilarityDomain::Image, 10, 10)
        .unwrap();
    assert_eq!(report.similarity_group_count, 1);
    assert_eq!(report.groups[0].members[0].hamming_distance, 0);
    assert_eq!(report.groups[0].members[1].hamming_distance, 0);
}

#[test]
fn test_b_resized_image() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let img1 = create_test_rgb_image(128, 128, (150, 200, 80));
    let img2 = create_test_rgb_image(64, 64, (150, 200, 80));

    let img1_path = root.join("large.png");
    let img2_path = root.join("small.png");
    img1.save(&img1_path).unwrap();
    img2.save(&img2_path).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let report = store
        .analyze_similarity(SimilarityDomain::Image, 10, 10)
        .unwrap();
    assert_eq!(report.similarity_group_count, 1);
    assert!(report.groups[0].max_hamming_distance <= 10);
}

#[test]
fn test_c_compression_variation() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let img = create_test_rgb_image(100, 100, (100, 150, 220));
    let png_path = root.join("photo.png");
    let jpg_path = root.join("photo.jpg");
    img.save(&png_path).unwrap();
    img.save(&jpg_path).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let report = store
        .analyze_similarity(SimilarityDomain::Image, 10, 10)
        .unwrap();
    assert_eq!(report.similarity_group_count, 1);
    assert!(report.groups[0].max_hamming_distance <= 10);
}

#[test]
fn test_d_visual_modification() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let mut img1 = ImageBuffer::new(64, 64);
    for (x, _y, pixel) in img1.enumerate_pixels_mut() {
        *pixel = Rgb([(x * 4) as u8, 100, 50]);
    }
    let mut img2 = ImageBuffer::new(64, 64);
    for (x, _y, pixel) in img2.enumerate_pixels_mut() {
        *pixel = Rgb([(x * 4) as u8, 102, 52]);
    }

    let img1_path = root.join("original.png");
    let img2_path = root.join("modified.png");
    img1.save(&img1_path).unwrap();
    img2.save(&img2_path).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let report = store
        .analyze_similarity(SimilarityDomain::Image, 10, 10)
        .unwrap();
    assert_eq!(report.similarity_group_count, 1);
}

#[test]
fn test_e_unrelated_images() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    // Left-to-right gradient vs Right-to-left gradient
    let mut img1 = ImageBuffer::new(64, 64);
    for (x, _y, pixel) in img1.enumerate_pixels_mut() {
        *pixel = Rgb([(x * 4) as u8, 50, 50]);
    }
    let mut img2 = ImageBuffer::new(64, 64);
    for (x, _y, pixel) in img2.enumerate_pixels_mut() {
        *pixel = Rgb([((63 - x) * 4) as u8, 50, 50]);
    }

    let img1_path = root.join("grad_lr.png");
    let img2_path = root.join("grad_rl.png");
    img1.save(&img1_path).unwrap();
    img2.save(&img2_path).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let report = store
        .analyze_similarity(SimilarityDomain::Image, 2, 10)
        .unwrap();
    assert_eq!(report.similarity_group_count, 0);
}

#[test]
fn test_f_text_exact_duplicate() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let text = b"pub fn example_function() { println!(\"Hello Triton Engine!\"); }";
    let f1 = root.join("code1.rs");
    let f2 = root.join("code2.rs");
    File::create(&f1).unwrap().write_all(text).unwrap();
    File::create(&f2).unwrap().write_all(text).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let report = store
        .analyze_similarity(SimilarityDomain::Text, 6, 10)
        .unwrap();
    assert_eq!(report.similarity_group_count, 1);
    assert_eq!(report.groups[0].members[0].hamming_distance, 0);
    assert_eq!(report.groups[0].members[1].hamming_distance, 0);
}

#[test]
fn test_g_text_minor_modification() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let t1 = b"pub fn example_function() { println!(\"Hello Triton Engine 1!\"); }";
    let t2 = b"pub fn example_function() { println!(\"Hello Triton Engine 2!\"); }";

    let f1 = root.join("v1.rs");
    let f2 = root.join("v2.rs");
    File::create(&f1).unwrap().write_all(t1).unwrap();
    File::create(&f2).unwrap().write_all(t2).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let report = store
        .analyze_similarity(SimilarityDomain::Text, 6, 10)
        .unwrap();
    assert_eq!(report.similarity_group_count, 1);
    assert!(report.groups[0].max_hamming_distance <= 6);
}

#[test]
fn test_h_text_unrelated_content() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let t1 = b"Rust is a systems programming language focused on safety, speed, and concurrency.";
    let t2 = b"Quantum computing leverages superposition and entanglement to execute complex algorithms.";

    let f1 = root.join("rust.txt");
    let f2 = root.join("quantum.txt");
    File::create(&f1).unwrap().write_all(t1).unwrap();
    File::create(&f2).unwrap().write_all(t2).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let report = store
        .analyze_similarity(SimilarityDomain::Text, 6, 10)
        .unwrap();
    assert_eq!(report.similarity_group_count, 0);
}

#[test]
fn test_i_hardlinks_similarity() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let f1 = root.join("orig.rs");
    let f2 = root.join("link.rs");
    File::create(&f1)
        .unwrap()
        .write_all(b"pub fn hardlink_test_function_for_triton() {}")
        .unwrap();
    fs::hard_link(&f1, &f2).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let count =
        SimilarityAnalyzer::compute_and_persist_similarity_fingerprints(store.raw_connection())
            .unwrap();
    assert_eq!(count, 1); // Only 1 fingerprint computed for physical object
}

#[test]
fn test_j_incremental_reuse() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("code.rs"))
        .unwrap()
        .write_all(b"pub fn test_reuse_function_name() {}")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();

    let computed1 =
        SimilarityAnalyzer::compute_and_persist_similarity_fingerprints(store.raw_connection())
            .unwrap();
    assert_eq!(computed1, 1);

    // Second scan with unchanged file
    let report2 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-2", root, 110, 115, &report2)
        .unwrap();

    let computed2 =
        SimilarityAnalyzer::compute_and_persist_similarity_fingerprints(store.raw_connection())
            .unwrap();
    assert_eq!(computed2, 0); // Zero recomputation!
}

#[test]
fn test_k_modified_object_invalidation() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let path = root.join("code.rs");
    File::create(&path)
        .unwrap()
        .write_all(b"pub fn original_function_code() {}")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();

    SimilarityAnalyzer::compute_and_persist_similarity_fingerprints(store.raw_connection())
        .unwrap();

    // Modify file
    std::thread::sleep(std::time::Duration::from_millis(10));
    File::create(&path)
        .unwrap()
        .write_all(b"pub fn modified_function_code_changed() {}")
        .unwrap();

    let report2 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-2", root, 110, 115, &report2)
        .unwrap();

    let computed2 =
        SimilarityAnalyzer::compute_and_persist_similarity_fingerprints(store.raw_connection())
            .unwrap();
    assert_eq!(computed2, 1); // Recomputed for modified object!
}

#[test]
fn test_l_removed_object_exclusion() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let f1 = root.join("file1.rs");
    let f2 = root.join("file2.rs");
    File::create(&f1)
        .unwrap()
        .write_all(b"pub fn remove_test_function_one() {}")
        .unwrap();
    File::create(&f2)
        .unwrap()
        .write_all(b"pub fn remove_test_function_two() {}")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();

    store
        .analyze_similarity(SimilarityDomain::Text, 10, 10)
        .unwrap();

    // Remove file1
    fs::remove_file(&f1).unwrap();

    let report2 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-2", root, 110, 115, &report2)
        .unwrap();

    let report = store
        .analyze_similarity(SimilarityDomain::Text, 10, 10)
        .unwrap();
    assert_eq!(report.similarity_group_count, 0); // Removed file excluded from active groups
}

#[test]
fn test_m_determinism_json() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("c1.rs"))
        .unwrap()
        .write_all(b"pub fn determinism_check_one() {}")
        .unwrap();
    File::create(root.join("c2.rs"))
        .unwrap()
        .write_all(b"pub fn determinism_check_two() {}")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let r1 = store
        .analyze_similarity(SimilarityDomain::Text, 10, 10)
        .unwrap()
        .to_json()
        .unwrap();
    let r2 = store
        .analyze_similarity(SimilarityDomain::Text, 10, 10)
        .unwrap()
        .to_json()
        .unwrap();
    assert_eq!(r1, r2);
}

#[test]
fn test_n_threshold_behavior() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let t1 = b"pub fn threshold_test_alpha_processing_pipeline_one() { let x = 100; }";
    let t2 = b"pub fn threshold_test_beta_rendering_routine_two() { let y = 200; }";

    File::create(root.join("t1.rs"))
        .unwrap()
        .write_all(t1)
        .unwrap();
    File::create(root.join("t2.rs"))
        .unwrap()
        .write_all(t2)
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    // Strict threshold 0 -> no group
    let r_strict = store
        .analyze_similarity(SimilarityDomain::Text, 0, 10)
        .unwrap();
    assert_eq!(r_strict.similarity_group_count, 0);

    // Generous threshold 25 -> forms group
    let r_generous = store
        .analyze_similarity(SimilarityDomain::Text, 25, 10)
        .unwrap();
    assert_eq!(r_generous.similarity_group_count, 1);
}

#[test]
fn test_o_unsupported_files_ignored() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("data.bin"))
        .unwrap()
        .write_all(&[0x00, 0xff, 0xfe, 0x01])
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let report = store
        .analyze_similarity(SimilarityDomain::Text, 10, 10)
        .unwrap();
    assert_eq!(report.total_eligible_objects, 0);
}

#[test]
fn test_p_empty_database_similarity() {
    let store = IndexStore::open_in_memory().unwrap();
    let report = QueryEngine::text_similarity(store.raw_connection(), 10, 10).unwrap();
    assert_eq!(report.total_eligible_objects, 0);
    assert_eq!(report.similarity_group_count, 0);
}

#[test]
fn test_q_read_only_query_guarantee() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("f.rs"))
        .unwrap()
        .write_all(b"pub fn text() {}")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let conn = store.raw_connection();
    let count_before: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM file_similarity_fingerprints",
            [],
            |r| r.get(0),
        )
        .unwrap();

    let _res = QueryEngine::text_similarity(conn, 10, 10).unwrap();

    let count_after: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM file_similarity_fingerprints",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(count_before, count_after); // QueryEngine performs ZERO computation or DB writes!
}

#[test]
fn test_r_stale_fingerprint_exclusion() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let path = root.join("code.rs");
    File::create(&path)
        .unwrap()
        .write_all(b"pub fn initial_state_code() {}")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    SimilarityAnalyzer::compute_and_persist_similarity_fingerprints(store.raw_connection())
        .unwrap();

    // Manually mutate version state table to simulate stale metadata
    store
        .raw_connection()
        .execute("UPDATE file_version_states SET size = size + 100", [])
        .unwrap();

    let report = QueryEngine::text_similarity(store.raw_connection(), 10, 10).unwrap();
    assert_eq!(report.total_eligible_objects, 0); // Stale fingerprint excluded from query
}
