use std::fs::{self, File};
use std::io::Write;
use tempfile::tempdir;
use triton_core::ContentFingerprint;
use triton_engine::identity::{CandidateFsObject, ContentIdentityEngine};
use triton_engine::{IndexStore, SingleThreadedScanner};

#[test]
fn test_a_empty_file() {
    let dir = tempdir().unwrap();
    let file_path = dir.path().join("empty.txt");
    File::create(&file_path).unwrap();

    let quick = ContentIdentityEngine::compute_quick_fingerprint(&file_path, 0).unwrap();
    let sampled = ContentIdentityEngine::compute_sampled_fingerprint(&file_path, 0).unwrap();
    let full = ContentIdentityEngine::compute_full_fingerprint(&file_path).unwrap();

    let bundle = ContentIdentityEngine::compute_bundle(&file_path, 0).unwrap();
    assert_eq!(bundle.quick, quick);
    assert_eq!(bundle.sampled, sampled);
    assert_eq!(bundle.full, full);

    let expected_empty_blake3 = blake3::hash(b"");
    assert_eq!(full, ContentFingerprint::new(expected_empty_blake3.into()));
}

#[test]
fn test_b_small_file() {
    let dir = tempdir().unwrap();
    let file_path = dir.path().join("small.txt");
    let content = b"Small file content under 16 KiB";
    File::create(&file_path)
        .unwrap()
        .write_all(content)
        .unwrap();

    let size = content.len() as u64;
    let quick = ContentIdentityEngine::compute_quick_fingerprint(&file_path, size).unwrap();
    let sampled = ContentIdentityEngine::compute_sampled_fingerprint(&file_path, size).unwrap();
    let full = ContentIdentityEngine::compute_full_fingerprint(&file_path).unwrap();

    assert!(quick.0 > 0);
    assert!(sampled.0 > 0);
    assert_eq!(full, ContentFingerprint::new(blake3::hash(content).into()));
}

#[test]
fn test_c_large_file_head_tail_quick_fingerprint() {
    let dir = tempdir().unwrap();
    let file_path = dir.path().join("large_20k.bin");

    let mut buf = vec![0u8; 20480]; // 20 KiB (> 16 KiB)
    for (i, item) in buf.iter_mut().enumerate() {
        *item = (i % 256) as u8;
    }
    File::create(&file_path).unwrap().write_all(&buf).unwrap();

    let quick = ContentIdentityEngine::compute_quick_fingerprint(&file_path, 20480).unwrap();
    assert!(quick.0 > 0);

    // Modify middle bytes (outside 8 KiB head and 8 KiB tail) -> Quick fingerprint MUST remain identical!
    let mut buf_mod = buf.clone();
    buf_mod[9000..10000].fill(0xFF);
    let file_path_mod = dir.path().join("large_20k_mod.bin");
    File::create(&file_path_mod)
        .unwrap()
        .write_all(&buf_mod)
        .unwrap();

    let quick_mod =
        ContentIdentityEngine::compute_quick_fingerprint(&file_path_mod, 20480).unwrap();
    assert_eq!(
        quick, quick_mod,
        "Modifying bytes outside 8 KiB head/tail must NOT change quick fingerprint"
    );

    // Modify head byte -> Quick fingerprint MUST change!
    let mut buf_head_mod = buf.clone();
    buf_head_mod[10] = 0xEE;
    let file_path_head_mod = dir.path().join("large_20k_head_mod.bin");
    File::create(&file_path_head_mod)
        .unwrap()
        .write_all(&buf_head_mod)
        .unwrap();

    let quick_head_mod =
        ContentIdentityEngine::compute_quick_fingerprint(&file_path_head_mod, 20480).unwrap();
    assert_ne!(
        quick, quick_head_mod,
        "Modifying head byte MUST change quick fingerprint"
    );
}

#[test]
fn test_d_sampled_fingerprint_middle_region() {
    let dir = tempdir().unwrap();
    let file_path = dir.path().join("sample_100k.bin");

    let mut buf = vec![0u8; 100_000]; // 100 KiB (> 64 KiB)
    for (i, item) in buf.iter_mut().enumerate() {
        *item = (i % 251) as u8;
    }
    File::create(&file_path).unwrap().write_all(&buf).unwrap();

    let sampled = ContentIdentityEngine::compute_sampled_fingerprint(&file_path, 100_000).unwrap();

    // Modify bytes in the middle 64 KiB sampled region -> Sampled fingerprint MUST change!
    let mut buf_mod = buf.clone();
    buf_mod[50_000] ^= 0xFF;
    let file_path_mod = dir.path().join("sample_100k_mod.bin");
    File::create(&file_path_mod)
        .unwrap()
        .write_all(&buf_mod)
        .unwrap();

    let sampled_mod =
        ContentIdentityEngine::compute_sampled_fingerprint(&file_path_mod, 100_000).unwrap();
    assert_ne!(sampled, sampled_mod);
}

#[test]
fn test_e_identical_files_produce_same_blake3() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let payload = b"Identical payload across distinct physical files";
    let f1 = root.join("file1.bin");
    let f2 = root.join("file2.bin");
    File::create(&f1).unwrap().write_all(payload).unwrap();
    File::create(&f2).unwrap().write_all(payload).unwrap();

    let full1 = ContentIdentityEngine::compute_full_fingerprint(&f1).unwrap();
    let full2 = ContentIdentityEngine::compute_full_fingerprint(&f2).unwrap();

    assert_eq!(
        full1, full2,
        "Identical content payload MUST yield identical BLAKE3 digest"
    );
}

#[test]
fn test_f_different_files_produce_different_blake3() {
    let dir = tempdir().unwrap();
    let f1 = dir.path().join("fileA.txt");
    let f2 = dir.path().join("fileB.txt");
    File::create(&f1).unwrap().write_all(b"Payload A").unwrap();
    File::create(&f2).unwrap().write_all(b"Payload B").unwrap();

    let full1 = ContentIdentityEngine::compute_full_fingerprint(&f1).unwrap();
    let full2 = ContentIdentityEngine::compute_full_fingerprint(&f2).unwrap();

    assert_ne!(full1, full2);
}

#[test]
fn test_g_same_size_different_content() {
    let dir = tempdir().unwrap();
    let f1 = dir.path().join("same1.txt");
    let f2 = dir.path().join("same2.txt");

    File::create(&f1).unwrap().write_all(b"AAAA").unwrap();
    File::create(&f2).unwrap().write_all(b"BBBB").unwrap();

    let q1 = ContentIdentityEngine::compute_quick_fingerprint(&f1, 4).unwrap();
    let q2 = ContentIdentityEngine::compute_quick_fingerprint(&f2, 4).unwrap();

    assert_ne!(
        q1, q2,
        "Different content must produce different quick fingerprints even if sizes match"
    );
}

#[test]
fn test_h_hardlinks_share_single_physical_object() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let f1 = root.join("source.txt");
    File::create(&f1)
        .unwrap()
        .write_all(b"Hardlink content")
        .unwrap();

    let f2 = root.join("link.txt");
    fs::hard_link(&f1, &f2).unwrap();

    let report = SingleThreadedScanner::scan_report(root).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_id = "scan-hardlink-identity";
    store
        .persist_scan_report(scan_id, root, 100, 105, &report)
        .unwrap();

    let stats = store
        .compute_and_persist_content_identities(scan_id)
        .unwrap();

    // Because f1 and f2 are hardlinks to 1 physical FsObject, candidate evaluation count MUST be 1!
    assert_eq!(stats.total_objects_evaluated, 1);
    assert_eq!(stats.size_filtered_singletons, 1);
    assert_eq!(
        stats.quick_hashes_computed, 0,
        "Singletons must not undergo quick hashing"
    );
}

#[test]
fn test_i_size_filtering_eliminates_unique_size_files() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    // 3 files with completely unique file sizes
    File::create(root.join("f1.txt"))
        .unwrap()
        .write_all(b"1")
        .unwrap(); // size 1
    File::create(root.join("f2.txt"))
        .unwrap()
        .write_all(b"12")
        .unwrap(); // size 2
    File::create(root.join("f3.txt"))
        .unwrap()
        .write_all(b"123")
        .unwrap(); // size 3

    let report = SingleThreadedScanner::scan_report(root).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_id = "scan-unique-sizes";
    store
        .persist_scan_report(scan_id, root, 100, 105, &report)
        .unwrap();

    let stats = store
        .compute_and_persist_content_identities(scan_id)
        .unwrap();

    assert_eq!(stats.total_objects_evaluated, 3);
    assert_eq!(stats.size_filtered_singletons, 3);
    assert_eq!(
        stats.quick_hashes_computed, 0,
        "Zero quick hashes should be computed for unique sizes!"
    );
    assert_eq!(stats.sampled_hashes_computed, 0);
    assert_eq!(stats.full_blake3_computed, 0);
}

#[test]
fn test_j_progressive_elimination() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    // 4 files with SAME size (20 KiB), but different head/tail contents
    let b1 = vec![b'A'; 20480];
    let b2 = vec![b'B'; 20480];
    let b3 = vec![b'C'; 20480];
    let b4 = vec![b'C'; 20480]; // b3 and b4 are identical

    File::create(root.join("f1.bin"))
        .unwrap()
        .write_all(&b1)
        .unwrap();
    File::create(root.join("f2.bin"))
        .unwrap()
        .write_all(&b2)
        .unwrap();
    File::create(root.join("f3.bin"))
        .unwrap()
        .write_all(&b3)
        .unwrap();
    File::create(root.join("f4.bin"))
        .unwrap()
        .write_all(&b4)
        .unwrap();

    let report = SingleThreadedScanner::scan_report(root).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_id = "scan-progressive";
    store
        .persist_scan_report(scan_id, root, 100, 105, &report)
        .unwrap();

    let stats = store
        .compute_and_persist_content_identities(scan_id)
        .unwrap();

    assert_eq!(stats.total_objects_evaluated, 4);
    assert_eq!(
        stats.size_filtered_singletons, 0,
        "All 4 files have same size (20 KiB)"
    );
    assert_eq!(stats.quick_hashes_computed, 4, "All 4 enter quick hashing");
    assert_eq!(
        stats.quick_filtered_singletons, 2,
        "f1 and f2 are singletons by quick hash and get eliminated!"
    );
    assert_eq!(
        stats.sampled_hashes_computed, 2,
        "Only f3 and f4 proceed to sampled hashing"
    );
    assert_eq!(
        stats.full_blake3_computed, 2,
        "Only f3 and f4 proceed to full BLAKE3"
    );
    assert_eq!(
        stats.final_duplicate_groups, 1,
        "f3 and f4 form 1 verified duplicate group!"
    );
}

#[test]
fn test_k_full_identity_grouping_convergence() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let payload = b"Exact duplicate contents across 3 files";
    File::create(root.join("dup1.txt"))
        .unwrap()
        .write_all(payload)
        .unwrap();
    File::create(root.join("dup2.txt"))
        .unwrap()
        .write_all(payload)
        .unwrap();
    File::create(root.join("dup3.txt"))
        .unwrap()
        .write_all(payload)
        .unwrap();

    let report = SingleThreadedScanner::scan_report(root).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_id = "scan-dup-convergence";
    store
        .persist_scan_report(scan_id, root, 100, 105, &report)
        .unwrap();

    let stats = store
        .compute_and_persist_content_identities(scan_id)
        .unwrap();

    assert_eq!(stats.full_blake3_computed, 3);
    assert_eq!(stats.final_duplicate_groups, 1);

    let conn = store.raw_connection();
    let count: i64 = conn
        .query_row("SELECT count(*) FROM file_fingerprints", [], |r| r.get(0))
        .unwrap();
    assert_eq!(
        count, 3,
        "All 3 duplicate files have their fingerprints persisted in database"
    );
}

#[test]
fn test_l_mutation_during_hashing_fails_consistency() {
    let dir = tempdir().unwrap();
    let f1 = dir.path().join("mutating.txt");
    let f2 = dir.path().join("other.txt");
    File::create(&f1)
        .unwrap()
        .write_all(b"Original content")
        .unwrap();
    File::create(&f2)
        .unwrap()
        .write_all(b"Original content")
        .unwrap();

    let cand1 = CandidateFsObject {
        fs_object_id: 1,
        path: f1.clone(),
        size: 16,
        identity: triton_core::PlatformFileIdentity::new(1, 1, 100, 0),
        is_file: true,
    };
    let cand2 = CandidateFsObject {
        fs_object_id: 2,
        path: f2,
        size: 16,
        identity: triton_core::PlatformFileIdentity::new(1, 2, 100, 0),
        is_file: true,
    };

    // Simulate mutation on f1: modify file mtime/content
    File::create(&f1)
        .unwrap()
        .write_all(b"Mutated content with different size")
        .unwrap();

    let (_results, stats) = ContentIdentityEngine::evaluate_candidates(vec![cand1, cand2]);
    assert_eq!(
        stats.hash_failures, 1,
        "Consistency failure must be recorded when file changes during hashing"
    );
}

#[test]
fn test_m_missing_file_handling() {
    let dir = tempdir().unwrap();
    let existing = dir.path().join("existing.txt");
    File::create(&existing)
        .unwrap()
        .write_all(&[b'A'; 100])
        .unwrap();

    let nonexistent = std::path::PathBuf::from("/nonexistent/file_triton_999.txt");
    let cand1 = CandidateFsObject {
        fs_object_id: 1,
        path: nonexistent,
        size: 100,
        identity: triton_core::PlatformFileIdentity::new(1, 1, 100, 0),
        is_file: true,
    };
    let cand2 = CandidateFsObject {
        fs_object_id: 2,
        path: existing,
        size: 100,
        identity: triton_core::PlatformFileIdentity::new(1, 2, 100, 0),
        is_file: true,
    };

    let (_results, stats) = ContentIdentityEngine::evaluate_candidates(vec![cand1, cand2]);
    assert_eq!(
        stats.hash_failures, 1,
        "Missing file should record hash failure gracefully"
    );
}

#[test]
fn test_n_u64_fingerprint_blob_roundtrip() {
    use rusqlite::params;

    let dir = tempdir().unwrap();
    let root = dir.path();

    let f1 = root.join("highbit1.bin");
    let f2 = root.join("highbit2.bin");
    File::create(&f1)
        .unwrap()
        .write_all(b"High bit hash payload")
        .unwrap();
    File::create(&f2)
        .unwrap()
        .write_all(b"High bit hash payload")
        .unwrap();

    let report = SingleThreadedScanner::scan_report(root).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_id = "scan-blob-roundtrip";
    store
        .persist_scan_report(scan_id, root, 100, 105, &report)
        .unwrap();
    store
        .compute_and_persist_content_identities(scan_id)
        .unwrap();

    let conn = store.raw_connection();

    // Test direct BLOB round-trip of u64 value with high bit set (0x8000_0000_0000_0001)
    let high_bit_val: u64 = 0x8000_0000_0000_0001;
    let high_bit_bytes = high_bit_val.to_be_bytes();

    conn.execute(
        "UPDATE file_fingerprints SET quick_hash = ?, sampled_hash = ? WHERE fs_object_id = 1",
        params![high_bit_bytes.as_slice(), high_bit_bytes.as_slice()],
    )
    .unwrap();

    let (quick_blob, sampled_blob): (Vec<u8>, Vec<u8>) = conn
        .query_row(
            "SELECT quick_hash, sampled_hash FROM file_fingerprints WHERE fs_object_id = 1",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap();

    assert_eq!(quick_blob.len(), 8);
    assert_eq!(sampled_blob.len(), 8);

    let quick_u64 = u64::from_be_bytes(quick_blob.try_into().unwrap());
    let sampled_u64 = u64::from_be_bytes(sampled_blob.try_into().unwrap());

    assert_eq!(
        quick_u64, high_bit_val,
        "u64 with high bit set must round-trip through SQLite BLOB with identical bit pattern!"
    );
    assert_eq!(sampled_u64, high_bit_val);
}
