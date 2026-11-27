use std::fs::{self, File};
use std::io::Write;
use tempfile::tempdir;
use triton_core::{
    normalize_path, DecisionRisk, Recommendation, RecommendationCategory, RecommendationConfidence,
    RecommendationEvidence, RemediationActionKind, RemediationStatus,
};
use triton_engine::{IndexStore, RemediationEngine, RemediationError, SingleThreadedScanner};

#[test]
fn test_01_preview_dry_run_generation() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let qdir = tempdir().unwrap();

    let target_file = root.join("junk.tmp");
    let content = b"temporary junk data";
    File::create(&target_file)
        .unwrap()
        .write_all(content)
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();

    let rec = Recommendation {
        target: target_file.clone(),
        category: RecommendationCategory::GeneratedArtifact,
        reason: "Temporary junk file".to_string(),
        evidence: RecommendationEvidence {
            fs_object_id: 1,
            file_size: content.len() as u64,
            is_hardlink: false,
            ..Default::default()
        },
        estimated_reclaimable_bytes: content.len() as u64,
        confidence: RecommendationConfidence::High,
        risk: DecisionRisk::SafeCandidate,
    };

    let plan = RemediationEngine::create_plan(
        store.raw_connection(),
        qdir.path(),
        &[rec],
        RemediationActionKind::Quarantine,
    )
    .unwrap();

    assert!(plan.is_dry_run);
    assert_eq!(plan.total_proposed_files, 1);
    assert_eq!(plan.total_blocked_files, 0);
    assert_eq!(plan.total_reclaimable_bytes, content.len() as u64);
    assert_eq!(
        plan.proposed_actions[0].target_path,
        normalize_path(&target_file)
    );

    // File on disk must remain untouched in dry run
    assert!(target_file.exists());
}

#[test]
fn test_02_unconfirmed_execution_rejected() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let qdir = tempdir().unwrap();

    let target_file = root.join("junk.tmp");
    File::create(&target_file)
        .unwrap()
        .write_all(b"12345")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();

    let rec = Recommendation {
        target: target_file.clone(),
        category: RecommendationCategory::GeneratedArtifact,
        reason: "Test".to_string(),
        evidence: RecommendationEvidence {
            fs_object_id: 1,
            file_size: 5,
            is_hardlink: false,
            ..Default::default()
        },
        estimated_reclaimable_bytes: 5,
        confidence: RecommendationConfidence::High,
        risk: DecisionRisk::SafeCandidate,
    };

    let plan = RemediationEngine::create_plan(
        store.raw_connection(),
        qdir.path(),
        &[rec],
        RemediationActionKind::Quarantine,
    )
    .unwrap();

    // Call execute with confirmed = false
    let res = store.execute_remediation(&plan, false);
    assert!(matches!(
        res,
        Err(RemediationError::UnconfirmedExecution(_))
    ));

    // Target file is completely unmodified
    assert!(target_file.exists());
}

#[test]
fn test_03_do_not_touch_files_blocked() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let qdir = tempdir().unwrap();

    let config_file = root.join("Cargo.toml");
    File::create(&config_file)
        .unwrap()
        .write_all(b"[package]\nname = \"test\"\n")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();

    let rec = Recommendation {
        target: config_file.clone(),
        category: RecommendationCategory::ImportantFile,
        reason: "Critical configuration".to_string(),
        evidence: RecommendationEvidence {
            fs_object_id: 1,
            file_size: 20,
            is_hardlink: false,
            ..Default::default()
        },
        estimated_reclaimable_bytes: 0,
        confidence: RecommendationConfidence::High,
        risk: DecisionRisk::DoNotTouch,
    };

    let plan = RemediationEngine::create_plan(
        store.raw_connection(),
        qdir.path(),
        &[rec],
        RemediationActionKind::Quarantine,
    )
    .unwrap();

    assert_eq!(plan.total_proposed_files, 0);
    assert_eq!(plan.total_blocked_files, 1);
    assert_eq!(
        plan.blocked_actions[0].target_path,
        normalize_path(&config_file)
    );
    assert_eq!(plan.blocked_actions[0].risk, DecisionRisk::DoNotTouch);
}

#[test]
fn test_04_quarantine_moves_file_safely() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let qdir = tempdir().unwrap();

    let target_file = root.join("artifact.o");
    let content = b"binary object bytecode";
    File::create(&target_file)
        .unwrap()
        .write_all(content)
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();

    let rec = Recommendation {
        target: target_file.clone(),
        category: RecommendationCategory::GeneratedArtifact,
        reason: "Compiled artifact".to_string(),
        evidence: RecommendationEvidence {
            fs_object_id: 1,
            file_size: content.len() as u64,
            is_hardlink: false,
            ..Default::default()
        },
        estimated_reclaimable_bytes: content.len() as u64,
        confidence: RecommendationConfidence::High,
        risk: DecisionRisk::LikelySafe,
    };

    let plan = store
        .create_remediation_plan(qdir.path(), &[rec], RemediationActionKind::Quarantine)
        .unwrap();

    let exec_report = store.execute_remediation(&plan, true).unwrap();

    assert_eq!(exec_report.successful_actions, 1);
    assert_eq!(exec_report.failed_actions, 0);
    assert_eq!(exec_report.reclaimed_bytes, content.len() as u64);

    // Target file is moved away from original location
    assert!(!target_file.exists());

    // Quarantined file exists in quarantine directory
    let q_path = exec_report.entries[0].quarantine_path.as_ref().unwrap();
    assert!(q_path.exists());
    let quarantined_bytes = fs::read(q_path).unwrap();
    assert_eq!(quarantined_bytes, content);
}

#[test]
fn test_05_quarantine_preserves_metadata() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let qdir = tempdir().unwrap();

    let target_file = root.join("data.bin");
    let content = b"data with permissions";
    File::create(&target_file)
        .unwrap()
        .write_all(content)
        .unwrap();

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&target_file, fs::Permissions::from_mode(0o755)).unwrap();
    }

    let meta_before = fs::metadata(&target_file).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();

    let rec = Recommendation {
        target: target_file.clone(),
        category: RecommendationCategory::GeneratedArtifact,
        reason: "Test".to_string(),
        evidence: RecommendationEvidence {
            fs_object_id: 1,
            file_size: content.len() as u64,
            is_hardlink: false,
            ..Default::default()
        },
        estimated_reclaimable_bytes: content.len() as u64,
        confidence: RecommendationConfidence::High,
        risk: DecisionRisk::SafeCandidate,
    };

    let plan = store
        .create_remediation_plan(qdir.path(), &[rec], RemediationActionKind::Quarantine)
        .unwrap();
    let exec_report = store.execute_remediation(&plan, true).unwrap();

    let entry = &exec_report.entries[0];
    assert_eq!(entry.file_size, meta_before.len());
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        assert_eq!(entry.mode, meta_before.mode());
    }
}

#[test]
fn test_06_operation_journal_records_actions() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let qdir = tempdir().unwrap();

    let target_file = root.join("journal_test.txt");
    File::create(&target_file)
        .unwrap()
        .write_all(b"recorded in journal")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();

    let rec = Recommendation {
        target: target_file.clone(),
        category: RecommendationCategory::ExactDuplicate,
        reason: "Duplicate copy".to_string(),
        evidence: RecommendationEvidence {
            fs_object_id: 1,
            file_size: 19,
            is_hardlink: false,
            ..Default::default()
        },
        estimated_reclaimable_bytes: 19,
        confidence: RecommendationConfidence::High,
        risk: DecisionRisk::LikelySafe,
    };

    let plan = store
        .create_remediation_plan(qdir.path(), &[rec], RemediationActionKind::Quarantine)
        .unwrap();
    let exec = store.execute_remediation(&plan, true).unwrap();

    let history = store.get_remediation_history(Some(10)).unwrap();
    assert!(!history.is_empty());

    let j_entry = history
        .iter()
        .find(|e| e.operation_id == exec.operation_id)
        .expect("Operation must be recorded in journal");

    assert_eq!(j_entry.status, RemediationStatus::Quarantined);
    assert_eq!(j_entry.original_path, normalize_path(&target_file));
    assert!(j_entry.quarantine_path.is_some());
    assert!(!j_entry.content_hash.is_empty());
}

#[test]
fn test_07_restore_quarantined_file() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let qdir = tempdir().unwrap();

    let target_file = root.join("restore_me.txt");
    let content = b"critical restored file content 12345";
    File::create(&target_file)
        .unwrap()
        .write_all(content)
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();

    let rec = Recommendation {
        target: target_file.clone(),
        category: RecommendationCategory::GeneratedArtifact,
        reason: "Quarantined".to_string(),
        evidence: RecommendationEvidence {
            fs_object_id: 1,
            file_size: content.len() as u64,
            is_hardlink: false,
            ..Default::default()
        },
        estimated_reclaimable_bytes: content.len() as u64,
        confidence: RecommendationConfidence::High,
        risk: DecisionRisk::SafeCandidate,
    };

    let plan = store
        .create_remediation_plan(qdir.path(), &[rec], RemediationActionKind::Quarantine)
        .unwrap();
    let exec = store.execute_remediation(&plan, true).unwrap();

    // Verify quarantined
    assert!(!target_file.exists());

    // Execute restore
    let restore_rep = store.restore_remediation(&exec.operation_id).unwrap();

    assert_eq!(restore_rep.restored_count, 1);
    assert_eq!(restore_rep.failed_count, 0);
    assert_eq!(restore_rep.restored_paths[0], normalize_path(&target_file));

    // File is safely back at original path with exact content
    assert!(target_file.exists());
    let restored_bytes = fs::read(&target_file).unwrap();
    assert_eq!(restored_bytes, content);

    // Journal status updated to RESTORED
    let history = store.get_remediation_history(Some(10)).unwrap();
    let entry = history
        .iter()
        .find(|e| e.operation_id == exec.operation_id)
        .unwrap();
    assert_eq!(entry.status, RemediationStatus::Restored);
    assert!(entry.restored_at.is_some());
}

#[test]
fn test_08_restore_integrity_check() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let qdir = tempdir().unwrap();

    let target_file = root.join("tamper.txt");
    File::create(&target_file)
        .unwrap()
        .write_all(b"original content")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();

    let rec = Recommendation {
        target: target_file.clone(),
        category: RecommendationCategory::GeneratedArtifact,
        reason: "Test".to_string(),
        evidence: RecommendationEvidence {
            fs_object_id: 1,
            file_size: 16,
            is_hardlink: false,
            ..Default::default()
        },
        estimated_reclaimable_bytes: 16,
        confidence: RecommendationConfidence::High,
        risk: DecisionRisk::SafeCandidate,
    };

    let plan = store
        .create_remediation_plan(qdir.path(), &[rec], RemediationActionKind::Quarantine)
        .unwrap();
    let exec = store.execute_remediation(&plan, true).unwrap();

    let q_path = exec.entries[0].quarantine_path.as_ref().unwrap();

    // Corrupt the file in quarantine
    File::create(q_path)
        .unwrap()
        .write_all(b"tampered and corrupted bytes")
        .unwrap();

    // Attempt restore
    let restore_rep = store.restore_remediation(&exec.operation_id).unwrap();

    assert_eq!(restore_rep.restored_count, 0);
    assert_eq!(restore_rep.failed_count, 1);
    assert!(restore_rep.errors[0].contains("Integrity check failed"));

    // Original file must NOT be restored with corrupted data
    assert!(!target_file.exists());
}

#[test]
fn test_09_restore_destination_collision_handling() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let qdir = tempdir().unwrap();

    let target_file = root.join("collide.txt");
    File::create(&target_file)
        .unwrap()
        .write_all(b"version 1")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();

    let rec = Recommendation {
        target: target_file.clone(),
        category: RecommendationCategory::GeneratedArtifact,
        reason: "Test".to_string(),
        evidence: RecommendationEvidence {
            fs_object_id: 1,
            file_size: 9,
            is_hardlink: false,
            ..Default::default()
        },
        estimated_reclaimable_bytes: 9,
        confidence: RecommendationConfidence::High,
        risk: DecisionRisk::SafeCandidate,
    };

    let plan = store
        .create_remediation_plan(qdir.path(), &[rec], RemediationActionKind::Quarantine)
        .unwrap();
    let exec = store.execute_remediation(&plan, true).unwrap();

    // Create a new conflicting file at original path before restore
    File::create(&target_file)
        .unwrap()
        .write_all(b"new version 2 created")
        .unwrap();

    // Attempt restore: must detect collision and not overwrite
    let restore_rep = store.restore_remediation(&exec.operation_id).unwrap();

    assert_eq!(restore_rep.restored_count, 0);
    assert_eq!(restore_rep.failed_count, 1);
    assert!(restore_rep.errors[0].contains("Destination collision"));

    // Destination file still has version 2 content (not overwritten)
    assert_eq!(fs::read(&target_file).unwrap(), b"new version 2 created");
}

#[test]
fn test_10_restore_parent_directory_recreation() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let qdir = tempdir().unwrap();

    let sub_dir = root.join("nested/folder/path");
    fs::create_dir_all(&sub_dir).unwrap();
    let target_file = sub_dir.join("deep_file.txt");
    let content = b"deeply nested file bytes";
    File::create(&target_file)
        .unwrap()
        .write_all(content)
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();

    let rec = Recommendation {
        target: target_file.clone(),
        category: RecommendationCategory::GeneratedArtifact,
        reason: "Nested".to_string(),
        evidence: RecommendationEvidence {
            fs_object_id: 1,
            file_size: content.len() as u64,
            is_hardlink: false,
            ..Default::default()
        },
        estimated_reclaimable_bytes: content.len() as u64,
        confidence: RecommendationConfidence::High,
        risk: DecisionRisk::SafeCandidate,
    };

    let plan = store
        .create_remediation_plan(qdir.path(), &[rec], RemediationActionKind::Quarantine)
        .unwrap();
    let exec = store.execute_remediation(&plan, true).unwrap();

    // Delete nested parent directories
    fs::remove_dir_all(root.join("nested")).unwrap();
    assert!(!target_file.exists());

    // Restore should recreate parent directories
    let restore_rep = store.restore_remediation(&exec.operation_id).unwrap();
    assert_eq!(restore_rep.restored_count, 1);
    assert!(target_file.exists());
    assert_eq!(fs::read(&target_file).unwrap(), content);
}

#[test]
fn test_11_hardlink_deduplication_remediation() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let qdir = tempdir().unwrap();

    let content = b"identical content across files for dedup";
    let orig = root.join("original.txt");
    let dup = root.join("duplicate.txt");

    File::create(&orig).unwrap().write_all(content).unwrap();
    File::create(&dup).unwrap().write_all(content).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();

    let rec = Recommendation {
        target: dup.clone(),
        category: RecommendationCategory::ExactDuplicate,
        reason: "Duplicate".to_string(),
        evidence: RecommendationEvidence {
            fs_object_id: 2,
            file_size: content.len() as u64,
            is_hardlink: false,
            preserved_path: Some(orig.clone()),
            ..Default::default()
        },
        estimated_reclaimable_bytes: content.len() as u64,
        confidence: RecommendationConfidence::High,
        risk: DecisionRisk::LikelySafe,
    };

    let plan = store
        .create_remediation_plan(
            qdir.path(),
            &[rec],
            RemediationActionKind::DeduplicateHardlink,
        )
        .unwrap();

    let exec = store.execute_remediation(&plan, true).unwrap();
    assert_eq!(exec.successful_actions, 1);
    assert_eq!(exec.entries[0].status, RemediationStatus::Deduplicated);

    // Verify duplicate is now a hardlink pointing to original
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let meta_orig = fs::metadata(&orig).unwrap();
        let meta_dup = fs::metadata(&dup).unwrap();
        assert_eq!(meta_orig.ino(), meta_dup.ino());
        assert_eq!(meta_orig.nlink(), 2);
    }
}

#[test]
fn test_12_hardlink_deduplication_restore() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let qdir = tempdir().unwrap();

    let content = b"dedup restore test bytes";
    let orig = root.join("orig.txt");
    let dup = root.join("dup.txt");

    File::create(&orig).unwrap().write_all(content).unwrap();
    File::create(&dup).unwrap().write_all(content).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();

    let rec = Recommendation {
        target: dup.clone(),
        category: RecommendationCategory::ExactDuplicate,
        reason: "Duplicate".to_string(),
        evidence: RecommendationEvidence {
            fs_object_id: 2,
            file_size: content.len() as u64,
            is_hardlink: false,
            preserved_path: Some(orig.clone()),
            ..Default::default()
        },
        estimated_reclaimable_bytes: content.len() as u64,
        confidence: RecommendationConfidence::High,
        risk: DecisionRisk::LikelySafe,
    };

    let plan = store
        .create_remediation_plan(
            qdir.path(),
            &[rec],
            RemediationActionKind::DeduplicateHardlink,
        )
        .unwrap();
    let exec = store.execute_remediation(&plan, true).unwrap();

    // Restore deduplicated hardlink: should restore original distinct file
    let restore_rep = store.restore_remediation(&exec.operation_id).unwrap();
    assert_eq!(restore_rep.restored_count, 1);

    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let meta_orig = fs::metadata(&orig).unwrap();
        let meta_dup = fs::metadata(&dup).unwrap();
        assert_ne!(meta_orig.ino(), meta_dup.ino());
        assert_eq!(meta_orig.nlink(), 1);
        assert_eq!(meta_dup.nlink(), 1);
    }
}

#[test]
fn test_13_hard_delete_action() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let qdir = tempdir().unwrap();

    let target_file = root.join("purge_me.tmp");
    File::create(&target_file)
        .unwrap()
        .write_all(b"to be permanently deleted")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();

    let rec = Recommendation {
        target: target_file.clone(),
        category: RecommendationCategory::GeneratedArtifact,
        reason: "Hard delete requested".to_string(),
        evidence: RecommendationEvidence {
            fs_object_id: 1,
            file_size: 25,
            is_hardlink: false,
            ..Default::default()
        },
        estimated_reclaimable_bytes: 25,
        confidence: RecommendationConfidence::High,
        risk: DecisionRisk::SafeCandidate,
    };

    let plan = store
        .create_remediation_plan(qdir.path(), &[rec], RemediationActionKind::HardDelete)
        .unwrap();
    let exec = store.execute_remediation(&plan, true).unwrap();

    assert_eq!(exec.successful_actions, 1);
    assert_eq!(exec.entries[0].status, RemediationStatus::Deleted);
    assert!(!target_file.exists());
}

#[test]
fn test_14_non_existent_target_handling() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let qdir = tempdir().unwrap();

    let missing = root.join("missing.txt");

    let store = IndexStore::open_in_memory().unwrap();
    let rec = Recommendation {
        target: missing.clone(),
        category: RecommendationCategory::GeneratedArtifact,
        reason: "Ghost file".to_string(),
        evidence: RecommendationEvidence {
            fs_object_id: 999,
            file_size: 100,
            is_hardlink: false,
            ..Default::default()
        },
        estimated_reclaimable_bytes: 100,
        confidence: RecommendationConfidence::Low,
        risk: DecisionRisk::ReviewRequired,
    };

    let plan = store
        .create_remediation_plan(qdir.path(), &[rec], RemediationActionKind::Quarantine)
        .unwrap();

    assert_eq!(plan.total_proposed_files, 0);
    assert_eq!(plan.total_blocked_files, 1);
    assert!(plan.blocked_actions[0].reason.contains("does not exist"));
}

#[test]
fn test_15_batch_quarantine_and_restore() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let qdir = tempdir().unwrap();

    let mut recs = Vec::new();
    let mut paths = Vec::new();

    for i in 0..5 {
        let p = root.join(format!("batch_{i}.log"));
        let content = format!("log content {i}");
        File::create(&p)
            .unwrap()
            .write_all(content.as_bytes())
            .unwrap();
        paths.push(p.clone());

        recs.push(Recommendation {
            target: p,
            category: RecommendationCategory::GeneratedArtifact,
            reason: format!("Log file {i}"),
            evidence: RecommendationEvidence {
                fs_object_id: (i + 1) as u64,
                file_size: content.len() as u64,
                is_hardlink: false,
                ..Default::default()
            },
            estimated_reclaimable_bytes: content.len() as u64,
            confidence: RecommendationConfidence::High,
            risk: DecisionRisk::SafeCandidate,
        });
    }

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();

    let plan = store
        .create_remediation_plan(qdir.path(), &recs, RemediationActionKind::Quarantine)
        .unwrap();

    assert_eq!(plan.total_proposed_files, 5);

    let exec = store.execute_remediation(&plan, true).unwrap();
    assert_eq!(exec.successful_actions, 5);

    for p in &paths {
        assert!(!p.exists());
    }

    let restore = store.restore_remediation(&exec.operation_id).unwrap();
    assert_eq!(restore.restored_count, 5);

    for p in &paths {
        assert!(p.exists());
    }
}

#[test]
fn test_16_deterministic_plan_serialization() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let qdir = tempdir().unwrap();

    let p1 = root.join("b.txt");
    let p2 = root.join("a.txt");
    File::create(&p1).unwrap().write_all(b"b").unwrap();
    File::create(&p2).unwrap().write_all(b"a").unwrap();

    let store = IndexStore::open_in_memory().unwrap();

    let rec1 = Recommendation {
        target: p1.clone(),
        category: RecommendationCategory::GeneratedArtifact,
        reason: "b".to_string(),
        evidence: RecommendationEvidence {
            fs_object_id: 2,
            file_size: 1,
            is_hardlink: false,
            ..Default::default()
        },
        estimated_reclaimable_bytes: 1,
        confidence: RecommendationConfidence::High,
        risk: DecisionRisk::SafeCandidate,
    };
    let rec2 = Recommendation {
        target: p2.clone(),
        category: RecommendationCategory::GeneratedArtifact,
        reason: "a".to_string(),
        evidence: RecommendationEvidence {
            fs_object_id: 1,
            file_size: 1,
            is_hardlink: false,
            ..Default::default()
        },
        estimated_reclaimable_bytes: 1,
        confidence: RecommendationConfidence::High,
        risk: DecisionRisk::SafeCandidate,
    };

    let plan = store
        .create_remediation_plan(
            qdir.path(),
            &[rec1, rec2],
            RemediationActionKind::Quarantine,
        )
        .unwrap();

    // Verify ordering is sorted by target path ASC ('a.txt' before 'b.txt')
    assert_eq!(plan.proposed_actions[0].target_path, normalize_path(&p2));
    assert_eq!(plan.proposed_actions[1].target_path, normalize_path(&p1));

    let json = plan.to_json().unwrap();
    assert!(json.contains("plan_id"));
    assert!(json.contains("proposed_actions"));
}
