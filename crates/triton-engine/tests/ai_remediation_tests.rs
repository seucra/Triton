use std::fs::{self, File};
use std::io::Write;
use std::path::PathBuf;
use tempfile::tempdir;
use triton_core::{DecisionRisk, RecommendationCategory, RemediationActionKind};
use triton_engine::{
    AiReasoningError, AiRemediationEngine, AiRemediationWorkflowResult, IndexStore,
    SingleThreadedScanner,
};

#[test]
fn test_01_parse_cleanup_intent_safe_defaults() {
    let intent = AiRemediationEngine::parse_intent("Clean up build artifacts").unwrap();

    assert_eq!(
        intent.action_kind,
        RemediationActionKind::Quarantine,
        "Must default to reversible QUARANTINE"
    );
    assert_eq!(
        intent.max_risk,
        DecisionRisk::SafeCandidate,
        "Must default to SAFE_CANDIDATE"
    );
    assert_eq!(
        intent.recommendation_category,
        Some(RecommendationCategory::GeneratedArtifact)
    );
    assert!(intent.dry_run, "Must default to dry_run: true");
    assert!(!intent.confirmed, "Must default to confirmed: false");
    assert!(intent.confirmation_token.is_none());
}

#[test]
fn test_02_parse_cleanup_intent_explicit_parameters() {
    let intent = AiRemediationEngine::parse_intent(
        "clean up build artifacts in /home/user/project including likely safe --confirm",
    )
    .unwrap();

    assert_eq!(intent.action_kind, RemediationActionKind::Quarantine);
    assert_eq!(intent.max_risk, DecisionRisk::LikelySafe);
    assert_eq!(
        intent.recommendation_category,
        Some(RecommendationCategory::GeneratedArtifact)
    );
    assert_eq!(intent.scope_path, Some(PathBuf::from("/home/user/project")));
    assert!(intent.confirmed);
    assert!(!intent.dry_run);
}

#[test]
fn test_03_parse_restore_intent_with_operation_id() {
    let intent = AiRemediationEngine::parse_intent(
        "restore operation op-a1b2c3d4-e5f6-7890-abcd-ef1234567890",
    )
    .unwrap();

    assert_eq!(intent.action_kind, RemediationActionKind::Restore);
    assert_eq!(
        intent.restore_operation_id,
        Some("op-a1b2c3d4-e5f6-7890-abcd-ef1234567890".to_string())
    );
}

#[test]
fn test_04_propose_dry_run_generates_token_and_preview() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    // Create 2 identical files
    let f1 = root.join("file1.txt");
    let f2 = root.join("file2.txt");
    let content = b"Identical file content for testing AI remediation";
    File::create(&f1).unwrap().write_all(content).unwrap();
    File::create(&f2).unwrap().write_all(content).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();
    store
        .compute_and_persist_content_identities("scan-1")
        .unwrap();

    let intent = AiRemediationEngine::parse_intent(&format!(
        "quarantine duplicate files in {}",
        root.display()
    ))
    .unwrap();

    let proposal = store.ai_propose_remediation(&intent).unwrap();

    assert!(
        !proposal.confirmation_token.is_empty(),
        "Token must be generated"
    );
    assert!(proposal.requires_confirmation, "Must require confirmation");
    assert_eq!(
        proposal.plan.proposed_actions.len(),
        1,
        "Exactly one duplicate copy proposed"
    );
    assert_eq!(proposal.total_reclaimable_bytes, content.len() as u64);

    // Verify disk has NOT been mutated
    assert!(
        f1.exists(),
        "Original files must not be touched during dry run preview"
    );
    assert!(
        f2.exists(),
        "Original files must not be touched during dry run preview"
    );
}

#[test]
fn test_05_propose_dry_run_blocks_do_not_touch_items() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    // Sensitive files like .git or Cargo.toml
    let git_config = root.join(".git").join("config");
    fs::create_dir_all(root.join(".git")).unwrap();
    File::create(&git_config)
        .unwrap()
        .write_all(b"[core]\nrepositoryformatversion = 0\n")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();

    let intent =
        AiRemediationEngine::parse_intent(&format!("clean up files in {}", root.display()))
            .unwrap();
    let proposal = store.ai_propose_remediation(&intent).unwrap();

    // Verify git config is NOT proposed and instead blocked
    assert!(
        proposal
            .plan
            .proposed_actions
            .iter()
            .all(|a| !a.target_path.ends_with(".git/config")),
        "Sensitive files must never be proposed for remediation"
    );
}

#[test]
fn test_06_unconfirmed_request_returns_proposal_not_execution() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let f1 = root.join("dup1.bin");
    let f2 = root.join("dup2.bin");
    let content = vec![0x42u8; 1024];
    File::create(&f1).unwrap().write_all(&content).unwrap();
    File::create(&f2).unwrap().write_all(&content).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();
    store
        .compute_and_persist_content_identities("scan-1")
        .unwrap();

    let result = store
        .ai_remediation_workflow(
            &format!("quarantine duplicates in {}", root.display()),
            false, // unconfirmed
            None,
            None,
        )
        .unwrap();

    match result {
        AiRemediationWorkflowResult::Proposed(proposal) => {
            assert!(proposal.requires_confirmation);
            assert_eq!(proposal.plan.proposed_actions.len(), 1);
        }
        AiRemediationWorkflowResult::Executed(_) => {
            panic!("Unconfirmed request must never execute!");
        }
    }
}

#[test]
fn test_07_invalid_token_rejects_execution() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let f1 = root.join("a.txt");
    let f2 = root.join("b.txt");
    File::create(&f1).unwrap().write_all(b"same").unwrap();
    File::create(&f2).unwrap().write_all(b"same").unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();
    store
        .compute_and_persist_content_identities("scan-1")
        .unwrap();

    let intent =
        AiRemediationEngine::parse_intent(&format!("clean duplicates in {}", root.display()))
            .unwrap();
    let proposal = store.ai_propose_remediation(&intent).unwrap();

    let exec_err = store
        .ai_execute_remediation(&proposal, "invalid-token-12345")
        .unwrap_err();

    match exec_err {
        AiReasoningError::ConfirmationTokenMismatch { expected, actual } => {
            assert_eq!(expected, proposal.confirmation_token);
            assert_eq!(actual, "invalid-token-12345");
        }
        other => panic!("Expected ConfirmationTokenMismatch, got: {:?}", other),
    }
}

#[test]
fn test_08_confirmed_execution_quarantines_files_and_journals() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let quarantine_dir = dir.path().join("quarantine_bucket");

    let f1 = root.join("original.txt");
    let f2 = root.join("redundant_copy.txt");
    let data = b"payload to be quarantined";
    File::create(&f1).unwrap().write_all(data).unwrap();
    File::create(&f2).unwrap().write_all(data).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();
    store
        .compute_and_persist_content_identities("scan-1")
        .unwrap();

    let mut intent =
        AiRemediationEngine::parse_intent(&format!("clean duplicates in {}", root.display()))
            .unwrap();
    intent.quarantine_dir = Some(quarantine_dir.clone());

    let proposal = store.ai_propose_remediation(&intent).unwrap();
    let token = proposal.confirmation_token.clone();

    let report = store.ai_execute_remediation(&proposal, &token).unwrap();

    assert!(report.executed);
    let exec = report.execution_report.unwrap();
    assert_eq!(exec.successful_actions, 1);
    assert_eq!(exec.failed_actions, 0);
    assert_eq!(exec.reclaimed_bytes, data.len() as u64);

    // Verify exactly one file remained in original location and one was moved to quarantine
    let f1_exists = f1.exists();
    let f2_exists = f2.exists();
    assert_ne!(
        f1_exists, f2_exists,
        "One file must remain and one must be quarantined"
    );
    assert!(
        quarantine_dir.exists(),
        "Quarantine directory must be created"
    );
}

#[test]
fn test_09_confirmed_execution_provides_restore_instructions() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let f1 = root.join("keep.txt");
    let f2 = root.join("dup.txt");
    File::create(&f1).unwrap().write_all(b"content").unwrap();
    File::create(&f2).unwrap().write_all(b"content").unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();
    store
        .compute_and_persist_content_identities("scan-1")
        .unwrap();

    let proposal = store
        .ai_propose_remediation(
            &AiRemediationEngine::parse_intent(&format!("clean duplicates in {}", root.display()))
                .unwrap(),
        )
        .unwrap();

    let token = proposal.confirmation_token.clone();
    let report = store.ai_execute_remediation(&proposal, &token).unwrap();

    assert!(report.journal_operation_id.is_some());
    let op_id = report.journal_operation_id.unwrap();
    assert!(report.restore_instructions.is_some());
    assert!(report.restore_instructions.unwrap().contains(&op_id));
}

#[test]
fn test_10_restore_preview_and_execution() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let quarantine_dir = dir.path().join("q_dir");

    let f1 = root.join("base.txt");
    let f2 = root.join("extra.txt");
    let payload = b"restore payload test data";
    File::create(&f1).unwrap().write_all(payload).unwrap();
    File::create(&f2).unwrap().write_all(payload).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();
    store
        .compute_and_persist_content_identities("scan-1")
        .unwrap();

    let mut intent =
        AiRemediationEngine::parse_intent(&format!("clean duplicates in {}", root.display()))
            .unwrap();
    intent.quarantine_dir = Some(quarantine_dir);
    let proposal = store.ai_propose_remediation(&intent).unwrap();
    let report = store
        .ai_execute_remediation(&proposal, &proposal.confirmation_token)
        .unwrap();

    let op_id = report.journal_operation_id.unwrap();

    // Now request restoration
    let restore_intent =
        AiRemediationEngine::parse_intent(&format!("restore operation {}", op_id)).unwrap();
    let restore_proposal = store.ai_propose_remediation(&restore_intent).unwrap();

    assert!(restore_proposal.requires_confirmation);
    assert_eq!(restore_proposal.planned_actions.len(), 1);

    // Confirm restoration
    let restore_report = store
        .ai_execute_remediation(&restore_proposal, &restore_proposal.confirmation_token)
        .unwrap();

    assert!(restore_report.executed);
    let rest_rep = restore_report.restore_report.unwrap();
    assert_eq!(rest_rep.restored_count, 1);
    assert_eq!(rest_rep.failed_count, 0);

    // Both files must exist again on disk with identical content
    assert!(f1.exists());
    assert!(f2.exists());
    assert_eq!(fs::read(&f1).unwrap(), payload);
    assert_eq!(fs::read(&f2).unwrap(), payload);
}

#[test]
fn test_11_deduplicate_hardlink_flow() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let f1 = root.join("source.txt");
    let f2 = root.join("duplicate.txt");
    let bytes = b"hardlink deduplication test";
    File::create(&f1).unwrap().write_all(bytes).unwrap();
    File::create(&f2).unwrap().write_all(bytes).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();
    store
        .compute_and_persist_content_identities("scan-1")
        .unwrap();

    let intent = AiRemediationEngine::parse_intent(&format!(
        "deduplicate exact files using hardlinks in {}",
        root.display()
    ))
    .unwrap();

    assert_eq!(
        intent.action_kind,
        RemediationActionKind::DeduplicateHardlink
    );

    let proposal = store.ai_propose_remediation(&intent).unwrap();
    assert_eq!(proposal.plan.proposed_actions.len(), 1);
    assert_eq!(
        proposal.plan.proposed_actions[0].action_kind,
        RemediationActionKind::DeduplicateHardlink
    );

    let report = store
        .ai_execute_remediation(&proposal, &proposal.confirmation_token)
        .unwrap();
    assert!(report.executed);

    // Both files must exist on disk and share the same inode
    assert!(f1.exists());
    assert!(f2.exists());
    let meta1 = fs::metadata(&f1).unwrap();
    let meta2 = fs::metadata(&f2).unwrap();

    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        assert_eq!(
            meta1.ino(),
            meta2.ino(),
            "Inodes must match after hardlink deduplication"
        );
    }
}

#[test]
fn test_12_no_files_modified_without_confirmation() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let file_path = root.join("protected.txt");
    File::create(&file_path)
        .unwrap()
        .write_all(b"sample data")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();

    // Run preview
    let intent =
        AiRemediationEngine::parse_intent(&format!("clean up files in {}", root.display()))
            .unwrap();
    let _ = store.ai_propose_remediation(&intent).unwrap();

    // File must be untouched
    assert!(file_path.exists());
    assert_eq!(fs::read(&file_path).unwrap(), b"sample data");
}

#[test]
fn test_13_remediation_proposal_and_report_serialization() {
    let intent = AiRemediationEngine::parse_intent("clean up duplicate files").unwrap();
    let proposal = triton_core::AiRemediationProposal {
        intent: intent.clone(),
        plan: triton_core::RemediationPlan {
            plan_id: "plan-123".to_string(),
            created_at: 1000,
            quarantine_directory: PathBuf::from("/tmp/q"),
            proposed_actions: Vec::new(),
            blocked_actions: Vec::new(),
            total_proposed_files: 0,
            total_blocked_files: 0,
            total_reclaimable_bytes: 0,
            is_dry_run: true,
        },
        confirmation_token: "tok-abc".to_string(),
        summary: "test summary".to_string(),
        planned_actions: vec!["action 1".to_string()],
        blocked_actions: Vec::new(),
        total_reclaimable_bytes: 0,
        requires_confirmation: true,
    };

    let json = proposal.to_json().unwrap();
    assert!(json.contains("plan-123"));
    assert!(json.contains("tok-abc"));

    let report = triton_core::AiRemediationReport {
        intent,
        executed: true,
        summary: "execution done".to_string(),
        execution_report: None,
        restore_report: None,
        journal_operation_id: Some("op-999".to_string()),
        restore_instructions: Some("run triton restore op-999".to_string()),
        key_facts: vec!["fact 1".to_string()],
    };

    let rep_json = report.to_json().unwrap();
    assert!(rep_json.contains("op-999"));
}

#[test]
fn test_14_end_to_end_ai_workflow_prompt_to_quarantine_to_restore() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let f1 = root.join("workflow_1.txt");
    let f2 = root.join("workflow_2.txt");
    File::create(&f1)
        .unwrap()
        .write_all(b"workflow identical bytes")
        .unwrap();
    File::create(&f2)
        .unwrap()
        .write_all(b"workflow identical bytes")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();
    store
        .compute_and_persist_content_identities("scan-1")
        .unwrap();

    // Step 1: User says "clean duplicate files in <root>" without confirmation
    let prompt = format!("clean duplicate files in {}", root.display());
    let step1 = store
        .ai_remediation_workflow(&prompt, false, None, None)
        .unwrap();

    let token = match step1 {
        AiRemediationWorkflowResult::Proposed(p) => {
            assert!(p.requires_confirmation);
            assert_eq!(p.plan.proposed_actions.len(), 1);
            p.confirmation_token
        }
        _ => panic!("Step 1 must be Proposed"),
    };

    // Step 2: User confirms with the token
    let step2 = store
        .ai_remediation_workflow(&prompt, true, Some(&token), None)
        .unwrap();

    let op_id = match step2 {
        AiRemediationWorkflowResult::Executed(rep) => {
            assert!(rep.executed);
            rep.journal_operation_id.unwrap()
        }
        _ => panic!("Step 2 must be Executed"),
    };

    // Exactly one file quarantined
    assert_ne!(f1.exists(), f2.exists());

    // Step 3: User says "restore operation <op_id>"
    let restore_prompt = format!("restore operation {}", op_id);
    let step3 = store
        .ai_remediation_workflow(&restore_prompt, true, None, None)
        .unwrap();

    match step3 {
        AiRemediationWorkflowResult::Executed(rep) => {
            assert!(rep.executed);
            assert_eq!(rep.restore_report.unwrap().restored_count, 1);
        }
        _ => panic!("Step 3 must execute restoration"),
    }

    // Both files restored
    assert!(f1.exists());
    assert!(f2.exists());
}

#[test]
fn test_15_ai_remediation_scope_isolation() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let scope_a = root.join("scope_a");
    let scope_b = root.join("scope_b");
    fs::create_dir_all(&scope_a).unwrap();
    fs::create_dir_all(&scope_b).unwrap();

    let a1 = scope_a.join("data.txt");
    let a2 = scope_a.join("data_copy.txt");
    File::create(&a1)
        .unwrap()
        .write_all(b"scope a duplicates")
        .unwrap();
    File::create(&a2)
        .unwrap()
        .write_all(b"scope a duplicates")
        .unwrap();

    let b1 = scope_b.join("other.txt");
    let b2 = scope_b.join("other_copy.txt");
    File::create(&b1)
        .unwrap()
        .write_all(b"scope b duplicates")
        .unwrap();
    File::create(&b2)
        .unwrap()
        .write_all(b"scope b duplicates")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();
    store
        .compute_and_persist_content_identities("scan-1")
        .unwrap();

    // Clean only in scope_a
    let prompt = format!("clean duplicate files in {}", scope_a.display());
    let proposal = store
        .ai_remediation_workflow(&prompt, false, None, None)
        .unwrap();

    let token = match proposal {
        AiRemediationWorkflowResult::Proposed(p) => {
            // Only items in scope_a should be proposed
            assert!(p
                .plan
                .proposed_actions
                .iter()
                .all(|a| a.target_path.starts_with(&scope_a)));
            assert!(p
                .plan
                .proposed_actions
                .iter()
                .all(|a| !a.target_path.starts_with(&scope_b)));
            p.confirmation_token
        }
        _ => panic!("Expected proposal"),
    };

    // Execute with confirmation
    let _ = store
        .ai_remediation_workflow(&prompt, true, Some(&token), None)
        .unwrap();

    // Scope A should be cleaned (one removed), but Scope B must be 100% untouched
    assert_ne!(a1.exists(), a2.exists());
    assert!(b1.exists());
    assert!(b2.exists());
}

#[test]
fn test_16_ai_remediation_generated_artifacts_vs_source() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    // Setup a simulated Rust project
    let proj = root.join("my_rust_app");
    let target = proj.join("target").join("debug");
    let src = proj.join("src");
    fs::create_dir_all(&target).unwrap();
    fs::create_dir_all(&src).unwrap();

    File::create(proj.join("Cargo.toml"))
        .unwrap()
        .write_all(b"[package]\nname = \"app\"\nversion = \"0.1.0\"\n")
        .unwrap();
    let source_file = src.join("main.rs");
    File::create(&source_file)
        .unwrap()
        .write_all(b"fn main() { println!(\"hello\"); }")
        .unwrap();

    let artifact_file = target.join("app.o");
    File::create(&artifact_file)
        .unwrap()
        .write_all(b"compiled object bytes")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();
    store.analyze_projects("scan-1").unwrap();

    // Ask to clean up build artifacts in the project including likely safe
    let prompt = format!(
        "clean up build artifacts in {} including likely safe",
        proj.display()
    );
    let result = store
        .ai_remediation_workflow(&prompt, false, None, None)
        .unwrap();

    match result {
        AiRemediationWorkflowResult::Proposed(p) => {
            // The artifact file should be targeted
            assert!(p
                .plan
                .proposed_actions
                .iter()
                .any(|a| a.target_path.ends_with("app.o")));
            // Source code and Cargo.toml must NEVER be targeted
            assert!(p
                .plan
                .proposed_actions
                .iter()
                .all(|a| !a.target_path.ends_with("main.rs")));
            assert!(p
                .plan
                .proposed_actions
                .iter()
                .all(|a| !a.target_path.ends_with("Cargo.toml")));
        }
        _ => panic!("Expected proposal"),
    }
}

#[test]
fn test_17_ai_remediation_unsupported_prompts_error() {
    let err = AiRemediationEngine::parse_intent("play a song on spotify").unwrap_err();
    match err {
        AiReasoningError::UnsupportedRequest(msg) => {
            assert!(msg.contains("spotify"));
        }
        other => panic!("Expected UnsupportedRequest, got: {:?}", other),
    }
}
