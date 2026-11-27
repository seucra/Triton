use crate::ai::AiReasoningError;
use crate::recommendation::RecommendationEngine;
use crate::remediation::RemediationEngine;
use rusqlite::Connection;
use std::path::PathBuf;
use triton_core::{
    AiRemediationIntent, AiRemediationProposal, AiRemediationReport, DecisionRisk,
    RecommendationCategory, RecommendationFilter, RemediationActionKind, RemediationPlan,
    RemediationStatus,
};

/// Result of an end-to-end AI remediation workflow.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AiRemediationWorkflowResult {
    /// Safe preview proposal requiring user confirmation.
    Proposed(AiRemediationProposal),
    /// Confirmed and executed remediation report.
    Executed(AiRemediationReport),
}

/// AI Remediation Orchestration Subsystem.
///
/// Converts natural-language cleanup requests into validated remediation intents,
/// generates safe dry-run proposals with confirmation tokens, executes confirmed
/// plans exclusively via `RemediationEngine`, and produces factual explanations.
pub struct AiRemediationEngine;

impl AiRemediationEngine {
    /// Parses natural-language cleanup instructions into a structured `AiRemediationIntent`.
    pub fn parse_intent(prompt: &str) -> Result<AiRemediationIntent, AiReasoningError> {
        let lower = prompt.to_lowercase();

        // 1. Determine action kind
        let is_restore = lower.contains("restore") || lower.contains("undo");
        let is_dedup =
            lower.contains("deduplicate") || lower.contains("hardlink") || lower.contains("dedup");
        let is_hard_delete = lower.contains("hard delete")
            || lower.contains("permanent delete")
            || lower.contains("permanently delete");
        let is_clean = lower.contains("clean")
            || lower.contains("cleanup")
            || lower.contains("quarantine")
            || lower.contains("remove")
            || lower.contains("delete");

        if !is_restore && !is_dedup && !is_hard_delete && !is_clean {
            return Err(AiReasoningError::UnsupportedRequest(format!(
                "Could not recognize cleanup or remediation request in: '{prompt}'"
            )));
        }

        let action_kind = if is_restore {
            RemediationActionKind::Restore
        } else if is_dedup {
            RemediationActionKind::DeduplicateHardlink
        } else if is_hard_delete {
            RemediationActionKind::HardDelete
        } else {
            // Default safe reversible action
            RemediationActionKind::Quarantine
        };

        // 2. Extract restore operation ID if restoring
        let mut restore_operation_id = None;
        if is_restore {
            for word in prompt.split_whitespace() {
                let trimmed = word.trim_matches(|c: char| {
                    c == '\'' || c == '"' || c == '`' || c == '.' || c == ','
                });
                if trimmed.starts_with("op-") || (trimmed.len() == 36 && trimmed.contains('-')) {
                    restore_operation_id = Some(trimmed.to_string());
                    break;
                }
            }
        }

        // 3. Extract path scope
        let scope_path = Self::extract_scope(prompt, &lower);

        // 4. Extract category
        let recommendation_category = if lower.contains("duplicate")
            || lower.contains("duplicates")
            || lower.contains("copies")
        {
            Some(RecommendationCategory::ExactDuplicate)
        } else if lower.contains("artifact")
            || lower.contains("build")
            || lower.contains("generated")
            || lower.contains("target")
            || lower.contains("node_modules")
            || lower.contains("dist")
            || lower.contains("cache")
        {
            Some(RecommendationCategory::GeneratedArtifact)
        } else {
            None
        };

        // 5. Extract project type
        let project_type = if lower.contains("rust") || lower.contains("cargo") {
            Some("Rust/Cargo".to_string())
        } else if lower.contains("node") || lower.contains("javascript") || lower.contains("npm") {
            Some("Node.js/JavaScript/TypeScript".to_string())
        } else if lower.contains("python") {
            Some("Python".to_string())
        } else {
            None
        };

        // 6. Extract risk tolerance
        let max_risk = if lower.contains("safe only") {
            DecisionRisk::SafeCandidate
        } else if lower.contains("include likely safe") || lower.contains("likely safe") {
            DecisionRisk::LikelySafe
        } else if lower.contains("review required")
            || lower.contains("all candidates")
            || lower.contains("all")
            || is_dedup
            || recommendation_category == Some(RecommendationCategory::ExactDuplicate)
        {
            DecisionRisk::ReviewRequired
        } else {
            DecisionRisk::SafeCandidate
        };

        // 7. Check confirmation flags
        let confirmed = lower.contains("--confirm")
            || lower.contains("confirm: true")
            || lower.contains("confirmed: true")
            || lower.contains("confirmed")
            || lower.contains("proceed with cleanup")
            || lower.contains("execute cleanup");

        // 8. Extract confirmation token if provided
        let confirmation_token = Self::extract_token(prompt);

        Ok(AiRemediationIntent {
            action_kind,
            max_risk,
            scope_path,
            recommendation_category,
            project_type,
            quarantine_dir: None,
            restore_operation_id,
            limit: Some(50),
            dry_run: !confirmed,
            confirmed,
            confirmation_token,
        })
    }

    /// Evaluates recommendations and generates a deterministic dry-run preview proposal.
    pub fn propose(
        conn: &Connection,
        intent: &AiRemediationIntent,
    ) -> Result<AiRemediationProposal, AiReasoningError> {
        if intent.action_kind == RemediationActionKind::Restore {
            return Self::propose_restore(conn, intent);
        }

        // 1. Fetch recommendations using intent filters
        let rec_filter = RecommendationFilter {
            scope_path: intent.scope_path.clone(),
            category: intent.recommendation_category,
            risk: None,
            min_confidence: None,
            limit: Some(intent.limit.unwrap_or(50)),
        };

        let rec_report = RecommendationEngine::generate_recommendations(conn, Some(&rec_filter))
            .map_err(AiReasoningError::QueryFailed)?;

        // 2. Separate eligible recommendations from blocked recommendations
        let mut eligible_recommendations = Vec::new();
        let mut blocked_actions = Vec::new();

        for rec in &rec_report.recommendations {
            // Absolute safety rule: DO_NOT_TOUCH is never eligible for automated cleanup
            if rec.risk == DecisionRisk::DoNotTouch {
                blocked_actions.push(format!(
                    "BLOCKED [{}] {}: {}",
                    rec.risk,
                    rec.target.display(),
                    rec.reason
                ));
                continue;
            }

            // Exceeds approved max_risk threshold
            if Self::risk_weight(rec.risk) > Self::risk_weight(intent.max_risk) {
                blocked_actions.push(format!(
                    "BLOCKED [{}] {}: Exceeds approved maximum risk threshold ({})",
                    rec.risk,
                    rec.target.display(),
                    intent.max_risk
                ));
                continue;
            }

            // Filter by project_type if requested
            if let Some(ref p_type) = intent.project_type {
                let matches_project = rec
                    .evidence
                    .project_type
                    .as_ref()
                    .map(|p| p.contains(p_type))
                    .unwrap_or(false);
                if !matches_project {
                    continue;
                }
            }

            eligible_recommendations.push(rec.clone());
        }

        // 3. Construct deterministic RemediationPlan
        let quarantine_dir = intent
            .quarantine_dir
            .clone()
            .unwrap_or_else(|| std::env::temp_dir().join("triton_quarantine"));

        let plan = RemediationEngine::create_plan(
            conn,
            &quarantine_dir,
            &eligible_recommendations,
            intent.action_kind,
        )
        .map_err(AiReasoningError::from)?;

        // 4. Generate deterministic confirmation token
        let confirmation_token = Self::compute_plan_token(&plan);

        // 5. Compile human-readable planned actions and summary
        let mut planned_actions = Vec::new();
        for item in &plan.proposed_actions {
            let dest_str = item
                .target_preserved_path
                .as_ref()
                .map(|p| format!(" (preserved copy: {})", p.display()))
                .unwrap_or_default();
            planned_actions.push(format!(
                "[{:?}] {}{} ({} bytes)",
                item.action_kind,
                item.target_path.display(),
                dest_str,
                item.estimated_reclaimable_bytes
            ));
        }

        for blocked in &plan.blocked_actions {
            blocked_actions.push(format!(
                "BLOCKED [{:?}] {}: {}",
                blocked.risk,
                blocked.target_path.display(),
                blocked.reason
            ));
        }

        let summary = format!(
            "Remediation Proposal: {} actions planned (estimated reclaimable space: {} bytes), {} items blocked.",
            plan.proposed_actions.len(),
            plan.total_reclaimable_bytes,
            blocked_actions.len()
        );

        Ok(AiRemediationProposal {
            intent: intent.clone(),
            plan,
            confirmation_token,
            summary,
            planned_actions,
            blocked_actions,
            total_reclaimable_bytes: rec_report.total_reclaimable_bytes,
            requires_confirmation: true,
        })
    }

    /// Proposes a restore preview for a journaled operation.
    fn propose_restore(
        conn: &Connection,
        intent: &AiRemediationIntent,
    ) -> Result<AiRemediationProposal, AiReasoningError> {
        let op_id = intent.restore_operation_id.as_deref().ok_or_else(|| {
            AiReasoningError::AmbiguousRequest(
                "Restore operation requires an operation_id (e.g. 'restore op-1234')".to_string(),
            )
        })?;

        let mut stmt = conn.prepare(
            "SELECT original_path, quarantine_path, file_size, status
             FROM remediation_journal
             WHERE operation_id = ?1
             ORDER BY id ASC",
        )?;

        let mut planned_actions = Vec::new();
        let mut total_bytes = 0u64;

        let rows = stmt.query_map([op_id], |row| {
            let orig: String = row.get(0)?;
            let quar: Option<String> = row.get(1)?;
            let size: i64 = row.get(2)?;
            let status: String = row.get(3)?;
            Ok((orig, quar, size, status))
        })?;

        for r in rows {
            let (orig, quar, size, status) = r?;
            if status == RemediationStatus::Quarantined.to_string()
                || status == RemediationStatus::Deduplicated.to_string()
            {
                let quar_str = quar.map(|q| format!("from {q} -> ")).unwrap_or_default();
                planned_actions.push(format!("Restore {quar_str}{orig} ({size} bytes)"));
                if size > 0 {
                    total_bytes += size as u64;
                }
            }
        }

        if planned_actions.is_empty() {
            return Err(AiReasoningError::UnsupportedRequest(format!(
                "No active restorable records found for operation ID '{op_id}'."
            )));
        }

        let empty_plan = RemediationPlan {
            plan_id: format!("restore-{op_id}"),
            created_at: 0,
            quarantine_directory: PathBuf::from("/"),
            proposed_actions: Vec::new(),
            blocked_actions: Vec::new(),
            total_proposed_files: 0,
            total_blocked_files: 0,
            total_reclaimable_bytes: 0,
            is_dry_run: true,
        };

        let mut hasher = blake3::Hasher::new();
        hasher.update(b"restore:");
        hasher.update(op_id.as_bytes());
        let confirmation_token = hasher.finalize().to_hex()[..16].to_string();

        let summary = format!(
            "Restore Proposal: {} files to restore for operation '{op_id}' ({} total bytes).",
            planned_actions.len(),
            total_bytes
        );

        Ok(AiRemediationProposal {
            intent: intent.clone(),
            plan: empty_plan,
            confirmation_token,
            summary,
            planned_actions,
            blocked_actions: Vec::new(),
            total_reclaimable_bytes: total_bytes,
            requires_confirmation: true,
        })
    }

    /// Executes a previously proposed remediation plan after validating the confirmation token.
    pub fn execute(
        conn: &mut Connection,
        proposal: &AiRemediationProposal,
        confirmation_token: &str,
    ) -> Result<AiRemediationReport, AiReasoningError> {
        if proposal.confirmation_token != confirmation_token {
            return Err(AiReasoningError::ConfirmationTokenMismatch {
                expected: proposal.confirmation_token.clone(),
                actual: confirmation_token.to_string(),
            });
        }

        if proposal.intent.action_kind == RemediationActionKind::Restore {
            let op_id = proposal
                .intent
                .restore_operation_id
                .as_deref()
                .ok_or_else(|| {
                    AiReasoningError::AmbiguousRequest(
                        "Missing operation ID for restore".to_string(),
                    )
                })?;

            let restore_report = RemediationEngine::restore_operation(conn, op_id)
                .map_err(AiReasoningError::from)?;

            let mut key_facts = Vec::new();
            key_facts.push(format!(
                "Restored {} files successfully",
                restore_report.restored_count
            ));
            if restore_report.failed_count > 0 {
                key_facts.push(format!(
                    "Failed to restore {} files",
                    restore_report.failed_count
                ));
            }

            let summary = format!(
                "Restoration complete: {} files restored from operation '{}'.",
                restore_report.restored_count, op_id
            );

            return Ok(AiRemediationReport {
                intent: proposal.intent.clone(),
                executed: true,
                summary,
                execution_report: None,
                restore_report: Some(restore_report),
                journal_operation_id: Some(op_id.to_string()),
                restore_instructions: None,
                key_facts,
            });
        }

        // Execute remediation plan
        let execution_report = RemediationEngine::execute_plan(conn, &proposal.plan, true)
            .map_err(AiReasoningError::from)?;

        let mut key_facts = Vec::new();
        key_facts.push(format!(
            "Executed {} actions (reclaimed {} bytes)",
            execution_report.successful_actions, execution_report.reclaimed_bytes
        ));
        if execution_report.failed_actions > 0 {
            key_facts.push(format!(
                "Encountered {} errors during execution",
                execution_report.failed_actions
            ));
        }

        let restore_instructions = if proposal.plan.proposed_actions.iter().any(|a| {
            a.action_kind == RemediationActionKind::Quarantine
                || a.action_kind == RemediationActionKind::DeduplicateHardlink
        }) {
            Some(format!(
                "To undo or restore these changes, run: triton restore {}",
                execution_report.operation_id
            ))
        } else {
            None
        };

        let summary = format!(
            "Remediation executed successfully: {} actions completed, {} bytes reclaimed. Journal Operation ID: {}",
            execution_report.successful_actions,
            execution_report.reclaimed_bytes,
            execution_report.operation_id
        );

        Ok(AiRemediationReport {
            intent: proposal.intent.clone(),
            executed: true,
            summary,
            execution_report: Some(execution_report.clone()),
            restore_report: None,
            journal_operation_id: Some(execution_report.operation_id),
            restore_instructions,
            key_facts,
        })
    }

    /// End-to-end workflow: takes a user prompt, determines intent, and either returns
    /// a dry-run proposal (if unconfirmed) or executes the remediation (if confirmed).
    pub fn workflow(
        conn: &mut Connection,
        prompt: &str,
        confirmed: bool,
        confirmation_token: Option<&str>,
        quarantine_dir: Option<PathBuf>,
    ) -> Result<AiRemediationWorkflowResult, AiReasoningError> {
        let mut intent = Self::parse_intent(prompt)?;
        if let Some(q) = quarantine_dir {
            intent.quarantine_dir = Some(q);
        }

        let proposal = Self::propose(conn, &intent)?;

        if !confirmed && !intent.confirmed {
            return Ok(AiRemediationWorkflowResult::Proposed(proposal));
        }

        // Caller requested execution
        let token = confirmation_token
            .or(intent.confirmation_token.as_deref())
            .unwrap_or(&proposal.confirmation_token);

        let report = Self::execute(conn, &proposal, token)?;
        Ok(AiRemediationWorkflowResult::Executed(report))
    }

    /// Computes a deterministic short Blake3 confirmation token for a plan.
    fn compute_plan_token(plan: &RemediationPlan) -> String {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"plan_content:");
        hasher.update(plan.quarantine_directory.to_string_lossy().as_bytes());
        hasher.update(&plan.total_reclaimable_bytes.to_be_bytes());
        for item in &plan.proposed_actions {
            hasher.update(item.target_path.to_string_lossy().as_bytes());
            hasher.update(item.action_kind.to_string().as_bytes());
            hasher.update(&item.estimated_reclaimable_bytes.to_be_bytes());
        }
        hasher.finalize().to_hex()[..16].to_string()
    }

    fn risk_weight(risk: DecisionRisk) -> u8 {
        match risk {
            DecisionRisk::SafeCandidate => 1,
            DecisionRisk::LikelySafe => 2,
            DecisionRisk::ReviewRequired => 3,
            DecisionRisk::DoNotTouch => 4,
        }
    }

    fn extract_scope(orig: &str, lower: &str) -> Option<PathBuf> {
        let orig_words: Vec<&str> = orig.split_whitespace().collect();
        let lower_words: Vec<&str> = lower.split_whitespace().collect();
        for i in 0..lower_words.len() {
            if (lower_words[i] == "in" || lower_words[i] == "under" || lower_words[i] == "for")
                && i + 1 < lower_words.len()
            {
                let candidate = orig_words[i + 1]
                    .trim_matches(|c| c == '"' || c == '\'' || c == '`' || c == '?' || c == '.');
                let cand_lower = candidate.to_lowercase();
                if cand_lower != "my"
                    && cand_lower != "the"
                    && cand_lower != "this"
                    && cand_lower != "a"
                    && cand_lower != "disk"
                    && cand_lower != "space"
                    && cand_lower != "all"
                    && cand_lower != "project"
                    && cand_lower != "rust"
                {
                    return Some(PathBuf::from(candidate));
                }
            }
        }
        None
    }

    fn extract_token(prompt: &str) -> Option<String> {
        let words: Vec<&str> = prompt.split_whitespace().collect();
        for i in 0..words.len() {
            if (words[i] == "token" || words[i] == "token:" || words[i] == "--token")
                && i + 1 < words.len()
            {
                let tok = words[i + 1]
                    .trim_matches(|c| c == '"' || c == '\'' || c == '`' || c == '.' || c == ',');
                return Some(tok.to_string());
            }
        }
        None
    }
}
