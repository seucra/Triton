use std::io::{self, Write};
use triton_core::{
    AiRemediationProposal, DecisionRisk, RecommendationReport, RemediationExecutionReport,
    RestoreReport, StorageSummary,
};
use triton_engine::{AiQueryResult, IndexStore, QueryEngine};

/// Formats a byte quantity into a human-readable string (B, KiB, MiB, GiB, TiB).
pub fn format_bytes(bytes: u64) -> String {
    const KIB: u64 = 1024;
    const MIB: u64 = 1024 * KIB;
    const GIB: u64 = 1024 * MIB;
    const TIB: u64 = 1024 * GIB;

    if bytes >= TIB {
        format!("{:.2} TiB", bytes as f64 / TIB as f64)
    } else if bytes >= GIB {
        format!("{:.2} GiB", bytes as f64 / GIB as f64)
    } else if bytes >= MIB {
        format!("{:.2} MiB", bytes as f64 / MIB as f64)
    } else if bytes >= KIB {
        format!("{:.2} KiB", bytes as f64 / KIB as f64)
    } else {
        format!("{} B", bytes)
    }
}

/// Prints a stylized header banner.
pub fn print_banner(title: &str) {
    println!("\x1b[1;36m┌──────────────────────────────────────────────────────────────────────────────┐\x1b[0m");
    println!(
        "\x1b[1;36m│\x1b[0m  \x1b[1;37m{:<76}\x1b[0m\x1b[1;36m│\x1b[0m",
        title
    );
    println!("\x1b[1;36m└──────────────────────────────────────────────────────────────────────────────┘\x1b[0m");
}

/// Prints a section divider.
pub fn print_section(name: &str) {
    println!("\n\x1b[1;33m▶ {}\x1b[0m", name);
    println!("\x1b[90m{}\x1b[0m", "─".repeat(78));
}

/// Renders the complete interactive terminal dashboard.
pub fn render_dashboard(store: &IndexStore) -> Result<(), Box<dyn std::error::Error>> {
    print_banner("TRITON :: Local Storage & File Intelligence Dashboard");

    // 1. Storage Summary
    print_section("Storage & Deduplication Overview");
    let summary: StorageSummary = QueryEngine::storage_summary(store.raw_connection())?;
    let dedup_ratio = if summary.total_physical_bytes > 0 {
        (summary.reclaimable_bytes as f64 / summary.total_physical_bytes as f64) * 100.0
    } else {
        0.0
    };

    println!(
        "  Total Regular Files:     \x1b[1m{}\x1b[0m",
        summary.total_files
    );
    println!(
        "  Total Directories:       \x1b[1m{}\x1b[0m",
        summary.total_directories
    );
    println!(
        "  Physical Storage:        \x1b[1m{}\x1b[0m ({} bytes)",
        format_bytes(summary.total_physical_bytes),
        summary.total_physical_bytes
    );
    println!(
        "  Logical Path Space:      \x1b[1m{}\x1b[0m ({} bytes)",
        format_bytes(summary.logical_path_bytes),
        summary.logical_path_bytes
    );
    println!(
        "  Reclaimable Duplicates:  \x1b[1;32m{}\x1b[0m ({:.1}% of physical space)",
        format_bytes(summary.reclaimable_bytes),
        dedup_ratio
    );

    // 2. Recommendations Summary
    print_section("Decision & Remediation Engine");
    let recs: RecommendationReport = store.recommendations(None)?;
    println!(
        "  Total Recommendations:   \x1b[1m{}\x1b[0m (Potential Space Savings: \x1b[1;32m{}\x1b[0m)",
        recs.total_recommendations,
        format_bytes(recs.total_reclaimable_bytes)
    );
    println!(
        "  • \x1b[1;32mSAFE_CANDIDATE\x1b[0m:        {} files (safe for automated cleanup)",
        recs.safe_candidate_count
    );
    println!(
        "  • \x1b[1;34mLIKELY_SAFE\x1b[0m:           {} files (copies, downloads, temp files)",
        recs.likely_safe_count
    );
    println!(
        "  • \x1b[1;33mREVIEW_REQUIRED\x1b[0m:       {} files (manual decision required)",
        recs.review_required_count
    );
    println!(
        "  • \x1b[1;31mDO_NOT_TOUCH\x1b[0m:          {} files (sensitive/active project files)",
        recs.do_not_touch_count
    );

    if !recs.recommendations.is_empty() {
        println!("\n  Top Action Candidates:");
        for (i, r) in recs.recommendations.iter().take(5).enumerate() {
            let color = match r.risk {
                DecisionRisk::SafeCandidate => "\x1b[1;32m",
                DecisionRisk::LikelySafe => "\x1b[1;34m",
                DecisionRisk::ReviewRequired => "\x1b[1;33m",
                DecisionRisk::DoNotTouch => "\x1b[1;31m",
            };
            println!(
                "    {}. {}[{}]\x1b[0m {} ({})",
                i + 1,
                color,
                r.risk,
                r.target.display(),
                format_bytes(r.estimated_reclaimable_bytes)
            );
            println!("       \x1b[90m↳ {}\x1b[0m", r.reason);
        }
    }

    // 3. Software Projects
    print_section("Detected Software Projects");
    let projects = store.get_projects()?;
    println!(
        "  Total Detected Projects: \x1b[1m{}\x1b[0m",
        projects.total_projects
    );
    for p in projects.projects.iter().take(5) {
        println!(
            "  • \x1b[1m{}\x1b[0m [{}] (Marker: {}, Members: {})",
            p.root_path.display(),
            p.project_type,
            p.marker_file,
            p.member_count
        );
    }

    // 4. Quick Help Footer
    println!("\n\x1b[90m{}\x1b[0m", "─".repeat(78));
    println!("\x1b[1;37mCommands:\x1b[0m");
    println!("  \x1b[36mtriton recommend --db <path>\x1b[0m       View all recommendations");
    println!("  \x1b[36mtriton clean --db <path>\x1b[0m           Interactive dry-run preview & safe cleanup");
    println!(
        "  \x1b[36mtriton restore <op-id> --db <path>\x1b[0m Reversible rollback from journal"
    );
    println!("  \x1b[36mtriton ask \"<prompt>\" --db <path>\x1b[0m  Natural language AI assistant");
    println!("  \x1b[36mtriton watch <dir> --db <path>\x1b[0m     Real-time monitoring & incremental sync");
    println!();

    Ok(())
}

/// Renders a structured recommendation report to stdout.
pub fn render_recommendations(report: &RecommendationReport) {
    print_banner("TRITON :: Cleanup & Remediation Recommendations");
    println!(
        "\nTotal Candidates: {} (Estimated Reclaimable: \x1b[1;32m{}\x1b[0m)",
        report.total_recommendations,
        format_bytes(report.total_reclaimable_bytes)
    );
    println!(
        "Risk breakdown: \x1b[1;32m{} safe\x1b[0m | \x1b[1;34m{} likely safe\x1b[0m | \x1b[1;33m{} review required\x1b[0m | \x1b[1;31m{} do not touch\x1b[0m\n",
        report.safe_candidate_count,
        report.likely_safe_count,
        report.review_required_count,
        report.do_not_touch_count
    );

    for (idx, r) in report.recommendations.iter().enumerate() {
        let risk_badge = match r.risk {
            DecisionRisk::SafeCandidate => "\x1b[1;32m[SAFE_CANDIDATE]\x1b[0m",
            DecisionRisk::LikelySafe => "\x1b[1;34m[LIKELY_SAFE]\x1b[0m   ",
            DecisionRisk::ReviewRequired => "\x1b[1;33m[REVIEW_REQUIRED]\x1b[0m",
            DecisionRisk::DoNotTouch => "\x1b[1;31m[DO_NOT_TOUCH]\x1b[0m  ",
        };

        println!(
            "{:>3}. {} {} ({})",
            idx + 1,
            risk_badge,
            r.target.display(),
            format_bytes(r.estimated_reclaimable_bytes)
        );
        println!(
            "     \x1b[90mCategory: {:?} | Confidence: {:?}\x1b[0m",
            r.category, r.confidence
        );
        println!("     \x1b[90mReason:   {}\x1b[0m", r.reason);
        for fact in &r.evidence.facts {
            println!("     \x1b[36m•\x1b[0m \x1b[90m{}\x1b[0m", fact);
        }
        println!();
    }
}

/// Renders a dry-run preview proposal before any remediation takes place.
pub fn render_proposal(proposal: &AiRemediationProposal) {
    print_banner("TRITON :: Remediation Plan Preview (Dry Run)");
    println!("\x1b[1;33m⚠ PREVIEW ONLY: No files have been modified or deleted.\x1b[0m\n");

    println!(
        "Action Kind:              \x1b[1m{:?}\x1b[0m",
        proposal.intent.action_kind
    );
    println!(
        "Estimated Space Savings:  \x1b[1;32m{}\x1b[0m ({} bytes)",
        format_bytes(proposal.total_reclaimable_bytes),
        proposal.total_reclaimable_bytes
    );
    println!(
        "Confirmation Token:       \x1b[1;36m{}\x1b[0m",
        proposal.confirmation_token
    );
    println!("Summary:                  {}", proposal.summary);

    if !proposal.planned_actions.is_empty() {
        print_section("Planned Actions (Will be executed upon confirmation)");
        for (i, action) in proposal.planned_actions.iter().enumerate() {
            println!("  {:>2}. {}", i + 1, action);
        }
    }

    if !proposal.blocked_actions.is_empty() {
        print_section("Blocked / Excluded Items (Protected by safety guardrails)");
        for (i, blocked) in proposal.blocked_actions.iter().enumerate() {
            println!("  {:>2}. \x1b[90m{}\x1b[0m", i + 1, blocked);
        }
    }

    println!("\n\x1b[90m{}\x1b[0m", "─".repeat(78));
    println!("\x1b[1;37mTo execute this remediation plan:\x1b[0m");
    println!(
        "  Run the command with \x1b[1;32m--confirm\x1b[0m and \x1b[1;36m--token {}\x1b[0m",
        proposal.confirmation_token
    );
    println!();
}

/// Renders execution report after confirmed remediation.
pub fn render_execution_report(report: &RemediationExecutionReport, instructions: Option<&str>) {
    print_banner("TRITON :: Remediation Execution Complete");
    println!(
        "\nOperation ID:         \x1b[1;36m{}\x1b[0m",
        report.operation_id
    );
    println!(
        "Successful Actions:   \x1b[1;32m{}\x1b[0m",
        report.successful_actions
    );
    println!(
        "Failed Actions:       \x1b[1;31m{}\x1b[0m",
        report.failed_actions
    );
    println!(
        "Reclaimed Space:      \x1b[1;32m{}\x1b[0m ({} bytes)",
        format_bytes(report.reclaimed_bytes),
        report.reclaimed_bytes
    );

    if let Some(instr) = instructions {
        println!("\n\x1b[1;33mRollback Guidance:\x1b[0m");
        println!("  {}", instr);
    }
    println!();
}

/// Renders restore report after rolling back changes from journal.
pub fn render_restore_report(report: &RestoreReport) {
    print_banner("TRITON :: Rollback & Restoration Report");
    println!(
        "\nOperation ID:     \x1b[1;36m{}\x1b[0m",
        report.operation_id
    );
    println!(
        "Restored Files:   \x1b[1;32m{}\x1b[0m",
        report.restored_count
    );
    println!("Failed Files:     \x1b[1;31m{}\x1b[0m", report.failed_count);

    if !report.restored_paths.is_empty() {
        println!("\nRestored Paths:");
        for p in &report.restored_paths {
            println!("  \x1b[1;32m✓\x1b[0m {}", p.display());
        }
    }

    if !report.errors.is_empty() {
        println!("\nErrors Encountered:");
        for err in &report.errors {
            println!("  \x1b[1;31m✗\x1b[0m {}", err);
        }
    }
    println!();
}

/// Renders AI query result.
pub fn render_ai_result(res: &AiQueryResult) {
    print_banner("TRITON :: Local AI Reasoning Assistant");
    println!("\n\x1b[1mUser Request:\x1b[0m {}", res.prompt);
    println!(
        "\x1b[1mInterpreted Intent:\x1b[0m {:?} (Limit: {:?})",
        res.intent.query_type, res.intent.limit
    );
    println!(
        "\n\x1b[1;36mExplanation:\x1b[0m\n{}",
        res.explanation.summary
    );

    if !res.explanation.key_facts.is_empty() {
        println!("\n\x1b[1mTraceable Facts:\x1b[0m");
        for fact in &res.explanation.key_facts {
            println!("  \x1b[36m•\x1b[0m {}", fact);
        }
    }

    if !res.explanation.traceable_metrics.is_empty() {
        println!("\n\x1b[1mMetrics Verified:\x1b[0m");
        for (k, v) in &res.explanation.traceable_metrics {
            println!("  {:.<30} {}", k, v);
        }
    }
    println!();
}

/// Prompts the user interactively in the terminal for confirmation.
pub fn prompt_confirmation(message: &str) -> bool {
    print!("\x1b[1;33m? {} [y/N]: \x1b[0m", message);
    let _ = io::stdout().flush();
    let mut input = String::new();
    if io::stdin().read_line(&mut input).is_ok() {
        let trimmed = input.trim().to_lowercase();
        trimmed == "y" || trimmed == "yes"
    } else {
        false
    }
}
