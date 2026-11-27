use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::process;
use std::str::FromStr;
use std::time::{SystemTime, UNIX_EPOCH};
use triton_core::{
    AiRemediationIntent, RecommendationCategory, RecommendationFilter, RemediationActionKind,
    ScanPolicy, SimilarityDomain, WatchConfig,
};
use triton_engine::{
    AiReasoningEngine, AiRemediationEngine, AiRemediationWorkflowResult, IndexStore, QueryEngine,
    SemanticAnalyzer, SingleThreadedScanner,
};
use uuid::Uuid;

mod ui;

#[derive(Parser)]
#[command(name = "triton")]
#[command(about = "Triton: Local File Intelligence & Deduplication Engine", long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Scan a target filesystem directory path
    Scan {
        /// Path to directory to scan
        path: PathBuf,

        /// Path to SQLite database index file to persist scan observations
        #[arg(long)]
        db: Option<PathBuf>,

        /// Respect .gitignore and .ignore rules during traversal
        #[arg(long)]
        respect_ignore: bool,

        /// Display detailed incremental delta classification breakdown
        #[arg(long)]
        delta: bool,

        /// Output results in machine-readable JSON format
        #[arg(long)]
        json: bool,

        /// Verbose output showing file metadata
        #[arg(short, long)]
        verbose: bool,
    },

    /// Analyze duplicate content groups across an indexed SQLite database
    Duplicates {
        /// Path to SQLite database index file
        #[arg(long)]
        db: PathBuf,

        /// Output results in machine-readable JSON format
        #[arg(long)]
        json: bool,
    },

    /// Execute read-only analytical query against an indexed SQLite database
    Query {
        /// Path to SQLite database index file
        #[arg(long)]
        db: PathBuf,

        #[command(subcommand)]
        query_type: QueryCommands,
    },

    /// Display cleanup and deduplication recommendations (Phase 2J)
    Recommend {
        /// Path to SQLite database index file
        #[arg(long)]
        db: PathBuf,

        /// Filter recommendations to a specific path scope
        #[arg(long)]
        scope: Option<PathBuf>,

        /// Filter recommendations to a category (e.g. duplicate, artifact)
        #[arg(long)]
        category: Option<String>,

        /// Maximum number of recommendations to return
        #[arg(long, default_value_t = 20)]
        limit: usize,

        /// Output results in machine-readable JSON format
        #[arg(long)]
        json: bool,
    },

    /// Safe remediation: preview (dry run) or execute confirmed cleanup (Phase 2K/2M)
    Clean {
        /// Path to SQLite database index file
        #[arg(long)]
        db: PathBuf,

        /// Path scope to clean
        #[arg(long)]
        scope: Option<PathBuf>,

        /// Recommendation category filter (e.g. duplicate, artifact)
        #[arg(long)]
        category: Option<String>,

        /// Remediation action (quarantine, deduplicate, hard-delete)
        #[arg(long, default_value = "quarantine")]
        action: String,

        /// Quarantine destination directory
        #[arg(long)]
        quarantine_dir: Option<PathBuf>,

        /// Explicitly confirm execution (otherwise previews only)
        #[arg(long)]
        confirm: bool,

        /// Maximum allowed risk level (safe, likely-safe, review-required)
        #[arg(long, default_value = "likely-safe")]
        risk: String,

        /// Confirmation token for execution
        #[arg(long)]
        token: Option<String>,

        /// Output results in machine-readable JSON format
        #[arg(long)]
        json: bool,
    },

    /// Roll back quarantined files from a previous remediation operation (Phase 2K)
    Restore {
        /// Operation ID to restore
        operation_id: String,

        /// Path to SQLite database index file
        #[arg(long)]
        db: PathBuf,

        /// Explicitly confirm restoration
        #[arg(long)]
        confirm: bool,

        /// Output results in machine-readable JSON format
        #[arg(long)]
        json: bool,
    },

    /// Real-time monitoring and incremental synchronization (Phase 2L)
    Watch {
        /// Target directory path to watch
        path: PathBuf,

        /// Path to SQLite database index file
        #[arg(long)]
        db: PathBuf,

        /// Run a single sync step then exit
        #[arg(long)]
        once: bool,

        /// Compute and update content fingerprints during sync
        #[arg(long)]
        recompute_fingerprints: bool,
    },

    /// Natural language AI assistant for queries and safe cleanup (Phase 2I/2M)
    Ask {
        /// Natural-language prompt (e.g. "quarantine duplicates in ~/Downloads")
        prompt: String,

        /// Path to SQLite database index file
        #[arg(long)]
        db: PathBuf,

        /// Explicit confirmation for remediation actions
        #[arg(long)]
        confirm: bool,

        /// Confirmation token
        #[arg(long)]
        token: Option<String>,

        /// Output results in machine-readable JSON format
        #[arg(long)]
        json: bool,
    },

    /// Interactive terminal interface / dashboard (Phase 2N)
    Tui {
        /// Path to SQLite database index file
        #[arg(long)]
        db: PathBuf,
    },
}

#[derive(Subcommand)]
enum QueryCommands {
    /// Show high-level quantitative storage summary
    Summary {
        #[arg(long)]
        json: bool,
    },
    /// List largest regular files
    Largest {
        #[arg(long, default_value_t = 10)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// List largest duplicate content groups
    Duplicates {
        #[arg(long, default_value_t = 10)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// Aggregate recursive directory subtree storage
    Directories {
        #[arg(long, default_value_t = 10)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// Aggregate file storage by extension
    Extensions {
        #[arg(long, default_value_t = 10)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// List physical objects with multiple path references (hardlinks)
    Hardlinks {
        #[arg(long, default_value_t = 10)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// Show change summary of recent scan
    Changes {
        #[arg(long)]
        scan_id: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Show file category distribution analysis
    Categories {
        #[arg(long)]
        json: bool,
    },
    /// Detect generated or build output artifacts
    Generated {
        #[arg(long, default_value_t = 10)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// Detect temporary, swap, or lock files
    Temporary {
        #[arg(long, default_value_t = 10)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// Detect software project/workspace roots
    Projects {
        #[arg(long, default_value_t = 10)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// Show comprehensive semantic analysis summary
    Semantic {
        #[arg(long)]
        json: bool,
    },
    /// Analyze near-duplicate similarity groups (image dHash64 / text SimHash64)
    Similarity {
        #[arg(long, default_value = "image")]
        domain: String,

        #[arg(long)]
        threshold: Option<u32>,

        #[arg(long, default_value_t = 10)]
        limit: usize,

        #[arg(long)]
        json: bool,
    },
}

fn main() {
    let cli = Cli::parse();

    match cli.command {
        Commands::Scan {
            path,
            db,
            respect_ignore,
            delta,
            json,
            verbose,
        } => {
            let started_at = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0);

            let policy = ScanPolicy { respect_ignore };
            match SingleThreadedScanner::scan_report_with_policy(&path, policy) {
                Ok(report) => {
                    let completed_at = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_secs() as i64)
                        .unwrap_or(0);

                    if let Some(db_path) = db {
                        let scan_id = Uuid::new_v4().to_string();
                        match IndexStore::open(&db_path) {
                            Ok(mut store) => {
                                match store.persist_scan_report_incremental(
                                    &scan_id,
                                    &path,
                                    started_at,
                                    completed_at,
                                    &report,
                                ) {
                                    Ok((delta_report, stats)) => {
                                        if json {
                                            match delta_report.to_json() {
                                                Ok(json_output) => println!("{json_output}"),
                                                Err(err) => {
                                                    eprintln!(
                                                        "Error serializing delta report to JSON: {err}"
                                                    );
                                                    process::exit(1);
                                                }
                                            }
                                        } else {
                                            println!(
                                                "Scan report and content identities successfully persisted to SQLite: {} (Scan ID: {})",
                                                db_path.display(),
                                                scan_id
                                            );
                                            println!("Scanning directory: {}", path.display());
                                            if respect_ignore {
                                                println!(
                                                    "Scan policy: respect_ignore = true (.gitignore & .ignore applied)"
                                                );
                                            }
                                            println!("\n--- Scan Summary ---");
                                            println!(
                                                "Files Scanned:        {}",
                                                report.summary.files_scanned
                                            );
                                            println!(
                                                "Directories Scanned:  {}",
                                                report.summary.directories_scanned
                                            );
                                            println!(
                                                "Total Payload Size:   {} bytes",
                                                report.summary.total_bytes
                                            );

                                            if delta
                                                || verbose
                                                || delta_report.baseline_scan_id.is_some()
                                            {
                                                println!(
                                                    "\n--- Incremental Delta Classification ---"
                                                );
                                                println!(
                                                    "Baseline Scan ID:     {}",
                                                    delta_report
                                                        .baseline_scan_id
                                                        .as_deref()
                                                        .unwrap_or("None (First Scan)")
                                                );
                                                println!(
                                                    "Unchanged Objects:    {}",
                                                    delta_report.summary.unchanged_objects
                                                );
                                                println!(
                                                    "New Objects:          {}",
                                                    delta_report.summary.new_objects
                                                );
                                                println!(
                                                    "Modified Objects:     {}",
                                                    delta_report.summary.modified_objects
                                                );
                                                println!(
                                                    "Removed Objects:      {}",
                                                    delta_report.summary.removed_objects
                                                );
                                                println!(
                                                    "Moved Paths:          {}",
                                                    delta_report.summary.moved_paths
                                                );
                                                println!(
                                                    "Added Paths:          {}",
                                                    delta_report.summary.added_paths
                                                );
                                                println!(
                                                    "Removed Paths:        {}",
                                                    delta_report.summary.removed_paths
                                                );
                                                println!(
                                                    "Quick Hashes Run:     {}",
                                                    stats.quick_hashes_computed
                                                );
                                                println!(
                                                    "Sampled Hashes Run:   {}",
                                                    stats.sampled_hashes_computed
                                                );
                                            }
                                        }
                                    }
                                    Err(err) => {
                                        eprintln!(
                                            "Error persisting incremental scan report to database '{}': {}",
                                            db_path.display(),
                                            err
                                        );
                                        process::exit(1);
                                    }
                                }
                            }
                            Err(err) => {
                                eprintln!(
                                    "Error opening database index at '{}': {}",
                                    db_path.display(),
                                    err
                                );
                                process::exit(1);
                            }
                        }
                    } else if json {
                        match report.to_json() {
                            Ok(json_output) => println!("{json_output}"),
                            Err(err) => {
                                eprintln!("Error serializing scan report to JSON: {err}");
                                process::exit(1);
                            }
                        }
                    } else {
                        println!("Scanning directory: {}", path.display());
                        if respect_ignore {
                            println!(
                                "Scan policy: respect_ignore = true (.gitignore & .ignore applied)"
                            );
                        }
                        println!("\n--- Scan Results ---");
                        println!("Files Scanned:        {}", report.summary.files_scanned);
                        println!(
                            "Directories Scanned:  {}",
                            report.summary.directories_scanned
                        );
                        println!("Total Payload Size:   {} bytes", report.summary.total_bytes);
                        println!("Total Records Saved:  {}", report.entries.len());
                    }
                }
                Err(err) => {
                    eprintln!("Error scanning path '{}': {}", path.display(), err);
                    process::exit(1);
                }
            }
        }

        Commands::Duplicates { db, json } => match IndexStore::open(&db) {
            Ok(store) => match store.analyze_duplicates() {
                Ok(analysis) => {
                    if json {
                        match analysis.to_json() {
                            Ok(json_out) => println!("{json_out}"),
                            Err(err) => {
                                eprintln!("Error serializing duplicate analysis to JSON: {err}");
                                process::exit(1);
                            }
                        }
                    } else {
                        println!("Duplicate Content Analysis Report");
                        println!("---------------------------------");
                        println!("Database Index:         {}", db.display());
                        println!("Duplicate Groups:       {}", analysis.duplicate_group_count);
                        println!("Unique Content Count:   {}", analysis.unique_content_count);
                        println!(
                            "Physical Objects:       {}",
                            analysis.total_physical_objects
                        );
                        println!("Total Paths:            {}", analysis.total_paths);
                        println!(
                            "Logical Path Payload:   {} bytes",
                            analysis.logical_path_bytes
                        );
                        println!(
                            "Physical Storage Bytes: {} bytes",
                            analysis.total_physical_bytes
                        );
                        println!(
                            "Reclaimable Storage:    {} bytes",
                            analysis.total_reclaimable_bytes
                        );

                        if !analysis.groups.is_empty() {
                            println!("\n--- Top Duplicate Content Groups ---");
                            for (idx, group) in analysis.groups.iter().enumerate().take(10) {
                                println!(
                                    "\nGroup {} [{}] (Size: {} bytes, Physical Objects: {}, Paths: {}, Reclaimable: {} bytes)",
                                    idx + 1,
                                    group.content_fingerprint.to_hex(),
                                    group.content_size,
                                    group.physical_object_count,
                                    group.path_count,
                                    group.reclaimable_bytes
                                );
                                for member in &group.members {
                                    println!(
                                        "  - {} (FsObject ID: {}{})",
                                        member.path.display(),
                                        member.fs_object_id,
                                        if member.is_hardlink { ", Hardlink" } else { "" }
                                    );
                                }
                            }
                        }
                    }
                }
                Err(err) => {
                    eprintln!(
                        "Error performing duplicate analysis on database '{}': {}",
                        db.display(),
                        err
                    );
                    process::exit(1);
                }
            },
            Err(err) => {
                eprintln!(
                    "Error opening database index file at '{}': {}",
                    db.display(),
                    err
                );
                process::exit(1);
            }
        },

        Commands::Query { db, query_type } => match IndexStore::open(&db) {
            Ok(mut store) => match query_type {
                QueryCommands::Summary { json } => {
                    match QueryEngine::storage_summary(store.raw_connection()) {
                        Ok(res) => {
                            if json {
                                println!("{}", res.to_json().unwrap());
                            } else {
                                println!("Storage Intelligence Summary");
                                println!("----------------------------");
                                println!("Total Files:            {}", res.total_files);
                                println!("Total Directories:      {}", res.total_directories);
                                println!("Total File Paths:       {}", res.total_paths);
                                println!(
                                    "Logical Path Bytes:     {} bytes",
                                    res.logical_path_bytes
                                );
                                println!(
                                    "Physical Storage Bytes: {} bytes",
                                    res.total_physical_bytes
                                );
                                println!(
                                    "Unique Content Bytes:   {} bytes",
                                    res.unique_content_bytes
                                );
                                println!(
                                    "Duplicate Physical:     {} bytes",
                                    res.duplicate_physical_bytes
                                );
                                println!("Reclaimable Bytes:      {} bytes", res.reclaimable_bytes);
                            }
                        }
                        Err(err) => {
                            eprintln!("Error querying storage summary: {err}");
                            process::exit(1);
                        }
                    }
                }
                QueryCommands::Largest { limit, json } => {
                    match QueryEngine::largest_files(store.raw_connection(), limit) {
                        Ok(res) => {
                            if json {
                                println!("{}", res.to_json().unwrap());
                            } else {
                                println!("Top {} Largest Files", limit);
                                println!("---------------------");
                                for (i, f) in res.files.iter().enumerate() {
                                    println!(
                                        "{}. {:>12} bytes  {}",
                                        i + 1,
                                        f.size,
                                        f.path.display()
                                    );
                                }
                            }
                        }
                        Err(err) => {
                            eprintln!("Error querying largest files: {err}");
                            process::exit(1);
                        }
                    }
                }
                QueryCommands::Duplicates { limit, json } => {
                    match QueryEngine::largest_duplicates(store.raw_connection(), limit) {
                        Ok(res) => {
                            if json {
                                println!("{}", res.to_json().unwrap());
                            } else {
                                println!("Top {} Duplicate Groups", limit);
                                println!("-----------------------");
                                for (i, g) in res.groups.iter().enumerate() {
                                    println!(
                                            "{}. [{}] Size: {} bytes, Objects: {}, Reclaimable: {} bytes",
                                            i + 1,
                                            g.content_fingerprint.to_hex(),
                                            g.content_size,
                                            g.physical_object_count,
                                            g.reclaimable_bytes
                                        );
                                }
                            }
                        }
                        Err(err) => {
                            eprintln!("Error querying duplicate groups: {err}");
                            process::exit(1);
                        }
                    }
                }
                QueryCommands::Directories { limit, json } => {
                    match QueryEngine::directory_statistics(store.raw_connection(), limit) {
                        Ok(res) => {
                            if json {
                                println!("{}", res.to_json().unwrap());
                            } else {
                                println!("Top {} Directory Subtrees by Physical Storage", limit);
                                println!("----------------------------------------------");
                                for (i, d) in res.directories.iter().enumerate() {
                                    println!(
                                        "{}. {:>12} bytes ({:>4} files)  {}",
                                        i + 1,
                                        d.physical_bytes,
                                        d.file_count,
                                        d.directory.display()
                                    );
                                }
                            }
                        }
                        Err(err) => {
                            eprintln!("Error querying directory statistics: {err}");
                            process::exit(1);
                        }
                    }
                }
                QueryCommands::Extensions { limit, json } => {
                    match QueryEngine::extension_statistics(store.raw_connection(), limit) {
                        Ok(res) => {
                            if json {
                                println!("{}", res.to_json().unwrap());
                            } else {
                                println!("Top {} File Extensions by Storage", limit);
                                println!("----------------------------------");
                                for (i, e) in res.extensions.iter().enumerate() {
                                    println!(
                                        "{}. {:<16} {:>12} bytes ({:>4} files)",
                                        i + 1,
                                        e.extension,
                                        e.physical_bytes,
                                        e.file_count
                                    );
                                }
                            }
                        }
                        Err(err) => {
                            eprintln!("Error querying extension statistics: {err}");
                            process::exit(1);
                        }
                    }
                }
                QueryCommands::Hardlinks { limit, json } => {
                    match QueryEngine::hardlink_analysis(store.raw_connection(), limit) {
                        Ok(res) => {
                            if json {
                                println!("{}", res.to_json().unwrap());
                            } else {
                                println!("Top {} Hardlink Physical Objects", limit);
                                println!("--------------------------------");
                                for (i, o) in res.objects.iter().enumerate() {
                                    println!(
                                        "{}. Inode ID: {}, Size: {} bytes, Links: {}",
                                        i + 1,
                                        o.fs_object_id,
                                        o.size,
                                        o.path_count
                                    );
                                    for p in &o.paths {
                                        println!("   - {}", p.display());
                                    }
                                }
                            }
                        }
                        Err(err) => {
                            eprintln!("Error querying hardlink analysis: {err}");
                            process::exit(1);
                        }
                    }
                }
                QueryCommands::Changes { scan_id, json } => {
                    match QueryEngine::recent_changes(store.raw_connection(), scan_id.as_deref()) {
                        Ok(res) => {
                            if json {
                                println!("{}", res.to_json().unwrap());
                            } else {
                                println!("Scan Change Summary");
                                println!("-------------------");
                                println!("Scan ID:           {}", res.scan_id);
                                println!("Target Path:       {}", res.target_path.display());
                                println!(
                                    "Baseline Scan ID:  {}",
                                    res.baseline_scan_id.as_deref().unwrap_or("None")
                                );
                                println!("Unchanged Objects: {}", res.summary.unchanged_objects);
                                println!("New Objects:       {}", res.summary.new_objects);
                                println!("Modified Objects:  {}", res.summary.modified_objects);
                                println!("Removed Objects:   {}", res.summary.removed_objects);
                                println!("Moved Paths:       {}", res.summary.moved_paths);
                            }
                        }
                        Err(err) => {
                            eprintln!("Error querying recent change summary: {err}");
                            process::exit(1);
                        }
                    }
                }
                QueryCommands::Categories { json } => {
                    match SemanticAnalyzer::query_file_categories(store.raw_connection()) {
                        Ok(res) => {
                            if json {
                                println!("{}", res.to_json().unwrap());
                            } else {
                                println!("File Category Distribution Report");
                                println!("---------------------------------");
                                for c in &res.categories {
                                    println!(
                                        "{:<15} {:>6} files  {:>12} bytes",
                                        c.category.to_string(),
                                        c.file_count,
                                        c.physical_bytes
                                    );
                                }
                            }
                        }
                        Err(err) => {
                            eprintln!("Error querying file categories: {err}");
                            process::exit(1);
                        }
                    }
                }
                QueryCommands::Generated { limit, json } => {
                    match SemanticAnalyzer::query_generated_artifacts(store.raw_connection(), limit)
                    {
                        Ok(res) => {
                            if json {
                                println!("{}", res.to_json().unwrap());
                            } else {
                                println!(
                                    "Detected Generated / Build Output Artifacts ({})",
                                    res.total_matched
                                );
                                println!("--------------------------------------------------");
                                for a in &res.artifacts {
                                    println!(
                                        "{} [Confidence: {:.2}]",
                                        a.path.display(),
                                        a.confidence
                                    );
                                    for ev in &a.evidence {
                                        println!("  - Reason: {}", ev.reason);
                                    }
                                }
                            }
                        }
                        Err(err) => {
                            eprintln!("Error querying generated artifacts: {err}");
                            process::exit(1);
                        }
                    }
                }
                QueryCommands::Temporary { limit, json } => {
                    match SemanticAnalyzer::query_temporary_files(store.raw_connection(), limit) {
                        Ok(res) => {
                            if json {
                                println!("{}", res.to_json().unwrap());
                            } else {
                                println!(
                                    "Detected Temporary / Cache Files ({})",
                                    res.total_matched
                                );
                                println!("----------------------------------------");
                                for f in &res.files {
                                    println!(
                                        "{} [Confidence: {:.2}]",
                                        f.path.display(),
                                        f.confidence
                                    );
                                    for ev in &f.evidence {
                                        println!("  - Reason: {}", ev.reason);
                                    }
                                }
                            }
                        }
                        Err(err) => {
                            eprintln!("Error querying temporary files: {err}");
                            process::exit(1);
                        }
                    }
                }
                QueryCommands::Projects { limit, json } => {
                    match SemanticAnalyzer::detect_project_roots(store.raw_connection(), limit) {
                        Ok(res) => {
                            if json {
                                println!("{}", res.to_json().unwrap());
                            } else {
                                println!("Detected Software Project Roots ({})", res.total_matched);
                                println!("---------------------------------------");
                                for p in &res.projects {
                                    println!(
                                        "{} [{}] (Marker: {}, Confidence: {:.2})",
                                        p.directory.display(),
                                        p.project_type,
                                        p.marker_file,
                                        p.confidence
                                    );
                                }
                            }
                        }
                        Err(err) => {
                            eprintln!("Error detecting project roots: {err}");
                            process::exit(1);
                        }
                    }
                }
                QueryCommands::Semantic { json } => {
                    match SemanticAnalyzer::full_semantic_summary(store.raw_connection()) {
                        Ok(res) => {
                            if json {
                                println!("{}", res.to_json().unwrap());
                            } else {
                                println!("Comprehensive Semantic Analysis Summary");
                                println!("---------------------------------------");
                                println!(
                                    "Total Files Analyzed:       {}",
                                    res.total_files_analyzed
                                );
                                println!(
                                    "Directories Analyzed:       {}",
                                    res.total_directories_analyzed
                                );
                                println!(
                                    "Generated Artifacts Found:  {}",
                                    res.generated_artifact_count
                                );
                                println!(
                                    "Temporary Files Found:      {}",
                                    res.temporary_file_count
                                );
                                println!("Project Roots Found:        {}", res.project_root_count);
                                println!("\nCategory Breakdown:");
                                for c in &res.category_distribution {
                                    println!(
                                        "  - {:<15} {:>6} files  {:>12} bytes",
                                        c.category.to_string(),
                                        c.file_count,
                                        c.physical_bytes
                                    );
                                }
                            }
                        }
                        Err(err) => {
                            eprintln!("Error performing full semantic analysis: {err}");
                            process::exit(1);
                        }
                    }
                }
                QueryCommands::Similarity {
                    domain,
                    threshold,
                    limit,
                    json,
                } => {
                    let sim_domain = SimilarityDomain::from_str(&domain).unwrap_or_else(|err| {
                        eprintln!("{err}");
                        process::exit(1);
                    });

                    let thresh = threshold.unwrap_or(match sim_domain {
                        SimilarityDomain::Image => 10,
                        SimilarityDomain::Text => 6,
                    });

                    match store.analyze_similarity(sim_domain, thresh, limit) {
                        Ok(res) => {
                            if json {
                                println!("{}", res.to_json().unwrap());
                            } else {
                                println!(
                                        "Near-Duplicate Similarity Analysis Report (Domain: {}, Algorithm: {}, Threshold: {})",
                                        res.domain, res.algorithm, res.threshold
                                    );
                                println!("----------------------------------------------------------------------------------");
                                println!("Eligible Objects:        {}", res.total_eligible_objects);
                                println!("Fingerprints Evaluated:  {}", res.fingerprints_computed);
                                println!("Similarity Groups:       {}", res.similarity_group_count);

                                if !res.groups.is_empty() {
                                    println!("\n--- Top Similarity Groups ---");
                                    for (i, grp) in res.groups.iter().enumerate() {
                                        println!(
                                                "\nGroup {} [{}] (Objects: {}, Paths: {}, Max Distance: {})",
                                                i + 1,
                                                grp.group_id,
                                                grp.physical_object_count,
                                                grp.path_count,
                                                grp.max_hamming_distance
                                            );
                                        for m in &grp.members {
                                            println!(
                                                "  - {} (Distance: {}, Fingerprint: {:016x})",
                                                m.path.display(),
                                                m.hamming_distance,
                                                m.fingerprint
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        Err(err) => {
                            eprintln!("Error performing similarity analysis: {err}");
                            process::exit(1);
                        }
                    }
                }
            },
            Err(err) => {
                eprintln!(
                    "Error opening database index file at '{}': {}",
                    db.display(),
                    err
                );
                process::exit(1);
            }
        },

        Commands::Recommend {
            db,
            scope,
            category,
            limit,
            json,
        } => match IndexStore::open(&db) {
            Ok(store) => {
                let cat = category.and_then(|c| RecommendationCategory::from_str(&c).ok());
                let filter = RecommendationFilter {
                    scope_path: scope,
                    category: cat,
                    risk: None,
                    min_confidence: None,
                    limit: Some(limit),
                };

                match store.recommendations(Some(&filter)) {
                    Ok(report) => {
                        if json {
                            println!("{}", report.to_json().unwrap());
                        } else {
                            ui::render_recommendations(&report);
                        }
                    }
                    Err(err) => {
                        eprintln!("Error generating recommendations: {err}");
                        process::exit(1);
                    }
                }
            }
            Err(err) => {
                eprintln!("Error opening database at '{}': {}", db.display(), err);
                process::exit(1);
            }
        },

        Commands::Clean {
            db,
            scope,
            category,
            action,
            quarantine_dir,
            confirm,
            risk,
            token,
            json,
        } => match IndexStore::open(&db) {
            Ok(mut store) => {
                let action_kind = match action.to_lowercase().as_str() {
                    "hard-delete" | "delete" => RemediationActionKind::HardDelete,
                    "deduplicate" | "hardlink" => RemediationActionKind::DeduplicateHardlink,
                    _ => RemediationActionKind::Quarantine,
                };
                let rec_cat = category.and_then(|c| RecommendationCategory::from_str(&c).ok());
                let max_risk = match risk.to_lowercase().as_str() {
                    "safe" | "safe-candidate" => triton_core::DecisionRisk::SafeCandidate,
                    "review" | "review-required" | "all" => {
                        triton_core::DecisionRisk::ReviewRequired
                    }
                    _ => triton_core::DecisionRisk::LikelySafe,
                };

                let intent = AiRemediationIntent {
                    action_kind,
                    max_risk,
                    scope_path: scope,
                    recommendation_category: rec_cat,
                    project_type: None,
                    quarantine_dir: quarantine_dir.clone(),
                    restore_operation_id: None,
                    limit: Some(100),
                    dry_run: !confirm,
                    confirmed: confirm,
                    confirmation_token: token.clone(),
                };

                match store.ai_propose_remediation(&intent) {
                    Ok(proposal) => {
                        if !confirm {
                            if json {
                                println!("{}", proposal.to_json().unwrap());
                            } else {
                                ui::render_proposal(&proposal);
                                if !proposal.planned_actions.is_empty()
                                    && ui::prompt_confirmation(
                                        "Would you like to execute this remediation plan now?",
                                    )
                                {
                                    match store.ai_execute_remediation(
                                        &proposal,
                                        &proposal.confirmation_token,
                                    ) {
                                        Ok(report) => {
                                            if let Some(ref exec) = report.execution_report {
                                                ui::render_execution_report(
                                                    exec,
                                                    report.restore_instructions.as_deref(),
                                                );
                                            }
                                        }
                                        Err(err) => {
                                            eprintln!("Remediation execution failed: {err}");
                                            process::exit(1);
                                        }
                                    }
                                }
                            }
                        } else {
                            let tok = token.as_deref().unwrap_or(&proposal.confirmation_token);
                            match store.ai_execute_remediation(&proposal, tok) {
                                Ok(report) => {
                                    if json {
                                        println!("{}", report.to_json().unwrap());
                                    } else if let Some(ref exec) = report.execution_report {
                                        ui::render_execution_report(
                                            exec,
                                            report.restore_instructions.as_deref(),
                                        );
                                    }
                                }
                                Err(err) => {
                                    eprintln!("Remediation execution failed: {err}");
                                    process::exit(1);
                                }
                            }
                        }
                    }
                    Err(err) => {
                        eprintln!("Error generating remediation plan: {err}");
                        process::exit(1);
                    }
                }
            }
            Err(err) => {
                eprintln!("Error opening database at '{}': {}", db.display(), err);
                process::exit(1);
            }
        },

        Commands::Restore {
            operation_id,
            db,
            confirm,
            json,
        } => match IndexStore::open(&db) {
            Ok(mut store) => {
                let intent = AiRemediationIntent {
                    action_kind: RemediationActionKind::Restore,
                    restore_operation_id: Some(operation_id.clone()),
                    ..Default::default()
                };

                match store.ai_propose_remediation(&intent) {
                    Ok(proposal) => {
                        if !confirm {
                            if json {
                                println!("{}", proposal.to_json().unwrap());
                            } else {
                                ui::render_proposal(&proposal);
                                if ui::prompt_confirmation(
                                    "Proceed with restoration of these files?",
                                ) {
                                    match store.ai_execute_remediation(
                                        &proposal,
                                        &proposal.confirmation_token,
                                    ) {
                                        Ok(report) => {
                                            if let Some(ref rest) = report.restore_report {
                                                ui::render_restore_report(rest);
                                            }
                                        }
                                        Err(err) => {
                                            eprintln!("Restore execution failed: {err}");
                                            process::exit(1);
                                        }
                                    }
                                }
                            }
                        } else {
                            match store
                                .ai_execute_remediation(&proposal, &proposal.confirmation_token)
                            {
                                Ok(report) => {
                                    if json {
                                        println!("{}", report.to_json().unwrap());
                                    } else if let Some(ref rest) = report.restore_report {
                                        ui::render_restore_report(rest);
                                    }
                                }
                                Err(err) => {
                                    eprintln!("Restore execution failed: {err}");
                                    process::exit(1);
                                }
                            }
                        }
                    }
                    Err(err) => {
                        eprintln!("Error evaluating restore preview: {err}");
                        process::exit(1);
                    }
                }
            }
            Err(err) => {
                eprintln!("Error opening database at '{}': {}", db.display(), err);
                process::exit(1);
            }
        },

        Commands::Watch {
            path,
            db,
            once,
            recompute_fingerprints,
        } => match IndexStore::open(&db) {
            Ok(mut store) => {
                let mut watcher = store.create_watch_engine(WatchConfig {
                    root_path: path.clone(),
                    recompute_fingerprints,
                    ..Default::default()
                });

                if once {
                    match watcher.scan_and_sync(store.raw_connection_mut()) {
                        Ok(stats) => {
                            println!(
                                    "Watch sync complete in {} ms (created: {}, modified: {}, removed: {}, fingerprints: {})",
                                    stats.elapsed_millis,
                                    stats.files_created,
                                    stats.files_modified,
                                    stats.files_removed,
                                    stats.fingerprints_updated
                                );
                        }
                        Err(err) => {
                            eprintln!("Watch sync failed: {err}");
                            process::exit(1);
                        }
                    }
                } else {
                    println!(
                            "\x1b[1;36m▶ Triton Watch:\x1b[0m Monitoring '{}' for changes (Ctrl+C to stop)...",
                            path.display()
                        );
                    loop {
                        match watcher.scan_and_sync(store.raw_connection_mut()) {
                            Ok(stats) => {
                                if stats.events_coalesced > 0 {
                                    println!(
                                            "  \x1b[1;32m✓\x1b[0m Synced {} changes (created: {}, modified: {}, removed: {}) in {} ms",
                                            stats.events_coalesced,
                                            stats.files_created,
                                            stats.files_modified,
                                            stats.files_removed,
                                            stats.elapsed_millis
                                        );
                                }
                            }
                            Err(err) => {
                                eprintln!("Watch sync error: {err}");
                            }
                        }
                        std::thread::sleep(std::time::Duration::from_millis(1000));
                    }
                }
            }
            Err(err) => {
                eprintln!("Error opening database at '{}': {}", db.display(), err);
                process::exit(1);
            }
        },

        Commands::Ask {
            prompt,
            db,
            confirm,
            token,
            json,
        } => {
            match IndexStore::open(&db) {
                Ok(mut store) => {
                    // Check if prompt is a cleanup/remediation request
                    let is_cleanup = AiRemediationEngine::parse_intent(&prompt).is_ok();

                    if is_cleanup {
                        match store.ai_remediation_workflow(
                            &prompt,
                            confirm,
                            token.as_deref(),
                            None,
                        ) {
                            Ok(AiRemediationWorkflowResult::Proposed(proposal)) => {
                                if json {
                                    println!("{}", proposal.to_json().unwrap());
                                } else {
                                    ui::render_proposal(&proposal);
                                }
                            }
                            Ok(AiRemediationWorkflowResult::Executed(report)) => {
                                if json {
                                    println!("{}", report.to_json().unwrap());
                                } else if let Some(ref exec) = report.execution_report {
                                    ui::render_execution_report(
                                        exec,
                                        report.restore_instructions.as_deref(),
                                    );
                                } else if let Some(ref rest) = report.restore_report {
                                    ui::render_restore_report(rest);
                                }
                            }
                            Err(err) => {
                                eprintln!("Remediation workflow error: {err}");
                                process::exit(1);
                            }
                        }
                    } else {
                        let ai_engine = AiReasoningEngine::with_default_provider();
                        match ai_engine.query(store.raw_connection(), &prompt) {
                            Ok(res) => {
                                if json {
                                    println!("{}", serde_json::to_string_pretty(&res).unwrap());
                                } else {
                                    ui::render_ai_result(&res);
                                }
                            }
                            Err(err) => {
                                eprintln!("AI query error: {err}");
                                process::exit(1);
                            }
                        }
                    }
                }
                Err(err) => {
                    eprintln!("Error opening database at '{}': {}", db.display(), err);
                    process::exit(1);
                }
            }
        }

        Commands::Tui { db } => match IndexStore::open(&db) {
            Ok(store) => {
                if let Err(err) = ui::render_dashboard(&store) {
                    eprintln!("Dashboard error: {err}");
                    process::exit(1);
                }
            }
            Err(err) => {
                eprintln!("Error opening database at '{}': {}", db.display(), err);
                process::exit(1);
            }
        },
    }
}
