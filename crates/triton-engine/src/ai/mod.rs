use crate::analysis::DuplicateAnalyzer;
use crate::index::IndexStoreError;
use crate::project::ProjectAnalyzer;
use crate::recommendation::RecommendationEngine;
use crate::relationship::RelationshipEngine;
use crate::similarity::SimilarityAnalyzer;
use crate::temporal::TemporalAnalyzer;
use crate::QueryEngine;
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::path::PathBuf;
use thiserror::Error;
use triton_core::{
    ArtifactClassificationReport, DecisionRisk, DirectoryStatisticsReport, DuplicateAnalysisReport,
    ExtensionStatisticsReport, FileCategory, LargestFilesReport, ProjectDetectionReport,
    ProjectMember, RecommendationCategory, RecommendationReport, RelationshipKind,
    RelationshipQueryReport, SimilarityAnalysisReport, SimilarityDomain, StorageSummary,
    TemporalHistoryReport,
};

/// Error types for the AI Reasoning and Query Orchestration Subsystem.
#[derive(Error, Debug)]
pub enum AiReasoningError {
    #[error("Intent validation failed: {0}")]
    ValidationFailed(#[from] IntentValidationError),

    #[error("Unsupported natural language request: '{0}'")]
    UnsupportedRequest(String),

    #[error("Ambiguous or insufficient query input: '{0}'")]
    AmbiguousRequest(String),

    #[error("Database query execution error: {0}")]
    QueryFailed(#[from] IndexStoreError),

    #[error("SQLite database error: {0}")]
    SqlError(#[from] rusqlite::Error),

    #[error("Remediation execution error: {0}")]
    RemediationError(#[from] crate::remediation::RemediationError),

    #[error("Confirmation token mismatch: expected '{expected}', got '{actual}'")]
    ConfirmationTokenMismatch { expected: String, actual: String },

    #[error("Remediation execution requires explicit user confirmation")]
    UnconfirmedExecutionBlocked,

    #[error("Provider reasoning error: {0}")]
    ProviderError(String),
}

/// Validation errors for structured query intents.
#[derive(Error, Debug, PartialEq, Eq)]
pub enum IntentValidationError {
    #[error("Limit must be between 1 and 10000, got: {0}")]
    InvalidLimit(usize),

    #[error("Similarity threshold must be between 0 and 64, got: {0}")]
    InvalidSimilarityThreshold(u32),

    #[error("Invalid size filter: min_bytes ({min}) > max_bytes ({max})")]
    InvalidSizeBounds { min: u64, max: u64 },

    #[error("Invalid time filter: min_timestamp ({min}) > max_timestamp ({max})")]
    InvalidTimeBounds { min: i64, max: i64 },

    #[error("Invalid extension format: '{0}' (must not contain path separators)")]
    InvalidExtension(String),

    #[error("Missing required parameter for query type {query_type:?}: {param}")]
    MissingRequiredParameter {
        query_type: IntentQueryType,
        param: &'static str,
    },

    #[error("Invalid path scope: '{0}'")]
    InvalidScope(String),
}

/// Allowlisted query types supported by the deterministic execution layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IntentQueryType {
    StorageSummary,
    LargestFiles,
    DirectoryStats,
    ExtensionStats,
    ExactDuplicates,
    NearDuplicates,
    Projects,
    ProjectMembers,
    GeneratedArtifacts,
    TemporalHistory,
    Relationships,
    Recommendations,
}

impl fmt::Display for IntentQueryType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self)
    }
}

/// Filter constraints for file sizes.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SizeFilter {
    pub min_bytes: Option<u64>,
    pub max_bytes: Option<u64>,
}

/// Filter constraints for timestamps / modification ages.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimeFilter {
    pub min_timestamp: Option<i64>,
    pub max_timestamp: Option<i64>,
}

/// Typed, serializable structured query intent parsed from natural language.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryIntent {
    pub query_type: IntentQueryType,
    pub scope_path: Option<PathBuf>,
    pub file_category: Option<FileCategory>,
    pub extension: Option<String>,
    pub project_name: Option<String>,
    pub project_type: Option<String>,
    pub artifact_category: Option<String>,
    pub relationship_kind: Option<RelationshipKind>,
    pub similarity_domain: Option<SimilarityDomain>,
    pub similarity_threshold: Option<u32>,
    pub size_filter: Option<SizeFilter>,
    pub time_filter: Option<TimeFilter>,
    pub recommendation_category: Option<RecommendationCategory>,
    pub decision_risk: Option<DecisionRisk>,
    pub limit: Option<usize>,
    pub sort_by: Option<String>,
}

impl Default for QueryIntent {
    fn default() -> Self {
        Self {
            query_type: IntentQueryType::StorageSummary,
            scope_path: None,
            file_category: None,
            extension: None,
            project_name: None,
            project_type: None,
            artifact_category: None,
            relationship_kind: None,
            similarity_domain: None,
            similarity_threshold: None,
            size_filter: None,
            time_filter: None,
            recommendation_category: None,
            decision_risk: None,
            limit: None,
            sort_by: None,
        }
    }
}

impl QueryIntent {
    /// Validates the intent against bounds and integrity constraints.
    pub fn validate(&self) -> Result<(), IntentValidationError> {
        if let Some(lim) = self.limit {
            if lim == 0 || lim > 10_000 {
                return Err(IntentValidationError::InvalidLimit(lim));
            }
        }

        if let Some(thresh) = self.similarity_threshold {
            if thresh > 64 {
                return Err(IntentValidationError::InvalidSimilarityThreshold(thresh));
            }
        }

        if let Some(ref sz) = self.size_filter {
            if let (Some(min), Some(max)) = (sz.min_bytes, sz.max_bytes) {
                if min > max {
                    return Err(IntentValidationError::InvalidSizeBounds { min, max });
                }
            }
        }

        if let Some(ref tm) = self.time_filter {
            if let (Some(min), Some(max)) = (tm.min_timestamp, tm.max_timestamp) {
                if min > max {
                    return Err(IntentValidationError::InvalidTimeBounds { min, max });
                }
            }
        }

        if let Some(ref ext) = self.extension {
            if ext.contains('/') || ext.contains('\\') || ext.contains('\0') {
                return Err(IntentValidationError::InvalidExtension(ext.clone()));
            }
        }

        if let Some(ref scope) = self.scope_path {
            let s = scope.to_string_lossy();
            if s.contains('\0') {
                return Err(IntentValidationError::InvalidScope(s.to_string()));
            }
        }

        if self.query_type == IntentQueryType::Relationships && self.scope_path.is_none() {
            return Err(IntentValidationError::MissingRequiredParameter {
                query_type: self.query_type,
                param: "scope_path",
            });
        }

        Ok(())
    }
}

/// Structured deterministic result payload returned by QueryEngine execution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum QueryResultPayload {
    StorageSummary(StorageSummary),
    LargestFiles(LargestFilesReport),
    DirectoryStats(DirectoryStatisticsReport),
    ExtensionStats(ExtensionStatisticsReport),
    ExactDuplicates(DuplicateAnalysisReport),
    NearDuplicates(SimilarityAnalysisReport),
    Projects(ProjectDetectionReport),
    ProjectMembers(Vec<ProjectMember>),
    GeneratedArtifacts(ArtifactClassificationReport),
    TemporalHistory(TemporalHistoryReport),
    Relationships(RelationshipQueryReport),
    Recommendations(RecommendationReport),
    Empty { message: String },
}

/// Structured, factual explanation generated by the reasoning layer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AiExplanation {
    pub intent: QueryIntent,
    pub summary: String,
    pub key_facts: Vec<String>,
    pub traceable_metrics: BTreeMap<String, String>,
}

/// Complete result bundle returned by an AI query invocation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AiQueryResult {
    pub prompt: String,
    pub intent: QueryIntent,
    pub result: QueryResultPayload,
    pub explanation: AiExplanation,
}

/// Pluggable provider abstraction for natural language interpretation and explanation.
pub trait AiQueryProvider: Send + Sync {
    /// Parses natural language input into a structured query intent.
    fn parse_intent(&self, input: &str) -> Result<QueryIntent, AiReasoningError>;

    /// Explains structured query execution results without hallucinating facts.
    fn explain_result(
        &self,
        intent: &QueryIntent,
        result: &QueryResultPayload,
    ) -> Result<AiExplanation, AiReasoningError>;
}

/// Deterministic, rule-based provider implementation.
pub struct DeterministicAiProvider;

impl DeterministicAiProvider {
    pub fn new() -> Self {
        Self
    }

    fn extract_limit(lower: &str) -> Option<usize> {
        let words: Vec<&str> = lower.split_whitespace().collect();
        for i in 0..words.len() {
            if (words[i] == "top" || words[i] == "limit" || words[i] == "first")
                && i + 1 < words.len()
            {
                if let Ok(num) = words[i + 1].parse::<usize>() {
                    return Some(num);
                }
            }
        }
        None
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
                {
                    return Some(PathBuf::from(candidate));
                }
            }
        }
        None
    }

    fn extract_size_filter(lower: &str) -> Option<SizeFilter> {
        let mut min_bytes = None;
        let mut max_bytes = None;

        let words: Vec<&str> = lower.split_whitespace().collect();
        for i in 0..words.len() {
            let w = words[i];
            let is_larger =
                w == "larger" || w == "over" || w == "greater" || w == "more" || w == "above";
            let is_smaller = w == "smaller" || w == "under" || w == "less" || w == "below";

            if (is_larger || is_smaller) && i + 1 < words.len() {
                let target = words[i + 1]
                    .trim_matches(|c| c == '"' || c == '\'' || c == '`' || c == '?' || c == '.');
                let target_val = if target == "than" && i + 2 < words.len() {
                    words[i + 2]
                        .trim_matches(|c| c == '"' || c == '\'' || c == '`' || c == '?' || c == '.')
                } else {
                    target
                };

                if let Some(bytes) = Self::parse_byte_size(target_val) {
                    if is_larger {
                        min_bytes = Some(bytes);
                    } else {
                        max_bytes = Some(bytes);
                    }
                }
            }
        }

        if min_bytes.is_some() || max_bytes.is_some() {
            Some(SizeFilter {
                min_bytes,
                max_bytes,
            })
        } else {
            None
        }
    }

    fn parse_byte_size(s: &str) -> Option<u64> {
        let s = s.to_lowercase();
        if let Some(num_str) = s.strip_suffix("gb") {
            num_str.parse::<u64>().ok().map(|n| n * 1_000_000_000)
        } else if let Some(num_str) = s.strip_suffix("mb") {
            num_str.parse::<u64>().ok().map(|n| n * 1_000_000)
        } else if let Some(num_str) = s.strip_suffix("kb") {
            num_str.parse::<u64>().ok().map(|n| n * 1_000)
        } else if let Some(num_str) = s.strip_suffix('b') {
            num_str.parse::<u64>().ok()
        } else {
            s.parse::<u64>().ok()
        }
    }

    fn extract_file_category(lower: &str) -> Option<FileCategory> {
        if lower.contains("video") || lower.contains("movies") || lower.contains("mp4") {
            Some(FileCategory::Video)
        } else if lower.contains("image") || lower.contains("photo") || lower.contains("pictures") {
            Some(FileCategory::Image)
        } else if lower.contains("audio") || lower.contains("music") || lower.contains("songs") {
            Some(FileCategory::Audio)
        } else if lower.contains("document") || lower.contains("docs") || lower.contains("pdf") {
            Some(FileCategory::Document)
        } else if lower.contains("code") || lower.contains("source") {
            Some(FileCategory::Code)
        } else if lower.contains("archive") || lower.contains("zip") || lower.contains("tar") {
            Some(FileCategory::Archive)
        } else {
            None
        }
    }
}

impl Default for DeterministicAiProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl AiQueryProvider for DeterministicAiProvider {
    fn parse_intent(&self, input: &str) -> Result<QueryIntent, AiReasoningError> {
        let trimmed = input.trim();
        if trimmed.is_empty() {
            return Err(AiReasoningError::AmbiguousRequest(
                "Empty query prompt".to_string(),
            ));
        }

        let lower = trimmed.to_lowercase();

        // Check for disallowed / unsafe actions
        if lower.contains("delete")
            || lower.contains("remove")
            || lower.contains("clean up")
            || lower.contains("remediate")
            || lower.contains("format disk")
            || lower.contains("rm ")
        {
            return Err(AiReasoningError::UnsupportedRequest(
                "Remediation and deletion actions are not supported in Query/Reasoning mode"
                    .to_string(),
            ));
        }

        let limit = Self::extract_limit(&lower);
        let scope_path = Self::extract_scope(trimmed, &lower);
        let size_filter = Self::extract_size_filter(&lower);
        let file_category = Self::extract_file_category(&lower);

        // Recommendations & Decision Engine Queries
        if lower.contains("recommend") || lower.contains("candidate") {
            return Ok(QueryIntent {
                query_type: IntentQueryType::Recommendations,
                scope_path,
                limit,
                ..Default::default()
            });
        }

        // 1. Storage Summary & Space Recovery
        if lower.contains("taking")
            || lower.contains("using most")
            || lower.contains("using all")
            || lower.contains("disk usage")
            || lower.contains("disk space")
            || lower.contains("storage summary")
            || lower.contains("space summary")
            || lower.contains("recover")
            || lower.contains("reclaim")
            || lower.contains("how much space")
        {
            return Ok(QueryIntent {
                query_type: IntentQueryType::StorageSummary,
                limit,
                scope_path,
                size_filter,
                ..Default::default()
            });
        }

        // 2. Near-Duplicate Similarity Queries
        if lower.contains("near-duplicate")
            || lower.contains("near duplicate")
            || lower.contains("similar image")
            || lower.contains("similar photo")
            || lower.contains("similar text")
            || lower.contains("similar code")
            || lower.contains("visually similar")
        {
            let similarity_domain =
                if lower.contains("text") || lower.contains("code") || lower.contains("doc") {
                    Some(SimilarityDomain::Text)
                } else {
                    Some(SimilarityDomain::Image)
                };

            return Ok(QueryIntent {
                query_type: IntentQueryType::NearDuplicates,
                similarity_domain,
                similarity_threshold: Some(10),
                limit: limit.or(Some(50)),
                scope_path,
                file_category,
                ..Default::default()
            });
        }

        // 3. Exact Duplicate Content Queries
        if lower.contains("duplicate")
            || lower.contains("duplicates")
            || lower.contains("identical")
        {
            return Ok(QueryIntent {
                query_type: IntentQueryType::ExactDuplicates,
                file_category,
                scope_path,
                size_filter,
                limit: limit.or(Some(50)),
                ..Default::default()
            });
        }

        // 4. Build Output / Generated Artifacts Queries
        if lower.contains("build garbage")
            || lower.contains("artifact")
            || lower.contains("artifacts")
            || lower.contains("generated")
            || lower.contains("build output")
            || lower.contains("cargo target")
            || lower.contains("node_modules")
            || lower.contains("__pycache__")
        {
            let project_type = if lower.contains("rust") || lower.contains("cargo") {
                Some("Rust/Cargo".to_string())
            } else if lower.contains("node") || lower.contains("js") || lower.contains("ts") {
                Some("Node.js/JavaScript/TypeScript".to_string())
            } else if lower.contains("python") || lower.contains("py") {
                Some("Python".to_string())
            } else {
                None
            };

            return Ok(QueryIntent {
                query_type: IntentQueryType::GeneratedArtifacts,
                project_type,
                scope_path,
                limit: limit.or(Some(50)),
                ..Default::default()
            });
        }

        // 5. Software Projects Queries
        if lower.contains("project") || lower.contains("projects") || lower.contains("workspaces") {
            let project_type = if lower.contains("rust") || lower.contains("cargo") {
                Some("Rust/Cargo".to_string())
            } else if lower.contains("node")
                || lower.contains("javascript")
                || lower.contains("typescript")
            {
                Some("Node.js/JavaScript/TypeScript".to_string())
            } else if lower.contains("python") {
                Some("Python".to_string())
            } else if lower.contains("go") {
                Some("Go".to_string())
            } else if lower.contains("c++") || lower.contains("cmake") {
                Some("C/C++".to_string())
            } else {
                None
            };

            return Ok(QueryIntent {
                query_type: IntentQueryType::Projects,
                project_type,
                scope_path,
                limit: limit.or(Some(50)),
                ..Default::default()
            });
        }

        // 6. Temporal Intelligence / Changes Queries
        if lower.contains("changed")
            || lower.contains("recent changes")
            || lower.contains("history")
            || lower.contains("old versions")
            || lower.contains("events")
            || lower.contains("modified recently")
        {
            return Ok(QueryIntent {
                query_type: IntentQueryType::TemporalHistory,
                file_category,
                scope_path,
                limit: limit.or(Some(50)),
                ..Default::default()
            });
        }

        // 7. Relationship Queries
        if lower.contains("relationship") || lower.contains("related") {
            if let Some(target) = scope_path.clone() {
                return Ok(QueryIntent {
                    query_type: IntentQueryType::Relationships,
                    scope_path: Some(target),
                    limit: limit.or(Some(50)),
                    ..Default::default()
                });
            } else {
                return Err(AiReasoningError::AmbiguousRequest(
                    "Relationship queries require a target file or path scope".to_string(),
                ));
            }
        }

        // 8. Directory Storage Rankings
        if lower.contains("folders")
            || lower.contains("directories")
            || lower.contains("directory stats")
        {
            return Ok(QueryIntent {
                query_type: IntentQueryType::DirectoryStats,
                limit: limit.or(Some(20)),
                scope_path,
                ..Default::default()
            });
        }

        // 9. Extension / File-Type Rankings
        if lower.contains("extension") || lower.contains("file types") || lower.contains("by type")
        {
            return Ok(QueryIntent {
                query_type: IntentQueryType::ExtensionStats,
                limit: limit.or(Some(20)),
                ..Default::default()
            });
        }

        // 10. Largest Files Rankings
        if lower.contains("largest")
            || lower.contains("biggest")
            || lower.contains("large files")
            || lower.contains("heavy files")
        {
            return Ok(QueryIntent {
                query_type: IntentQueryType::LargestFiles,
                limit: limit.or(Some(20)),
                scope_path,
                file_category,
                size_filter,
                ..Default::default()
            });
        }

        // Unrecognized natural-language input
        Err(AiReasoningError::UnsupportedRequest(format!(
            "Could not map request to an approved Triton query intent: '{input}'"
        )))
    }

    fn explain_result(
        &self,
        intent: &QueryIntent,
        result: &QueryResultPayload,
    ) -> Result<AiExplanation, AiReasoningError> {
        let mut key_facts = Vec::new();
        let mut traceable_metrics = BTreeMap::new();
        let summary: String;

        match result {
            QueryResultPayload::StorageSummary(s) => {
                summary = format!(
                    "Indexed database contains {} files across {} directories ({} total physical bytes, {} logical bytes).",
                    s.total_files, s.total_directories, s.total_physical_bytes, s.logical_path_bytes
                );
                key_facts.push(format!("Total indexed regular files: {}", s.total_files));
                key_facts.push(format!(
                    "Total physical storage: {} bytes",
                    s.total_physical_bytes
                ));
                key_facts.push(format!(
                    "Unique content bytes: {} bytes",
                    s.unique_content_bytes
                ));
                key_facts.push(format!(
                    "Duplicate physical bytes: {} bytes",
                    s.duplicate_physical_bytes
                ));
                key_facts.push(format!(
                    "Reclaimable duplicate space: {} bytes",
                    s.reclaimable_bytes
                ));

                traceable_metrics.insert("total_files".to_string(), s.total_files.to_string());
                traceable_metrics.insert(
                    "total_physical_bytes".to_string(),
                    s.total_physical_bytes.to_string(),
                );
                traceable_metrics.insert(
                    "reclaimable_bytes".to_string(),
                    s.reclaimable_bytes.to_string(),
                );
            }

            QueryResultPayload::LargestFiles(l) => {
                summary = format!(
                    "Identified {} largest regular files matching query criteria.",
                    l.files.len()
                );
                for f in &l.files {
                    key_facts.push(format!(
                        "{} ({} bytes, fs_object_id: {})",
                        f.path.display(),
                        f.size,
                        f.fs_object_id
                    ));
                }
                traceable_metrics.insert("file_count".to_string(), l.files.len().to_string());
                if let Some(first) = l.files.first() {
                    traceable_metrics
                        .insert("largest_file_bytes".to_string(), first.size.to_string());
                }
            }

            QueryResultPayload::ExactDuplicates(d) => {
                summary = format!(
                    "Found {} duplicate groups across {} physical objects ({} reclaimable bytes).",
                    d.duplicate_group_count, d.total_physical_objects, d.total_reclaimable_bytes
                );
                key_facts.push(format!("Duplicate groups: {}", d.duplicate_group_count));
                key_facts.push(format!(
                    "Total reclaimable duplicate bytes: {}",
                    d.total_reclaimable_bytes
                ));
                for (idx, g) in d.groups.iter().take(5).enumerate() {
                    key_facts.push(format!(
                        "Group {}: {} objects ({} bytes each), {} total paths",
                        idx + 1,
                        g.physical_object_count,
                        g.content_size,
                        g.path_count
                    ));
                }
                traceable_metrics.insert(
                    "duplicate_group_count".to_string(),
                    d.duplicate_group_count.to_string(),
                );
                traceable_metrics.insert(
                    "total_reclaimable_bytes".to_string(),
                    d.total_reclaimable_bytes.to_string(),
                );
            }

            QueryResultPayload::NearDuplicates(s) => {
                summary = format!(
                    "Identified {} near-duplicate similarity clusters for domain '{}' (threshold {}).",
                    s.similarity_group_count, s.domain, s.threshold
                );
                key_facts.push(format!("Domain: {}", s.domain));
                key_facts.push(format!(
                    "Eligible objects evaluated: {}",
                    s.total_eligible_objects
                ));
                key_facts.push(format!("Clusters found: {}", s.similarity_group_count));
                for (idx, g) in s.groups.iter().take(5).enumerate() {
                    key_facts.push(format!(
                        "Cluster {}: {} objects, max Hamming distance {}",
                        idx + 1,
                        g.physical_object_count,
                        g.max_hamming_distance
                    ));
                }
                traceable_metrics.insert(
                    "similarity_group_count".to_string(),
                    s.similarity_group_count.to_string(),
                );
            }

            QueryResultPayload::Projects(p) => {
                summary = format!(
                    "Discovered {} software projects across the indexed filesystem.",
                    p.total_projects
                );
                key_facts.push(format!("Total detected projects: {}", p.total_projects));
                key_facts.push(format!("Total project members: {}", p.total_members));
                for proj in &p.projects {
                    key_facts.push(format!(
                        "{} (Type: {}, Marker: {}, Members: {})",
                        proj.root_path.display(),
                        proj.project_type,
                        proj.marker_file,
                        proj.member_count
                    ));
                }
                traceable_metrics
                    .insert("total_projects".to_string(), p.total_projects.to_string());
                traceable_metrics.insert("total_members".to_string(), p.total_members.to_string());
            }

            QueryResultPayload::ProjectMembers(members) => {
                summary = format!(
                    "Found {} member files belonging to the project.",
                    members.len()
                );
                for m in members.iter().take(10) {
                    key_facts.push(format!(
                        "{} (Role: {:?}, fs_object_id: {})",
                        m.path.display(),
                        m.role,
                        m.fs_object_id
                    ));
                }
                traceable_metrics.insert("member_count".to_string(), members.len().to_string());
            }

            QueryResultPayload::GeneratedArtifacts(a) => {
                summary = format!(
                    "Identified {} classified generated/build artifacts.",
                    a.total_classified
                );
                key_facts.push(format!(
                    "Total classified artifacts: {}",
                    a.total_classified
                ));
                for art in a.classifications.iter().take(10) {
                    key_facts.push(format!(
                        "{} [Category: {}, Rule: {}] - {}",
                        art.path.display(),
                        art.category,
                        art.evidence_rule,
                        art.reason
                    ));
                }
                traceable_metrics.insert(
                    "total_classified".to_string(),
                    a.total_classified.to_string(),
                );
            }

            QueryResultPayload::TemporalHistory(t) => {
                summary = format!(
                    "Retrieved {} temporal filesystem transition events.",
                    t.events.len()
                );
                key_facts.push(format!("Total transition events: {}", t.events.len()));
                for ev in t.events.iter().take(10) {
                    key_facts.push(format!(
                        "Event #{}: {:?} on {} (Scan ID: {})",
                        ev.id,
                        ev.event_type,
                        ev.path.display(),
                        ev.scan_id
                    ));
                }
                traceable_metrics.insert("event_count".to_string(), t.events.len().to_string());
            }

            QueryResultPayload::Relationships(r) => {
                summary = format!(
                    "Resolved {} derived relationships for '{}' (fs_object_id: {}).",
                    r.relationships.len(),
                    r.target_path.display(),
                    r.fs_object_id
                );
                key_facts.push(format!("Target path: {}", r.target_path.display()));
                key_facts.push(format!("Target fs_object_id: {}", r.fs_object_id));
                key_facts.push(format!("Relationship count: {}", r.relationships.len()));
                for rel in r.relationships.iter().take(10) {
                    let target_str = rel
                        .target_path
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| "none".to_string());
                    key_facts.push(format!(
                        "Relationship: {:?} -> {} (Rule: {})",
                        rel.kind, target_str, rel.evidence_rule
                    ));
                }
                traceable_metrics.insert(
                    "relationship_count".to_string(),
                    r.relationships.len().to_string(),
                );
            }

            QueryResultPayload::DirectoryStats(d) => {
                summary = format!(
                    "Computed storage statistics across {} directory subtrees.",
                    d.directories.len()
                );
                for dir_stat in &d.directories {
                    key_facts.push(format!(
                        "{} ({} files, {} physical bytes, {} logical bytes)",
                        dir_stat.directory.display(),
                        dir_stat.file_count,
                        dir_stat.physical_bytes,
                        dir_stat.logical_path_bytes
                    ));
                }
                traceable_metrics.insert(
                    "directory_count".to_string(),
                    d.directories.len().to_string(),
                );
            }

            QueryResultPayload::ExtensionStats(e) => {
                summary = format!(
                    "Computed storage rankings across {} file extensions.",
                    e.extensions.len()
                );
                for ext_stat in &e.extensions {
                    key_facts.push(format!(
                        "Extension '.{}': {} files, {} physical bytes",
                        ext_stat.extension, ext_stat.file_count, ext_stat.physical_bytes
                    ));
                }
                traceable_metrics.insert(
                    "extension_count".to_string(),
                    e.extensions.len().to_string(),
                );
            }

            QueryResultPayload::Empty { message } => {
                summary = "No matching records found in indexed database.".to_string();
                key_facts.push(message.clone());
                traceable_metrics.insert("records_found".to_string(), "0".to_string());
            }

            QueryResultPayload::Recommendations(rec_rep) => {
                summary = format!(
                    "Found {} recommendations (safe candidates: {}, likely safe: {}, review required: {}, do not touch: {}), estimated reclaimable space: {} bytes",
                    rec_rep.total_recommendations,
                    rec_rep.safe_candidate_count,
                    rec_rep.likely_safe_count,
                    rec_rep.review_required_count,
                    rec_rep.do_not_touch_count,
                    rec_rep.total_reclaimable_bytes
                );
                for r in rec_rep.recommendations.iter().take(5) {
                    key_facts.push(format!(
                        "[{}] {} - {} ({} bytes)",
                        r.risk,
                        r.target.display(),
                        r.reason,
                        r.estimated_reclaimable_bytes
                    ));
                }
                traceable_metrics.insert(
                    "total_recommendations".to_string(),
                    rec_rep.total_recommendations.to_string(),
                );
                traceable_metrics.insert(
                    "safe_candidate_count".to_string(),
                    rec_rep.safe_candidate_count.to_string(),
                );
                traceable_metrics.insert(
                    "likely_safe_count".to_string(),
                    rec_rep.likely_safe_count.to_string(),
                );
                traceable_metrics.insert(
                    "review_required_count".to_string(),
                    rec_rep.review_required_count.to_string(),
                );
                traceable_metrics.insert(
                    "do_not_touch_count".to_string(),
                    rec_rep.do_not_touch_count.to_string(),
                );
                traceable_metrics.insert(
                    "total_reclaimable_bytes".to_string(),
                    rec_rep.total_reclaimable_bytes.to_string(),
                );
            }
        }

        Ok(AiExplanation {
            intent: intent.clone(),
            summary,
            key_facts,
            traceable_metrics,
        })
    }
}

/// AI Reasoning & Query Orchestration Engine.
pub struct AiReasoningEngine {
    provider: Box<dyn AiQueryProvider>,
}

impl AiReasoningEngine {
    /// Constructs an AI engine with a custom provider.
    pub fn new(provider: Box<dyn AiQueryProvider>) -> Self {
        Self { provider }
    }

    /// Constructs an AI engine with the default deterministic provider.
    pub fn with_default_provider() -> Self {
        Self {
            provider: Box::new(DeterministicAiProvider::new()),
        }
    }

    /// Full end-to-end reasoning pipeline: Natural Language -> Intent -> Query Execution -> Explanation.
    pub fn query(
        &self,
        conn: &Connection,
        user_prompt: &str,
    ) -> Result<AiQueryResult, AiReasoningError> {
        let intent = self.provider.parse_intent(user_prompt)?;
        intent.validate()?;

        let result = self.execute_intent(conn, &intent)?;
        let explanation = self.provider.explain_result(&intent, &result)?;

        Ok(AiQueryResult {
            prompt: user_prompt.to_string(),
            intent,
            result,
            explanation,
        })
    }

    /// Executes an approved, validated `QueryIntent` exclusively through deterministic Triton APIs.
    pub fn execute_intent(
        &self,
        conn: &Connection,
        intent: &QueryIntent,
    ) -> Result<QueryResultPayload, AiReasoningError> {
        intent.validate()?;

        let limit = intent.limit.unwrap_or(50);

        match intent.query_type {
            IntentQueryType::StorageSummary => {
                let summary = QueryEngine::storage_summary(conn)?;
                Ok(QueryResultPayload::StorageSummary(summary))
            }

            IntentQueryType::LargestFiles => {
                let report = QueryEngine::largest_files(conn, limit)?;
                // Apply post-query filters if specified
                let filtered_files: Vec<_> = report
                    .files
                    .into_iter()
                    .filter(|f| {
                        if let Some(ref scope) = intent.scope_path {
                            if !f.path.starts_with(scope) {
                                return false;
                            }
                        }
                        if let Some(ref sz) = intent.size_filter {
                            if let Some(min) = sz.min_bytes {
                                if f.size < min {
                                    return false;
                                }
                            }
                            if let Some(max) = sz.max_bytes {
                                if f.size > max {
                                    return false;
                                }
                            }
                        }
                        true
                    })
                    .collect();

                Ok(QueryResultPayload::LargestFiles(LargestFilesReport {
                    limit,
                    files: filtered_files,
                }))
            }

            IntentQueryType::DirectoryStats => {
                let report = QueryEngine::directory_statistics(conn, limit)?;
                Ok(QueryResultPayload::DirectoryStats(report))
            }

            IntentQueryType::ExtensionStats => {
                let report = QueryEngine::extension_statistics(conn, limit)?;
                Ok(QueryResultPayload::ExtensionStats(report))
            }

            IntentQueryType::ExactDuplicates => {
                let mut report = DuplicateAnalyzer::analyze(conn)?;
                if let Some(ref scope) = intent.scope_path {
                    report
                        .groups
                        .retain(|g| g.members.iter().any(|m| m.path.starts_with(scope)));
                }
                if let Some(ref sz) = intent.size_filter {
                    if let Some(min) = sz.min_bytes {
                        report.groups.retain(|g| g.content_size >= min);
                    }
                    if let Some(max) = sz.max_bytes {
                        report.groups.retain(|g| g.content_size <= max);
                    }
                }
                report.duplicate_group_count = report.groups.len();
                Ok(QueryResultPayload::ExactDuplicates(report))
            }

            IntentQueryType::NearDuplicates => {
                let domain = intent.similarity_domain.unwrap_or(SimilarityDomain::Image);
                let threshold = intent.similarity_threshold.unwrap_or(10);
                let report =
                    SimilarityAnalyzer::analyze_similarity(conn, domain, threshold, limit)?;
                Ok(QueryResultPayload::NearDuplicates(report))
            }

            IntentQueryType::Projects => {
                let mut report = ProjectAnalyzer::get_projects(conn)?;
                if let Some(ref p_type) = intent.project_type {
                    report
                        .projects
                        .retain(|p| p.project_type.to_lowercase() == p_type.to_lowercase());
                }
                if let Some(ref scope) = intent.scope_path {
                    report.projects.retain(|p| p.root_path.starts_with(scope));
                }
                report.total_projects = report.projects.len();
                report.total_members = report.projects.iter().map(|p| p.member_count).sum();
                Ok(QueryResultPayload::Projects(report))
            }

            IntentQueryType::ProjectMembers => {
                let projects = ProjectAnalyzer::get_projects(conn)?;
                if let Some(ref target_proj) = intent.project_name {
                    if let Some(p) = projects
                        .projects
                        .iter()
                        .find(|p| p.root_path.to_string_lossy().contains(target_proj))
                    {
                        let members = ProjectAnalyzer::get_project_members(conn, p.id)?;
                        return Ok(QueryResultPayload::ProjectMembers(members));
                    }
                } else if let Some(first_p) = projects.projects.first() {
                    let members = ProjectAnalyzer::get_project_members(conn, first_p.id)?;
                    return Ok(QueryResultPayload::ProjectMembers(members));
                }
                Ok(QueryResultPayload::ProjectMembers(Vec::new()))
            }

            IntentQueryType::GeneratedArtifacts => {
                let mut report = ProjectAnalyzer::get_artifact_classifications(conn)?;
                if let Some(ref cat) = intent.artifact_category {
                    report.classifications.retain(|c| c.category == *cat);
                }
                if let Some(ref scope) = intent.scope_path {
                    report.classifications.retain(|c| c.path.starts_with(scope));
                }
                report.total_classified = report.classifications.len();
                Ok(QueryResultPayload::GeneratedArtifacts(report))
            }

            IntentQueryType::TemporalHistory => {
                let path_filter = intent.scope_path.as_ref().and_then(|p| p.to_str());
                let report = TemporalAnalyzer::get_temporal_history(conn, path_filter, limit)?;
                Ok(QueryResultPayload::TemporalHistory(report))
            }

            IntentQueryType::Relationships => {
                let target = match intent.scope_path {
                    Some(ref p) => p.as_path(),
                    None => {
                        return Err(AiReasoningError::ValidationFailed(
                            IntentValidationError::MissingRequiredParameter {
                                query_type: IntentQueryType::Relationships,
                                param: "scope_path",
                            },
                        ));
                    }
                };

                let report = if let Some(ref k) = intent.relationship_kind {
                    RelationshipEngine::query_relationships_filtered(conn, target, Some(&[*k]))?
                } else {
                    RelationshipEngine::query_relationships(conn, target)?
                };

                Ok(QueryResultPayload::Relationships(report))
            }

            IntentQueryType::Recommendations => {
                let filter = triton_core::RecommendationFilter {
                    scope_path: intent.scope_path.clone(),
                    category: intent.recommendation_category,
                    risk: intent.decision_risk,
                    min_confidence: None,
                    limit: intent.limit,
                };
                let report = RecommendationEngine::generate_recommendations(conn, Some(&filter))?;
                Ok(QueryResultPayload::Recommendations(report))
            }
        }
    }
}
