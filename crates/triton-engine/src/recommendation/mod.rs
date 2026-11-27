use crate::analysis::DuplicateAnalyzer;
use crate::index::IndexStoreError;
use crate::project::ProjectAnalyzer;
use crate::similarity::SimilarityAnalyzer;
use rusqlite::Connection;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use triton_core::{
    normalize_path, DecisionRisk, ProjectMemberRole, Recommendation, RecommendationCategory,
    RecommendationConfidence, RecommendationEvidence, RecommendationFilter, RecommendationReport,
    SimilarityDomain,
};

/// Deterministic Recommendation and Decision Engine.
///
/// Converts indexed Triton facts into structured, risk-assessed recommendations
/// without mutating the filesystem or index state.
pub struct RecommendationEngine;

/// Helper structure caching physical object metadata.
#[derive(Debug, Clone)]
struct FsObjectMeta {
    #[allow(dead_code)]
    fs_object_id: u64,
    size: u64,
    mtime_sec: i64,
    paths: Vec<PathBuf>,
}

impl RecommendationEngine {
    /// Generates recommendations across the indexed database with an optional filter.
    pub fn generate_recommendations(
        conn: &Connection,
        filter: Option<&RecommendationFilter>,
    ) -> Result<RecommendationReport, IndexStoreError> {
        let normalized_scope = filter
            .and_then(|f| f.scope_path.as_ref())
            .map(normalize_path);

        // Step 1: Query all physical file objects and paths
        let mut obj_stmt = conn.prepare(
            "SELECT p.fs_object_id, p.raw_path, v.size, v.mtime_sec
             FROM file_paths p
             JOIN file_version_states v ON p.fs_object_id = v.fs_object_id
             WHERE v.is_file = 1
             ORDER BY p.raw_path ASC",
        )?;

        let mut objects_by_id: HashMap<u64, FsObjectMeta> = HashMap::new();
        let mut path_to_obj_id: HashMap<PathBuf, u64> = HashMap::new();

        let rows = obj_stmt.query_map([], |row| {
            let fs_obj_id: i64 = row.get(0)?;
            let raw_path: String = row.get(1)?;
            let size: i64 = row.get(2)?;
            let mtime_sec: i64 = row.get(3)?;
            Ok((
                fs_obj_id as u64,
                PathBuf::from(raw_path),
                size as u64,
                mtime_sec,
            ))
        })?;

        for r in rows {
            let (obj_id, path, size, mtime_sec) = r?;
            path_to_obj_id.insert(path.clone(), obj_id);
            let entry = objects_by_id.entry(obj_id).or_insert_with(|| FsObjectMeta {
                fs_object_id: obj_id,
                size,
                mtime_sec,
                paths: Vec::new(),
            });
            entry.paths.push(path);
        }

        // If scope is provided and no files exist in scope, return empty report immediately
        if let Some(ref scope) = normalized_scope {
            let any_in_scope = path_to_obj_id.keys().any(|p| p.starts_with(scope));
            if !any_in_scope {
                return Ok(RecommendationReport::default());
            }
        }

        // Step 2: Query Project Membership
        let mut pm_stmt = conn.prepare(
            "SELECT p.raw_path, m.role, pr.project_type
             FROM project_members m
             JOIN file_paths p ON m.path_id = p.id
             JOIN projects pr ON m.project_id = pr.id",
        )?;

        let mut project_membership: HashMap<PathBuf, (ProjectMemberRole, String)> = HashMap::new();
        let pm_rows = pm_stmt.query_map([], |row| {
            let raw_path: String = row.get(0)?;
            let role_str: String = row.get(1)?;
            let proj_type: String = row.get(2)?;
            let role = role_str
                .parse::<ProjectMemberRole>()
                .unwrap_or(ProjectMemberRole::Source);
            Ok((PathBuf::from(raw_path), (role, proj_type)))
        })?;
        for r in pm_rows {
            let (path, info) = r?;
            project_membership.insert(path, info);
        }

        // Step 3: Query Artifact Classifications
        let artifact_report = ProjectAnalyzer::get_artifact_classifications(conn)?;
        let mut artifact_by_obj: HashMap<u64, (String, String, String)> = HashMap::new();
        for art in artifact_report.classifications {
            artifact_by_obj.insert(
                art.fs_object_id,
                (art.category, art.evidence_rule, art.reason),
            );
        }

        // Step 4: Query Exact Duplicate Groups
        let dup_report = DuplicateAnalyzer::analyze(conn)?;

        // Recommendations map: target_path -> Recommendation (ensures at most 1 primary rec per path)
        let mut recommendations_by_path: HashMap<PathBuf, Recommendation> = HashMap::new();

        // 4A. Evaluate Exact Duplicates
        for group in &dup_report.groups {
            if group.members.len() < 2 {
                continue;
            }

            // Deterministically select the canonical preserved member
            let mut scored_members: Vec<(&triton_core::DuplicateMember, i32)> = group
                .members
                .iter()
                .map(|m| {
                    let mut score = 100i32;

                    // Sensitive path must never be deleted
                    if Self::is_sensitive_path(&m.path) {
                        score += 10000;
                    }

                    // Project source/configuration role has high preservation priority
                    if let Some((role, _)) = project_membership.get(&m.path) {
                        match role {
                            ProjectMemberRole::Source => score += 5000,
                            ProjectMemberRole::Configuration => score += 4000,
                            ProjectMemberRole::Documentation => score += 1000,
                            ProjectMemberRole::Asset => score += 800,
                            ProjectMemberRole::Generated => score -= 500,
                            ProjectMemberRole::Dependency => score -= 500,
                        }
                    }

                    // Artifact directory penalizes preservation
                    if artifact_by_obj.contains_key(&m.fs_object_id) {
                        score -= 500;
                    }
                    let path_str = m.path.to_string_lossy().replace('\\', "/");
                    if path_str.contains("/target/")
                        || path_str.contains("/node_modules/")
                        || path_str.contains("/__pycache__/")
                        || path_str.contains("/.cache/")
                    {
                        score -= 500;
                    }
                    if path_str.contains("/Downloads/")
                        || path_str.contains("/tmp/")
                        || path_str.contains("copy")
                    {
                        score -= 200;
                    }

                    (m, score)
                })
                .collect();

            // Pick highest score; tie-breaker: shortest path string, then path ASC
            scored_members.sort_by(|a, b| {
                b.1.cmp(&a.1)
                    .then_with(|| a.0.path.as_os_str().len().cmp(&b.0.path.as_os_str().len()))
                    .then_with(|| a.0.path.cmp(&b.0.path))
            });

            let preserved = scored_members[0].0;

            // Mark candidate duplicates for cleanup / review
            for &(cand, _) in &scored_members[1..] {
                // If candidate is a hardlink of preserved object (same physical object)
                let is_same_physical_object = cand.fs_object_id == preserved.fs_object_id;

                let mut facts = Vec::new();
                facts.push(format!(
                    "Exact duplicate of preserved file '{}'",
                    preserved.path.display()
                ));
                facts.push(format!(
                    "Duplicate content fingerprint: {}",
                    group.content_fingerprint.to_hex()
                ));
                facts.push(format!(
                    "Total duplicate group copies: {}",
                    group.path_count
                ));

                let (risk, confidence, reason, reclaimable_bytes) = if is_same_physical_object {
                    facts.push(
                        "Candidate shares physical inode (hardlink) with preserved file; unlinking this path alone will not reclaim physical disk storage".to_string(),
                    );
                    (
                        DecisionRisk::ReviewRequired,
                        RecommendationConfidence::High,
                        format!(
                            "Hardlink copy of preserved file '{}'; removing this path does not reclaim physical disk space",
                            preserved.path.display()
                        ),
                        0u64,
                    )
                } else if Self::is_sensitive_path(&cand.path) {
                    facts.push(
                        "Path is marked as sensitive project or version control file".to_string(),
                    );
                    (
                        DecisionRisk::DoNotTouch,
                        RecommendationConfidence::High,
                        format!(
                            "Exact duplicate of '{}', but path is sensitive project/configuration file; do not remove",
                            preserved.path.display()
                        ),
                        0u64,
                    )
                } else if let Some((role, _)) = project_membership.get(&cand.path) {
                    match role {
                        ProjectMemberRole::Source | ProjectMemberRole::Configuration => {
                            facts.push(format!("Candidate has project member role: {role}"));
                            (
                                DecisionRisk::ReviewRequired,
                                RecommendationConfidence::High,
                                format!(
                                    "Exact duplicate of '{}', but candidate is an active project source/config file; manual developer review required",
                                    preserved.path.display()
                                ),
                                if cand.is_hardlink { 0 } else { group.content_size },
                            )
                        }
                        ProjectMemberRole::Generated | ProjectMemberRole::Dependency => {
                            facts.push(format!("Candidate has project member role: {role}"));
                            (
                                DecisionRisk::SafeCandidate,
                                RecommendationConfidence::High,
                                format!(
                                    "Exact duplicate of preserved file '{}', located in generated/dependency project directory",
                                    preserved.path.display()
                                ),
                                if cand.is_hardlink { 0 } else { group.content_size },
                            )
                        }
                        _ => {
                            (
                                DecisionRisk::ReviewRequired,
                                RecommendationConfidence::Medium,
                                format!(
                                    "Exact duplicate of '{}'; manual review required to select which copy to retain",
                                    preserved.path.display()
                                ),
                                if cand.is_hardlink { 0 } else { group.content_size },
                            )
                        }
                    }
                } else if artifact_by_obj.contains_key(&cand.fs_object_id) {
                    facts.push(
                        "Candidate is classified as a generated build or cache artifact"
                            .to_string(),
                    );
                    (
                        DecisionRisk::SafeCandidate,
                        RecommendationConfidence::High,
                        format!(
                            "Exact duplicate of preserved file '{}', located in generated build/cache directory",
                            preserved.path.display()
                        ),
                        if cand.is_hardlink { 0 } else { group.content_size },
                    )
                } else {
                    let cand_str = cand.path.to_string_lossy().replace('\\', "/");
                    if cand_str.contains("/Downloads/")
                        || cand_str.contains("/tmp/")
                        || cand_str.contains("copy")
                    {
                        facts.push(
                            "Candidate path is in temporary, download, or copy directory"
                                .to_string(),
                        );
                        (
                            DecisionRisk::LikelySafe,
                            RecommendationConfidence::High,
                            format!(
                                "Exact duplicate of primary file '{}' in temporary/download location",
                                preserved.path.display()
                            ),
                            if cand.is_hardlink { 0 } else { group.content_size },
                        )
                    } else {
                        (
                            DecisionRisk::ReviewRequired,
                            RecommendationConfidence::Medium,
                            format!(
                                "Exact duplicate of '{}'; user review required to choose which copy to retain",
                                preserved.path.display()
                            ),
                            if cand.is_hardlink { 0 } else { group.content_size },
                        )
                    }
                };

                let evidence = RecommendationEvidence {
                    fs_object_id: cand.fs_object_id,
                    file_size: group.content_size,
                    is_hardlink: cand.is_hardlink,
                    duplicate_hash: Some(group.content_fingerprint.to_hex()),
                    duplicate_copies: Some(group.path_count),
                    preserved_path: Some(preserved.path.clone()),
                    artifact_category: artifact_by_obj.get(&cand.fs_object_id).map(|a| a.0.clone()),
                    artifact_rule: artifact_by_obj.get(&cand.fs_object_id).map(|a| a.1.clone()),
                    project_type: project_membership.get(&cand.path).map(|p| p.1.clone()),
                    project_role: project_membership.get(&cand.path).map(|p| p.0.to_string()),
                    facts,
                    ..Default::default()
                };

                recommendations_by_path.insert(
                    cand.path.clone(),
                    Recommendation {
                        target: cand.path.clone(),
                        category: RecommendationCategory::ExactDuplicate,
                        reason,
                        evidence,
                        estimated_reclaimable_bytes: reclaimable_bytes,
                        confidence,
                        risk,
                    },
                );
            }
        }

        // 4B. Evaluate Generated Artifacts
        for (obj_id, (category, rule, reason_text)) in &artifact_by_obj {
            if let Some(meta) = objects_by_id.get(obj_id) {
                for path in &meta.paths {
                    if recommendations_by_path.contains_key(path) {
                        // Already covered by exact duplicate; enrich facts
                        if let Some(existing) = recommendations_by_path.get_mut(path) {
                            existing.evidence.artifact_category = Some(category.clone());
                            existing.evidence.artifact_rule = Some(rule.clone());
                            existing.evidence.facts.push(format!(
                                "Also matches generated artifact rule '{rule}': {reason_text}"
                            ));
                        }
                        continue;
                    }

                    let is_hardlink = meta.paths.len() > 1;
                    let mut facts = Vec::new();
                    facts.push(format!(
                        "Classified as generated artifact '{category}' by rule '{rule}'"
                    ));
                    facts.push(format!("Evidence rationale: {reason_text}"));

                    let (risk, confidence, reclaimable) = if Self::is_sensitive_path(path) {
                        facts.push(
                            "Target path is marked as protected project/version control file"
                                .to_string(),
                        );
                        (
                            DecisionRisk::DoNotTouch,
                            RecommendationConfidence::High,
                            0u64,
                        )
                    } else {
                        match category.as_str() {
                            "pycache" | "cache_dir" => (
                                DecisionRisk::SafeCandidate,
                                RecommendationConfidence::High,
                                if is_hardlink { 0 } else { meta.size },
                            ),
                            "cargo_target" | "build_dist" => (
                                DecisionRisk::LikelySafe,
                                RecommendationConfidence::High,
                                if is_hardlink { 0 } else { meta.size },
                            ),
                            "node_modules" => (
                                DecisionRisk::LikelySafe,
                                RecommendationConfidence::Medium,
                                if is_hardlink { 0 } else { meta.size },
                            ),
                            "compiled_binary" => (
                                DecisionRisk::ReviewRequired,
                                RecommendationConfidence::Medium,
                                if is_hardlink { 0 } else { meta.size },
                            ),
                            _ => (
                                DecisionRisk::ReviewRequired,
                                RecommendationConfidence::Low,
                                if is_hardlink { 0 } else { meta.size },
                            ),
                        }
                    };

                    let evidence = RecommendationEvidence {
                        fs_object_id: *obj_id,
                        file_size: meta.size,
                        is_hardlink,
                        artifact_category: Some(category.clone()),
                        artifact_rule: Some(rule.clone()),
                        project_type: project_membership.get(path).map(|p| p.1.clone()),
                        project_role: project_membership.get(path).map(|p| p.0.to_string()),
                        facts,
                        ..Default::default()
                    };

                    recommendations_by_path.insert(
                        path.clone(),
                        Recommendation {
                            target: path.clone(),
                            category: RecommendationCategory::GeneratedArtifact,
                            reason: format!(
                                "Generated build/cache artifact matching rule '{rule}': {reason_text}"
                            ),
                            evidence,
                            estimated_reclaimable_bytes: reclaimable,
                            confidence,
                            risk,
                        },
                    );
                }
            }
        }

        // 4C. Evaluate Near-Duplicate Similarity Groups
        for domain in [SimilarityDomain::Image, SimilarityDomain::Text] {
            if let Ok(sim_report) = SimilarityAnalyzer::analyze_similarity(conn, domain, 10, 1000) {
                for group in sim_report.groups {
                    for member in group.members {
                        if let Some(meta) = objects_by_id.get(&member.fs_object_id) {
                            for path in &meta.paths {
                                if recommendations_by_path.contains_key(path) {
                                    continue;
                                }

                                let mut facts = Vec::new();
                                facts.push(format!(
                                    "Clustered into near-duplicate group '{}' ({:?} domain)",
                                    group.group_id, domain
                                ));
                                facts.push(format!(
                                    "Hamming distance from representative cluster: {}",
                                    member.hamming_distance
                                ));
                                facts.push(
                                    "Similarity indicates perceptual/content resemblance but not interchangeability".to_string(),
                                );

                                let evidence = RecommendationEvidence {
                                    fs_object_id: member.fs_object_id,
                                    file_size: meta.size,
                                    is_hardlink: meta.paths.len() > 1,
                                    similarity_group_id: Some(group.group_id.clone()),
                                    similarity_distance: Some(member.hamming_distance),
                                    facts,
                                    ..Default::default()
                                };

                                recommendations_by_path.insert(
                                    path.clone(),
                                    Recommendation {
                                        target: path.clone(),
                                        category: RecommendationCategory::NearDuplicate,
                                        reason: format!(
                                            "Near-duplicate candidate (distance: {}); manual review required to confirm interchangeability",
                                            member.hamming_distance
                                        ),
                                        evidence,
                                        estimated_reclaimable_bytes: 0, // Never guess reclaimable bytes for near-duplicates
                                        confidence: RecommendationConfidence::Medium,
                                        risk: DecisionRisk::ReviewRequired,
                                    },
                                );
                            }
                        }
                    }
                }
            }
        }

        // 4D. Evaluate Important Files (Sensitive, Large, Old)
        for (obj_id, meta) in &objects_by_id {
            for path in &meta.paths {
                if recommendations_by_path.contains_key(path) {
                    continue;
                }

                // 1. Sensitive / Project Control Files
                if Self::is_sensitive_path(path) {
                    let facts = vec![
                        "Critical project configuration or repository control file".to_string()
                    ];

                    let evidence = RecommendationEvidence {
                        fs_object_id: *obj_id,
                        file_size: meta.size,
                        is_hardlink: meta.paths.len() > 1,
                        project_type: project_membership.get(path).map(|p| p.1.clone()),
                        project_role: project_membership.get(path).map(|p| p.0.to_string()),
                        facts,
                        ..Default::default()
                    };

                    recommendations_by_path.insert(
                        path.clone(),
                        Recommendation {
                            target: path.clone(),
                            category: RecommendationCategory::ImportantFile,
                            reason: "Critical project or version control file; must not be removed"
                                .to_string(),
                            evidence,
                            estimated_reclaimable_bytes: 0,
                            confidence: RecommendationConfidence::High,
                            risk: DecisionRisk::DoNotTouch,
                        },
                    );
                    continue;
                }

                // 2. Project Source / Configuration files
                if let Some((role, proj_type)) = project_membership.get(path) {
                    if *role == ProjectMemberRole::Source
                        || *role == ProjectMemberRole::Configuration
                    {
                        let mut facts = Vec::new();
                        facts.push(format!(
                            "Project member role '{role}' in '{proj_type}' project"
                        ));

                        let evidence = RecommendationEvidence {
                            fs_object_id: *obj_id,
                            file_size: meta.size,
                            is_hardlink: meta.paths.len() > 1,
                            project_type: Some(proj_type.clone()),
                            project_role: Some(role.to_string()),
                            facts,
                            ..Default::default()
                        };

                        recommendations_by_path.insert(
                            path.clone(),
                            Recommendation {
                                target: path.clone(),
                                category: RecommendationCategory::ImportantFile,
                                reason: format!(
                                    "Project {role} file in {proj_type}; required for project compilation/operation"
                                ),
                                evidence,
                                estimated_reclaimable_bytes: 0,
                                confidence: RecommendationConfidence::High,
                                risk: DecisionRisk::DoNotTouch,
                            },
                        );
                        continue;
                    }
                }

                // 3. Very Large Files (> 50 MB) without other evidence
                if meta.size >= 50 * 1024 * 1024 {
                    let mut facts = Vec::new();
                    facts.push(format!("File size is {} bytes (>= 50 MB)", meta.size));
                    facts.push(
                        "No duplicate or generated artifact classification exists for this file"
                            .to_string(),
                    );

                    let evidence = RecommendationEvidence {
                        fs_object_id: *obj_id,
                        file_size: meta.size,
                        is_hardlink: meta.paths.len() > 1,
                        facts,
                        ..Default::default()
                    };

                    recommendations_by_path.insert(
                        path.clone(),
                        Recommendation {
                            target: path.clone(),
                            category: RecommendationCategory::ImportantFile,
                            reason: format!(
                                "Large file ({} bytes); file size alone does not imply safe cleanup or dispensability",
                                meta.size
                            ),
                            evidence,
                            estimated_reclaimable_bytes: 0,
                            confidence: RecommendationConfidence::High,
                            risk: DecisionRisk::DoNotTouch,
                        },
                    );
                    continue;
                }

                // 4. Very Old Files (mtime > 365 days ago) without other evidence
                let now_ts = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs() as i64)
                    .unwrap_or(0);
                let age_sec = now_ts.saturating_sub(meta.mtime_sec);
                if age_sec >= 365 * 86400 {
                    let mut facts = Vec::new();
                    facts.push(format!(
                        "File modification age is {} days (>= 365 days)",
                        age_sec / 86400
                    ));
                    facts.push(
                        "No duplicate or generated artifact classification exists for this file"
                            .to_string(),
                    );

                    let evidence = RecommendationEvidence {
                        fs_object_id: *obj_id,
                        file_size: meta.size,
                        is_hardlink: meta.paths.len() > 1,
                        facts,
                        ..Default::default()
                    };

                    recommendations_by_path.insert(
                        path.clone(),
                        Recommendation {
                            target: path.clone(),
                            category: RecommendationCategory::ImportantFile,
                            reason: "Historical file; age alone does not imply safe cleanup or dispensability".to_string(),
                            evidence,
                            estimated_reclaimable_bytes: 0,
                            confidence: RecommendationConfidence::High,
                            risk: DecisionRisk::DoNotTouch,
                        },
                    );
                }
            }
        }

        // Step 5: Filter Recommendations
        let mut filtered: Vec<Recommendation> = recommendations_by_path
            .into_values()
            .filter(|r| {
                if let Some(ref scope) = normalized_scope {
                    if !r.target.starts_with(scope) {
                        return false;
                    }
                }
                if let Some(f) = filter {
                    if let Some(ref cat) = f.category {
                        if r.category != *cat {
                            return false;
                        }
                    }
                    if let Some(ref risk) = f.risk {
                        if r.risk != *risk {
                            return false;
                        }
                    }
                    if let Some(ref min_conf) = f.min_confidence {
                        if r.confidence < *min_conf {
                            return false;
                        }
                    }
                }
                true
            })
            .collect();

        // Step 6: Deterministic Ordering
        // Priority: risk (SafeCandidate -> LikelySafe -> ReviewRequired -> DoNotTouch),
        // then estimated_reclaimable_bytes DESC, then target path ASC, then category ASC
        fn risk_rank(risk: DecisionRisk) -> u8 {
            match risk {
                DecisionRisk::SafeCandidate => 0,
                DecisionRisk::LikelySafe => 1,
                DecisionRisk::ReviewRequired => 2,
                DecisionRisk::DoNotTouch => 3,
            }
        }

        fn category_rank(cat: RecommendationCategory) -> u8 {
            match cat {
                RecommendationCategory::ExactDuplicate => 0,
                RecommendationCategory::GeneratedArtifact => 1,
                RecommendationCategory::NearDuplicate => 2,
                RecommendationCategory::ImportantFile => 3,
            }
        }

        filtered.sort_by(|a, b| {
            risk_rank(a.risk)
                .cmp(&risk_rank(b.risk))
                .then_with(|| {
                    b.estimated_reclaimable_bytes
                        .cmp(&a.estimated_reclaimable_bytes)
                })
                .then_with(|| a.target.cmp(&b.target))
                .then_with(|| category_rank(a.category).cmp(&category_rank(b.category)))
        });

        if let Some(limit) = filter.and_then(|f| f.limit) {
            filtered.truncate(limit);
        }

        // Step 7: Calculate Total Reclaimable Bytes without Double-Counting
        // Each physical fs_object_id can contribute at most once.
        let mut accounted_fs_objects: HashSet<u64> = HashSet::new();
        let mut total_reclaimable_bytes = 0u64;

        for r in &filtered {
            // Only consider actionable candidates that have positive reclaimable bytes
            if (r.risk == DecisionRisk::SafeCandidate || r.risk == DecisionRisk::LikelySafe)
                && r.estimated_reclaimable_bytes > 0
            {
                let obj_id = r.evidence.fs_object_id;
                if !accounted_fs_objects.contains(&obj_id) {
                    accounted_fs_objects.insert(obj_id);
                    total_reclaimable_bytes += r.estimated_reclaimable_bytes;
                }
            }
        }

        let total_recommendations = filtered.len();
        let safe_candidate_count = filtered
            .iter()
            .filter(|r| r.risk == DecisionRisk::SafeCandidate)
            .count();
        let likely_safe_count = filtered
            .iter()
            .filter(|r| r.risk == DecisionRisk::LikelySafe)
            .count();
        let review_required_count = filtered
            .iter()
            .filter(|r| r.risk == DecisionRisk::ReviewRequired)
            .count();
        let do_not_touch_count = filtered
            .iter()
            .filter(|r| r.risk == DecisionRisk::DoNotTouch)
            .count();

        Ok(RecommendationReport {
            total_recommendations,
            safe_candidate_count,
            likely_safe_count,
            review_required_count,
            do_not_touch_count,
            total_reclaimable_bytes,
            recommendations: filtered,
        })
    }

    /// Convenience: Generates recommendations for an optional scope path.
    pub fn recommendations_for_scope(
        conn: &Connection,
        scope: Option<&Path>,
    ) -> Result<RecommendationReport, IndexStoreError> {
        let filter = scope.map(|s| RecommendationFilter {
            scope_path: Some(s.to_path_buf()),
            ..Default::default()
        });
        Self::generate_recommendations(conn, filter.as_ref())
    }

    /// Convenience: Generates recommendations filtered by category and/or risk.
    pub fn recommendations_filtered(
        conn: &Connection,
        category: Option<RecommendationCategory>,
        risk: Option<DecisionRisk>,
    ) -> Result<RecommendationReport, IndexStoreError> {
        let filter = RecommendationFilter {
            category,
            risk,
            ..Default::default()
        };
        Self::generate_recommendations(conn, Some(&filter))
    }

    /// Checks if a file path is a sensitive or protected repository/system file.
    pub fn is_sensitive_path(path: &Path) -> bool {
        let path_str = path.to_string_lossy().replace('\\', "/");
        if path_str.contains("/.git/") || path_str.ends_with("/.git") || path_str == ".git" {
            return true;
        }
        if let Some(filename) = path.file_name().and_then(|f| f.to_str()) {
            let fl = filename.to_lowercase();
            if fl == "cargo.toml"
                || fl == "package.json"
                || fl == "pyproject.toml"
                || fl == "requirements.txt"
                || fl == "go.mod"
                || fl == "pom.xml"
                || fl == "build.gradle"
                || fl == "build.gradle.kts"
                || fl == "cmakelists.txt"
                || fl == "makefile"
                || fl == ".env"
                || fl == ".gitignore"
                || fl.ends_with(".pem")
                || fl.ends_with(".key")
                || fl.ends_with(".sqlite")
                || fl.ends_with(".db")
                || fl == "id_rsa"
                || fl == "id_ed25519"
            {
                return true;
            }
        }
        false
    }
}
