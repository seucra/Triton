use crate::index::IndexStoreError;
use rusqlite::{params, Connection};
use std::collections::{BTreeMap, HashMap};
use std::path::{Component, Path, PathBuf};
use triton_core::{
    ArtifactClassification, ArtifactClassificationReport, ProjectDetectionReport, ProjectInfo,
    ProjectMember, ProjectMemberRole,
};

/// Deterministic Project Intelligence & Artifact Classification Subsystem.
pub struct ProjectAnalyzer;

/// Marker definition for deterministic project root detection.
struct MarkerDef {
    marker: &'static str,
    project_type: &'static str,
    priority: usize,
}

const PROJECT_MARKERS: &[MarkerDef] = &[
    MarkerDef {
        marker: "Cargo.toml",
        project_type: "Rust/Cargo",
        priority: 1,
    },
    MarkerDef {
        marker: "package.json",
        project_type: "Node.js/JavaScript/TypeScript",
        priority: 2,
    },
    MarkerDef {
        marker: "pyproject.toml",
        project_type: "Python",
        priority: 3,
    },
    MarkerDef {
        marker: "requirements.txt",
        project_type: "Python",
        priority: 4,
    },
    MarkerDef {
        marker: "go.mod",
        project_type: "Go",
        priority: 5,
    },
    MarkerDef {
        marker: "pom.xml",
        project_type: "Maven/Java",
        priority: 6,
    },
    MarkerDef {
        marker: "build.gradle.kts",
        project_type: "Gradle",
        priority: 7,
    },
    MarkerDef {
        marker: "build.gradle",
        project_type: "Gradle",
        priority: 8,
    },
    MarkerDef {
        marker: "CMakeLists.txt",
        project_type: "C/C++",
        priority: 9,
    },
    MarkerDef {
        marker: "Makefile",
        project_type: "Make",
        priority: 10,
    },
    MarkerDef {
        marker: ".git",
        project_type: "Git project root",
        priority: 11,
    },
];

#[derive(Debug, Clone)]
struct DetectedProjectCandidate {
    project_type: String,
    marker_file: String,
    priority: usize,
}

#[derive(Debug, Clone)]
struct PathRecord {
    path_id: i64,
    fs_object_id: i64,
    raw_path: PathBuf,
    filename: String,
    parent_dir: PathBuf,
    is_file: bool,
}

impl ProjectAnalyzer {
    /// Maps a marker filename to its project type and priority.
    pub fn marker_info(marker_name: &str) -> Option<(&'static str, &'static str, usize)> {
        PROJECT_MARKERS
            .iter()
            .find(|m| m.marker == marker_name)
            .map(|m| (m.marker, m.project_type, m.priority))
    }

    /// Evaluates deterministic member role inference based on filesystem facts.
    pub fn infer_member_role(path: &Path) -> ProjectMemberRole {
        let path_str = path.to_string_lossy().to_lowercase();
        let filename = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        let filename_lower = filename.to_lowercase();
        let ext = path
            .extension()
            .map(|e| e.to_string_lossy().to_lowercase())
            .unwrap_or_default();

        let components: Vec<String> = path
            .components()
            .filter_map(|c| match c {
                Component::Normal(p) => Some(p.to_string_lossy().to_lowercase()),
                _ => None,
            })
            .collect();

        // 1. Dependency Role
        if components.iter().any(|c| {
            c == "node_modules"
                || c == "vendor"
                || c == "third_party"
                || c == "packages"
                || c == ".pnpm"
                || c == "pods"
        }) || path_str.replace('\\', "/").contains("/.cargo/vendor/")
        {
            return ProjectMemberRole::Dependency;
        }

        // 2. Generated Role
        let is_in_build_dir = components.iter().enumerate().any(|(i, c)| {
            // "build" as a directory component (not the leaf file if it's build.rs / build.gradle)
            if c == "build" && i < components.len() - 1 {
                return true;
            }
            c == "target"
                || c == "__pycache__"
                || c == "dist"
                || c == ".cache"
                || c == ".next"
                || c == "coverage"
                || c == ".turbo"
                || c == "out"
        });

        if is_in_build_dir {
            return ProjectMemberRole::Generated;
        }

        if matches!(
            ext.as_str(),
            "pyc" | "o" | "class" | "so" | "dylib" | "dll" | "exe" | "a"
        ) || filename_lower.ends_with(".min.js")
            || filename_lower.ends_with(".min.css")
        {
            return ProjectMemberRole::Generated;
        }

        // 3. Documentation Role
        let is_in_docs_dir = components.iter().any(|c| {
            c == "docs" || c == "doc" || c == "documentation" || c == "manual" || c == "guides"
        });

        if is_in_docs_dir {
            return ProjectMemberRole::Documentation;
        }

        let is_doc_filename = matches!(
            filename_lower.as_str(),
            "readme"
                | "readme.md"
                | "readme.txt"
                | "readme.rst"
                | "license"
                | "license.md"
                | "license.txt"
                | "license-mit"
                | "license-apache"
                | "copying"
                | "notice"
                | "patents"
                | "authors"
                | "contributors"
                | "contributing"
                | "contributing.md"
                | "changelog"
                | "changelog.md"
                | "changes"
                | "changes.md"
                | "history.md"
                | "architecture.md"
                | "security.md"
                | "code_of_conduct.md"
        );

        if is_doc_filename
            || matches!(
                ext.as_str(),
                "md" | "markdown" | "rst" | "adoc" | "pdf" | "epub"
            )
        {
            return ProjectMemberRole::Documentation;
        }

        // 4. Configuration Role
        let is_config_filename = matches!(
            filename.as_str(),
            "Cargo.toml"
                | "Cargo.lock"
                | "package.json"
                | "package-lock.json"
                | "yarn.lock"
                | "pnpm-lock.yaml"
                | "pyproject.toml"
                | "requirements.txt"
                | "Pipfile"
                | "Pipfile.lock"
                | "setup.py"
                | "setup.cfg"
                | "tox.ini"
                | "CMakeLists.txt"
                | "Makefile"
                | "Makefile.am"
                | "Makefile.in"
                | "go.mod"
                | "go.sum"
                | "go.work"
                | "pom.xml"
                | "build.gradle"
                | "build.gradle.kts"
                | "settings.gradle"
                | "settings.gradle.kts"
                | "gradle.properties"
                | "Dockerfile"
                | "docker-compose.yml"
                | "docker-compose.yaml"
                | "Containerfile"
                | "Vagrantfile"
                | "Procfile"
                | "tsconfig.json"
                | "jsconfig.json"
                | "webpack.config.js"
                | "vite.config.js"
                | "vite.config.ts"
                | "rollup.config.js"
                | "babel.config.json"
                | ".eslintrc"
                | ".eslintrc.json"
                | ".eslintrc.js"
                | ".prettierrc"
                | ".prettierrc.json"
                | ".editorconfig"
                | ".gitignore"
                | ".gitattributes"
                | ".gitmodules"
                | ".env"
                | ".env.example"
                | ".env.local"
        ) || filename_lower.starts_with(".env");

        if is_config_filename
            || matches!(
                ext.as_str(),
                "toml" | "yaml" | "yml" | "ini" | "conf" | "config" | "env" | "properties"
            )
        {
            return ProjectMemberRole::Configuration;
        }

        // 5. Asset Role
        let is_in_assets_dir = components.iter().any(|c| {
            c == "assets"
                || c == "static"
                || c == "public"
                || c == "media"
                || c == "images"
                || c == "fonts"
                || c == "icons"
        });

        if is_in_assets_dir
            || matches!(
                ext.as_str(),
                "png"
                    | "jpg"
                    | "jpeg"
                    | "gif"
                    | "svg"
                    | "webp"
                    | "ico"
                    | "bmp"
                    | "tiff"
                    | "mp3"
                    | "wav"
                    | "flac"
                    | "ogg"
                    | "aac"
                    | "m4a"
                    | "mp4"
                    | "mkv"
                    | "avi"
                    | "webm"
                    | "mov"
                    | "ttf"
                    | "otf"
                    | "woff"
                    | "woff2"
                    | "eot"
                    | "glb"
                    | "gltf"
            )
        {
            return ProjectMemberRole::Asset;
        }

        // 6. Source Role
        if matches!(
            ext.as_str(),
            "rs" | "py"
                | "js"
                | "ts"
                | "jsx"
                | "tsx"
                | "c"
                | "cpp"
                | "cc"
                | "cxx"
                | "h"
                | "hpp"
                | "go"
                | "java"
                | "kt"
                | "kts"
                | "rb"
                | "php"
                | "cs"
                | "sh"
                | "bash"
                | "zsh"
                | "swift"
                | "m"
                | "scala"
                | "lua"
                | "r"
                | "sql"
                | "html"
                | "css"
                | "scss"
                | "sass"
                | "less"
                | "vue"
                | "svelte"
                | "graphql"
                | "proto"
        ) || filename == "build.rs"
        {
            return ProjectMemberRole::Source;
        }

        // Default fallback for any remaining file in a project
        ProjectMemberRole::Source
    }

    /// Classifies whether a physical filesystem path represents a generated or build artifact.
    /// Returns `Some((category, evidence_rule, reason))` if classified, or `None` if regular file.
    pub fn classify_artifact(path: &Path) -> Option<(String, String, String)> {
        let filename = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        let filename_lower = filename.to_lowercase();
        let ext = path
            .extension()
            .map(|e| e.to_string_lossy().to_lowercase())
            .unwrap_or_default();

        let components: Vec<String> = path
            .components()
            .filter_map(|c| match c {
                Component::Normal(p) => Some(p.to_string_lossy().to_lowercase()),
                _ => None,
            })
            .collect();

        // 1. Cargo target/ directory
        if components.iter().any(|c| c == "target") {
            return Some((
                "cargo_target".to_string(),
                "cargo_target_dir".to_string(),
                "Path is located inside Cargo target/ build directory".to_string(),
            ));
        }

        // 2. node_modules/ directory
        if components.iter().any(|c| c == "node_modules") {
            return Some((
                "node_modules".to_string(),
                "node_modules_dir".to_string(),
                "Path is located inside node_modules/ dependency directory".to_string(),
            ));
        }

        // 3. __pycache__/ directory
        if components.iter().any(|c| c == "__pycache__") {
            return Some((
                "pycache".to_string(),
                "pycache_dir".to_string(),
                "Path is located inside Python __pycache__/ bytecode directory".to_string(),
            ));
        }

        // 4. build/ or dist/ directory
        let is_build_dist_dir = components
            .iter()
            .enumerate()
            .any(|(i, c)| (c == "build" && i < components.len() - 1) || c == "dist" || c == "out");
        if is_build_dist_dir {
            return Some((
                "build_dist".to_string(),
                "build_dist_dir".to_string(),
                "Path is located inside build/ or dist/ directory".to_string(),
            ));
        }

        // 5. .cache/ directory
        if components.iter().any(|c| c == ".cache") {
            return Some((
                "cache_dir".to_string(),
                "cache_dir".to_string(),
                "Path is located inside .cache/ directory".to_string(),
            ));
        }

        // 6. Compiled binary / bytecode file extension
        if matches!(
            ext.as_str(),
            "pyc" | "class" | "o" | "so" | "dylib" | "dll" | "exe" | "a"
        ) {
            return Some((
                "compiled_binary".to_string(),
                "compiled_binary_extension".to_string(),
                "File extension indicates compiled binary or bytecode".to_string(),
            ));
        }

        // 7. Minified web asset
        if filename_lower.ends_with(".min.js") || filename_lower.ends_with(".min.css") {
            return Some((
                "minified_asset".to_string(),
                "minified_asset".to_string(),
                "Filename pattern indicates minified web asset".to_string(),
            ));
        }

        None
    }

    /// Evaluates and detects all project roots and project member assignments from the database facts,
    /// and persists them idempotently into `projects`, `project_members`, and `file_artifact_classifications`.
    pub fn analyze_and_persist(
        conn: &mut Connection,
        scan_id: &str,
    ) -> Result<(), IndexStoreError> {
        // Step 1: Query all observed file paths in this scan
        let mut paths_stmt = conn.prepare(
            "SELECT p.id, p.fs_object_id, p.raw_path, p.filename, p.parent_dir, v.is_file
             FROM scan_observations o
             JOIN file_paths p ON o.path_id = p.id
             JOIN file_version_states v ON p.fs_object_id = v.fs_object_id
             WHERE o.scan_id = ?
             ORDER BY p.raw_path ASC, p.fs_object_id ASC",
        )?;

        let path_rows = paths_stmt.query_map(params![scan_id], |row| {
            let path_id: i64 = row.get(0)?;
            let fs_object_id: i64 = row.get(1)?;
            let raw_path: String = row.get(2)?;
            let filename: String = row.get(3)?;
            let parent_dir: String = row.get(4)?;
            let is_file_int: i64 = row.get(5)?;

            Ok(PathRecord {
                path_id,
                fs_object_id,
                raw_path: PathBuf::from(raw_path),
                filename,
                parent_dir: PathBuf::from(parent_dir),
                is_file: is_file_int == 1,
            })
        })?;

        let mut all_paths = Vec::new();
        for r in path_rows {
            all_paths.push(r?);
        }
        drop(paths_stmt);

        // Step 2: Marker detection and group by root path (parent directory)
        // BTreeMap<root_path, DetectedProjectCandidate> ensures root_path ASC ordering
        let mut candidates_by_root: BTreeMap<PathBuf, DetectedProjectCandidate> = BTreeMap::new();

        for record in &all_paths {
            let is_git_dir = record.filename == ".git"
                || record
                    .raw_path
                    .to_string_lossy()
                    .replace('\\', "/")
                    .ends_with("/.git");
            let marker_name = if is_git_dir {
                ".git"
            } else {
                record.filename.as_str()
            };

            if let Some((marker, project_type, priority)) = Self::marker_info(marker_name) {
                let candidate_root = record.parent_dir.clone();

                let candidate = DetectedProjectCandidate {
                    project_type: project_type.to_string(),
                    marker_file: marker.to_string(),
                    priority,
                };

                match candidates_by_root.get(&candidate_root) {
                    Some(existing) => {
                        // Keep the candidate with higher priority (lower priority number)
                        if priority < existing.priority {
                            candidates_by_root.insert(candidate_root, candidate);
                        }
                    }
                    None => {
                        candidates_by_root.insert(candidate_root, candidate);
                    }
                }
            }
        }

        let now_ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);

        let tx = conn.transaction()?;

        // Step 3: Upsert detected projects into `projects` table
        // Map of root_path -> project_id
        let mut project_ids_by_root: HashMap<PathBuf, i64> = HashMap::new();

        for (root_path, candidate) in &candidates_by_root {
            let root_path_str = root_path.to_string_lossy().to_string();

            let existing_id: Option<i64> = tx
                .query_row(
                    "SELECT id FROM projects WHERE root_path = ?",
                    params![root_path_str],
                    |row| row.get(0),
                )
                .ok();

            let project_id = match existing_id {
                Some(id) => {
                    tx.execute(
                        "UPDATE projects SET project_type = ?, marker_file = ?, detected_at_scan_id = ?, created_at = ? WHERE id = ?",
                        params![
                            candidate.project_type,
                            candidate.marker_file,
                            scan_id,
                            now_ts,
                            id
                        ],
                    )?;
                    id
                }
                None => {
                    tx.execute(
                        "INSERT INTO projects (root_path, project_type, marker_file, detected_at_scan_id, created_at)
                         VALUES (?, ?, ?, ?, ?)",
                        params![
                            root_path_str,
                            candidate.project_type,
                            candidate.marker_file,
                            scan_id,
                            now_ts
                        ],
                    )?;
                    tx.last_insert_rowid()
                }
            };

            project_ids_by_root.insert(root_path.clone(), project_id);
        }

        // Delete projects not in current candidate set
        let detected_root_strs: Vec<String> = candidates_by_root
            .keys()
            .map(|p| p.to_string_lossy().to_string())
            .collect();

        if detected_root_strs.is_empty() {
            tx.execute("DELETE FROM project_members", [])?;
            tx.execute("DELETE FROM projects", [])?;
        } else {
            // Delete projects whose root_path is not in detected set
            let placeholders = vec!["?"; detected_root_strs.len()].join(",");
            let del_query = format!("DELETE FROM projects WHERE root_path NOT IN ({placeholders})");
            let mut del_stmt = tx.prepare(&del_query)?;
            let params_vec: Vec<&dyn rusqlite::ToSql> = detected_root_strs
                .iter()
                .map(|s| s as &dyn rusqlite::ToSql)
                .collect();
            del_stmt.execute(params_vec.as_slice())?;
        }

        // Clear existing memberships for updated projects
        for &proj_id in project_ids_by_root.values() {
            tx.execute(
                "DELETE FROM project_members WHERE project_id = ?",
                params![proj_id],
            )?;
        }

        // Step 4: Deterministic Nearest-Project-Root Membership Assignment
        let sorted_roots: Vec<PathBuf> = candidates_by_root.keys().cloned().collect();

        for record in &all_paths {
            // Find all matching ancestor roots
            let mut matching_roots: Vec<&PathBuf> = sorted_roots
                .iter()
                .filter(|root| record.raw_path.starts_with(root))
                .collect();

            if matching_roots.is_empty() {
                // File is outside all projects -> no project membership
                continue;
            }

            // Pick nearest ancestor root (maximum path components / longest string length)
            matching_roots.sort_by(|a, b| {
                let count_a = a.components().count();
                let count_b = b.components().count();
                count_b
                    .cmp(&count_a)
                    .then_with(|| b.as_os_str().len().cmp(&a.as_os_str().len()))
                    .then_with(|| a.cmp(b))
            });

            let nearest_root = matching_roots[0];
            if let Some(&project_id) = project_ids_by_root.get(nearest_root) {
                let role = Self::infer_member_role(&record.raw_path);
                tx.execute(
                    "INSERT INTO project_members (project_id, fs_object_id, path_id, role)
                     VALUES (?, ?, ?, ?)
                     ON CONFLICT(project_id, fs_object_id, path_id) DO UPDATE SET role = excluded.role",
                    params![
                        project_id,
                        record.fs_object_id,
                        record.path_id,
                        role.as_str()
                    ],
                )?;
            }
        }

        // Step 5: Generated Artifact Classification
        // Query distinct regular file fs_objects observed in this scan
        let mut distinct_objs: HashMap<i64, PathBuf> = HashMap::new();
        for record in &all_paths {
            if record.is_file {
                distinct_objs
                    .entry(record.fs_object_id)
                    .or_insert_with(|| record.raw_path.clone());
            }
        }

        // Clean stale classifications for observed objects
        for &fs_obj_id in distinct_objs.keys() {
            tx.execute(
                "DELETE FROM file_artifact_classifications WHERE fs_object_id = ?",
                params![fs_obj_id],
            )?;
        }

        // Check each observed fs_object against artifact rules
        // Sort fs_objects for deterministic insertion
        let mut sorted_obj_ids: Vec<i64> = distinct_objs.keys().copied().collect();
        sorted_obj_ids.sort_unstable();

        for fs_obj_id in sorted_obj_ids {
            if let Some(sample_path) = distinct_objs.get(&fs_obj_id) {
                if let Some((category, evidence_rule, reason)) =
                    Self::classify_artifact(sample_path)
                {
                    tx.execute(
                        "INSERT INTO file_artifact_classifications (fs_object_id, category, evidence_rule, reason, detected_at_scan_id, created_at)
                         VALUES (?, ?, ?, ?, ?, ?)
                         ON CONFLICT(fs_object_id) DO UPDATE SET
                            category = excluded.category,
                            evidence_rule = excluded.evidence_rule,
                            reason = excluded.reason,
                            detected_at_scan_id = excluded.detected_at_scan_id,
                            created_at = excluded.created_at",
                        params![
                            fs_obj_id,
                            category,
                            evidence_rule,
                            reason,
                            scan_id,
                            now_ts
                        ],
                    )?;
                }
            }
        }

        tx.commit()?;
        Ok(())
    }

    /// Queries detected projects ordered deterministically by `root_path ASC`.
    pub fn get_projects(conn: &Connection) -> Result<ProjectDetectionReport, IndexStoreError> {
        let mut stmt = conn.prepare(
            "SELECT p.id, p.root_path, p.project_type, p.marker_file, p.detected_at_scan_id, COUNT(m.fs_object_id) as member_count
             FROM projects p
             LEFT JOIN project_members m ON p.id = m.project_id
             GROUP BY p.id
             ORDER BY p.root_path ASC",
        )?;

        let rows = stmt.query_map([], |row| {
            let id: i64 = row.get(0)?;
            let root_path_str: String = row.get(1)?;
            let project_type: String = row.get(2)?;
            let marker_file: String = row.get(3)?;
            let detected_at_scan_id: String = row.get(4)?;
            let member_count: usize = row.get(5)?;

            Ok(ProjectInfo {
                id,
                root_path: PathBuf::from(root_path_str),
                project_type,
                marker_file,
                detected_at_scan_id,
                member_count,
            })
        })?;

        let mut projects = Vec::new();
        let mut total_members = 0usize;
        for r in rows {
            let p = r?;
            total_members += p.member_count;
            projects.push(p);
        }

        let total_projects = projects.len();

        Ok(ProjectDetectionReport {
            total_projects,
            total_members,
            projects,
        })
    }

    /// Queries members of a project ordered deterministically by `path ASC, fs_object_id ASC`.
    pub fn get_project_members(
        conn: &Connection,
        project_id: i64,
    ) -> Result<Vec<ProjectMember>, IndexStoreError> {
        let mut stmt = conn.prepare(
            "SELECT m.project_id, m.fs_object_id, p.raw_path, m.role
             FROM project_members m
             JOIN file_paths p ON m.path_id = p.id
             WHERE m.project_id = ?
             ORDER BY p.raw_path ASC, m.fs_object_id ASC",
        )?;

        let rows = stmt.query_map(params![project_id], |row| {
            let proj_id: i64 = row.get(0)?;
            let fs_object_id: i64 = row.get(1)?;
            let raw_path: String = row.get(2)?;
            let role_str: String = row.get(3)?;
            let role = role_str
                .parse::<ProjectMemberRole>()
                .unwrap_or(ProjectMemberRole::Source);

            Ok(ProjectMember {
                project_id: proj_id,
                fs_object_id: fs_object_id as u64,
                path: PathBuf::from(raw_path),
                role,
            })
        })?;

        let mut members = Vec::new();
        for r in rows {
            members.push(r?);
        }

        Ok(members)
    }

    /// Queries classified artifacts ordered deterministically by `fs_object_id ASC, category ASC`.
    pub fn get_artifact_classifications(
        conn: &Connection,
    ) -> Result<ArtifactClassificationReport, IndexStoreError> {
        let mut stmt = conn.prepare(
            "SELECT c.fs_object_id, p.raw_path, c.category, c.evidence_rule, c.reason, c.detected_at_scan_id
             FROM file_artifact_classifications c
             JOIN (
                 SELECT fs_object_id, MIN(raw_path) as raw_path
                 FROM file_paths
                 GROUP BY fs_object_id
             ) p ON c.fs_object_id = p.fs_object_id
             ORDER BY c.fs_object_id ASC, c.category ASC",
        )?;

        let rows = stmt.query_map([], |row| {
            let fs_object_id: i64 = row.get(0)?;
            let raw_path: String = row.get(1)?;
            let category: String = row.get(2)?;
            let evidence_rule: String = row.get(3)?;
            let reason: String = row.get(4)?;
            let detected_at_scan_id: String = row.get(5)?;

            Ok(ArtifactClassification {
                fs_object_id: fs_object_id as u64,
                path: PathBuf::from(raw_path),
                category,
                evidence_rule,
                reason,
                detected_at_scan_id,
            })
        })?;

        let mut classifications = Vec::new();
        for r in rows {
            classifications.push(r?);
        }

        let total_classified = classifications.len();

        Ok(ArtifactClassificationReport {
            total_classified,
            classifications,
        })
    }
}
