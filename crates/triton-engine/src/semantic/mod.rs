use crate::index::IndexStoreError;
use rusqlite::Connection;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use triton_core::{
    DirectoryCategory, DirectoryClassificationsReport, DirectorySemanticClassification,
    EvidenceItem, FileCategory, FileCategoryDistributionStat, FileCategoryReport,
    GeneratedArtifactSignal, GeneratedArtifactsReport, ProjectRootSignal, ProjectRootsReport,
    SemanticAnalysisSummaryReport, TemporaryFileSignal, TemporaryFilesReport,
};

/// Semantic Intelligence Subsystem Rule Engine.
pub struct SemanticAnalyzer;

impl SemanticAnalyzer {
    /// Classifies an individual file into a high-level FileCategory based on deterministic evidence.
    pub fn classify_file_category(
        _path: &Path,
        _filename: &str,
        extension: Option<&str>,
    ) -> (FileCategory, f64, Vec<EvidenceItem>) {
        let ext = match extension {
            Some(e) => e.to_lowercase(),
            None => "".to_string(),
        };

        let trimmed_ext = ext.trim_start_matches('.');

        match trimmed_ext {
            "rs" | "py" | "c" | "cpp" | "h" | "hpp" | "cc" | "js" | "jsx" | "ts" | "tsx"
            | "go" | "java" | "kt" | "rb" | "php" | "cs" | "sh" | "bash" | "zsh" | "swift"
            | "m" | "scala" | "lua" | "r" | "sql" | "html" | "css" | "scss" | "vue"
            | "svelte" => (
                FileCategory::Code,
                0.95,
                vec![EvidenceItem {
                    rule: "code_extension_match".to_string(),
                    reason: format!("File extension '.{trimmed_ext}' identifies source code"),
                }],
            ),

            "pdf" | "md" | "markdown" | "doc" | "docx" | "xls" | "xlsx" | "ppt" | "pptx"
            | "txt" | "rst" | "odt" | "rtf" | "epub" | "pages" => (
                FileCategory::Document,
                0.95,
                vec![EvidenceItem {
                    rule: "document_extension_match".to_string(),
                    reason: format!("File extension '.{trimmed_ext}' identifies document content"),
                }],
            ),

            "jpg" | "jpeg" | "png" | "gif" | "svg" | "webp" | "bmp" | "ico" | "tiff" | "heic"
            | "psd" | "ai" => (
                FileCategory::Image,
                0.95,
                vec![EvidenceItem {
                    rule: "image_extension_match".to_string(),
                    reason: format!("File extension '.{trimmed_ext}' identifies image media"),
                }],
            ),

            "mp4" | "mkv" | "avi" | "mov" | "wmv" | "flv" | "webm" | "m4v" | "mpg" | "mpeg" => (
                FileCategory::Video,
                0.95,
                vec![EvidenceItem {
                    rule: "video_extension_match".to_string(),
                    reason: format!("File extension '.{trimmed_ext}' identifies video media"),
                }],
            ),

            "mp3" | "wav" | "flac" | "aac" | "ogg" | "m4a" | "wma" | "alac" => (
                FileCategory::Audio,
                0.95,
                vec![EvidenceItem {
                    rule: "audio_extension_match".to_string(),
                    reason: format!("File extension '.{trimmed_ext}' identifies audio media"),
                }],
            ),

            "zip" | "tar" | "gz" | "tgz" | "bz2" | "xz" | "7z" | "rar" | "zst" | "iso" | "dmg" => (
                FileCategory::Archive,
                0.95,
                vec![EvidenceItem {
                    rule: "archive_extension_match".to_string(),
                    reason: format!("File extension '.{trimmed_ext}' identifies archive container"),
                }],
            ),

            "db" | "sqlite" | "sqlite3" | "db3" | "mdb" | "accdb" | "dump" => (
                FileCategory::Database,
                0.95,
                vec![EvidenceItem {
                    rule: "database_extension_match".to_string(),
                    reason: format!("File extension '.{trimmed_ext}' identifies database file"),
                }],
            ),

            "bin" | "so" | "dylib" | "dll" | "exe" | "elf" | "o" | "a" | "class" | "pyc"
            | "dat" => (
                FileCategory::Binary,
                0.95,
                vec![EvidenceItem {
                    rule: "binary_extension_match".to_string(),
                    reason: format!(
                        "File extension '.{trimmed_ext}' identifies binary executable or object file"
                    ),
                }],
            ),

            "toml" | "json" | "yaml" | "yml" | "ini" | "xml" | "conf" | "config" | "env"
            | "properties" => (
                FileCategory::Configuration,
                0.95,
                vec![EvidenceItem {
                    rule: "config_extension_match".to_string(),
                    reason: format!("File extension '.{trimmed_ext}' identifies configuration data"),
                }],
            ),

            "csv" | "tsv" | "parquet" | "feather" | "hdf5" | "h5" | "arrow" | "jsonl"
            | "ndjson" => (
                FileCategory::Dataset,
                0.95,
                vec![EvidenceItem {
                    rule: "dataset_extension_match".to_string(),
                    reason: format!("File extension '.{trimmed_ext}' identifies tabular/dataset data"),
                }],
            ),

            _ => (
                FileCategory::Unknown,
                0.0,
                vec![EvidenceItem {
                    rule: "unknown_extension".to_string(),
                    reason: format!("File extension '{ext}' has no deterministic category mapping"),
                }],
            ),
        }
    }

    /// Evaluates whether a file path represents a generated or build output artifact.
    pub fn detect_generated_artifact(path: &Path) -> Option<GeneratedArtifactSignal> {
        let path_str = path.to_string_lossy().replace('\\', "/");
        let filename = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        let ext = path
            .extension()
            .map(|e| e.to_string_lossy().to_lowercase())
            .unwrap_or_default();

        if path_str.contains("/target/") || path_str.ends_with("/target") {
            return Some(GeneratedArtifactSignal {
                path: path.to_path_buf(),
                matched_rule: "cargo_target_dir".to_string(),
                confidence: 0.98,
                evidence: vec![EvidenceItem {
                    rule: "path_target_dir".to_string(),
                    reason: "Path contains 'target/' build output directory".to_string(),
                }],
            });
        }

        if path_str.contains("/node_modules/") || path_str.ends_with("/node_modules") {
            return Some(GeneratedArtifactSignal {
                path: path.to_path_buf(),
                matched_rule: "node_modules_dir".to_string(),
                confidence: 0.98,
                evidence: vec![EvidenceItem {
                    rule: "path_node_modules".to_string(),
                    reason: "Path contains 'node_modules/' dependency/build directory".to_string(),
                }],
            });
        }

        if path_str.contains("/dist/")
            || path_str.ends_with("/dist")
            || path_str.contains("/build/")
            || path_str.ends_with("/build")
            || path_str.contains("/out/")
            || path_str.ends_with("/out")
        {
            return Some(GeneratedArtifactSignal {
                path: path.to_path_buf(),
                matched_rule: "build_output_dir".to_string(),
                confidence: 0.95,
                evidence: vec![EvidenceItem {
                    rule: "path_build_dir".to_string(),
                    reason: "Path contains build output directory ('dist/', 'build/', or 'out/')"
                        .to_string(),
                }],
            });
        }

        if path_str.contains("/__pycache__/") || path_str.ends_with("/__pycache__") {
            return Some(GeneratedArtifactSignal {
                path: path.to_path_buf(),
                matched_rule: "pycache_dir".to_string(),
                confidence: 0.98,
                evidence: vec![EvidenceItem {
                    rule: "path_pycache".to_string(),
                    reason: "Path contains Python '__pycache__/' bytecode directory".to_string(),
                }],
            });
        }

        if path_str.contains("/.next/")
            || path_str.contains("/.cache/")
            || path_str.contains("/coverage/")
            || path_str.contains("/.turbo/")
        {
            return Some(GeneratedArtifactSignal {
                path: path.to_path_buf(),
                matched_rule: "framework_cache_dir".to_string(),
                confidence: 0.95,
                evidence: vec![EvidenceItem {
                    rule: "path_framework_cache".to_string(),
                    reason: "Path contains framework cache or build output directory".to_string(),
                }],
            });
        }

        if matches!(
            ext.as_str(),
            "pyc" | "o" | "class" | "so" | "dylib" | "dll" | "exe" | "out" | "a"
        ) {
            return Some(GeneratedArtifactSignal {
                path: path.to_path_buf(),
                matched_rule: "compiled_binary_extension".to_string(),
                confidence: 0.90,
                evidence: vec![EvidenceItem {
                    rule: "compiled_artifact_extension".to_string(),
                    reason: format!(
                        "File extension '.{ext}' indicates a compiled object or binary artifact"
                    ),
                }],
            });
        }

        if filename.ends_with(".min.js") || filename.ends_with(".min.css") {
            return Some(GeneratedArtifactSignal {
                path: path.to_path_buf(),
                matched_rule: "minified_asset".to_string(),
                confidence: 0.95,
                evidence: vec![EvidenceItem {
                    rule: "minified_filename".to_string(),
                    reason: "Filename pattern indicates minified web asset".to_string(),
                }],
            });
        }

        None
    }

    /// Evaluates whether a file path represents a temporary, swap, or lock file.
    pub fn detect_temporary_file(path: &Path) -> Option<TemporaryFileSignal> {
        let filename = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        let ext = path
            .extension()
            .map(|e| e.to_string_lossy().to_lowercase())
            .unwrap_or_default();

        if matches!(
            ext.as_str(),
            "tmp" | "temp" | "bak" | "swp" | "swo" | "lock" | "crdownload"
        ) {
            return Some(TemporaryFileSignal {
                path: path.to_path_buf(),
                matched_rule: "temp_extension".to_string(),
                confidence: 0.95,
                evidence: vec![EvidenceItem {
                    rule: "temp_extension_match".to_string(),
                    reason: format!("File extension '.{ext}' indicates temporary or lock file"),
                }],
            });
        }

        if filename == ".DS_Store" || filename == "Thumbs.db" {
            return Some(TemporaryFileSignal {
                path: path.to_path_buf(),
                matched_rule: "system_cache_file".to_string(),
                confidence: 0.99,
                evidence: vec![EvidenceItem {
                    rule: "system_cache_filename".to_string(),
                    reason: format!("Filename '{filename}' matches OS system cache file"),
                }],
            });
        }

        if filename.starts_with("~") || filename.starts_with(".#") {
            return Some(TemporaryFileSignal {
                path: path.to_path_buf(),
                matched_rule: "editor_temp_file".to_string(),
                confidence: 0.95,
                evidence: vec![EvidenceItem {
                    rule: "editor_swap_naming".to_string(),
                    reason: format!("Filename '{filename}' matches editor swap file convention"),
                }],
            });
        }

        let path_str = path.to_string_lossy().replace('\\', "/");
        if path_str.contains("/.idea/") || path_str.contains("/.vscode/") {
            return Some(TemporaryFileSignal {
                path: path.to_path_buf(),
                matched_rule: "editor_workspace_cache".to_string(),
                confidence: 0.90,
                evidence: vec![EvidenceItem {
                    rule: "path_editor_cache".to_string(),
                    reason: "Path is inside IDE workspace cache directory".to_string(),
                }],
            });
        }

        None
    }

    /// Queries the indexed database to detect software project/workspace roots.
    pub fn detect_project_roots(
        conn: &Connection,
        limit: usize,
    ) -> Result<ProjectRootsReport, IndexStoreError> {
        let mut stmt = conn.prepare(
            "SELECT p.raw_path, p.filename, p.parent_dir
             FROM file_paths p
             JOIN file_version_states v ON p.fs_object_id = v.fs_object_id
             WHERE p.filename IN ('Cargo.toml', 'package.json', 'pyproject.toml', 'CMakeLists.txt', 'Makefile', 'go.mod', 'pom.xml', 'build.gradle', '.git')
               OR p.raw_path LIKE '%/.git'",
        )?;

        let rows = stmt.query_map([], |row| {
            let _raw_path: String = row.get(0)?;
            let filename: String = row.get(1)?;
            let parent_dir: String = row.get(2)?;
            Ok((filename, PathBuf::from(parent_dir)))
        })?;

        let mut project_map: HashMap<PathBuf, (String, String, f64)> = HashMap::new();

        for r_res in rows {
            let (marker, parent) = r_res?;
            let (project_type, conf) = match marker.as_str() {
                "Cargo.toml" => ("Cargo (Rust)".to_string(), 0.99),
                "package.json" => ("npm / Node.js".to_string(), 0.99),
                "pyproject.toml" => ("Python (PyPI)".to_string(), 0.99),
                "CMakeLists.txt" | "Makefile" => ("C/C++ Build System".to_string(), 0.90),
                "go.mod" => ("Go Module".to_string(), 0.99),
                "pom.xml" | "build.gradle" => ("Java / Kotlin Build".to_string(), 0.95),
                ".git" => ("Git Repository".to_string(), 0.99),
                _ => ("Generic Workspace".to_string(), 0.85),
            };

            project_map
                .entry(parent.clone())
                .or_insert((project_type, marker, conf));
        }

        let total_matched = project_map.len();
        let mut projects = Vec::new();

        for (dir, (p_type, marker, conf)) in project_map {
            projects.push(ProjectRootSignal {
                directory: dir.clone(),
                project_type: p_type.clone(),
                marker_file: marker.clone(),
                confidence: conf,
                evidence: vec![EvidenceItem {
                    rule: "project_marker_file".to_string(),
                    reason: format!(
                        "Found project marker file '{marker}' in directory '{}'",
                        dir.display()
                    ),
                }],
            });
        }

        // Sort deterministically by directory path ASC
        projects.sort_by(|a, b| a.directory.cmp(&b.directory));
        projects.truncate(limit);

        Ok(ProjectRootsReport {
            limit,
            total_matched,
            projects,
        })
    }

    /// Queries file category distribution stats across all indexed active files.
    pub fn query_file_categories(conn: &Connection) -> Result<FileCategoryReport, IndexStoreError> {
        let mut stmt = conn.prepare(
            "SELECT p.raw_path, p.extension, p.filename, p.fs_object_id, v.size
             FROM file_paths p
             JOIN file_version_states v ON p.fs_object_id = v.fs_object_id
             WHERE v.is_file = 1",
        )?;

        let rows = stmt.query_map([], |row| {
            let raw_path: String = row.get(0)?;
            let ext_opt: Option<String> = row.get(1)?;
            let filename: String = row.get(2)?;
            let fs_object_id: i64 = row.get(3)?;
            let size: i64 = row.get(4)?;
            Ok((
                PathBuf::from(raw_path),
                ext_opt,
                filename,
                fs_object_id as u64,
                size as u64,
            ))
        })?;

        struct CatAcc {
            file_count: usize,
            logical_bytes: u64,
            physical_objects: HashMap<u64, u64>,
        }

        let mut cat_map: HashMap<FileCategory, CatAcc> = HashMap::new();

        for r_res in rows {
            let (path, ext_opt, filename, fs_obj_id, size) = r_res?;
            let (cat, _conf, _ev) =
                Self::classify_file_category(&path, &filename, ext_opt.as_deref());

            let acc = cat_map.entry(cat).or_insert_with(|| CatAcc {
                file_count: 0,
                logical_bytes: 0,
                physical_objects: HashMap::new(),
            });

            acc.file_count += 1;
            acc.logical_bytes += size;
            acc.physical_objects.entry(fs_obj_id).or_insert(size);
        }

        let mut categories = Vec::new();
        for (cat, acc) in cat_map {
            let physical_bytes: u64 = acc.physical_objects.values().sum();
            categories.push(FileCategoryDistributionStat {
                category: cat,
                file_count: acc.file_count,
                logical_bytes: acc.logical_bytes,
                physical_bytes,
            });
        }

        // Sort deterministically by physical_bytes DESC, category name ASC
        categories.sort_by(|a, b| {
            b.physical_bytes
                .cmp(&a.physical_bytes)
                .then_with(|| a.category.to_string().cmp(&b.category.to_string()))
        });

        Ok(FileCategoryReport { categories })
    }

    /// Queries all detected generated artifacts across the indexed database.
    pub fn query_generated_artifacts(
        conn: &Connection,
        limit: usize,
    ) -> Result<GeneratedArtifactsReport, IndexStoreError> {
        let mut stmt = conn.prepare(
            "SELECT p.raw_path
             FROM file_paths p
             JOIN file_version_states v ON p.fs_object_id = v.fs_object_id
             WHERE v.is_file = 1",
        )?;

        let rows = stmt.query_map([], |row| {
            let raw_path: String = row.get(0)?;
            Ok(PathBuf::from(raw_path))
        })?;

        let mut artifacts = Vec::new();
        for r_res in rows {
            let path = r_res?;
            if let Some(signal) = Self::detect_generated_artifact(&path) {
                artifacts.push(signal);
            }
        }

        let total_matched = artifacts.len();

        // Sort deterministically by path ASC
        artifacts.sort_by(|a, b| a.path.cmp(&b.path));
        artifacts.truncate(limit);

        Ok(GeneratedArtifactsReport {
            limit,
            total_matched,
            artifacts,
        })
    }

    /// Queries all detected temporary files across the indexed database.
    pub fn query_temporary_files(
        conn: &Connection,
        limit: usize,
    ) -> Result<TemporaryFilesReport, IndexStoreError> {
        let mut stmt = conn.prepare(
            "SELECT p.raw_path
             FROM file_paths p
             JOIN file_version_states v ON p.fs_object_id = v.fs_object_id
             WHERE v.is_file = 1",
        )?;

        let rows = stmt.query_map([], |row| {
            let raw_path: String = row.get(0)?;
            Ok(PathBuf::from(raw_path))
        })?;

        let mut files = Vec::new();
        for r_res in rows {
            let path = r_res?;
            if let Some(signal) = Self::detect_temporary_file(&path) {
                files.push(signal);
            }
        }

        let total_matched = files.len();

        // Sort deterministically by path ASC
        files.sort_by(|a, b| a.path.cmp(&b.path));
        files.truncate(limit);

        Ok(TemporaryFilesReport {
            limit,
            total_matched,
            files,
        })
    }

    /// Performs directory semantic classification based on structural evidence.
    pub fn query_directory_classifications(
        conn: &Connection,
        limit: usize,
    ) -> Result<DirectoryClassificationsReport, IndexStoreError> {
        let mut stmt = conn.prepare(
            "SELECT p.parent_dir, p.filename, p.extension
             FROM file_paths p
             JOIN file_version_states v ON p.fs_object_id = v.fs_object_id",
        )?;

        let rows = stmt.query_map([], |row| {
            let parent_dir: String = row.get(0)?;
            let filename: String = row.get(1)?;
            let ext_opt: Option<String> = row.get(2)?;
            Ok((PathBuf::from(parent_dir), filename, ext_opt))
        })?;

        let mut dir_files: HashMap<PathBuf, Vec<(String, Option<String>)>> = HashMap::new();
        for r_res in rows {
            let (dir, filename, ext) = r_res?;
            dir_files.entry(dir).or_default().push((filename, ext));
        }

        let mut directories = Vec::new();

        for (dir, files) in dir_files {
            let filenames: HashSet<&str> = files.iter().map(|(f, _)| f.as_str()).collect();
            let dir_norm = dir.to_string_lossy().replace('\\', "/");

            let (cat, conf, evidence) = if filenames.contains("Cargo.toml")
                || filenames.contains("package.json")
                || filenames.contains("pyproject.toml")
                || filenames.contains("go.mod")
            {
                (
                    DirectoryCategory::ProjectRoot,
                    0.95,
                    vec![EvidenceItem {
                        rule: "directory_project_marker".to_string(),
                        reason: "Directory contains project root configuration file".to_string(),
                    }],
                )
            } else if dir_norm.contains("/target")
                || dir_norm.contains("/dist")
                || dir_norm.contains("/build")
            {
                (
                    DirectoryCategory::BuildOutput,
                    0.95,
                    vec![EvidenceItem {
                        rule: "directory_build_path".to_string(),
                        reason: "Directory path indicates build output directory".to_string(),
                    }],
                )
            } else if dir_norm.contains("/__pycache__") || dir_norm.contains("/.cache") {
                (
                    DirectoryCategory::Cache,
                    0.90,
                    vec![EvidenceItem {
                        rule: "directory_cache_path".to_string(),
                        reason: "Directory path indicates cache storage".to_string(),
                    }],
                )
            } else {
                let mut code_count = 0;
                let mut media_count = 0;
                let mut doc_count = 0;

                for (f, ext_opt) in &files {
                    let (fc, _, _) =
                        Self::classify_file_category(&dir.join(f), f, ext_opt.as_deref());
                    match fc {
                        FileCategory::Code => code_count += 1,
                        FileCategory::Image | FileCategory::Video | FileCategory::Audio => {
                            media_count += 1
                        }
                        FileCategory::Document => doc_count += 1,
                        _ => {}
                    }
                }

                let total = files.len();
                if total > 0 && code_count as f64 / total as f64 > 0.6 {
                    (
                        DirectoryCategory::SourceTree,
                        0.85,
                        vec![EvidenceItem {
                            rule: "predominantly_source_code".to_string(),
                            reason: format!("{code_count}/{total} files are source code"),
                        }],
                    )
                } else if total > 0 && media_count as f64 / total as f64 > 0.6 {
                    (
                        DirectoryCategory::MediaCollection,
                        0.85,
                        vec![EvidenceItem {
                            rule: "predominantly_media_files".to_string(),
                            reason: format!("{media_count}/{total} files are media files"),
                        }],
                    )
                } else if total > 0 && doc_count as f64 / total as f64 > 0.6 {
                    (
                        DirectoryCategory::Documents,
                        0.85,
                        vec![EvidenceItem {
                            rule: "predominantly_document_files".to_string(),
                            reason: format!("{doc_count}/{total} files are documents"),
                        }],
                    )
                } else {
                    (
                        DirectoryCategory::Unknown,
                        0.0,
                        vec![EvidenceItem {
                            rule: "unclassified_directory".to_string(),
                            reason: "Directory structure has no strong semantic marker".to_string(),
                        }],
                    )
                }
            };

            directories.push(DirectorySemanticClassification {
                directory: dir,
                category: cat,
                confidence: conf,
                evidence,
            });
        }

        let total_matched = directories.len();

        // Sort deterministically by directory path ASC
        directories.sort_by(|a, b| a.directory.cmp(&b.directory));
        directories.truncate(limit);

        Ok(DirectoryClassificationsReport {
            limit,
            total_matched,
            directories,
        })
    }

    /// Computes full high-level semantic analysis summary across the database.
    pub fn full_semantic_summary(
        conn: &Connection,
    ) -> Result<SemanticAnalysisSummaryReport, IndexStoreError> {
        let cat_report = Self::query_file_categories(conn)?;
        let gen_report = Self::query_generated_artifacts(conn, usize::MAX)?;
        let temp_report = Self::query_temporary_files(conn, usize::MAX)?;
        let proj_report = Self::detect_project_roots(conn, usize::MAX)?;
        let dir_report = Self::query_directory_classifications(conn, usize::MAX)?;

        let total_files: usize = cat_report.categories.iter().map(|c| c.file_count).sum();

        Ok(SemanticAnalysisSummaryReport {
            total_files_analyzed: total_files,
            total_directories_analyzed: dir_report.total_matched,
            generated_artifact_count: gen_report.total_matched,
            temporary_file_count: temp_report.total_matched,
            project_root_count: proj_report.total_matched,
            category_distribution: cat_report.categories,
        })
    }
}
