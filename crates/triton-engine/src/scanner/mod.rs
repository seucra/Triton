use ignore::{ParallelVisitor, ParallelVisitorBuilder, WalkBuilder, WalkState};
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};
use triton_core::{
    normalize_path, FileEntry, FileMetadataExt, ScanPolicy, ScanReport, ScanSummary,
    TritonCoreError,
};

/// Minimal single-threaded directory scanner supporting configurable ignore filtering policies.
pub struct SingleThreadedScanner;

impl SingleThreadedScanner {
    /// Recursively scans target root path using default policy (respect_ignore = false).
    pub fn scan<P: AsRef<Path>>(
        root_path: P,
    ) -> Result<(Vec<FileEntry>, ScanSummary), TritonCoreError> {
        Self::scan_with_policy(root_path, ScanPolicy::default())
    }

    /// Scans target root path using default policy and returns a full deterministic `ScanReport`.
    pub fn scan_report<P: AsRef<Path>>(root_path: P) -> Result<ScanReport, TritonCoreError> {
        Self::scan_report_with_policy(root_path, ScanPolicy::default())
    }

    /// Recursively scans target root path with explicit `ScanPolicy`.
    pub fn scan_with_policy<P: AsRef<Path>>(
        root_path: P,
        policy: ScanPolicy,
    ) -> Result<(Vec<FileEntry>, ScanSummary), TritonCoreError> {
        let report = Self::scan_report_with_policy(root_path, policy)?;
        Ok((report.entries, report.summary))
    }

    /// Scans target root path with explicit `ScanPolicy` and returns a deterministic `ScanReport`.
    pub fn scan_report_with_policy<P: AsRef<Path>>(
        root_path: P,
        policy: ScanPolicy,
    ) -> Result<ScanReport, TritonCoreError> {
        let raw_path = root_path.as_ref();
        if !raw_path.exists() {
            return Err(TritonCoreError::InvalidPath(raw_path.to_path_buf()));
        }

        let mut entries = Vec::new();
        let mut summary = ScanSummary::default();

        let mut builder = WalkBuilder::new(raw_path);
        builder.follow_links(false);

        if policy.respect_ignore {
            builder.standard_filters(true);
            builder.git_ignore(true);
            builder.ignore(true);
            builder.parents(true);
            builder.hidden(false);
            builder.add_custom_ignore_filename(".gitignore");
            builder.add_custom_ignore_filename(".ignore");
        } else {
            builder.standard_filters(false);
            builder.git_ignore(false);
            builder.ignore(false);
            builder.parents(false);
            builder.hidden(false);
        }

        for result in builder.build() {
            let entry = match result {
                Ok(e) => e,
                Err(err) => {
                    eprintln!("Warning: Traversal error: {err}");
                    continue;
                }
            };

            let depth = entry.depth();
            let entry_path = normalize_path(entry.path());

            let metadata = match fs::symlink_metadata(entry.path()) {
                Ok(meta) => meta,
                Err(err) => {
                    eprintln!(
                        "Warning: Failed to read metadata for {:?}: {err}",
                        entry_path
                    );
                    continue;
                }
            };

            let file_type = metadata.file_type();
            let is_symlink = file_type.is_symlink();
            let is_dir = file_type.is_dir();
            let is_file = file_type.is_file();
            let size = if is_file { metadata.len() } else { 0 };

            if is_dir {
                summary.add_directory();
            } else if is_file {
                summary.add_file(size);
            }

            // Skip adding the root target directory itself to entries
            if depth == 0 {
                continue;
            }

            let identity = Some(metadata.extract_identity());
            let mode = metadata.extract_mode();

            let record = FileEntry::new(
                entry_path, size, identity, mode, is_file, is_dir, is_symlink,
            );

            entries.push(record);
        }

        // Deterministic Ordering Policy: Sort records lexicographically by normalized path string
        entries.sort_by(|a, b| a.path.cmp(&b.path));

        Ok(ScanReport::new(summary, entries))
    }
}

/// Multi-threaded parallel directory scanner using thread-pool traversal.
pub struct ParallelScanner;

impl ParallelScanner {
    /// Recursively scans target root path in parallel using default policy.
    pub fn scan<P: AsRef<Path>>(
        root_path: P,
    ) -> Result<(Vec<FileEntry>, ScanSummary), TritonCoreError> {
        Self::scan_with_policy(root_path, ScanPolicy::default())
    }

    /// Scans target root path in parallel using default policy and returns a deterministic `ScanReport`.
    pub fn scan_report<P: AsRef<Path>>(root_path: P) -> Result<ScanReport, TritonCoreError> {
        Self::scan_report_with_policy(root_path, ScanPolicy::default())
    }

    /// Recursively scans target root path in parallel with explicit `ScanPolicy`.
    pub fn scan_with_policy<P: AsRef<Path>>(
        root_path: P,
        policy: ScanPolicy,
    ) -> Result<(Vec<FileEntry>, ScanSummary), TritonCoreError> {
        let report = Self::scan_report_with_policy(root_path, policy)?;
        Ok((report.entries, report.summary))
    }

    /// Scans target root path in parallel with explicit `ScanPolicy` and returns a deterministic `ScanReport`.
    pub fn scan_report_with_policy<P: AsRef<Path>>(
        root_path: P,
        policy: ScanPolicy,
    ) -> Result<ScanReport, TritonCoreError> {
        let raw_path = root_path.as_ref();
        if !raw_path.exists() {
            return Err(TritonCoreError::InvalidPath(raw_path.to_path_buf()));
        }

        let mut builder = WalkBuilder::new(raw_path);
        builder.follow_links(false);

        if policy.respect_ignore {
            builder.standard_filters(true);
            builder.git_ignore(true);
            builder.ignore(true);
            builder.parents(true);
            builder.hidden(false);
            builder.add_custom_ignore_filename(".gitignore");
            builder.add_custom_ignore_filename(".ignore");
        } else {
            builder.standard_filters(false);
            builder.git_ignore(false);
            builder.ignore(false);
            builder.parents(false);
            builder.hidden(false);
        }

        let aggregated_entries = Arc::new(Mutex::new(Vec::new()));
        let aggregated_summary = Arc::new(Mutex::new(ScanSummary::default()));

        let walker = builder.build_parallel();

        struct Visitor {
            local_entries: Vec<FileEntry>,
            local_summary: ScanSummary,
            shared_entries: Arc<Mutex<Vec<FileEntry>>>,
            shared_summary: Arc<Mutex<ScanSummary>>,
        }

        impl Drop for Visitor {
            fn drop(&mut self) {
                if let Ok(mut g_entries) = self.shared_entries.lock() {
                    g_entries.append(&mut self.local_entries);
                }
                if let Ok(mut g_summary) = self.shared_summary.lock() {
                    g_summary.files_scanned += self.local_summary.files_scanned;
                    g_summary.directories_scanned += self.local_summary.directories_scanned;
                    g_summary.total_bytes += self.local_summary.total_bytes;
                }
            }
        }

        impl ParallelVisitor for Visitor {
            fn visit(&mut self, result: Result<ignore::DirEntry, ignore::Error>) -> WalkState {
                let entry = match result {
                    Ok(e) => e,
                    Err(err) => {
                        eprintln!("Warning: Parallel traversal error: {err}");
                        return WalkState::Continue;
                    }
                };

                let depth = entry.depth();
                let entry_path = normalize_path(entry.path());

                let metadata = match fs::symlink_metadata(entry.path()) {
                    Ok(meta) => meta,
                    Err(err) => {
                        eprintln!(
                            "Warning: Failed to read metadata for {:?}: {err}",
                            entry_path
                        );
                        return WalkState::Continue;
                    }
                };

                let file_type = metadata.file_type();
                let is_symlink = file_type.is_symlink();
                let is_dir = file_type.is_dir();
                let is_file = file_type.is_file();
                let size = if is_file { metadata.len() } else { 0 };

                if is_dir {
                    self.local_summary.add_directory();
                } else if is_file {
                    self.local_summary.add_file(size);
                }

                if depth > 0 {
                    let identity = Some(metadata.extract_identity());
                    let mode = metadata.extract_mode();

                    let record = FileEntry::new(
                        entry_path, size, identity, mode, is_file, is_dir, is_symlink,
                    );
                    self.local_entries.push(record);
                }

                WalkState::Continue
            }
        }

        struct VisitorBuilder {
            shared_entries: Arc<Mutex<Vec<FileEntry>>>,
            shared_summary: Arc<Mutex<ScanSummary>>,
        }

        impl<'s> ParallelVisitorBuilder<'s> for VisitorBuilder {
            fn build(&mut self) -> Box<dyn ParallelVisitor + 's> {
                Box::new(Visitor {
                    local_entries: Vec::new(),
                    local_summary: ScanSummary::default(),
                    shared_entries: Arc::clone(&self.shared_entries),
                    shared_summary: Arc::clone(&self.shared_summary),
                })
            }
        }

        let mut visitor_builder = VisitorBuilder {
            shared_entries: Arc::clone(&aggregated_entries),
            shared_summary: Arc::clone(&aggregated_summary),
        };

        walker.visit(&mut visitor_builder);

        let mut entries =
            std::mem::take(&mut *aggregated_entries.lock().expect("Mutex lock failed"));
        let summary = aggregated_summary
            .lock()
            .expect("Mutex lock failed")
            .clone();

        // Deterministic Ordering Policy: Sort records lexicographically by normalized path string
        entries.sort_by(|a, b| a.path.cmp(&b.path));

        Ok(ScanReport::new(summary, entries))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::Write;
    use tempfile::tempdir;

    #[test]
    fn test_single_threaded_scanner_recursion() {
        let dir = tempdir().expect("failed to create temp dir");
        let root = dir.path();

        let file1_path = root.join("file1.txt");
        let mut f1 = File::create(&file1_path).unwrap();
        f1.write_all(b"Hello Triton").unwrap();

        let sub_dir = root.join("sub");
        fs::create_dir(&sub_dir).unwrap();

        let file2_path = sub_dir.join("file2.txt");
        let mut f2 = File::create(&file2_path).unwrap();
        f2.write_all(b"Phase 1A Scanner!").unwrap();

        let (entries, summary) = SingleThreadedScanner::scan(root).unwrap();

        assert_eq!(summary.files_scanned, 2);
        assert_eq!(summary.directories_scanned, 2);
        assert_eq!(summary.total_bytes, 12 + 17);
        assert_eq!(entries.len(), 3);
    }

    #[test]
    fn test_invalid_path_returns_error() {
        let nonexistent = Path::new("/nonexistent_path_triton_test_12345");
        assert!(SingleThreadedScanner::scan(nonexistent).is_err());
        assert!(ParallelScanner::scan(nonexistent).is_err());
    }

    #[test]
    fn test_parallel_vs_single_threaded_equivalence() {
        let dir = tempdir().expect("failed to create temp dir");
        let root = dir.path();

        let sub = root.join("nested_folder");
        fs::create_dir(&sub).unwrap();
        File::create(sub.join("a.txt"))
            .unwrap()
            .write_all(b"AAA")
            .unwrap();
        File::create(sub.join("b.txt"))
            .unwrap()
            .write_all(b"BBB")
            .unwrap();
        File::create(root.join("root.txt"))
            .unwrap()
            .write_all(b"ROOT")
            .unwrap();

        let report_single = SingleThreadedScanner::scan_report(root).unwrap();
        let report_parallel = ParallelScanner::scan_report(root).unwrap();

        let json_single = report_single.to_json().unwrap();
        let json_parallel = report_parallel.to_json().unwrap();

        assert_eq!(
            json_single, json_parallel,
            "Parallel and Single-Threaded reports must be bit-for-bit identical"
        );
    }

    #[test]
    fn test_parallel_scanner_repeatability() {
        let dir = tempdir().expect("failed to create temp dir");
        let root = dir.path();

        File::create(root.join("file.txt"))
            .unwrap()
            .write_all(b"data")
            .unwrap();

        let report1 = ParallelScanner::scan_report(root).unwrap();
        let report2 = ParallelScanner::scan_report(root).unwrap();

        assert_eq!(report1.to_json().unwrap(), report2.to_json().unwrap());
    }

    #[test]
    fn test_empty_directory_scan() {
        let dir = tempdir().expect("failed to create temp dir");
        let root = dir.path();

        let report_single = SingleThreadedScanner::scan_report(root).unwrap();
        let report_parallel = ParallelScanner::scan_report(root).unwrap();

        assert_eq!(report_single.summary.files_scanned, 0);
        assert_eq!(report_single.summary.directories_scanned, 1);
        assert_eq!(report_single.entries.len(), 0);
        assert_eq!(
            report_single.to_json().unwrap(),
            report_parallel.to_json().unwrap()
        );
    }
}
