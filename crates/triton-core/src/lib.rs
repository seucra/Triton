use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::{Component, Path, PathBuf};
use thiserror::Error;

/// Domain error types for core operations.
#[derive(Error, Debug)]
pub enum TritonCoreError {
    #[error("I/O error at '{path}': {source}")]
    IoError {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("Invalid target scan path: '{0}'")]
    InvalidPath(PathBuf),

    #[error("File modified during fingerprint calculation at '{0}'")]
    FileModifiedDuringHash(PathBuf),
}

/// Configurable scan policy controlling scanner behavior options.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScanPolicy {
    /// Whether to respect `.gitignore` and `.ignore` rules during traversal.
    /// Default is `false` (scans everything unconditionally).
    pub respect_ignore: bool,
}

/// Physical platform-specific identity of a file on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PlatformFileIdentity {
    pub device_id: u64,
    pub inode_id: u64,
    pub mtime_sec: i64,
    pub mtime_nsec: u32,
}

impl PlatformFileIdentity {
    pub fn new(device_id: u64, inode_id: u64, mtime_sec: i64, mtime_nsec: u32) -> Self {
        Self {
            device_id,
            inode_id,
            mtime_sec,
            mtime_nsec,
        }
    }
}

/// Narrow platform boundary trait to extract platform identity and permissions mode.
pub trait FileMetadataExt {
    fn extract_identity(&self) -> PlatformFileIdentity;
    fn extract_mode(&self) -> u32;
}

#[cfg(unix)]
impl FileMetadataExt for std::fs::Metadata {
    fn extract_identity(&self) -> PlatformFileIdentity {
        use std::os::unix::fs::MetadataExt;
        PlatformFileIdentity {
            device_id: self.dev(),
            inode_id: self.ino(),
            mtime_sec: self.mtime(),
            mtime_nsec: self.mtime_nsec() as u32,
        }
    }

    fn extract_mode(&self) -> u32 {
        use std::os::unix::fs::MetadataExt;
        self.mode()
    }
}

#[cfg(not(unix))]
impl FileMetadataExt for std::fs::Metadata {
    fn extract_identity(&self) -> PlatformFileIdentity {
        let (mtime_sec, mtime_nsec) = match self.modified() {
            Ok(t) => {
                let d = t.duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
                (d.as_secs() as i64, d.subsec_nanos())
            }
            Err(_) => (0i64, 0u32),
        };
        PlatformFileIdentity {
            device_id: 0,
            inode_id: 0,
            mtime_sec,
            mtime_nsec,
        }
    }

    fn extract_mode(&self) -> u32 {
        if self.permissions().readonly() {
            0o444
        } else {
            0o644
        }
    }
}

/// Detailed record representing an encountered filesystem entry during traversal.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileEntry {
    pub path: PathBuf,
    pub size: u64,
    pub identity: Option<PlatformFileIdentity>,
    pub mode: u32,
    pub is_file: bool,
    pub is_dir: bool,
    pub is_symlink: bool,
}

impl FileEntry {
    pub fn new(
        path: PathBuf,
        size: u64,
        identity: Option<PlatformFileIdentity>,
        mode: u32,
        is_file: bool,
        is_dir: bool,
        is_symlink: bool,
    ) -> Self {
        Self {
            path,
            size,
            identity,
            mode,
            is_file,
            is_dir,
            is_symlink,
        }
    }
}

fn default_true() -> bool {
    true
}

/// Aggregate summary of a scan execution run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScanSummary {
    pub files_scanned: u64,
    pub directories_scanned: u64,
    pub total_bytes: u64,
    #[serde(default = "default_true")]
    pub is_complete: bool,
    #[serde(default)]
    pub error_count: usize,
}

impl Default for ScanSummary {
    fn default() -> Self {
        Self {
            files_scanned: 0,
            directories_scanned: 0,
            total_bytes: 0,
            is_complete: true,
            error_count: 0,
        }
    }
}

impl ScanSummary {
    pub fn add_file(&mut self, size: u64) {
        self.files_scanned += 1;
        self.total_bytes += size;
    }

    pub fn add_directory(&mut self) {
        self.directories_scanned += 1;
    }

    pub fn add_error(&mut self) {
        self.error_count += 1;
        self.is_complete = false;
    }
}

/// Complete deterministic scan output report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScanReport {
    pub summary: ScanSummary,
    pub entries: Vec<FileEntry>,
}

impl ScanReport {
    pub fn new(summary: ScanSummary, entries: Vec<FileEntry>) -> Self {
        Self { summary, entries }
    }

    /// Serialize report to pretty JSON string.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

// ============================================================================
// Phase 2B: Content Fingerprint Domain Types
// ============================================================================

/// Candidate reduction fingerprint computed via xxHash3 over 8 KiB head + 8 KiB tail.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct QuickFingerprint(pub u64);

impl QuickFingerprint {
    pub fn to_hex(&self) -> String {
        format!("{:016x}", self.0)
    }
}

impl fmt::Display for QuickFingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:016x}", self.0)
    }
}

/// Candidate reduction fingerprint computed via xxHash3 over a 64 KiB sampled region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SampledFingerprint(pub u64);

impl SampledFingerprint {
    pub fn to_hex(&self) -> String {
        format!("{:016x}", self.0)
    }
}

impl fmt::Display for SampledFingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:016x}", self.0)
    }
}

/// Full content identity represented as a 256-bit (32-byte) cryptographic BLAKE3 digest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContentFingerprint(pub [u8; 32]);

impl ContentFingerprint {
    pub fn new(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    pub fn to_hex(&self) -> String {
        let mut hex = String::with_capacity(64);
        for byte in &self.0 {
            use fmt::Write;
            let _ = write!(hex, "{:02x}", byte);
        }
        hex
    }

    pub fn from_hex(s: &str) -> Result<Self, String> {
        if s.len() != 64 {
            return Err(format!(
                "Invalid BLAKE3 hex length: expected 64, got {}",
                s.len()
            ));
        }
        let mut bytes = [0u8; 32];
        for i in 0..32 {
            bytes[i] = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16)
                .map_err(|e| format!("Invalid hex byte at index {}: {}", i, e))?;
        }
        Ok(Self(bytes))
    }
}

impl Serialize for ContentFingerprint {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(&self.to_hex())
    }
}

impl<'de> Deserialize<'de> for ContentFingerprint {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        Self::from_hex(&s).map_err(serde::de::Error::custom)
    }
}

impl fmt::Display for ContentFingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_hex())
    }
}

/// Complete progressive fingerprint bundle for a physical filesystem object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileFingerprintBundle {
    pub quick: QuickFingerprint,
    pub sampled: SampledFingerprint,
    pub full: ContentFingerprint,
}

// ============================================================================
// Phase 2C: Duplicate Grouping & Storage Analysis Domain Types
// ============================================================================

/// Individual member record within a duplicate content group.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DuplicateMember {
    pub path: PathBuf,
    pub fs_object_id: u64,
    pub is_hardlink: bool,
}

/// A cluster of physical objects with verified identical BLAKE3 byte payloads.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DuplicateGroup {
    pub content_fingerprint: ContentFingerprint,
    pub content_size: u64,
    pub physical_object_count: usize,
    pub path_count: usize,
    pub physical_bytes: u64,
    pub reclaimable_bytes: u64,
    pub members: Vec<DuplicateMember>,
}

/// Comprehensive report of duplicate content analysis across an indexed database.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DuplicateAnalysisReport {
    pub groups: Vec<DuplicateGroup>,
    pub unique_content_count: usize,
    pub duplicate_group_count: usize,
    pub total_physical_objects: usize,
    pub total_paths: usize,
    pub logical_path_bytes: u64,
    pub total_physical_bytes: u64,
    pub total_reclaimable_bytes: u64,
}

impl DuplicateAnalysisReport {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

// ============================================================================
// Phase 2D: Incremental / Delta Indexing Domain Types
// ============================================================================

/// Classification of physical object state change relative to previous scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ObjectDeltaKind {
    Unchanged,
    New,
    Modified,
    Removed,
}

/// Classification of path location change relative to previous scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PathDeltaKind {
    Unchanged,
    Added,
    Removed,
    Moved,
}

/// Record of a path location change associated with a physical object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PathDelta {
    pub path: PathBuf,
    pub fs_object_id: u64,
    pub kind: PathDeltaKind,
    pub old_path: Option<PathBuf>,
}

/// Detailed delta record for a physical filesystem object (inode level).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FsObjectDelta {
    pub fs_object_id: u64,
    pub identity: PlatformFileIdentity,
    pub kind: ObjectDeltaKind,
    pub size: u64,
    pub mtime_sec: i64,
    pub mtime_nsec: u32,
    pub path_deltas: Vec<PathDelta>,
}

/// Quantitative breakdown of changes detected during an incremental scan.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeltaSummary {
    pub unchanged_objects: usize,
    pub new_objects: usize,
    pub modified_objects: usize,
    pub removed_objects: usize,
    pub moved_paths: usize,
    pub added_paths: usize,
    pub removed_paths: usize,
}

/// Complete report of filesystem delta classification comparing current scan against baseline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeltaReport {
    pub scan_id: String,
    pub baseline_scan_id: Option<String>,
    pub summary: DeltaSummary,
    pub object_deltas: Vec<FsObjectDelta>,
}

impl DeltaReport {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

// ============================================================================
// Phase 2E: Storage Intelligence & Query Layer Domain Types
// ============================================================================

/// High-level quantitative storage summary across an indexed database.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageSummary {
    pub total_files: usize,
    pub total_directories: usize,
    pub total_paths: usize,
    pub logical_path_bytes: u64,
    pub total_physical_bytes: u64,
    pub unique_content_bytes: u64,
    pub duplicate_physical_bytes: u64,
    pub reclaimable_bytes: u64,
}

impl StorageSummary {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// Single file entry in largest-files ranking.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LargestFileEntry {
    pub path: PathBuf,
    pub fs_object_id: u64,
    pub size: u64,
    pub mtime_sec: i64,
}

/// Ranking report of largest regular files.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LargestFilesReport {
    pub limit: usize,
    pub files: Vec<LargestFileEntry>,
}

impl LargestFilesReport {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// Aggregated storage statistics for a directory subtree (recursive).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirectorySubtreeStat {
    pub directory: PathBuf,
    pub file_count: usize,
    pub logical_path_bytes: u64,
    pub physical_bytes: u64,
}

/// Report of directory subtree storage rankings.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirectoryStatisticsReport {
    pub limit: usize,
    pub directories: Vec<DirectorySubtreeStat>,
}

impl DirectoryStatisticsReport {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// Aggregated storage statistics for a file extension / file-type category.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtensionStat {
    pub extension: String,
    pub file_count: usize,
    pub logical_path_bytes: u64,
    pub physical_bytes: u64,
}

/// Report of file-type extension storage rankings.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtensionStatisticsReport {
    pub limit: usize,
    pub extensions: Vec<ExtensionStat>,
}

impl ExtensionStatisticsReport {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// Physical object with multiple path references (hardlinks).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardlinkObject {
    pub fs_object_id: u64,
    pub size: u64,
    pub path_count: usize,
    pub paths: Vec<PathBuf>,
}

/// Report of physical objects having multiple hardlinks.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardlinkAnalysisReport {
    pub limit: usize,
    pub hardlink_object_count: usize,
    pub objects: Vec<HardlinkObject>,
}

impl HardlinkAnalysisReport {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// Report of recent scan delta changes.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScanChangeSummaryReport {
    pub scan_id: String,
    pub target_path: PathBuf,
    pub baseline_scan_id: Option<String>,
    pub summary: DeltaSummary,
}

impl ScanChangeSummaryReport {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

// ============================================================================
// Phase 2F: Filesystem Intelligence & Semantic Analysis Foundation Domain Types
// ============================================================================

/// High-level semantic file category classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FileCategory {
    Code,
    Document,
    Image,
    Video,
    Audio,
    Archive,
    Database,
    Binary,
    Configuration,
    Dataset,
    Unknown,
}

impl fmt::Display for FileCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self)
    }
}

/// High-level semantic directory category classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DirectoryCategory {
    ProjectRoot,
    SourceTree,
    MediaCollection,
    Documents,
    Downloads,
    Cache,
    BuildOutput,
    Archive,
    Dataset,
    Unknown,
}

impl fmt::Display for DirectoryCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self)
    }
}

/// Explainable evidence piece supporting a semantic inference.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceItem {
    pub rule: String,
    pub reason: String,
}

/// Structured signal identifying a likely generated or build output artifact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeneratedArtifactSignal {
    pub path: PathBuf,
    pub matched_rule: String,
    pub confidence: f64,
    pub evidence: Vec<EvidenceItem>,
}

/// Structured signal identifying a likely temporary or cache file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TemporaryFileSignal {
    pub path: PathBuf,
    pub matched_rule: String,
    pub confidence: f64,
    pub evidence: Vec<EvidenceItem>,
}

/// Structured signal identifying a software project or workspace root.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectRootSignal {
    pub directory: PathBuf,
    pub project_type: String,
    pub marker_file: String,
    pub confidence: f64,
    pub evidence: Vec<EvidenceItem>,
}

/// Semantic classification of an individual file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FileSemanticClassification {
    pub path: PathBuf,
    pub category: FileCategory,
    pub is_generated: bool,
    pub is_temporary: bool,
    pub confidence: f64,
    pub evidence: Vec<EvidenceItem>,
}

/// Semantic classification of a directory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DirectorySemanticClassification {
    pub directory: PathBuf,
    pub category: DirectoryCategory,
    pub confidence: f64,
    pub evidence: Vec<EvidenceItem>,
}

/// Report of file category distribution across indexed files.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FileCategoryDistributionStat {
    pub category: FileCategory,
    pub file_count: usize,
    pub logical_bytes: u64,
    pub physical_bytes: u64,
}

#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct FileCategoryReport {
    pub categories: Vec<FileCategoryDistributionStat>,
}

impl FileCategoryReport {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// Report of generated / build output artifacts.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeneratedArtifactsReport {
    pub limit: usize,
    pub total_matched: usize,
    pub artifacts: Vec<GeneratedArtifactSignal>,
}

impl GeneratedArtifactsReport {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// Report of temporary or cache files.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct TemporaryFilesReport {
    pub limit: usize,
    pub total_matched: usize,
    pub files: Vec<TemporaryFileSignal>,
}

impl TemporaryFilesReport {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// Report of detected project/workspace roots.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectRootsReport {
    pub limit: usize,
    pub total_matched: usize,
    pub projects: Vec<ProjectRootSignal>,
}

impl ProjectRootsReport {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// Report of directory semantic classifications.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct DirectoryClassificationsReport {
    pub limit: usize,
    pub total_matched: usize,
    pub directories: Vec<DirectorySemanticClassification>,
}

impl DirectoryClassificationsReport {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// Comprehensive semantic analysis report.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemanticAnalysisSummaryReport {
    pub total_files_analyzed: usize,
    pub total_directories_analyzed: usize,
    pub generated_artifact_count: usize,
    pub temporary_file_count: usize,
    pub project_root_count: usize,
    pub category_distribution: Vec<FileCategoryDistributionStat>,
}

impl SemanticAnalysisSummaryReport {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

// ============================================================================
// Phase 2G: Similarity Intelligence Domain Types
// ============================================================================

/// Analytical similarity domain target.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SimilarityDomain {
    #[default]
    Image,
    Text,
}

impl fmt::Display for SimilarityDomain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SimilarityDomain::Image => write!(f, "image"),
            SimilarityDomain::Text => write!(f, "text"),
        }
    }
}

impl std::str::FromStr for SimilarityDomain {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "image" | "img" => Ok(SimilarityDomain::Image),
            "text" | "txt" | "code" | "doc" => Ok(SimilarityDomain::Text),
            _ => Err(format!("Unknown similarity domain: '{s}'")),
        }
    }
}

/// Similarity fingerprinting algorithm.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SimilarityAlgorithm {
    #[default]
    DHash64,
    SimHash64,
}

impl fmt::Display for SimilarityAlgorithm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SimilarityAlgorithm::DHash64 => write!(f, "dhash64"),
            SimilarityAlgorithm::SimHash64 => write!(f, "simhash64"),
        }
    }
}

/// Image 64-bit difference hash (dHash) perceptual fingerprint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ImagePerceptualFingerprint(pub u64);

impl ImagePerceptualFingerprint {
    pub fn to_hex(&self) -> String {
        format!("{:016x}", self.0)
    }
}

impl fmt::Display for ImagePerceptualFingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:016x}", self.0)
    }
}

/// Text 64-bit SimHash locality-sensitive fingerprint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TextSimHashFingerprint(pub u64);

impl TextSimHashFingerprint {
    pub fn to_hex(&self) -> String {
        format!("{:016x}", self.0)
    }
}

impl fmt::Display for TextSimHashFingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:016x}", self.0)
    }
}

/// Member object record in a near-duplicate similarity group.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimilarityMember {
    pub path: PathBuf,
    pub fs_object_id: u64,
    pub fingerprint: u64,
    pub hamming_distance: u32,
}

/// Bounded cluster of physical objects possessing near-duplicate similarity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimilarityGroup {
    pub group_id: String,
    pub domain: SimilarityDomain,
    pub algorithm: SimilarityAlgorithm,
    pub representative_fingerprint: u64,
    pub physical_object_count: usize,
    pub path_count: usize,
    pub max_hamming_distance: u32,
    pub threshold: u32,
    pub members: Vec<SimilarityMember>,
}

/// Report summarizing near-duplicate similarity analysis results.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimilarityAnalysisReport {
    pub domain: SimilarityDomain,
    pub algorithm: SimilarityAlgorithm,
    pub threshold: u32,
    pub total_eligible_objects: usize,
    pub fingerprints_computed: usize,
    pub similarity_group_count: usize,
    pub groups: Vec<SimilarityGroup>,
}

impl SimilarityAnalysisReport {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

// ============================================================================
// Phase 2H: Filesystem Relationship & Temporal Intelligence Domain Types
// ============================================================================

/// State classification of temporal transitions across scans.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TemporalEventType {
    Created,
    Modified,
    Moved,
    Removed,
    Reappeared,
}

impl fmt::Display for TemporalEventType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TemporalEventType::Created => write!(f, "created"),
            TemporalEventType::Modified => write!(f, "modified"),
            TemporalEventType::Moved => write!(f, "moved"),
            TemporalEventType::Removed => write!(f, "removed"),
            TemporalEventType::Reappeared => write!(f, "reappeared"),
        }
    }
}

/// Detailed temporal event record for a physical filesystem object transition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TemporalEvent {
    pub id: i64,
    pub scan_id: String,
    pub baseline_scan_id: Option<String>,
    pub fs_object_id: u64,
    pub event_type: TemporalEventType,
    pub path: PathBuf,
    pub old_path: Option<PathBuf>,
    pub size: u64,
    pub mtime_sec: i64,
    pub mtime_nsec: u32,
    pub timestamp: i64,
}

/// Report summarizing temporal filesystem transitions across scans.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TemporalHistoryReport {
    pub limit: usize,
    pub total_events: usize,
    pub events: Vec<TemporalEvent>,
}

impl TemporalHistoryReport {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// Information representing a detected project root.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectInfo {
    pub id: i64,
    pub root_path: PathBuf,
    pub project_type: String,
    pub marker_file: String,
    pub detected_at_scan_id: String,
    pub member_count: usize,
}

/// Member role classification within a software project.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ProjectMemberRole {
    Source,
    Configuration,
    Documentation,
    Asset,
    Generated,
    Dependency,
}

impl fmt::Display for ProjectMemberRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ProjectMemberRole::Source => write!(f, "source"),
            ProjectMemberRole::Configuration => write!(f, "configuration"),
            ProjectMemberRole::Documentation => write!(f, "documentation"),
            ProjectMemberRole::Asset => write!(f, "asset"),
            ProjectMemberRole::Generated => write!(f, "generated"),
            ProjectMemberRole::Dependency => write!(f, "dependency"),
        }
    }
}

impl ProjectMemberRole {
    pub fn as_str(&self) -> &'static str {
        match self {
            ProjectMemberRole::Source => "source",
            ProjectMemberRole::Configuration => "configuration",
            ProjectMemberRole::Documentation => "documentation",
            ProjectMemberRole::Asset => "asset",
            ProjectMemberRole::Generated => "generated",
            ProjectMemberRole::Dependency => "dependency",
        }
    }
}

impl std::str::FromStr for ProjectMemberRole {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "source" => Ok(ProjectMemberRole::Source),
            "configuration" | "config" => Ok(ProjectMemberRole::Configuration),
            "documentation" | "doc" => Ok(ProjectMemberRole::Documentation),
            "asset" => Ok(ProjectMemberRole::Asset),
            "generated" => Ok(ProjectMemberRole::Generated),
            "dependency" | "dep" => Ok(ProjectMemberRole::Dependency),
            _ => Err(format!("Unknown project member role: '{s}'")),
        }
    }
}

/// Member object assigned to a project.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectMember {
    pub project_id: i64,
    pub fs_object_id: u64,
    pub path: PathBuf,
    pub role: ProjectMemberRole,
}

/// Comprehensive report of detected projects across an indexed database.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectDetectionReport {
    pub total_projects: usize,
    pub total_members: usize,
    pub projects: Vec<ProjectInfo>,
}

impl ProjectDetectionReport {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// Persisted classification record for generated or build output artifacts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactClassification {
    pub fs_object_id: u64,
    pub path: PathBuf,
    pub category: String,
    pub evidence_rule: String,
    pub reason: String,
    pub detected_at_scan_id: String,
}

/// Comprehensive report of classified generated / build artifacts across an indexed database.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactClassificationReport {
    pub total_classified: usize,
    pub classifications: Vec<ArtifactClassification>,
}

impl ArtifactClassificationReport {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// Authoritative relationship kind vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RelationshipKind {
    ParentDirectory,
    SameDirectory,
    SameExtension,
    SameCategory,
    ExactDuplicate,
    NearDuplicate,
    Hardlink,
    GeneratedArtifact,
}

impl fmt::Display for RelationshipKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RelationshipKind::ParentDirectory => write!(f, "parent_directory"),
            RelationshipKind::SameDirectory => write!(f, "same_directory"),
            RelationshipKind::SameExtension => write!(f, "same_extension"),
            RelationshipKind::SameCategory => write!(f, "same_category"),
            RelationshipKind::ExactDuplicate => write!(f, "exact_duplicate"),
            RelationshipKind::NearDuplicate => write!(f, "near_duplicate"),
            RelationshipKind::Hardlink => write!(f, "hardlink"),
            RelationshipKind::GeneratedArtifact => write!(f, "generated_artifact"),
        }
    }
}

/// Resolved relationship between filesystem entities.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileRelationship {
    pub source_fs_object_id: u64,
    pub source_path: PathBuf,
    pub target_fs_object_id: Option<u64>,
    pub target_path: Option<PathBuf>,
    pub kind: RelationshipKind,
    pub evidence_rule: String,
}

/// Report of resolved relationships for a filesystem object or path.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RelationshipQueryReport {
    pub target_path: PathBuf,
    pub fs_object_id: u64,
    pub relationships: Vec<FileRelationship>,
}

impl RelationshipQueryReport {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

// ============================================================================
// Phase 2J: Recommendation & Decision Engine Domain Types
// ============================================================================

/// Explicit decision and risk classification for recommendations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum DecisionRisk {
    SafeCandidate,
    LikelySafe,
    ReviewRequired,
    DoNotTouch,
}

pub type RecommendationRisk = DecisionRisk;

impl fmt::Display for DecisionRisk {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DecisionRisk::SafeCandidate => write!(f, "SAFE_CANDIDATE"),
            DecisionRisk::LikelySafe => write!(f, "LIKELY_SAFE"),
            DecisionRisk::ReviewRequired => write!(f, "REVIEW_REQUIRED"),
            DecisionRisk::DoNotTouch => write!(f, "DO_NOT_TOUCH"),
        }
    }
}

impl std::str::FromStr for DecisionRisk {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_uppercase().replace('-', "_").as_str() {
            "SAFE_CANDIDATE" | "SAFECANDIDATE" | "SAFE" => Ok(DecisionRisk::SafeCandidate),
            "LIKELY_SAFE" | "LIKELYSAFE" => Ok(DecisionRisk::LikelySafe),
            "REVIEW_REQUIRED" | "REVIEWREQUIRED" | "REVIEW" => Ok(DecisionRisk::ReviewRequired),
            "DO_NOT_TOUCH" | "DONOTTOUCH" => Ok(DecisionRisk::DoNotTouch),
            _ => Err(format!("Unknown decision risk: '{s}'")),
        }
    }
}

/// Confidence level in the accuracy of the recommendation classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum RecommendationConfidence {
    Low,
    Medium,
    High,
}

impl fmt::Display for RecommendationConfidence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RecommendationConfidence::High => write!(f, "HIGH"),
            RecommendationConfidence::Medium => write!(f, "MEDIUM"),
            RecommendationConfidence::Low => write!(f, "LOW"),
        }
    }
}

impl std::str::FromStr for RecommendationConfidence {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_uppercase().as_str() {
            "HIGH" => Ok(RecommendationConfidence::High),
            "MEDIUM" | "MED" => Ok(RecommendationConfidence::Medium),
            "LOW" => Ok(RecommendationConfidence::Low),
            _ => Err(format!("Unknown recommendation confidence: '{s}'")),
        }
    }
}

/// Category of recommendation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum RecommendationCategory {
    ExactDuplicate,
    GeneratedArtifact,
    NearDuplicate,
    ImportantFile,
}

impl fmt::Display for RecommendationCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RecommendationCategory::ExactDuplicate => write!(f, "EXACT_DUPLICATE"),
            RecommendationCategory::GeneratedArtifact => write!(f, "GENERATED_ARTIFACT"),
            RecommendationCategory::NearDuplicate => write!(f, "NEAR_DUPLICATE"),
            RecommendationCategory::ImportantFile => write!(f, "IMPORTANT_FILE"),
        }
    }
}

impl std::str::FromStr for RecommendationCategory {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_uppercase().replace('-', "_").as_str() {
            "EXACT_DUPLICATE" | "EXACTDUPLICATE" | "DUPLICATE" => {
                Ok(RecommendationCategory::ExactDuplicate)
            }
            "GENERATED_ARTIFACT" | "GENERATEDARTIFACT" | "ARTIFACT" => {
                Ok(RecommendationCategory::GeneratedArtifact)
            }
            "NEAR_DUPLICATE" | "NEARDUPLICATE" | "SIMILAR" => {
                Ok(RecommendationCategory::NearDuplicate)
            }
            "IMPORTANT_FILE" | "IMPORTANTFILE" | "IMPORTANT" => {
                Ok(RecommendationCategory::ImportantFile)
            }
            _ => Err(format!("Unknown recommendation category: '{s}'")),
        }
    }
}

/// Structured evidence backing a recommendation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct RecommendationEvidence {
    pub fs_object_id: u64,
    pub file_size: u64,
    pub is_hardlink: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duplicate_hash: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duplicate_copies: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preserved_path: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub similarity_group_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub similarity_distance: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact_category: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact_rule: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project_role: Option<String>,
    pub facts: Vec<String>,
}

/// Structured recommendation item evaluating candidate file actions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Recommendation {
    pub target: PathBuf,
    pub category: RecommendationCategory,
    pub reason: String,
    pub evidence: RecommendationEvidence,
    pub estimated_reclaimable_bytes: u64,
    pub confidence: RecommendationConfidence,
    pub risk: DecisionRisk,
}

/// Filter options for querying recommendations.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecommendationFilter {
    pub scope_path: Option<PathBuf>,
    pub category: Option<RecommendationCategory>,
    pub risk: Option<DecisionRisk>,
    pub min_confidence: Option<RecommendationConfidence>,
    pub limit: Option<usize>,
}

/// Comprehensive report of recommendations and space reclaimability metrics.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecommendationReport {
    pub total_recommendations: usize,
    pub safe_candidate_count: usize,
    pub likely_safe_count: usize,
    pub review_required_count: usize,
    pub do_not_touch_count: usize,
    pub total_reclaimable_bytes: u64,
    pub recommendations: Vec<Recommendation>,
}

impl RecommendationReport {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

// ============================================================================
// Phase 2K: Safe Remediation & Restore Domain Types
// ============================================================================

/// Action type for remediation operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum RemediationActionKind {
    Quarantine,
    HardDelete,
    DeduplicateHardlink,
    Restore,
}

impl fmt::Display for RemediationActionKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RemediationActionKind::Quarantine => write!(f, "QUARANTINE"),
            RemediationActionKind::HardDelete => write!(f, "HARD_DELETE"),
            RemediationActionKind::DeduplicateHardlink => write!(f, "DEDUPLICATE_HARDLINK"),
            RemediationActionKind::Restore => write!(f, "RESTORE"),
        }
    }
}

/// Status of an individual remediation journal entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum RemediationStatus {
    Quarantined,
    Restored,
    Deleted,
    Deduplicated,
    Failed,
}

impl fmt::Display for RemediationStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RemediationStatus::Quarantined => write!(f, "QUARANTINED"),
            RemediationStatus::Restored => write!(f, "RESTORED"),
            RemediationStatus::Deleted => write!(f, "DELETED"),
            RemediationStatus::Deduplicated => write!(f, "DEDUPLICATED"),
            RemediationStatus::Failed => write!(f, "FAILED"),
        }
    }
}

/// Proposed action in a remediation plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemediationActionItem {
    pub target_path: PathBuf,
    pub fs_object_id: u64,
    pub action_kind: RemediationActionKind,
    pub estimated_reclaimable_bytes: u64,
    pub risk: DecisionRisk,
    pub confidence: RecommendationConfidence,
    pub reason: String,
    pub target_preserved_path: Option<PathBuf>,
}

/// Blocked or excluded item in a remediation plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockedActionItem {
    pub target_path: PathBuf,
    pub reason: String,
    pub risk: DecisionRisk,
}

/// Detailed execution plan / preview generated prior to any remediation action.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemediationPlan {
    pub plan_id: String,
    pub created_at: i64,
    pub quarantine_directory: PathBuf,
    pub proposed_actions: Vec<RemediationActionItem>,
    pub blocked_actions: Vec<BlockedActionItem>,
    pub total_proposed_files: usize,
    pub total_blocked_files: usize,
    pub total_reclaimable_bytes: u64,
    pub is_dry_run: bool,
}

impl RemediationPlan {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// Journal entry recording an executed remediation event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemediationJournalEntry {
    pub id: i64,
    pub operation_id: String,
    pub action_kind: RemediationActionKind,
    pub fs_object_id: u64,
    pub original_path: PathBuf,
    pub quarantine_path: Option<PathBuf>,
    pub file_size: u64,
    pub content_hash: String,
    pub mode: u32,
    pub mtime_sec: i64,
    pub mtime_nsec: u32,
    pub status: RemediationStatus,
    pub error_message: Option<String>,
    pub created_at: i64,
    pub restored_at: Option<i64>,
}

/// Result report from executing a remediation plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemediationExecutionReport {
    pub operation_id: String,
    pub plan_id: String,
    pub executed_at: i64,
    pub successful_actions: usize,
    pub failed_actions: usize,
    pub reclaimed_bytes: u64,
    pub entries: Vec<RemediationJournalEntry>,
}

impl RemediationExecutionReport {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// Result report from executing a restore operation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RestoreReport {
    pub operation_id: String,
    pub restored_count: usize,
    pub failed_count: usize,
    pub restored_paths: Vec<PathBuf>,
    pub errors: Vec<String>,
}

impl RestoreReport {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

// ============================================================================
// Phase 2L: Real-Time Indexing & Watch Subsystem Domain Types
// ============================================================================

/// Kind of filesystem change event detected in real time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum FsChangeKind {
    Created,
    Modified,
    Removed,
    Renamed,
}

impl fmt::Display for FsChangeKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FsChangeKind::Created => write!(f, "CREATED"),
            FsChangeKind::Modified => write!(f, "MODIFIED"),
            FsChangeKind::Removed => write!(f, "REMOVED"),
            FsChangeKind::Renamed => write!(f, "RENAMED"),
        }
    }
}

/// A specific filesystem change event with path information.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FsChangeEvent {
    Created(PathBuf),
    Modified(PathBuf),
    Removed(PathBuf),
    Renamed { from: PathBuf, to: PathBuf },
}

impl FsChangeEvent {
    pub fn kind(&self) -> FsChangeKind {
        match self {
            FsChangeEvent::Created(_) => FsChangeKind::Created,
            FsChangeEvent::Modified(_) => FsChangeKind::Modified,
            FsChangeEvent::Removed(_) => FsChangeKind::Removed,
            FsChangeEvent::Renamed { .. } => FsChangeKind::Renamed,
        }
    }

    pub fn primary_path(&self) -> &Path {
        match self {
            FsChangeEvent::Created(p) | FsChangeEvent::Modified(p) | FsChangeEvent::Removed(p) => p,
            FsChangeEvent::Renamed { to, .. } => to,
        }
    }
}

/// Configuration options for the real-time file watcher.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchConfig {
    pub root_path: PathBuf,
    pub debounce_ms: u64,
    pub poll_interval_ms: u64,
    pub recompute_fingerprints: bool,
}

impl Default for WatchConfig {
    fn default() -> Self {
        Self {
            root_path: PathBuf::from("."),
            debounce_ms: 100,
            poll_interval_ms: 250,
            recompute_fingerprints: true,
        }
    }
}

/// Summary statistics of an applied real-time index synchronization batch.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RealTimeSyncStats {
    pub events_received: usize,
    pub events_coalesced: usize,
    pub files_created: usize,
    pub files_modified: usize,
    pub files_removed: usize,
    pub files_renamed: usize,
    pub fingerprints_updated: usize,
    pub elapsed_millis: u64,
}

impl RealTimeSyncStats {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

// ============================================================================
// Phase 2M: AI + Remediation Integration Data Models
// ============================================================================

/// Typed intent for AI-driven safe remediation parsed from natural language.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AiRemediationIntent {
    pub action_kind: RemediationActionKind,
    pub max_risk: DecisionRisk,
    pub scope_path: Option<PathBuf>,
    pub recommendation_category: Option<RecommendationCategory>,
    pub project_type: Option<String>,
    pub quarantine_dir: Option<PathBuf>,
    pub restore_operation_id: Option<String>,
    pub limit: Option<usize>,
    pub dry_run: bool,
    pub confirmed: bool,
    pub confirmation_token: Option<String>,
}

impl Default for AiRemediationIntent {
    fn default() -> Self {
        Self {
            action_kind: RemediationActionKind::Quarantine,
            max_risk: DecisionRisk::SafeCandidate,
            scope_path: None,
            recommendation_category: None,
            project_type: None,
            quarantine_dir: None,
            restore_operation_id: None,
            limit: Some(50),
            dry_run: true,
            confirmed: false,
            confirmation_token: None,
        }
    }
}

/// A structured dry-run proposal generated by AI remediation before execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AiRemediationProposal {
    pub intent: AiRemediationIntent,
    pub plan: RemediationPlan,
    pub confirmation_token: String,
    pub summary: String,
    pub planned_actions: Vec<String>,
    pub blocked_actions: Vec<String>,
    pub total_reclaimable_bytes: u64,
    pub requires_confirmation: bool,
}

impl AiRemediationProposal {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// Structured factual report returned after AI remediation preview or confirmed execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AiRemediationReport {
    pub intent: AiRemediationIntent,
    pub executed: bool,
    pub summary: String,
    pub execution_report: Option<RemediationExecutionReport>,
    pub restore_report: Option<RestoreReport>,
    pub journal_operation_id: Option<String>,
    pub restore_instructions: Option<String>,
    pub key_facts: Vec<String>,
}

impl AiRemediationReport {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// Syntactically normalizes a path representation without dereferencing symlinks.
pub fn normalize_path<P: AsRef<Path>>(path: P) -> PathBuf {
    let p = path.as_ref();
    let absolute_path = if p.is_relative() {
        match std::env::current_dir() {
            Ok(cwd) => cwd.join(p),
            Err(_) => p.to_path_buf(),
        }
    } else {
        p.to_path_buf()
    };

    let mut normalized = PathBuf::new();
    for component in absolute_path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            Component::RootDir | Component::Prefix(_) | Component::Normal(_) => {
                normalized.push(component);
            }
        }
    }
    normalized
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fingerprint_hex_formatting() {
        let q = QuickFingerprint(0x123456789abcdef0);
        assert_eq!(q.to_hex(), "123456789abcdef0");

        let s = SampledFingerprint(0x0fedcba987654321);
        assert_eq!(s.to_hex(), "0fedcba987654321");

        let raw_bytes = [0xab; 32];
        let c = ContentFingerprint::new(raw_bytes);
        assert_eq!(c.to_hex().len(), 64);
        let parsed = ContentFingerprint::from_hex(&c.to_hex()).unwrap();
        assert_eq!(c, parsed);

        let img_fp = ImagePerceptualFingerprint(0x1122334455667788);
        assert_eq!(img_fp.to_hex(), "1122334455667788");

        let txt_fp = TextSimHashFingerprint(0x8877665544332211);
        assert_eq!(txt_fp.to_hex(), "8877665544332211");
    }
}
