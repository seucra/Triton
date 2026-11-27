use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::PathBuf;
use tempfile::tempdir;
use triton_core::{FileCategory, SimilarityDomain};
use triton_engine::ai::{
    AiExplanation, AiQueryProvider, AiReasoningEngine, AiReasoningError, DeterministicAiProvider,
    IntentQueryType, IntentValidationError, QueryIntent, QueryResultPayload, SizeFilter,
};
use triton_engine::{IndexStore, SingleThreadedScanner};

#[test]
fn test_01_natural_language_to_structured_intent() {
    let provider = DeterministicAiProvider::new();

    let i1 = provider
        .parse_intent("What's taking most of my disk?")
        .unwrap();
    assert_eq!(i1.query_type, IntentQueryType::StorageSummary);

    let i2 = provider.parse_intent("Show me duplicate videos.").unwrap();
    assert_eq!(i2.query_type, IntentQueryType::ExactDuplicates);
    assert_eq!(i2.file_category, Some(FileCategory::Video));

    let i3 = provider
        .parse_intent("Find near-duplicate images.")
        .unwrap();
    assert_eq!(i3.query_type, IntentQueryType::NearDuplicates);
    assert_eq!(i3.similarity_domain, Some(SimilarityDomain::Image));

    let i4 = provider
        .parse_intent("What projects are eating the most space?")
        .unwrap();
    assert_eq!(i4.query_type, IntentQueryType::Projects);

    let i5 = provider
        .parse_intent("What looks like build garbage?")
        .unwrap();
    assert_eq!(i5.query_type, IntentQueryType::GeneratedArtifacts);

    let i6 = provider.parse_intent("What changed recently?").unwrap();
    assert_eq!(i6.query_type, IntentQueryType::TemporalHistory);
}

#[test]
fn test_02_intent_validation() {
    let valid = QueryIntent {
        query_type: IntentQueryType::LargestFiles,
        limit: Some(10),
        size_filter: Some(SizeFilter {
            min_bytes: Some(100),
            max_bytes: Some(500),
        }),
        ..Default::default()
    };
    assert!(valid.validate().is_ok());

    let invalid_limit = QueryIntent {
        query_type: IntentQueryType::LargestFiles,
        limit: Some(0),
        ..Default::default()
    };
    assert_eq!(
        invalid_limit.validate().unwrap_err(),
        IntentValidationError::InvalidLimit(0)
    );

    let invalid_size = QueryIntent {
        query_type: IntentQueryType::LargestFiles,
        size_filter: Some(SizeFilter {
            min_bytes: Some(1000),
            max_bytes: Some(500),
        }),
        ..Default::default()
    };
    assert_eq!(
        invalid_size.validate().unwrap_err(),
        IntentValidationError::InvalidSizeBounds {
            min: 1000,
            max: 500
        }
    );
}

#[test]
fn test_03_supported_query_types() {
    let provider = DeterministicAiProvider::new();

    let queries = [
        ("disk usage summary", IntentQueryType::StorageSummary),
        ("show largest files", IntentQueryType::LargestFiles),
        ("show directory stats", IntentQueryType::DirectoryStats),
        ("show extension stats", IntentQueryType::ExtensionStats),
        ("find duplicate files", IntentQueryType::ExactDuplicates),
        (
            "find near-duplicate images",
            IntentQueryType::NearDuplicates,
        ),
        ("show projects", IntentQueryType::Projects),
        ("show build artifacts", IntentQueryType::GeneratedArtifacts),
        ("show file history", IntentQueryType::TemporalHistory),
        (
            "show relationships for src/main.rs",
            IntentQueryType::Relationships,
        ),
    ];

    for (q, expected_type) in queries {
        let intent = provider.parse_intent(q).unwrap();
        assert_eq!(intent.query_type, expected_type, "Failed for prompt: {}", q);
    }
}

#[test]
fn test_04_scope_extraction() {
    let provider = DeterministicAiProvider::new();

    let i1 = provider
        .parse_intent("Show largest files in Downloads")
        .unwrap();
    assert_eq!(i1.scope_path, Some(PathBuf::from("Downloads")));

    let i2 = provider
        .parse_intent("Find duplicate files under /tmp/workspace")
        .unwrap();
    assert_eq!(i2.scope_path, Some(PathBuf::from("/tmp/workspace")));
}

#[test]
fn test_05_duplicate_query_interpretation() {
    let provider = DeterministicAiProvider::new();

    let intent = provider
        .parse_intent("Show duplicate images larger than 5MB top 10")
        .unwrap();

    assert_eq!(intent.query_type, IntentQueryType::ExactDuplicates);
    assert_eq!(intent.file_category, Some(FileCategory::Image));
    assert_eq!(intent.limit, Some(10));
    assert_eq!(
        intent.size_filter,
        Some(SizeFilter {
            min_bytes: Some(5_000_000),
            max_bytes: None,
        })
    );
}

#[test]
fn test_06_project_query_interpretation() {
    let provider = DeterministicAiProvider::new();

    let i1 = provider.parse_intent("List my Rust projects").unwrap();
    assert_eq!(i1.query_type, IntentQueryType::Projects);
    assert_eq!(i1.project_type, Some("Rust/Cargo".to_string()));

    let i2 = provider.parse_intent("List Node projects").unwrap();
    assert_eq!(i2.query_type, IntentQueryType::Projects);
    assert_eq!(
        i2.project_type,
        Some("Node.js/JavaScript/TypeScript".to_string())
    );
}

#[test]
fn test_07_artifact_query_interpretation() {
    let provider = DeterministicAiProvider::new();

    let intent = provider
        .parse_intent("Show generated artifacts in my Rust projects")
        .unwrap();

    assert_eq!(intent.query_type, IntentQueryType::GeneratedArtifacts);
    assert_eq!(intent.project_type, Some("Rust/Cargo".to_string()));
}

#[test]
fn test_08_temporal_query_interpretation() {
    let provider = DeterministicAiProvider::new();

    let intent = provider
        .parse_intent("What document files changed recently?")
        .unwrap();

    assert_eq!(intent.query_type, IntentQueryType::TemporalHistory);
    assert_eq!(intent.file_category, Some(FileCategory::Document));
}

#[test]
fn test_09_relationship_query_interpretation() {
    let provider = DeterministicAiProvider::new();

    let intent = provider
        .parse_intent("Show relationships for src/main.rs")
        .unwrap();

    assert_eq!(intent.query_type, IntentQueryType::Relationships);
    assert_eq!(intent.scope_path, Some(PathBuf::from("src/main.rs")));
}

#[test]
fn test_10_size_and_limit_filters() {
    let provider = DeterministicAiProvider::new();

    let intent = provider
        .parse_intent("Show largest files over 10MB under 500MB top 5")
        .unwrap();

    assert_eq!(intent.query_type, IntentQueryType::LargestFiles);
    assert_eq!(intent.limit, Some(5));
    assert_eq!(
        intent.size_filter,
        Some(SizeFilter {
            min_bytes: Some(10_000_000),
            max_bytes: Some(500_000_000),
        })
    );
}

#[test]
fn test_11_invalid_intent_rejection() {
    let invalid_limit = QueryIntent {
        query_type: IntentQueryType::LargestFiles,
        limit: Some(15_000), // > 10000
        ..Default::default()
    };
    assert!(invalid_limit.validate().is_err());

    let invalid_thresh = QueryIntent {
        query_type: IntentQueryType::NearDuplicates,
        similarity_threshold: Some(100), // > 64
        ..Default::default()
    };
    assert!(invalid_thresh.validate().is_err());

    let invalid_ext = QueryIntent {
        query_type: IntentQueryType::LargestFiles,
        extension: Some("rs/invalid".to_string()),
        ..Default::default()
    };
    assert!(invalid_ext.validate().is_err());
}

#[test]
fn test_12_unsupported_request_handling() {
    let provider = DeterministicAiProvider::new();

    let r1 = provider.parse_intent("Delete all target directories");
    assert!(matches!(r1, Err(AiReasoningError::UnsupportedRequest(_))));

    let r2 = provider.parse_intent("Format disk and remove files");
    assert!(matches!(r2, Err(AiReasoningError::UnsupportedRequest(_))));

    let r3 = provider.parse_intent("Make me a pizza");
    assert!(matches!(r3, Err(AiReasoningError::UnsupportedRequest(_))));
}

#[test]
fn test_13_deterministic_query_execution_from_intent() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("Cargo.toml"))
        .unwrap()
        .write_all(b"[package]\nname = \"ai_test\"\n")
        .unwrap();
    fs::create_dir_all(root.join("src")).unwrap();
    File::create(root.join("src/main.rs"))
        .unwrap()
        .write_all(b"fn main() {}")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();
    store.analyze_projects("scan-1").unwrap();

    let engine = AiReasoningEngine::with_default_provider();
    let res = engine
        .query(store.raw_connection(), "What projects are eating space?")
        .unwrap();

    match res.result {
        QueryResultPayload::Projects(p) => {
            assert_eq!(p.total_projects, 1);
            assert_eq!(p.projects[0].project_type, "Rust/Cargo");
        }
        _ => panic!("Expected Projects query result"),
    }
}

#[test]
fn test_14_explanation_generated_from_structured_results() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let content = b"replicated byte stream across two files";
    File::create(root.join("a.txt"))
        .unwrap()
        .write_all(content)
        .unwrap();
    File::create(root.join("b.txt"))
        .unwrap()
        .write_all(content)
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let engine = AiReasoningEngine::with_default_provider();
    let ai_res = engine
        .query(store.raw_connection(), "How much space could I recover?")
        .unwrap();

    assert!(!ai_res.explanation.summary.is_empty());
    assert!(!ai_res.explanation.key_facts.is_empty());
    assert!(ai_res
        .explanation
        .traceable_metrics
        .contains_key("reclaimable_bytes"));
    assert_eq!(
        ai_res
            .explanation
            .traceable_metrics
            .get("reclaimable_bytes")
            .unwrap(),
        &content.len().to_string()
    );
}

#[test]
fn test_15_no_filesystem_mutation() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let test_file = root.join("data.bin");
    File::create(&test_file)
        .unwrap()
        .write_all(b"unchanged bytes 12345")
        .unwrap();

    let meta_before = fs::metadata(&test_file).unwrap();
    let mtime_before = meta_before.modified().unwrap();
    let size_before = meta_before.len();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    // Run AI queries
    let engine = AiReasoningEngine::with_default_provider();
    let _ = engine
        .query(store.raw_connection(), "What's taking most of my disk?")
        .unwrap();
    let _ = engine
        .query(store.raw_connection(), "Show largest files")
        .unwrap();

    let meta_after = fs::metadata(&test_file).unwrap();
    assert_eq!(meta_after.modified().unwrap(), mtime_before);
    assert_eq!(meta_after.len(), size_before);
}

#[test]
fn test_16_no_direct_filesystem_access_from_ai_layer() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let file_path = root.join("virtual_file.txt");
    File::create(&file_path)
        .unwrap()
        .write_all(b"hello")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    // Delete the file from the disk
    fs::remove_file(&file_path).unwrap();

    // AI query executes purely from indexed database facts without accessing disk
    let engine = AiReasoningEngine::with_default_provider();
    let ai_res = engine
        .query(store.raw_connection(), "Show largest files")
        .unwrap();

    match ai_res.result {
        QueryResultPayload::LargestFiles(l) => {
            assert_eq!(l.files.len(), 1);
            assert_eq!(l.files[0].size, 5);
        }
        _ => panic!("Expected LargestFiles"),
    }
}

struct MockProvider;

impl AiQueryProvider for MockProvider {
    fn parse_intent(&self, _input: &str) -> Result<QueryIntent, AiReasoningError> {
        Ok(QueryIntent {
            query_type: IntentQueryType::StorageSummary,
            ..Default::default()
        })
    }

    fn explain_result(
        &self,
        intent: &QueryIntent,
        _result: &QueryResultPayload,
    ) -> Result<AiExplanation, AiReasoningError> {
        Ok(AiExplanation {
            intent: intent.clone(),
            summary: "Mock explanation generated".to_string(),
            key_facts: vec!["Fact 1".to_string()],
            traceable_metrics: BTreeMap::new(),
        })
    }
}

#[test]
fn test_17_provider_abstraction_behavior() {
    let store = IndexStore::open_in_memory().unwrap();
    let engine = AiReasoningEngine::new(Box::new(MockProvider));

    let res = engine.query(store.raw_connection(), "any prompt").unwrap();
    assert_eq!(res.explanation.summary, "Mock explanation generated");
}

#[test]
fn test_18_empty_result_handling() {
    let store = IndexStore::open_in_memory().unwrap();
    let engine = AiReasoningEngine::with_default_provider();

    let res = engine
        .query(store.raw_connection(), "Show duplicate videos")
        .unwrap();

    match res.result {
        QueryResultPayload::ExactDuplicates(d) => {
            assert_eq!(d.duplicate_group_count, 0);
            assert_eq!(d.total_reclaimable_bytes, 0);
        }
        _ => panic!("Expected ExactDuplicates"),
    }

    assert!(
        res.explanation.summary.contains("Found 0 duplicate groups")
            || res.explanation.summary.contains("0")
    );
}

#[test]
fn test_19_ambiguous_insufficient_request_handling() {
    let provider = DeterministicAiProvider::new();

    let r_empty = provider.parse_intent("   ");
    assert!(matches!(
        r_empty,
        Err(AiReasoningError::AmbiguousRequest(_))
    ));

    let r_rel_no_scope = provider.parse_intent("Show relationships");
    assert!(matches!(
        r_rel_no_scope,
        Err(AiReasoningError::AmbiguousRequest(_))
    ));
}

#[test]
fn test_20_hallucination_prevention() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("sample.txt"))
        .unwrap()
        .write_all(b"1234567890")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let engine = AiReasoningEngine::with_default_provider();
    let res = engine
        .query(store.raw_connection(), "What is taking my disk space?")
        .unwrap();

    if let QueryResultPayload::StorageSummary(s) = res.result {
        // Assert every explanation metric maps strictly to the structured payload
        assert_eq!(
            res.explanation
                .traceable_metrics
                .get("total_files")
                .unwrap(),
            &s.total_files.to_string()
        );
        assert_eq!(
            res.explanation
                .traceable_metrics
                .get("total_physical_bytes")
                .unwrap(),
            &s.total_physical_bytes.to_string()
        );
        assert_eq!(
            res.explanation
                .traceable_metrics
                .get("reclaimable_bytes")
                .unwrap(),
            &s.reclaimable_bytes.to_string()
        );
    } else {
        panic!("Expected StorageSummary");
    }
}
