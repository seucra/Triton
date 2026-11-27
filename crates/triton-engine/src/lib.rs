pub mod ai;
pub mod ai_remediation;
pub mod analysis;
pub mod delta;
pub mod identity;
pub mod index;
pub mod project;
pub mod query;
pub mod recommendation;
pub mod relationship;
pub mod remediation;
pub mod scanner;
pub mod semantic;
pub mod similarity;
pub mod temporal;
pub mod watch;

pub use ai::{
    AiExplanation, AiQueryProvider, AiQueryResult, AiReasoningEngine, AiReasoningError,
    DeterministicAiProvider, IntentQueryType, IntentValidationError, QueryIntent,
    QueryResultPayload, SizeFilter, TimeFilter,
};
pub use ai_remediation::{AiRemediationEngine, AiRemediationWorkflowResult};
pub use analysis::DuplicateAnalyzer;
pub use delta::DeltaAnalyzer;
pub use identity::{CandidateFsObject, ContentIdentityEngine, PipelineStats};
pub use index::{IndexStore, IndexStoreError};
pub use project::ProjectAnalyzer;
pub use query::QueryEngine;
pub use recommendation::RecommendationEngine;
pub use relationship::RelationshipEngine;
pub use remediation::{RemediationEngine, RemediationError};
pub use scanner::{ParallelScanner, SingleThreadedScanner};
pub use semantic::SemanticAnalyzer;
pub use similarity::SimilarityAnalyzer;
pub use temporal::TemporalAnalyzer;
pub use watch::{EventDebouncer, RealTimeIndexer, WatchEngine};
