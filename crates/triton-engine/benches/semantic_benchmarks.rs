use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use std::fs::File;
use std::io::Write;
use tempfile::TempDir;
use triton_engine::{IndexStore, SemanticAnalyzer, SingleThreadedScanner};

fn setup_semantic_fixture(dir: &TempDir, count: usize) {
    let root = dir.path();
    File::create(root.join("Cargo.toml"))
        .unwrap()
        .write_all(b"[package]")
        .unwrap();

    let target_dir = root.join("target").join("debug");
    std::fs::create_dir_all(&target_dir).unwrap();

    for i in 0..count {
        let ext = match i % 5 {
            0 => "rs",
            1 => "tmp",
            2 => "pyc",
            3 => "pdf",
            _ => "mp4",
        };
        let p = if i % 2 == 0 {
            target_dir.join(format!("build_artifact_{i}.{ext}"))
        } else {
            root.join(format!("source_file_{i}.{ext}"))
        };
        File::create(&p).unwrap().write_all(b"Payload").unwrap();
    }
}

fn bench_semantic_analyzer(c: &mut Criterion) {
    let mut group = c.benchmark_group("semantic_analyzer");

    let count = 100usize;
    let dir = TempDir::new().unwrap();
    let root = dir.path();
    setup_semantic_fixture(&dir, count);

    let report = SingleThreadedScanner::scan_report(root).unwrap();
    let mut store = IndexStore::open_in_memory().unwrap();
    store
        .persist_scan_report_incremental("scan-sem-bench", root, 100, 105, &report)
        .unwrap();

    let conn = store.raw_connection();

    group.throughput(Throughput::Elements(count as u64));

    group.bench_function("query_file_categories_100", |b| {
        b.iter(|| {
            SemanticAnalyzer::query_file_categories(conn).unwrap();
        });
    });

    group.bench_function("detect_project_roots_100", |b| {
        b.iter(|| {
            SemanticAnalyzer::detect_project_roots(conn, 10).unwrap();
        });
    });

    group.bench_function("query_generated_artifacts_100", |b| {
        b.iter(|| {
            SemanticAnalyzer::query_generated_artifacts(conn, 10).unwrap();
        });
    });

    group.bench_function("query_temporary_files_100", |b| {
        b.iter(|| {
            SemanticAnalyzer::query_temporary_files(conn, 10).unwrap();
        });
    });

    group.bench_function("full_semantic_summary_100", |b| {
        b.iter(|| {
            SemanticAnalyzer::full_semantic_summary(conn).unwrap();
        });
    });

    group.finish();
}

criterion_group!(benches, bench_semantic_analyzer);
criterion_main!(benches);
