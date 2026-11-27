use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use std::fs::File;
use std::io::Write;
use tempfile::TempDir;
use triton_engine::{IndexStore, QueryEngine, SingleThreadedScanner};

fn setup_query_fixture(dir: &TempDir, count: usize) {
    let root = dir.path();
    for i in 0..count {
        let ext = match i % 4 {
            0 => "mp4",
            1 => "jpg",
            2 => "pdf",
            _ => "rs",
        };
        let sub = root.join(format!("dir_{}", i % 5));
        std::fs::create_dir_all(&sub).unwrap();

        let p = sub.join(format!("file_{i}.{ext}"));
        // Create duplicate payloads for even indices
        let payload = vec![(i % 2) as u8; 512];
        File::create(&p).unwrap().write_all(&payload).unwrap();
    }
}

fn bench_query_engine(c: &mut Criterion) {
    let mut group = c.benchmark_group("query_engine");

    let count = 100usize;
    let dir = TempDir::new().unwrap();
    let root = dir.path();
    setup_query_fixture(&dir, count);

    let report = SingleThreadedScanner::scan_report(root).unwrap();
    let mut store = IndexStore::open_in_memory().unwrap();
    store
        .persist_scan_report_incremental("scan-bench", root, 100, 105, &report)
        .unwrap();

    let conn = store.raw_connection();

    group.throughput(Throughput::Elements(count as u64));

    group.bench_function("storage_summary_100", |b| {
        b.iter(|| {
            QueryEngine::storage_summary(conn).unwrap();
        });
    });

    group.bench_function("largest_files_100", |b| {
        b.iter(|| {
            QueryEngine::largest_files(conn, 10).unwrap();
        });
    });

    group.bench_function("largest_duplicates_100", |b| {
        b.iter(|| {
            QueryEngine::largest_duplicates(conn, 10).unwrap();
        });
    });

    group.bench_function("directory_statistics_100", |b| {
        b.iter(|| {
            QueryEngine::directory_statistics(conn, 10).unwrap();
        });
    });

    group.bench_function("extension_statistics_100", |b| {
        b.iter(|| {
            QueryEngine::extension_statistics(conn, 10).unwrap();
        });
    });

    group.bench_function("hardlink_analysis_100", |b| {
        b.iter(|| {
            QueryEngine::hardlink_analysis(conn, 10).unwrap();
        });
    });

    group.bench_function("recent_changes_100", |b| {
        b.iter(|| {
            QueryEngine::recent_changes(conn, None).unwrap();
        });
    });

    group.finish();
}

criterion_group!(benches, bench_query_engine);
criterion_main!(benches);
