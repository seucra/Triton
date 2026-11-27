use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use image::{ImageBuffer, Rgb};
use std::fs::File;
use std::io::Write;
use tempfile::TempDir;
use triton_engine::{IndexStore, QueryEngine, SimilarityAnalyzer, SingleThreadedScanner};

fn setup_similarity_fixture(dir: &TempDir, count: usize) {
    let root = dir.path();

    for i in 0..count {
        if i % 2 == 0 {
            let img = ImageBuffer::from_fn(64, 64, |x, y| {
                Rgb([(x % 256) as u8, (y % 256) as u8, (i % 256) as u8])
            });
            img.save(root.join(format!("image_{i}.png"))).unwrap();
        } else {
            let mut f = File::create(root.join(format!("code_{i}.rs"))).unwrap();
            write!(f, "pub fn sample_function_{i}() {{ println!(\"Sample text content iteration {i}\"); }}").unwrap();
        }
    }
}

fn bench_similarity_analyzer(c: &mut Criterion) {
    let mut group = c.benchmark_group("similarity_analyzer");

    let count = 100usize;
    let dir = TempDir::new().unwrap();
    let root = dir.path();
    setup_similarity_fixture(&dir, count);

    let report = SingleThreadedScanner::scan_report(root).unwrap();
    let mut store = IndexStore::open_in_memory().unwrap();
    store
        .persist_scan_report_incremental("scan-sim-bench", root, 100, 105, &report)
        .unwrap();

    let conn = store.raw_connection();

    group.throughput(Throughput::Elements(count as u64));

    group.bench_function("compute_and_persist_similarity_100", |b| {
        b.iter(|| {
            SimilarityAnalyzer::compute_and_persist_similarity_fingerprints(conn).unwrap();
        });
    });

    group.bench_function("read_only_image_similarity_query_100", |b| {
        b.iter(|| {
            QueryEngine::image_similarity(conn, 10, 10).unwrap();
        });
    });

    group.bench_function("read_only_text_similarity_query_100", |b| {
        b.iter(|| {
            QueryEngine::text_similarity(conn, 6, 10).unwrap();
        });
    });

    group.finish();
}

criterion_group!(benches, bench_similarity_analyzer);
criterion_main!(benches);
