use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use std::fs::File;
use std::io::Write;
use tempfile::TempDir;
use triton_engine::{IndexStore, SingleThreadedScanner};
use uuid::Uuid;

fn setup_incremental_fixture(dir: &TempDir, count: usize) {
    let root = dir.path();
    for i in 0..count {
        let p = root.join(format!("file_{i}.bin"));
        let payload = vec![(i % 256) as u8; 1024];
        File::create(&p).unwrap().write_all(&payload).unwrap();
    }
}

fn bench_incremental_indexing(c: &mut Criterion) {
    let mut group = c.benchmark_group("incremental_indexing");

    let count = 100usize;
    let dir = TempDir::new().unwrap();
    let root = dir.path();
    setup_incremental_fixture(&dir, count);

    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    let mut store = IndexStore::open_in_memory().unwrap();

    // Initial full scan benchmark
    group.throughput(Throughput::Elements(count as u64));
    group.bench_function("initial_full_index_100", |b| {
        b.iter(|| {
            let mut st = IndexStore::open_in_memory().unwrap();
            let scan_id = Uuid::new_v4().to_string();
            st.persist_scan_report_incremental(&scan_id, root, 100, 105, &report1)
                .unwrap();
        });
    });

    // Baseline index persisted
    let base_scan_id = Uuid::new_v4().to_string();
    store
        .persist_scan_report_incremental(&base_scan_id, root, 100, 105, &report1)
        .unwrap();

    let report_unchanged = SingleThreadedScanner::scan_report(root).unwrap();

    // Unchanged rescan benchmark (fingerprint reuse & zero hashing)
    group.bench_function("unchanged_rescan_100", |b| {
        b.iter(|| {
            let scan_id = Uuid::new_v4().to_string();
            store
                .persist_scan_report_incremental(&scan_id, root, 110, 115, &report_unchanged)
                .unwrap();
        });
    });

    group.finish();
}

criterion_group!(benches, bench_incremental_indexing);
criterion_main!(benches);
