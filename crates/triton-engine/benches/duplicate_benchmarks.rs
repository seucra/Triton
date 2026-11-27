use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use std::fs::File;
use std::io::Write;
use tempfile::TempDir;
use triton_engine::{IndexStore, SingleThreadedScanner};

fn setup_duplicate_fixture(dir: &TempDir, count: usize) -> IndexStore {
    let root = dir.path();

    let shared_payload_a = vec![0xAA; 1024]; // 1 KiB
    let shared_payload_b = vec![0xBB; 1024];

    for i in 0..count {
        let file_path = root.join(format!("file_{i}.bin"));
        let payload = match i % 5 {
            0 | 1 => shared_payload_a.clone(),
            2 | 3 => shared_payload_b.clone(),
            _ => vec![(i % 256) as u8; 1024],
        };
        File::create(&file_path)
            .unwrap()
            .write_all(&payload)
            .unwrap();
    }

    let report = SingleThreadedScanner::scan_report(root).unwrap();
    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_id = "bench-scan";
    store
        .persist_scan_report(scan_id, root, 100, 105, &report)
        .unwrap();
    store
        .compute_and_persist_content_identities(scan_id)
        .unwrap();
    store
}

fn bench_duplicate_analysis(c: &mut Criterion) {
    let mut group = c.benchmark_group("duplicate_analysis");

    for size in [100, 500] {
        let dir = TempDir::new().unwrap();
        let store = setup_duplicate_fixture(&dir, size);

        group.throughput(Throughput::Elements(size as u64));

        group.bench_with_input(
            BenchmarkId::new("analyze_duplicates", size),
            &store,
            |b, st| {
                b.iter(|| {
                    st.analyze_duplicates().unwrap();
                });
            },
        );
    }

    group.finish();
}

criterion_group!(benches, bench_duplicate_analysis);
criterion_main!(benches);
