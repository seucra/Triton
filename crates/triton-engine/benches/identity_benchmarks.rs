use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use std::fs::{self, File};
use std::io::Write;
use tempfile::TempDir;
use triton_engine::identity::{CandidateFsObject, ContentIdentityEngine};

fn setup_benchmark_fixture(dir: &TempDir, count: usize) -> Vec<CandidateFsObject> {
    let root = dir.path();
    let mut candidates = Vec::with_capacity(count);

    let shared_payload_a = vec![0xAA; 32768]; // 32 KiB
    let shared_payload_b = vec![0xBB; 32768];

    for i in 0..count {
        let file_path = root.join(format!("file_{i}.bin"));

        let payload = match i % 10 {
            0..=3 => shared_payload_a.clone(),
            4..=6 => shared_payload_b.clone(),
            _ => {
                let mut unique = vec![(i % 256) as u8; 32768];
                unique[0] = (i & 0xFF) as u8;
                unique
            }
        };

        File::create(&file_path)
            .unwrap()
            .write_all(&payload)
            .unwrap();
        let meta = fs::metadata(&file_path).unwrap();

        candidates.push(CandidateFsObject {
            fs_object_id: (i + 1) as i64,
            path: file_path,
            size: payload.len() as u64,
            identity: triton_core::PlatformFileIdentity::new(
                1,
                (i + 100) as u64,
                meta.modified()
                    .unwrap()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_secs() as i64,
                0,
            ),
            is_file: true,
        });
    }

    candidates
}

fn bench_fingerprint_stages(c: &mut Criterion) {
    let dir = TempDir::new().unwrap();
    let file_path = dir.path().join("bench_1mb.bin");

    let payload = vec![0x42u8; 1_048_576]; // 1 MiB
    File::create(&file_path)
        .unwrap()
        .write_all(&payload)
        .unwrap();

    let mut group = c.benchmark_group("fingerprint_stages");
    group.throughput(Throughput::Bytes(1_048_576));

    group.bench_function("quick_xxhash3_1mb", |b| {
        b.iter(|| {
            ContentIdentityEngine::compute_quick_fingerprint(&file_path, 1_048_576).unwrap();
        });
    });

    group.bench_function("sampled_xxhash3_1mb", |b| {
        b.iter(|| {
            ContentIdentityEngine::compute_sampled_fingerprint(&file_path, 1_048_576).unwrap();
        });
    });

    group.bench_function("full_blake3_1mb", |b| {
        b.iter(|| {
            ContentIdentityEngine::compute_full_fingerprint(&file_path).unwrap();
        });
    });

    group.finish();
}

fn bench_progressive_pipeline(c: &mut Criterion) {
    let dir = TempDir::new().unwrap();
    let candidates = setup_benchmark_fixture(&dir, 100);

    let mut group = c.benchmark_group("progressive_pipeline");
    group.throughput(Throughput::Elements(100));

    group.bench_with_input(
        BenchmarkId::new("evaluate_candidates", 100),
        &candidates,
        |b, cands| {
            b.iter(|| {
                ContentIdentityEngine::evaluate_candidates(cands.clone());
            });
        },
    );

    group.finish();
}

criterion_group!(
    benches,
    bench_fingerprint_stages,
    bench_progressive_pipeline
);
criterion_main!(benches);
