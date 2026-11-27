use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use std::fs::{self, File};
use std::io::Write;
use tempfile::TempDir;
use triton_core::ScanPolicy;
use triton_engine::{ParallelScanner, SingleThreadedScanner};

fn create_synthetic_fixture(num_files: usize) -> TempDir {
    let dir = TempDir::new().expect("failed to create benchmark tempdir");
    let root = dir.path();

    // Create .gitignore
    let gitignore = root.join(".gitignore");
    let mut f_ignore = File::create(&gitignore).unwrap();
    f_ignore.write_all(b"*.tmp\n*.log\nignore_dir/\n").unwrap();

    let files_per_dir = 50;
    let num_dirs = (num_files / files_per_dir).max(1);

    for d in 0..num_dirs {
        let sub = root.join(format!("dir_{d:04}"));
        fs::create_dir_all(&sub).unwrap();

        for f in 0..files_per_dir {
            let ext = match f % 5 {
                0 => "txt",
                1 => "rs",
                2 => "log", // ignored by .gitignore
                3 => "tmp", // ignored by .gitignore
                _ => "json",
            };
            let file_path = sub.join(format!("file_{f:04}.{ext}"));
            let mut file = File::create(&file_path).unwrap();
            let content = format!("Benchmark payload file {f} in dir {d}");
            file.write_all(content.as_bytes()).unwrap();
        }
    }

    dir
}

fn bench_scanners(c: &mut Criterion) {
    let mut group = c.benchmark_group("scanner_traversal");

    // Test Small (100 files), Medium (1,000 files), Large (5,000 files for fast benchmarking)
    let sizes = [100, 1000, 5000];

    for &num_files in &sizes {
        let fixture = create_synthetic_fixture(num_files);
        let root = fixture.path();

        group.throughput(Throughput::Elements(num_files as u64));

        let policy_no_ignore = ScanPolicy {
            respect_ignore: false,
        };
        let policy_ignore = ScanPolicy {
            respect_ignore: true,
        };

        // Single-Threaded Baseline (respect_ignore = false)
        group.bench_with_input(
            BenchmarkId::new("single_threaded_all", num_files),
            &root,
            |b, path| {
                b.iter(|| {
                    SingleThreadedScanner::scan_report_with_policy(path, policy_no_ignore.clone())
                        .unwrap()
                })
            },
        );

        // Parallel Scanner (respect_ignore = false)
        group.bench_with_input(
            BenchmarkId::new("parallel_all", num_files),
            &root,
            |b, path| {
                b.iter(|| {
                    ParallelScanner::scan_report_with_policy(path, policy_no_ignore.clone())
                        .unwrap()
                })
            },
        );

        // Single-Threaded Baseline (respect_ignore = true)
        group.bench_with_input(
            BenchmarkId::new("single_threaded_ignore", num_files),
            &root,
            |b, path| {
                b.iter(|| {
                    SingleThreadedScanner::scan_report_with_policy(path, policy_ignore.clone())
                        .unwrap()
                })
            },
        );

        // Parallel Scanner (respect_ignore = true)
        group.bench_with_input(
            BenchmarkId::new("parallel_ignore", num_files),
            &root,
            |b, path| {
                b.iter(|| {
                    ParallelScanner::scan_report_with_policy(path, policy_ignore.clone()).unwrap()
                })
            },
        );
    }

    group.finish();
}

criterion_group!(benches, bench_scanners);
criterion_main!(benches);
