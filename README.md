# Triton

Triton is a local file intelligence, deduplication, and safe cleanup tool written in Rust. It indexes directory trees into a local SQLite database so you can inspect storage usage, find exact and near duplicates, detect software projects and build artifacts, preview cleanup recommendations, and move files to quarantine with full rollback support.

## Building

Requires a Rust toolchain (1.75+ recommended).

```bash
cargo build --release
```

The binary will be at `target/release/triton`, or you can run commands directly with `cargo run --bin triton -- ...`.

## Usage

### Scan a directory

Index a directory into a SQLite database:

```bash
triton scan /path/to/dir --db triton.db
```

Pass `--respect-ignore` to honor `.gitignore` and `.ignore` files.

### Inspect storage and duplicates

```bash
# Terminal summary dashboard
triton tui --db triton.db

# Exact duplicate groups
triton duplicates --db triton.db

# Analytical queries
triton query --db triton.db summary
triton query --db triton.db largest --limit 20
triton query --db triton.db directories
triton query --db triton.db extensions
triton query --db triton.db projects
triton query --db triton.db similarity --domain image
```

Most commands accept `--json` for machine-readable output.

### Recommendations and safe cleanup

Triton separates facts from actions. Cleanup commands default to a dry-run preview and move files to a quarantine directory rather than deleting them permanently.

```bash
# View cleanup recommendations with risk levels
triton recommend --db triton.db

# Preview a cleanup plan (dry run)
triton clean --db triton.db

# Execute cleanup (quarantines files and records a journal entry)
triton clean --db triton.db --confirm

# Deduplicate exact copies using hardlinks
triton clean --db triton.db --action deduplicate --risk review-required --confirm

# Roll back a previous operation from the journal
triton restore <operation-id> --db triton.db --confirm
```

### Natural-language queries and cleanup

```bash
triton ask "show storage summary" --db triton.db
triton ask "clean up build artifacts in /path/to/project" --db triton.db
```

Cleanup requests through `ask` produce a preview and confirmation token first, and only execute when `--confirm` (and `--token` if specified) is provided.

### Incremental watch mode

Keep an existing index up to date without running a full rescan:

```bash
triton watch /path/to/dir --db triton.db --once
```

Omit `--once` to poll continuously.

## Project layout

- `crates/triton-core` — shared data models, path normalization, and platform metadata traits.
- `crates/triton-engine` — scanner, progressive hashing (xxHash3 + BLAKE3), perceptual similarity (dHash / SimHash), SQLite index, project/artifact detection, recommendation engine, remediation journal, watch engine, and query/reasoning layer.
- `crates/triton-cli` — command-line interface and terminal dashboard.

## License

Dual-licensed under MIT or Apache-2.0.
