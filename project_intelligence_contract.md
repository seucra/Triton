# Triton Project Intelligence & Artifact Classification Contract (Phase 2H)

## 1. Overview & Architectural Scope

The **Project Intelligence & Artifact Classification Subsystem** provides deterministic, marker-based detection of software project roots, establishes hierarchical ownership of filesystem entities via nearest-ancestor semantics, assigns deterministic member roles, and classifies generated/build artifacts with explainable evidence.

Temporal Intelligence is **closed and frozen**. This subsystem builds upon the authoritative relational foundation established in previous phases (`fs_objects`, `file_paths`, `file_version_states`, `scan_observations`, and `scans`) without introducing redundant graph edges or ad-hoc relationship structures.

---

## 2. Supported Project Markers & Marker-Based Detection

Project detection is strictly marker-based. Configuration files are **not parsed** at this stage.

### Authoritative Marker Registry & Precedence

When multiple project markers exist within the same directory, priority resolves the project type and marker file assignment deterministically:

| Priority | Marker File | Inferred Project Type | Description |
| :--- | :--- | :--- | :--- |
| **1** | `Cargo.toml` | `Rust/Cargo` | Rust Cargo manifest |
| **2** | `package.json` | `Node.js/JavaScript/TypeScript` | Node.js npm/pnpm/yarn manifest |
| **3** | `pyproject.toml` | `Python` | Python modern packaging manifest |
| **4** | `requirements.txt` | `Python` | Python pip dependencies file |
| **5** | `go.mod` | `Go` | Go modules definition |
| **6** | `pom.xml` | `Maven/Java` | Apache Maven project descriptor |
| **7** | `build.gradle.kts` | `Gradle` | Gradle Kotlin DSL script |
| **8** | `build.gradle` | `Gradle` | Gradle Groovy DSL script |
| **9** | `CMakeLists.txt` | `C/C++` | CMake build configuration |
| **10** | `Makefile` | `Make` | Make build automation script |
| **11** | `.git` | `Git project root` | Git VCS root directory or pointer |

---

## 3. Nested Projects & Nearest-Project-Root Semantics

The subsystem natively supports nested project roots (e.g., a Rust workspace containing a Node.js frontend subdirectory).

### Hierarchy & Membership Rules:

1. **Nested Project Independence**:
   - Both parent and nested child directories with markers are registered as separate, valid projects in `projects`.
2. **Nearest-Ancestor-Root Rule**:
   - A file or directory path `P` belongs exclusively to the detected project root `R` that is an ancestor prefix of `P` (`P.starts_with(R)`) with the **longest path length** (maximum path component count).
3. **No Redundant / Multi-Project Membership**:
   - A path is assigned to at most **one** project. A file inside `workspace/frontend/src/index.ts` belongs to `workspace/frontend`, and is **never** assigned to `workspace`.
4. **Project Root Self-Membership**:
   - A project root directory itself and its marker files belong to that project.
5. **Files Outside All Projects**:
   - Files and directories located outside any detected project root hierarchy are indexed in `fs_objects` and `file_paths`, but receive **no entry** in `project_members`.

---

## 4. Deterministic Project Member Roles

Member roles are inferred deterministically based strictly on existing filesystem facts without heuristic or ML/LLM guesswork:

| Role | Deterministic Classification Conditions |
| :--- | :--- |
| **`Dependency`** | Path contains `/node_modules/`, `/vendor/`, `/third_party/`, `/packages/`, `/.pnpm/`, `/Pods/`, or `/.cargo/vendor/`. |
| **`Generated`** | Path directory component contains `/target/`, `/__pycache__/`, `/dist/`, `/build/` (non-leaf/output), `/.cache/`, `/.next/`, `/coverage/`, `/.turbo/`, `/out/`, `/bin/`, or compiled binary extensions (`.pyc`, `.o`, `.class`, `.so`, `.dylib`, `.dll`, `.exe`, `.a`, `.min.js`, `.min.css`). |
| **`Documentation`** | Filename is `README*`, `LICENSE*`, `AUTHORS`, `CONTRIBUTORS`, `CONTRIBUTING*`, `CHANGELOG*`, `NOTICE`, `PATENTS` (case-insensitive), or path is in `/docs/`, `/doc/`, `/documentation/`, `/manual/`, `/guides/`, or extension is `md`, `markdown`, `rst`, `adoc`, `pdf`, `epub`. |
| **`Configuration`** | Filename is `Cargo.toml`, `Cargo.lock`, `package.json`, `package-lock.json`, `yarn.lock`, `pnpm-lock.yaml`, `pyproject.toml`, `requirements.txt`, `Pipfile*`, `setup.py`, `setup.cfg`, `tox.ini`, `CMakeLists.txt`, `Makefile*`, `go.mod`, `go.sum`, `pom.xml`, `build.gradle*`, `settings.gradle*`, `Dockerfile`, `docker-compose.yml`, `tsconfig.json`, `jsconfig.json`, `.gitignore`, `.gitattributes`, `.editorconfig`, `.env*`, or extension is `toml`, `yaml`, `yml`, `ini`, `conf`, `config`, `properties`. |
| **`Asset`** | Path is in `/assets/`, `/static/`, `/public/`, `/media/`, `/images/`, `/fonts/`, or extension is an image/audio/video/font format (`.png`, `.jpg`, `.jpeg`, `.gif`, `.svg`, `.webp`, `.ico`, `.mp3`, `.wav`, `.flac`, `.mp4`, `.webm`, `.ttf`, `.woff`, `.woff2`, etc.). |
| **`Source`** | Extension identifies code (`.rs`, `.py`, `.js`, `.ts`, `.jsx`, `.tsx`, `.c`, `.cpp`, `.cc`, `.h`, `.hpp`, `.go`, `.java`, `.kt`, `.rb`, `.php`, `.cs`, `.sh`, `.swift`, `.sql`, `.html`, `.css`, etc.) or filename is `build.rs`. Default role fallback for unassigned project files. |

---

## 5. Generated Artifact Classification & Evidence Semantics

The subsystem evaluates physical regular file objects (`file_version_states.is_file = 1`) against explicit rules and persists evidence-backed classifications into `file_artifact_classifications`.

### Semantic Non-Destructive Guarantee:
- Classification means strictly: **"this object matches rule X"**.
- Classification **does NOT claim** that a file is safe to delete or should be deleted.

### Authoritative Classification Rules:
1. **Cargo Target**:
   - `category`: `"cargo_target"`
   - `evidence_rule`: `"cargo_target_dir"`
   - `reason`: `"Path is located inside Cargo target/ build directory"`
2. **Node Modules**:
   - `category`: `"node_modules"`
   - `evidence_rule`: `"node_modules_dir"`
   - `reason`: `"Path is located inside node_modules/ dependency directory"`
3. **Python Bytecode Cache**:
   - `category`: `"pycache"`
   - `evidence_rule`: `"pycache_dir"`
   - `reason`: `"Path is located inside Python __pycache__/ bytecode directory"`
4. **Build Output / Distribution**:
   - `category`: `"build_dist"`
   - `evidence_rule`: `"build_dist_dir"`
   - `reason`: `"Path is located inside build/ or dist/ directory"`
5. **Framework / System Cache**:
   - `category`: `"cache_dir"`
   - `evidence_rule`: `"cache_dir"`
   - `reason`: `"Path is located inside .cache/ directory"`
6. **Compiled Binary / Bytecode**:
   - `category`: `"compiled_binary"`
   - `evidence_rule`: `"compiled_binary_extension"`
   - `reason`: `"File extension indicates compiled binary or bytecode"`
7. **Minified Asset**:
   - `category`: `"minified_asset"`
   - `evidence_rule`: `"minified_asset"`
   - `reason`: `"Filename pattern indicates minified web asset"`

---

## 6. Persistence & Relational Structure

Project detection and artifact classifications are persisted transactionally in the relational schema:

### `projects`
- `id INTEGER PRIMARY KEY AUTOINCREMENT`
- `root_path TEXT NOT NULL UNIQUE`
- `project_type TEXT NOT NULL`
- `marker_file TEXT NOT NULL`
- `detected_at_scan_id TEXT NOT NULL`
- `created_at INTEGER NOT NULL`

### `project_members`
- `project_id INTEGER NOT NULL`
- `fs_object_id INTEGER NOT NULL`
- `path_id INTEGER NOT NULL`
- `role TEXT NOT NULL`
- `PRIMARY KEY(project_id, fs_object_id, path_id)`
- `FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE`
- `FOREIGN KEY(fs_object_id) REFERENCES fs_objects(id) ON DELETE CASCADE`
- `FOREIGN KEY(path_id) REFERENCES file_paths(id) ON DELETE CASCADE`

### `file_artifact_classifications`
- `fs_object_id INTEGER PRIMARY KEY`
- `category TEXT NOT NULL`
- `evidence_rule TEXT NOT NULL`
- `reason TEXT NOT NULL`
- `detected_at_scan_id TEXT NOT NULL`
- `created_at INTEGER NOT NULL`
- `FOREIGN KEY(fs_object_id) REFERENCES fs_objects(id) ON DELETE CASCADE`
- `FOREIGN KEY(detected_at_scan_id) REFERENCES scans(id) ON DELETE CASCADE`

### Idempotency Guarantee
Repeated executions of `ProjectAnalyzer::analyze_and_persist` over identical database state produce identical project records, project IDs, member associations, and artifact classifications.

---

## 7. Deterministic Ordering

All analytical reports and queries guarantee strict deterministic ordering:
- **Projects**: `root_path ASC`
- **Project Members**: `raw_path ASC, fs_object_id ASC`
- **Artifact Classifications**: `fs_object_id ASC, category ASC`

Serialized JSON outputs are 100% byte-for-byte identical across runs over identical database states.

---

## 8. Explicit Subsystem Limitations

1. **No Project Manifest Parsing**: Manifest file contents (e.g. `Cargo.toml` dependencies or `package.json` scripts) are not parsed during this phase.
2. **No Generic Relationship Graph Insertion**: Project memberships remain encapsulated within `project_members`; no redundant edges are added to `file_relationships`.
3. **No Automatic Remediation**: Triton does not perform automatic deletion or cleanup of classified artifacts.
4. **No LLM / Heuristic Guessing**: Project detection and role inference remain entirely deterministic and explainable.
