use std::fs::{self, File};
use std::io::Write;
use tempfile::tempdir;
use triton_core::{normalize_path, ProjectMemberRole};
use triton_engine::{IndexStore, ProjectAnalyzer, QueryEngine, SingleThreadedScanner};

#[test]
fn test_a_cargo_project_detection() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("Cargo.toml"))
        .unwrap()
        .write_all(b"[package]\nname = \"my_pkg\"\n")
        .unwrap();
    fs::create_dir_all(root.join("src")).unwrap();
    File::create(root.join("src/main.rs"))
        .unwrap()
        .write_all(b"fn main() {}")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let proj_report = store.analyze_projects("scan-1").unwrap();
    assert_eq!(proj_report.total_projects, 1);
    assert_eq!(proj_report.projects[0].project_type, "Rust/Cargo");
    assert_eq!(proj_report.projects[0].marker_file, "Cargo.toml");
    assert_eq!(proj_report.projects[0].root_path, normalize_path(root));
}

#[test]
fn test_b_node_project_detection() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("package.json"))
        .unwrap()
        .write_all(b"{\"name\": \"my-app\"}")
        .unwrap();
    fs::create_dir_all(root.join("src")).unwrap();
    File::create(root.join("src/index.js"))
        .unwrap()
        .write_all(b"console.log('hello');")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let proj_report = store.analyze_projects("scan-1").unwrap();
    assert_eq!(proj_report.total_projects, 1);
    assert_eq!(
        proj_report.projects[0].project_type,
        "Node.js/JavaScript/TypeScript"
    );
    assert_eq!(proj_report.projects[0].marker_file, "package.json");
}

#[test]
fn test_c_python_project_detection() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let pyproj_dir = root.join("pyproj");
    fs::create_dir_all(&pyproj_dir).unwrap();
    File::create(pyproj_dir.join("pyproject.toml"))
        .unwrap()
        .write_all(b"[project]\nname = \"app\"\n")
        .unwrap();

    let req_dir = root.join("reqproj");
    fs::create_dir_all(&req_dir).unwrap();
    File::create(req_dir.join("requirements.txt"))
        .unwrap()
        .write_all(b"flask>=2.0\n")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let proj_report = store.analyze_projects("scan-1").unwrap();
    assert_eq!(proj_report.total_projects, 2);
    for p in &proj_report.projects {
        assert_eq!(p.project_type, "Python");
    }
}

#[test]
fn test_d_cmake_make_go_java_marker_detection() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let cmake_dir = root.join("cmake_app");
    fs::create_dir_all(&cmake_dir).unwrap();
    File::create(cmake_dir.join("CMakeLists.txt"))
        .unwrap()
        .write_all(b"cmake_minimum_required(VERSION 3.10)\n")
        .unwrap();

    let make_dir = root.join("make_app");
    fs::create_dir_all(&make_dir).unwrap();
    File::create(make_dir.join("Makefile"))
        .unwrap()
        .write_all(b"all:\n\techo done\n")
        .unwrap();

    let go_dir = root.join("go_app");
    fs::create_dir_all(&go_dir).unwrap();
    File::create(go_dir.join("go.mod"))
        .unwrap()
        .write_all(b"module example.com/app\n")
        .unwrap();

    let maven_dir = root.join("maven_app");
    fs::create_dir_all(&maven_dir).unwrap();
    File::create(maven_dir.join("pom.xml"))
        .unwrap()
        .write_all(b"<project></project>\n")
        .unwrap();

    let gradle_dir = root.join("gradle_app");
    fs::create_dir_all(&gradle_dir).unwrap();
    File::create(gradle_dir.join("build.gradle"))
        .unwrap()
        .write_all(b"plugins { id 'java' }\n")
        .unwrap();

    let gradlekts_dir = root.join("gradlekts_app");
    fs::create_dir_all(&gradlekts_dir).unwrap();
    File::create(gradlekts_dir.join("build.gradle.kts"))
        .unwrap()
        .write_all(b"plugins { kotlin(\"jvm\") }\n")
        .unwrap();

    let git_dir = root.join("git_only_app");
    fs::create_dir_all(git_dir.join(".git")).unwrap();
    File::create(git_dir.join(".git/config"))
        .unwrap()
        .write_all(b"[core]\n")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let proj_report = store.analyze_projects("scan-1").unwrap();
    assert_eq!(proj_report.total_projects, 7);

    let types: Vec<&str> = proj_report
        .projects
        .iter()
        .map(|p| p.project_type.as_str())
        .collect();
    assert!(types.contains(&"C/C++"));
    assert!(types.contains(&"Make"));
    assert!(types.contains(&"Go"));
    assert!(types.contains(&"Maven/Java"));
    assert!(types.contains(&"Gradle"));
    assert!(types.contains(&"Git project root"));
}

#[test]
fn test_e_unknown_directory() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    fs::create_dir_all(root.join("sub")).unwrap();
    File::create(root.join("sub/random_file.xyz"))
        .unwrap()
        .write_all(b"random content")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let proj_report = store.analyze_projects("scan-1").unwrap();
    assert_eq!(proj_report.total_projects, 0);
    assert_eq!(proj_report.total_members, 0);
}

#[test]
fn test_f_nested_project_roots() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("Cargo.toml"))
        .unwrap()
        .write_all(b"[package]\nname = \"root\"\n")
        .unwrap();
    let frontend_dir = root.join("frontend");
    fs::create_dir_all(&frontend_dir).unwrap();
    File::create(frontend_dir.join("package.json"))
        .unwrap()
        .write_all(b"{\"name\": \"frontend\"}")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let proj_report = store.analyze_projects("scan-1").unwrap();
    assert_eq!(proj_report.total_projects, 2);

    let norm_root = normalize_path(root);
    let norm_frontend = normalize_path(&frontend_dir);

    assert_eq!(proj_report.projects[0].root_path, norm_root);
    assert_eq!(proj_report.projects[0].project_type, "Rust/Cargo");

    assert_eq!(proj_report.projects[1].root_path, norm_frontend);
    assert_eq!(
        proj_report.projects[1].project_type,
        "Node.js/JavaScript/TypeScript"
    );
}

#[test]
fn test_g_nearest_project_membership() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("Cargo.toml"))
        .unwrap()
        .write_all(b"[package]\nname = \"root\"\n")
        .unwrap();
    fs::create_dir_all(root.join("src")).unwrap();
    File::create(root.join("src/main.rs"))
        .unwrap()
        .write_all(b"fn main() {}")
        .unwrap();

    let frontend_dir = root.join("frontend");
    fs::create_dir_all(frontend_dir.join("src")).unwrap();
    File::create(frontend_dir.join("package.json"))
        .unwrap()
        .write_all(b"{\"name\": \"frontend\"}")
        .unwrap();
    File::create(frontend_dir.join("src/index.ts"))
        .unwrap()
        .write_all(b"export const x = 1;")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let proj_report = store.analyze_projects("scan-1").unwrap();
    assert_eq!(proj_report.total_projects, 2);

    let root_proj = &proj_report.projects[0];
    let frontend_proj = &proj_report.projects[1];

    let root_members = store.get_project_members(root_proj.id).unwrap();
    let frontend_members = store.get_project_members(frontend_proj.id).unwrap();

    let root_member_paths: Vec<String> = root_members
        .iter()
        .map(|m| m.path.to_string_lossy().to_string())
        .collect();
    let frontend_member_paths: Vec<String> = frontend_members
        .iter()
        .map(|m| m.path.to_string_lossy().to_string())
        .collect();

    // src/main.rs belongs to root project
    assert!(root_member_paths.iter().any(|p| p.ends_with("src/main.rs")));
    assert!(!frontend_member_paths
        .iter()
        .any(|p| p.ends_with("src/main.rs")));

    // frontend/src/index.ts belongs to frontend project only (nearest root)
    assert!(frontend_member_paths
        .iter()
        .any(|p| p.ends_with("frontend/src/index.ts")));
    assert!(!root_member_paths
        .iter()
        .any(|p| p.ends_with("frontend/src/index.ts")));
}

#[test]
fn test_h_files_outside_projects() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let proj_dir = root.join("my_project");
    fs::create_dir_all(&proj_dir).unwrap();
    File::create(proj_dir.join("Cargo.toml"))
        .unwrap()
        .write_all(b"[package]\nname = \"p\"\n")
        .unwrap();
    File::create(proj_dir.join("main.rs"))
        .unwrap()
        .write_all(b"fn main() {}")
        .unwrap();

    let outside_dir = root.join("outside");
    fs::create_dir_all(&outside_dir).unwrap();
    File::create(outside_dir.join("loose_file.txt"))
        .unwrap()
        .write_all(b"outside project")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let proj_report = store.analyze_projects("scan-1").unwrap();
    assert_eq!(proj_report.total_projects, 1);

    let members = store
        .get_project_members(proj_report.projects[0].id)
        .unwrap();
    for m in &members {
        assert!(!m.path.to_string_lossy().contains("loose_file.txt"));
    }
}

#[test]
fn test_i_project_detection_idempotency() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("Cargo.toml"))
        .unwrap()
        .write_all(b"[package]\nname = \"p\"\n")
        .unwrap();
    fs::create_dir_all(root.join("src")).unwrap();
    File::create(root.join("src/lib.rs"))
        .unwrap()
        .write_all(b"pub fn foo() {}")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let report1 = store.analyze_projects("scan-1").unwrap();
    let json1 = report1.to_json().unwrap();

    let report2 = store.analyze_projects("scan-1").unwrap();
    let json2 = report2.to_json().unwrap();

    assert_eq!(report1, report2);
    assert_eq!(json1, json2);
}

#[test]
fn test_j_source_role() {
    assert_eq!(
        ProjectAnalyzer::infer_member_role(std::path::Path::new("/proj/src/main.rs")),
        ProjectMemberRole::Source
    );
    assert_eq!(
        ProjectAnalyzer::infer_member_role(std::path::Path::new("/proj/app/server.py")),
        ProjectMemberRole::Source
    );
    assert_eq!(
        ProjectAnalyzer::infer_member_role(std::path::Path::new("/proj/frontend/app.tsx")),
        ProjectMemberRole::Source
    );
    assert_eq!(
        ProjectAnalyzer::infer_member_role(std::path::Path::new("/proj/main.go")),
        ProjectMemberRole::Source
    );
}

#[test]
fn test_k_configuration_role() {
    assert_eq!(
        ProjectAnalyzer::infer_member_role(std::path::Path::new("/proj/Cargo.toml")),
        ProjectMemberRole::Configuration
    );
    assert_eq!(
        ProjectAnalyzer::infer_member_role(std::path::Path::new("/proj/package.json")),
        ProjectMemberRole::Configuration
    );
    assert_eq!(
        ProjectAnalyzer::infer_member_role(std::path::Path::new("/proj/.env")),
        ProjectMemberRole::Configuration
    );
    assert_eq!(
        ProjectAnalyzer::infer_member_role(std::path::Path::new("/proj/tsconfig.json")),
        ProjectMemberRole::Configuration
    );
    assert_eq!(
        ProjectAnalyzer::infer_member_role(std::path::Path::new("/proj/pyproject.toml")),
        ProjectMemberRole::Configuration
    );
}

#[test]
fn test_l_documentation_role() {
    assert_eq!(
        ProjectAnalyzer::infer_member_role(std::path::Path::new("/proj/README.md")),
        ProjectMemberRole::Documentation
    );
    assert_eq!(
        ProjectAnalyzer::infer_member_role(std::path::Path::new("/proj/LICENSE")),
        ProjectMemberRole::Documentation
    );
    assert_eq!(
        ProjectAnalyzer::infer_member_role(std::path::Path::new("/proj/docs/architecture.md")),
        ProjectMemberRole::Documentation
    );
    assert_eq!(
        ProjectAnalyzer::infer_member_role(std::path::Path::new("/proj/CHANGELOG.md")),
        ProjectMemberRole::Documentation
    );
}

#[test]
fn test_m_asset_role() {
    assert_eq!(
        ProjectAnalyzer::infer_member_role(std::path::Path::new("/proj/logo.png")),
        ProjectMemberRole::Asset
    );
    assert_eq!(
        ProjectAnalyzer::infer_member_role(std::path::Path::new("/proj/assets/font.ttf")),
        ProjectMemberRole::Asset
    );
    assert_eq!(
        ProjectAnalyzer::infer_member_role(std::path::Path::new("/proj/public/icon.svg")),
        ProjectMemberRole::Asset
    );
}

#[test]
fn test_n_generated_role() {
    assert_eq!(
        ProjectAnalyzer::infer_member_role(std::path::Path::new("/proj/target/debug/app")),
        ProjectMemberRole::Generated
    );
    assert_eq!(
        ProjectAnalyzer::infer_member_role(std::path::Path::new("/proj/dist/bundle.js")),
        ProjectMemberRole::Generated
    );
    assert_eq!(
        ProjectAnalyzer::infer_member_role(std::path::Path::new("/proj/__pycache__/app.pyc")),
        ProjectMemberRole::Generated
    );
    assert_eq!(
        ProjectAnalyzer::infer_member_role(std::path::Path::new("/proj/build/out.bin")),
        ProjectMemberRole::Generated
    );
}

#[test]
fn test_o_dependency_role() {
    assert_eq!(
        ProjectAnalyzer::infer_member_role(std::path::Path::new(
            "/proj/node_modules/react/index.js"
        )),
        ProjectMemberRole::Dependency
    );
    assert_eq!(
        ProjectAnalyzer::infer_member_role(std::path::Path::new("/proj/vendor/lib.c")),
        ProjectMemberRole::Dependency
    );
    assert_eq!(
        ProjectAnalyzer::infer_member_role(std::path::Path::new("/proj/third_party/sqlite.c")),
        ProjectMemberRole::Dependency
    );
}

#[test]
fn test_p_cargo_target_classification() {
    let path = std::path::Path::new("/home/user/project/target/debug/app");
    let classified = ProjectAnalyzer::classify_artifact(path);
    assert!(classified.is_some());
    let (cat, rule, reason) = classified.unwrap();
    assert_eq!(cat, "cargo_target");
    assert_eq!(rule, "cargo_target_dir");
    assert!(reason.contains("Cargo target/"));
}

#[test]
fn test_q_node_modules_classification() {
    let path = std::path::Path::new("/home/user/app/node_modules/express/index.js");
    let classified = ProjectAnalyzer::classify_artifact(path);
    assert!(classified.is_some());
    let (cat, rule, reason) = classified.unwrap();
    assert_eq!(cat, "node_modules");
    assert_eq!(rule, "node_modules_dir");
    assert!(reason.contains("node_modules/"));
}

#[test]
fn test_r_pycache_classification() {
    let path = std::path::Path::new("/home/user/app/__pycache__/main.cpython-310.pyc");
    let classified = ProjectAnalyzer::classify_artifact(path);
    assert!(classified.is_some());
    let (cat, rule, reason) = classified.unwrap();
    assert_eq!(cat, "pycache");
    assert_eq!(rule, "pycache_dir");
    assert!(reason.contains("__pycache__/"));
}

#[test]
fn test_s_build_dist_classification() {
    let path_dist = std::path::Path::new("/home/user/app/dist/bundle.js");
    let classified_dist = ProjectAnalyzer::classify_artifact(path_dist);
    assert!(classified_dist.is_some());
    let (cat, rule, _) = classified_dist.unwrap();
    assert_eq!(cat, "build_dist");
    assert_eq!(rule, "build_dist_dir");

    let path_build = std::path::Path::new("/home/user/app/build/output.bin");
    let classified_build = ProjectAnalyzer::classify_artifact(path_build);
    assert!(classified_build.is_some());
    let (cat, rule, _) = classified_build.unwrap();
    assert_eq!(cat, "build_dist");
    assert_eq!(rule, "build_dist_dir");
}

#[test]
fn test_t_cache_classification() {
    let path = std::path::Path::new("/home/user/app/.cache/temp_file.dat");
    let classified = ProjectAnalyzer::classify_artifact(path);
    assert!(classified.is_some());
    let (cat, rule, _) = classified.unwrap();
    assert_eq!(cat, "cache_dir");
    assert_eq!(rule, "cache_dir");
}

#[test]
fn test_u_normal_source_not_classified() {
    let path = std::path::Path::new("/home/user/project/src/main.rs");
    assert!(ProjectAnalyzer::classify_artifact(path).is_none());

    let path2 = std::path::Path::new("/home/user/project/app/components/Button.tsx");
    assert!(ProjectAnalyzer::classify_artifact(path2).is_none());

    let path3 = std::path::Path::new("/home/user/project/docs/index.md");
    assert!(ProjectAnalyzer::classify_artifact(path3).is_none());
}

#[test]
fn test_v_evidence_rule_persistence() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("Cargo.toml"))
        .unwrap()
        .write_all(b"[package]\nname = \"p\"\n")
        .unwrap();
    fs::create_dir_all(root.join("target/debug")).unwrap();
    File::create(root.join("target/debug/app"))
        .unwrap()
        .write_all(b"ELF binary payload")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    store.analyze_projects("scan-1").unwrap();

    let art_report = store.get_artifact_classifications().unwrap();
    assert_eq!(art_report.total_classified, 1);
    let art = &art_report.classifications[0];
    assert_eq!(art.category, "cargo_target");
    assert_eq!(art.evidence_rule, "cargo_target_dir");
    assert!(art.reason.contains("Cargo target/"));
    assert_eq!(art.detected_at_scan_id, "scan-1");
}

#[test]
fn test_w_deterministic_ordering() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    // Create multiple nested projects
    let proj_b = root.join("b_project");
    fs::create_dir_all(&proj_b).unwrap();
    File::create(proj_b.join("Cargo.toml"))
        .unwrap()
        .write_all(b"[package]\nname = \"b\"\n")
        .unwrap();

    let proj_a = root.join("a_project");
    fs::create_dir_all(&proj_a).unwrap();
    File::create(proj_a.join("package.json"))
        .unwrap()
        .write_all(b"{\"name\": \"a\"}")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();

    let proj_report = store.analyze_projects("scan-1").unwrap();
    assert_eq!(proj_report.total_projects, 2);
    // root_path ASC ordering
    assert!(proj_report.projects[0].root_path < proj_report.projects[1].root_path);
}

#[test]
fn test_x_empty_database() {
    let mut store = IndexStore::open_in_memory().unwrap();
    let proj_report = store.analyze_projects("nonexistent-scan").unwrap();
    assert_eq!(proj_report.total_projects, 0);
    assert_eq!(proj_report.total_members, 0);

    let art_report = store.get_artifact_classifications().unwrap();
    assert_eq!(art_report.total_classified, 0);
}

#[test]
fn test_y_readonly_query_compatibility() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("Cargo.toml"))
        .unwrap()
        .write_all(b"[package]\nname = \"p\"\n")
        .unwrap();
    fs::create_dir_all(root.join("target")).unwrap();
    File::create(root.join("target/app"))
        .unwrap()
        .write_all(b"binary")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report)
        .unwrap();
    store.analyze_projects("scan-1").unwrap();

    // Read-only query execution through QueryEngine
    let conn = store.raw_connection();
    let projects = QueryEngine::projects(conn).unwrap();
    assert_eq!(projects.total_projects, 1);

    let members = QueryEngine::project_members(conn, projects.projects[0].id).unwrap();
    assert!(!members.is_empty());

    let artifacts = QueryEngine::artifact_classifications(conn).unwrap();
    assert_eq!(artifacts.total_classified, 1);
}
