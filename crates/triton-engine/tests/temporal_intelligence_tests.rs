use std::fs::{self, File};
use std::io::Write;
use tempfile::tempdir;
use triton_core::{ScanReport, ScanSummary, TemporalEventType};
use triton_engine::{IndexStore, SingleThreadedScanner, TemporalAnalyzer};

#[test]
fn test_a_initial_scan_created_events() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("file1.txt"))
        .unwrap()
        .write_all(b"content 1")
        .unwrap();
    File::create(root.join("file2.txt"))
        .unwrap()
        .write_all(b"content 2")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();

    let count =
        TemporalAnalyzer::evaluate_and_persist_events(store.raw_connection_mut(), "scan-1", None)
            .unwrap();

    assert_eq!(count, 2);

    let history =
        TemporalAnalyzer::get_temporal_history(store.raw_connection(), Some("scan-1"), 10).unwrap();

    assert_eq!(history.events.len(), 2);
    assert_eq!(history.events[0].event_type, TemporalEventType::Created);
    assert_eq!(history.events[1].event_type, TemporalEventType::Created);
}

#[test]
fn test_b_unchanged_second_scan_no_false_events() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("file1.txt"))
        .unwrap()
        .write_all(b"content 1")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();

    TemporalAnalyzer::evaluate_and_persist_events(store.raw_connection_mut(), "scan-1", None)
        .unwrap();

    // Second scan with unchanged file
    let report2 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-2", root, 110, 115, &report2)
        .unwrap();

    let count2 =
        TemporalAnalyzer::evaluate_and_persist_events(store.raw_connection_mut(), "scan-2", None)
            .unwrap();

    assert_eq!(count2, 0);
}

#[test]
fn test_c_metadata_change_modified() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let file_path = root.join("file1.txt");

    File::create(&file_path)
        .unwrap()
        .write_all(b"initial")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();

    // Modify content
    std::thread::sleep(std::time::Duration::from_millis(10));
    File::create(&file_path)
        .unwrap()
        .write_all(b"updated longer content")
        .unwrap();

    let report2 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-2", root, 110, 115, &report2)
        .unwrap();

    let count2 =
        TemporalAnalyzer::evaluate_and_persist_events(store.raw_connection_mut(), "scan-2", None)
            .unwrap();

    assert_eq!(count2, 1);

    let history =
        TemporalAnalyzer::get_temporal_history(store.raw_connection(), Some("scan-2"), 10).unwrap();

    assert_eq!(history.events[0].event_type, TemporalEventType::Modified);
}

#[test]
fn test_d_rename_moved() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let file1 = root.join("file1.txt");
    let file2 = root.join("file2.txt");

    File::create(&file1).unwrap().write_all(b"data").unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();

    // Rename file1 to file2
    fs::rename(&file1, &file2).unwrap();

    let report2 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-2", root, 110, 115, &report2)
        .unwrap();

    let count2 =
        TemporalAnalyzer::evaluate_and_persist_events(store.raw_connection_mut(), "scan-2", None)
            .unwrap();

    assert_eq!(count2, 1);

    let history =
        TemporalAnalyzer::get_temporal_history(store.raw_connection(), Some("scan-2"), 10).unwrap();

    assert_eq!(history.events[0].event_type, TemporalEventType::Moved);
    assert_eq!(history.events[0].path, file2);
    assert_eq!(history.events[0].old_path, Some(file1));
}

#[test]
fn test_e_file_deletion_after_complete_scan_removed() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let file_path = root.join("delete_me.txt");

    File::create(&file_path)
        .unwrap()
        .write_all(b"temp")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();

    fs::remove_file(&file_path).unwrap();

    let report2 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-2", root, 110, 115, &report2)
        .unwrap();

    let count2 =
        TemporalAnalyzer::evaluate_and_persist_events(store.raw_connection_mut(), "scan-2", None)
            .unwrap();

    assert_eq!(count2, 1);

    let history =
        TemporalAnalyzer::get_temporal_history(store.raw_connection(), Some("scan-2"), 10).unwrap();

    assert_eq!(history.events[0].event_type, TemporalEventType::Removed);
    assert_eq!(history.events[0].path, file_path);
}

#[test]
fn test_f_deletion_observed_through_incomplete_scan_no_removed() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let file_path = root.join("file.txt");

    File::create(&file_path)
        .unwrap()
        .write_all(b"hello")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();

    fs::remove_file(&file_path).unwrap();

    // Create incomplete scan (error_count > 0, is_complete = false)
    let mut incomplete_summary = ScanSummary::default();
    incomplete_summary.add_error(); // is_complete = false, error_count = 1
    let report2 = ScanReport::new(incomplete_summary, vec![]);

    store
        .persist_scan_report_incremental("scan-2-incomplete", root, 110, 115, &report2)
        .unwrap();

    let count2 = TemporalAnalyzer::evaluate_and_persist_events(
        store.raw_connection_mut(),
        "scan-2-incomplete",
        None,
    )
    .unwrap();

    // Incomplete scan must NOT produce removal events!
    assert_eq!(count2, 0);
}

#[test]
fn test_g_reappearance_after_one_complete_scan_absence() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let file_path = root.join("transient.txt");

    File::create(&file_path)
        .unwrap()
        .write_all(b"transient data")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();

    // Scan 1: present
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();

    // Delete for Scan 2
    fs::remove_file(&file_path).unwrap();

    // Scan 2: complete scan, file absent
    let report2 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-2", root, 110, 115, &report2)
        .unwrap();
    TemporalAnalyzer::evaluate_and_persist_events(store.raw_connection_mut(), "scan-2", None)
        .unwrap();

    // Recreate file for Scan 3 with identical physical identity
    File::create(&file_path)
        .unwrap()
        .write_all(b"transient data")
        .unwrap();

    let mut report3 = SingleThreadedScanner::scan_report(root).unwrap();
    report3.entries[0].identity = report1.entries[0].identity;
    store
        .persist_scan_report_incremental("scan-3", root, 120, 125, &report3)
        .unwrap();

    let count3 =
        TemporalAnalyzer::evaluate_and_persist_events(store.raw_connection_mut(), "scan-3", None)
            .unwrap();

    assert_eq!(count3, 1);

    let history =
        TemporalAnalyzer::get_temporal_history(store.raw_connection(), Some("scan-3"), 10).unwrap();

    assert_eq!(history.events[0].event_type, TemporalEventType::Reappeared);
    assert_eq!(history.events[0].path, file_path);
    assert_eq!(
        history.events[0].baseline_scan_id,
        Some("scan-1".to_string())
    );
}

#[test]
fn test_h_reappearance_after_multiple_complete_scan_absences() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let file_path = root.join("multi_absent.txt");

    File::create(&file_path)
        .unwrap()
        .write_all(b"multi data")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();

    // Scan 1: present
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();

    fs::remove_file(&file_path).unwrap();

    // Scan 2: absent
    let report2 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-2", root, 110, 115, &report2)
        .unwrap();

    // Scan 3: absent
    let report3 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-3", root, 120, 125, &report3)
        .unwrap();

    // Recreate for Scan 4
    File::create(&file_path)
        .unwrap()
        .write_all(b"multi data")
        .unwrap();

    // Scan 4: present again with identical physical identity
    let mut report4 = SingleThreadedScanner::scan_report(root).unwrap();
    report4.entries[0].identity = report1.entries[0].identity;
    store
        .persist_scan_report_incremental("scan-4", root, 130, 135, &report4)
        .unwrap();

    let count4 =
        TemporalAnalyzer::evaluate_and_persist_events(store.raw_connection_mut(), "scan-4", None)
            .unwrap();

    assert_eq!(count4, 1);

    let history =
        TemporalAnalyzer::get_temporal_history(store.raw_connection(), Some("scan-4"), 10).unwrap();

    assert_eq!(history.events[0].event_type, TemporalEventType::Reappeared);
    assert_eq!(
        history.events[0].baseline_scan_id,
        Some("scan-1".to_string())
    );
}

#[test]
fn test_i_incomplete_intermediate_scan_does_not_establish_reappearance_history() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let file_path = root.join("file.txt");

    File::create(&file_path)
        .unwrap()
        .write_all(b"content")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();

    // Scan 1: complete scan, file present
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();

    // Scan 2: incomplete scan (skipped file)
    let mut inc_summary = ScanSummary::default();
    inc_summary.add_error();
    let report2 = ScanReport::new(inc_summary, vec![]);
    store
        .persist_scan_report_incremental("scan-2-inc", root, 110, 115, &report2)
        .unwrap();

    // Scan 3: complete scan, file present
    let report3 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-3", root, 120, 125, &report3)
        .unwrap();

    let count3 =
        TemporalAnalyzer::evaluate_and_persist_events(store.raw_connection_mut(), "scan-3", None)
            .unwrap();

    // Because scan 2 was incomplete, baseline complete scan for scan 3 is scan 1.
    // In scan 1 the file was present, so scan 3 evaluates as Unchanged (0 events), NOT Reappeared!
    assert_eq!(count3, 0);
}

#[test]
fn test_j_hardlink_addition_no_physical_created() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let file1 = root.join("file1.txt");
    let file2 = root.join("file2_link.txt");

    File::create(&file1).unwrap().write_all(b"shared").unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();

    TemporalAnalyzer::evaluate_and_persist_events(store.raw_connection_mut(), "scan-1", None)
        .unwrap();

    // Create hardlink
    fs::hard_link(&file1, &file2).unwrap();

    let report2 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-2", root, 110, 115, &report2)
        .unwrap();

    let count2 =
        TemporalAnalyzer::evaluate_and_persist_events(store.raw_connection_mut(), "scan-2", None)
            .unwrap();

    // Hardlink addition to existing physical object is NOT a physical Created event!
    assert_eq!(count2, 0);
}

#[test]
fn test_k_removing_one_hardlink_no_physical_removed() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let file1 = root.join("file1.txt");
    let file2 = root.join("file2_link.txt");

    File::create(&file1).unwrap().write_all(b"shared").unwrap();
    fs::hard_link(&file1, &file2).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();

    // Remove one hardlink path, keeping file1
    fs::remove_file(&file2).unwrap();

    let report2 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-2", root, 110, 115, &report2)
        .unwrap();

    let count2 =
        TemporalAnalyzer::evaluate_and_persist_events(store.raw_connection_mut(), "scan-2", None)
            .unwrap();

    // Removing 1 hardlink while physical object survives at file1 is NOT a physical Removed event!
    assert_eq!(count2, 0);
}

#[test]
fn test_l_removing_final_hardlink_removed() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let file1 = root.join("file1.txt");
    let file2 = root.join("file2_link.txt");

    File::create(&file1).unwrap().write_all(b"shared").unwrap();
    fs::hard_link(&file1, &file2).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();

    // Remove BOTH hardlinks
    fs::remove_file(&file1).unwrap();
    fs::remove_file(&file2).unwrap();

    let report2 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-2", root, 110, 115, &report2)
        .unwrap();

    let count2 =
        TemporalAnalyzer::evaluate_and_persist_events(store.raw_connection_mut(), "scan-2", None)
            .unwrap();

    // Physical object now completely gone -> Removed event emitted!
    assert_eq!(count2, 1);

    let history =
        TemporalAnalyzer::get_temporal_history(store.raw_connection(), Some("scan-2"), 10).unwrap();

    assert_eq!(history.events[0].event_type, TemporalEventType::Removed);
}

#[test]
fn test_m_repeated_analysis_of_same_scan_is_idempotent() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("f1.txt")).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();

    let c1 =
        TemporalAnalyzer::evaluate_and_persist_events(store.raw_connection_mut(), "scan-1", None)
            .unwrap();
    let c2 =
        TemporalAnalyzer::evaluate_and_persist_events(store.raw_connection_mut(), "scan-1", None)
            .unwrap();

    assert_eq!(c1, c2);

    let history =
        TemporalAnalyzer::get_temporal_history(store.raw_connection(), Some("scan-1"), 10).unwrap();

    assert_eq!(history.events.len(), 1);
}

#[test]
fn test_n_deterministic_event_ordering() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("z_file.txt")).unwrap();
    File::create(root.join("a_file.txt")).unwrap();
    File::create(root.join("m_file.txt")).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();

    TemporalAnalyzer::evaluate_and_persist_events(store.raw_connection_mut(), "scan-1", None)
        .unwrap();

    let history1 =
        TemporalAnalyzer::get_temporal_history(store.raw_connection(), Some("scan-1"), 10).unwrap();

    TemporalAnalyzer::evaluate_and_persist_events(store.raw_connection_mut(), "scan-1", None)
        .unwrap();

    let history2 =
        TemporalAnalyzer::get_temporal_history(store.raw_connection(), Some("scan-1"), 10).unwrap();

    assert_eq!(history1.events.len(), history2.events.len());
    for (e1, e2) in history1.events.iter().zip(history2.events.iter()) {
        assert_eq!(e1.event_type, e2.event_type);
        assert_eq!(e1.path, e2.path);
        assert_eq!(e1.old_path, e2.old_path);
        assert_eq!(e1.fs_object_id, e2.fs_object_id);
        assert_eq!(e1.size, e2.size);
    }
}

#[test]
fn test_o_existing_historical_scans_remain_unaffected() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("file1.txt")).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();
    TemporalAnalyzer::evaluate_and_persist_events(store.raw_connection_mut(), "scan-1", None)
        .unwrap();

    // Scan 2
    File::create(root.join("file2.txt")).unwrap();
    let report2 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-2", root, 110, 115, &report2)
        .unwrap();
    TemporalAnalyzer::evaluate_and_persist_events(store.raw_connection_mut(), "scan-2", None)
        .unwrap();

    let h1 =
        TemporalAnalyzer::get_temporal_history(store.raw_connection(), Some("scan-1"), 10).unwrap();
    let h2 =
        TemporalAnalyzer::get_temporal_history(store.raw_connection(), Some("scan-2"), 10).unwrap();

    assert_eq!(h1.events.len(), 1);
    assert_eq!(h2.events.len(), 1);
    assert_eq!(h1.events[0].scan_id, "scan-1");
    assert_eq!(h2.events[0].scan_id, "scan-2");
}

#[test]
fn test_p_read_only_query_does_not_mutate_filesystem_state() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("read_only.txt")).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let report1 = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &report1)
        .unwrap();
    TemporalAnalyzer::evaluate_and_persist_events(store.raw_connection_mut(), "scan-1", None)
        .unwrap();

    let h1 = TemporalAnalyzer::get_temporal_history(store.raw_connection(), None, 10).unwrap();
    let h2 = TemporalAnalyzer::get_temporal_history(store.raw_connection(), None, 10).unwrap();

    assert_eq!(h1, h2);
}
