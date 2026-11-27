use rusqlite::params;
use std::fs::{self, File};
use std::io::Write;
use std::path::PathBuf;
use tempfile::tempdir;
use triton_core::{normalize_path, FsChangeEvent, WatchConfig};
use triton_engine::{EventDebouncer, IndexStore, SingleThreadedScanner, WatchEngine};

#[test]
fn test_01_debouncer_coalesces_rapid_modifications() {
    let mut debouncer = EventDebouncer::new();
    let path = PathBuf::from("/workspace/src/lib.rs");

    debouncer.push(FsChangeEvent::Modified(path.clone()));
    debouncer.push(FsChangeEvent::Modified(path.clone()));
    debouncer.push(FsChangeEvent::Modified(path.clone()));

    let (raw, coalesced) = debouncer.drain();
    assert_eq!(raw, 3);
    assert_eq!(coalesced.len(), 1);
    assert_eq!(coalesced[0], FsChangeEvent::Modified(normalize_path(&path)));
}

#[test]
fn test_02_debouncer_coalesces_create_and_modify() {
    let mut debouncer = EventDebouncer::new();
    let path = PathBuf::from("/workspace/new_file.txt");

    debouncer.push(FsChangeEvent::Created(path.clone()));
    debouncer.push(FsChangeEvent::Modified(path.clone()));

    let (raw, coalesced) = debouncer.drain();
    assert_eq!(raw, 2);
    assert_eq!(coalesced.len(), 1);
    assert_eq!(coalesced[0], FsChangeEvent::Created(normalize_path(&path)));
}

#[test]
fn test_03_debouncer_cancels_ephemeral_create_and_remove() {
    let mut debouncer = EventDebouncer::new();
    let path = PathBuf::from("/workspace/temp_build.lock");

    debouncer.push(FsChangeEvent::Created(path.clone()));
    debouncer.push(FsChangeEvent::Removed(path));

    let (raw, coalesced) = debouncer.drain();
    assert_eq!(raw, 2);
    assert_eq!(
        coalesced.len(),
        0,
        "Ephemeral create+delete should cancel out"
    );
}

#[test]
fn test_04_debouncer_coalesces_remove_and_recreate() {
    let mut debouncer = EventDebouncer::new();
    let path = PathBuf::from("/workspace/recreated.txt");

    debouncer.push(FsChangeEvent::Removed(path.clone()));
    debouncer.push(FsChangeEvent::Created(path.clone()));

    let (raw, coalesced) = debouncer.drain();
    assert_eq!(raw, 2);
    assert_eq!(coalesced.len(), 1);
    assert_eq!(coalesced[0], FsChangeEvent::Modified(normalize_path(&path)));
}

#[test]
fn test_05_debouncer_coalesces_rename_chain() {
    let mut debouncer = EventDebouncer::new();
    let a = PathBuf::from("/workspace/a.txt");
    let b = PathBuf::from("/workspace/b.txt");
    let c = PathBuf::from("/workspace/c.txt");

    debouncer.push(FsChangeEvent::Renamed {
        from: a.clone(),
        to: b.clone(),
    });
    debouncer.push(FsChangeEvent::Renamed {
        from: b,
        to: c.clone(),
    });

    let (raw, coalesced) = debouncer.drain();
    assert_eq!(raw, 2);
    assert_eq!(coalesced.len(), 1);
    assert_eq!(
        coalesced[0],
        FsChangeEvent::Renamed {
            from: normalize_path(&a),
            to: normalize_path(&c)
        }
    );
}

#[test]
fn test_06_realtime_created_updates_sqlite_index() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let new_file = root.join("created_live.txt");
    let content = b"live created file content";
    File::create(&new_file).unwrap().write_all(content).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();

    let stats = store
        .sync_realtime_changes(&[FsChangeEvent::Created(new_file.clone())], true)
        .unwrap();

    assert_eq!(stats.files_created, 1);
    assert_eq!(stats.fingerprints_updated, 1);

    let conn = store.raw_connection();
    let norm_str = normalize_path(&new_file).to_string_lossy().to_string();

    let path_count: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM file_paths WHERE raw_path = ?1",
            params![norm_str],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(path_count, 1);

    let event_type: String = conn
        .query_row(
            "SELECT event_type FROM filesystem_events WHERE path = ?1",
            params![norm_str],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(event_type, "created");
}

#[test]
fn test_07_realtime_modified_updates_fingerprints_and_clears_stale_caches() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let file_path = root.join("mod_test.txt");
    File::create(&file_path)
        .unwrap()
        .write_all(b"v1 content")
        .unwrap();
    let dup_path = root.join("mod_test_copy.txt");
    File::create(&dup_path)
        .unwrap()
        .write_all(b"v1 content")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();
    store
        .compute_and_persist_content_identities("scan-1")
        .unwrap();

    let conn = store.raw_connection();
    let norm_str = normalize_path(&file_path).to_string_lossy().to_string();
    let hash_v1: Vec<u8> = conn
        .query_row(
            "SELECT f.blake3_hash FROM file_fingerprints f
             JOIN file_paths p ON f.fs_object_id = p.fs_object_id
             WHERE p.raw_path = ?1",
            params![norm_str],
            |r| r.get(0),
        )
        .unwrap();

    // Modify file on disk
    File::create(&file_path)
        .unwrap()
        .write_all(b"v2 content updated with changes")
        .unwrap();

    let stats = store
        .sync_realtime_changes(&[FsChangeEvent::Modified(file_path.clone())], true)
        .unwrap();

    assert_eq!(stats.files_modified, 1);
    assert_eq!(stats.fingerprints_updated, 1);

    let conn = store.raw_connection();
    let hash_v2: Vec<u8> = conn
        .query_row(
            "SELECT f.blake3_hash FROM file_fingerprints f
             JOIN file_paths p ON f.fs_object_id = p.fs_object_id
             WHERE p.raw_path = ?1",
            params![norm_str],
            |r| r.get(0),
        )
        .unwrap();

    assert_ne!(
        hash_v1, hash_v2,
        "Blake3 hash must update after real-time modification"
    );
}

#[test]
fn test_08_realtime_removed_prunes_index_and_orphaned_objects() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let file_path = root.join("delete_me.txt");
    File::create(&file_path)
        .unwrap()
        .write_all(b"to be removed")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();

    // Verify present
    let conn = store.raw_connection();
    let norm_str = normalize_path(&file_path).to_string_lossy().to_string();
    let obj_id: i64 = conn
        .query_row(
            "SELECT fs_object_id FROM file_paths WHERE raw_path = ?1",
            params![norm_str],
            |r| r.get(0),
        )
        .unwrap();

    // Delete on disk
    fs::remove_file(&file_path).unwrap();

    // Sync removal
    let stats = store
        .sync_realtime_changes(&[FsChangeEvent::Removed(file_path.clone())], true)
        .unwrap();

    assert_eq!(stats.files_removed, 1);

    let conn = store.raw_connection();
    let path_count: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM file_paths WHERE raw_path = ?1",
            params![norm_str],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(path_count, 0, "Path must be removed from file_paths");

    let version_count: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM file_version_states WHERE fs_object_id = ?1",
            params![obj_id],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(version_count, 0, "Active version state must be pruned");

    let event_count: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM filesystem_events WHERE path = ?1 AND event_type = 'removed'",
            params![norm_str],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(
        event_count, 1,
        "Removal event must be recorded in temporal events"
    );
}

#[test]
fn test_09_realtime_removed_hardlink_preserves_shared_physical_object() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let orig = root.join("shared_orig.txt");
    let link = root.join("shared_link.txt");
    let content = b"shared physical inode";
    File::create(&orig).unwrap().write_all(content).unwrap();
    fs::hard_link(&orig, &link).unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();

    let conn = store.raw_connection();
    let norm_orig = normalize_path(&orig).to_string_lossy().to_string();
    let norm_link = normalize_path(&link).to_string_lossy().to_string();

    let obj_id: i64 = conn
        .query_row(
            "SELECT fs_object_id FROM file_paths WHERE raw_path = ?1",
            params![norm_orig],
            |r| r.get(0),
        )
        .unwrap();

    // Remove one link
    fs::remove_file(&link).unwrap();

    let stats = store
        .sync_realtime_changes(&[FsChangeEvent::Removed(link.clone())], true)
        .unwrap();

    assert_eq!(stats.files_removed, 1);

    let conn = store.raw_connection();
    // Link path is gone
    let link_count: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM file_paths WHERE raw_path = ?1",
            params![norm_link],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(link_count, 0);

    // Original path and fs_object are still intact!
    let orig_count: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM file_paths WHERE raw_path = ?1",
            params![norm_orig],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(orig_count, 1);

    let obj_count: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM fs_objects WHERE id = ?1",
            params![obj_id],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(
        obj_count, 1,
        "Physical object must remain while hardlink still exists"
    );
}

#[test]
fn test_10_realtime_renamed_updates_path_without_reindexing_object() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let file_a = root.join("initial_name.txt");
    let file_b = root.join("renamed_name.txt");
    File::create(&file_a)
        .unwrap()
        .write_all(b"persistent object")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();

    let conn = store.raw_connection();
    let norm_a = normalize_path(&file_a).to_string_lossy().to_string();
    let norm_b = normalize_path(&file_b).to_string_lossy().to_string();

    let obj_id_before: i64 = conn
        .query_row(
            "SELECT fs_object_id FROM file_paths WHERE raw_path = ?1",
            params![norm_a],
            |r| r.get(0),
        )
        .unwrap();

    // Rename on disk
    fs::rename(&file_a, &file_b).unwrap();

    let stats = store
        .sync_realtime_changes(
            &[FsChangeEvent::Renamed {
                from: file_a.clone(),
                to: file_b.clone(),
            }],
            true,
        )
        .unwrap();

    assert_eq!(stats.files_renamed, 1);

    let conn = store.raw_connection();
    let obj_id_after: i64 = conn
        .query_row(
            "SELECT fs_object_id FROM file_paths WHERE raw_path = ?1",
            params![norm_b],
            |r| r.get(0),
        )
        .unwrap();

    assert_eq!(
        obj_id_before, obj_id_after,
        "Object ID must be preserved across rename"
    );

    let event_type: String = conn
        .query_row(
            "SELECT event_type FROM filesystem_events WHERE path = ?1 AND old_path = ?2",
            params![norm_b, norm_a],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(event_type, "moved");
}

#[test]
fn test_11_watch_engine_scan_and_sync_detects_all_changes() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    // Base state
    let f_keep = root.join("keep.txt");
    let f_mod = root.join("modify.txt");
    let f_del = root.join("delete.txt");

    File::create(&f_keep).unwrap().write_all(b"keep").unwrap();
    File::create(&f_mod).unwrap().write_all(b"v1").unwrap();
    File::create(&f_del).unwrap().write_all(b"delete").unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();

    // Changes on disk
    let f_new = root.join("new_live.txt");
    File::create(&f_new)
        .unwrap()
        .write_all(b"newly created")
        .unwrap();
    File::create(&f_mod)
        .unwrap()
        .write_all(b"v2 modified content")
        .unwrap();
    fs::remove_file(&f_del).unwrap();

    let mut watcher = store.create_watch_engine(WatchConfig {
        root_path: root.to_path_buf(),
        debounce_ms: 50,
        poll_interval_ms: 100,
        recompute_fingerprints: true,
    });

    let stats = watcher.scan_and_sync(store.raw_connection_mut()).unwrap();

    assert_eq!(stats.files_created, 1);
    assert_eq!(stats.files_modified, 1);
    assert_eq!(stats.files_removed, 1);

    // Verify index is synced
    let conn = store.raw_connection();
    let norm_del = normalize_path(&f_del).to_string_lossy().to_string();
    let del_count: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM file_paths WHERE raw_path = ?1",
            params![norm_del],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(del_count, 0);

    let norm_new = normalize_path(&f_new).to_string_lossy().to_string();
    let new_count: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM file_paths WHERE raw_path = ?1",
            params![norm_new],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(new_count, 1);
}

#[test]
fn test_12_watch_engine_step_is_idempotent_when_no_changes() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    File::create(root.join("sample.txt"))
        .unwrap()
        .write_all(b"content")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();
    let scan_report = SingleThreadedScanner::scan_report(root).unwrap();
    store
        .persist_scan_report_incremental("scan-1", root, 100, 105, &scan_report)
        .unwrap();

    let mut watcher = store.create_watch_engine(WatchConfig {
        root_path: root.to_path_buf(),
        ..Default::default()
    });

    // Step with no disk changes
    let stats = watcher.step(store.raw_connection_mut()).unwrap();
    assert_eq!(stats.files_created, 0);
    assert_eq!(stats.files_modified, 0);
    assert_eq!(stats.files_removed, 0);
    assert_eq!(stats.events_coalesced, 0);
}

#[test]
fn test_13_watch_engine_queue_and_flush() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let file_path = root.join("queued_file.txt");
    File::create(&file_path)
        .unwrap()
        .write_all(b"queued payload")
        .unwrap();

    let mut store = IndexStore::open_in_memory().unwrap();

    let mut watcher = WatchEngine::new(WatchConfig {
        root_path: root.to_path_buf(),
        ..Default::default()
    });

    watcher.queue_change(FsChangeEvent::Created(file_path.clone()));
    let stats = watcher.flush_sync(store.raw_connection_mut()).unwrap();

    assert_eq!(stats.files_created, 1);
    assert_eq!(stats.events_received, 1);

    let conn = store.raw_connection();
    let norm = normalize_path(&file_path).to_string_lossy().to_string();
    let count: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM file_paths WHERE raw_path = ?1",
            params![norm],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(count, 1);
}

#[test]
fn test_14_realtime_sync_stats_serialization() {
    let stats = triton_core::RealTimeSyncStats {
        events_received: 10,
        events_coalesced: 4,
        files_created: 2,
        files_modified: 1,
        files_removed: 1,
        files_renamed: 0,
        fingerprints_updated: 3,
        elapsed_millis: 12,
    };

    let json = stats.to_json().unwrap();
    assert!(json.contains("\"events_received\": 10"));
    assert!(json.contains("\"files_created\": 2"));
    assert!(json.contains("\"fingerprints_updated\": 3"));
}
