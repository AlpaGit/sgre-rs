//! Unit tests and real SGRE integration tests for `m2-host`.
//!
//! Synthetic unit tests run on every platform with zero external files.
//! The `sgre_*` integration tests read the user's local Steam installation via `SGRE_DIR`
//! (never modifying it or executing `sgre_steam.exe`) and skip cleanly when `SGRE_DIR` is unset.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use m2_host::eval::eval_squirrel_expr;
use m2_host::{
    FrameInput, Host, HostConfig, MemoryArchiveProvider, MemorySaveStore, ThreadStatus, key,
};
use m2_squirrel::{FunctionProto, Instruction, Literal, Opcode, SqString, Table, Value};

// ============================================================================
// Minimal Squirrel bytecode & PSB v3 builders for deterministic unit tests
// ============================================================================

struct ProtoBuilder {
    name: String,
    stacksize: u32,
    params: Vec<String>,
    literals: Vec<Literal>,
    functions: Vec<FunctionProto>,
    instructions: Vec<Instruction>,
}

impl ProtoBuilder {
    fn new(name: &str) -> Self {
        Self {
            name: name.to_owned(),
            stacksize: 16,
            params: vec!["this".to_owned()],
            literals: Vec::new(),
            functions: Vec::new(),
            instructions: Vec::new(),
        }
    }

    fn stack(mut self, n: u32) -> Self {
        self.stacksize = n;
        self
    }

    fn lit_str(&mut self, s: &str) -> i32 {
        let idx = self.literals.len() as i32;
        self.literals.push(Literal::String(SqString::new(s)));
        idx
    }

    fn add_fn(&mut self, child: ProtoBuilder) -> i32 {
        let idx = self.functions.len() as i32;
        self.functions.push(child.build());
        idx
    }

    fn emit(&mut self, op: Opcode, arg0: u8, arg1: i32, arg2: u8, arg3: u8) {
        self.instructions.push(Instruction {
            op,
            arg0,
            arg1,
            arg2,
            arg3,
        });
    }

    fn build(self) -> FunctionProto {
        FunctionProto {
            source_name: SqString::new("test.nut"),
            name: SqString::new(&self.name),
            literals: self.literals.into_boxed_slice(),
            parameters: self
                .params
                .into_iter()
                .map(|s| SqString::new(&s))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            outer_values: Box::new([]),
            local_var_infos: Box::new([]),
            line_infos: Box::new([]),
            default_params: Box::new([]),
            instructions: self.instructions.into_boxed_slice(),
            functions: self
                .functions
                .into_iter()
                .map(Rc::new)
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            stack_size: self.stacksize,
            is_generator: false,
            var_params: false,
        }
    }
}

/// Encodes a minimal valid PSB v3 file containing `{ title: "SGRE", count: 42, tags: ["a", "b"] }`.
fn build_minimal_psb_v3() -> Vec<u8> {
    // PSB v3 layout:
    // header (40 bytes):
    //   0..4: "PSB\0", 4..6: version 3, 6..8: encrypt 0, 8..12: header_len 40
    //   12..16: off_names, 16..20: off_strings, 20..24: off_strings_data
    //   24..28: off_chunk_offsets, 28..32: off_chunk_lengths, 32..36: off_chunk_data
    //   36..40: off_entries
    // Simple non-compressed BTree name table for sorted names: ["count", "tags", "title"]
    // Let's use `write_int_array` helper (type 0x0D = 1-byte u8 elements, 0x0E = 2-byte u16).
    fn push_u8_array(buf: &mut Vec<u8>, vals: &[u8]) {
        buf.push(0x0D); // ArrayN with 1-byte count
        buf.push(vals.len() as u8);
        buf.push(0x0D); // 1-byte element width (0x0D - 0x0C = 1)
        buf.extend_from_slice(vals);
    }

    fn push_u16_array(buf: &mut Vec<u8>, vals: &[u16]) {
        buf.push(0x0D);
        buf.push(vals.len() as u8);
        buf.push(0x0E); // 2-byte element width
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    // Build a valid PSB name trie for keys: 0="count", 1="tags", 2="title".
    // Each trie node: value[node] = parent_offset, tree[child] = parent_node,
    // character c at node -> child = value[node] + c, and tree[child] == node.
    // Root node 0: value[0] = 0.
    // Let's insert "count\0" (id 0), "tags\0" (id 1), "title\0" (id 2).
    let words: [&[u8]; 3] = [b"count\0", b"tags\0", b"title\0"];
    let mut values: Vec<u16> = vec![0];
    let mut trees: Vec<u16> = vec![0];
    let mut tails: Vec<u16> = vec![0; words.len()];

    // Build trie using simple distinct node ranges per level so there are zero collisions.
    let mut next_free: usize = 1;
    // Track children per node: map (node, byte) -> child_node
    let mut children: std::collections::BTreeMap<(usize, u8), usize> =
        std::collections::BTreeMap::new();
    let mut node_base: std::collections::BTreeMap<usize, usize> = std::collections::BTreeMap::new();

    // First collect all (parent_node, byte) edges using temporary node IDs, then lay out.
    let mut edge_list: Vec<std::collections::BTreeMap<u8, usize>> = vec![Default::default()];
    let mut term_word: std::collections::BTreeMap<usize, usize> = Default::default();
    for (wid, w) in words.iter().enumerate() {
        let mut cur = 0usize;
        for &b in *w {
            if let Some(&nxt) = edge_list[cur].get(&b) {
                cur = nxt;
            } else {
                let nxt = edge_list.len();
                edge_list.push(Default::default());
                edge_list[cur].insert(b, nxt);
                cur = nxt;
            }
        }
        term_word.insert(cur, wid);
    }

    // Assign real array indices in `values`/`trees`: real_idx[0] = 0.
    let mut real_idx = vec![0usize; edge_list.len()];
    let mut queue = std::collections::VecDeque::new();
    queue.push_back(0usize);
    while let Some(u) = queue.pop_front() {
        if edge_list[u].is_empty() {
            continue;
        }
        let min_b = *edge_list[u].keys().next().unwrap() as usize;
        let max_b = *edge_list[u].keys().next_back().unwrap() as usize;
        // Choose base so base + min_b >= next_free
        let base = next_free.saturating_sub(min_b);
        let needed_end = base + max_b + 1;
        if values.len() < needed_end {
            values.resize(needed_end, 0);
            trees.resize(needed_end, 0);
        }
        values[real_idx[u]] = base as u16;
        node_base.insert(real_idx[u], base);
        for (&b, &v) in &edge_list[u] {
            let child = base + b as usize;
            real_idx[v] = child;
            trees[child] = real_idx[u] as u16;
            children.insert((real_idx[u], b), child);
            if let Some(&wid) = term_word.get(&v) {
                values[child] = wid as u16;
                tails[wid] = child as u16;
            }
            queue.push_back(v);
        }
        next_free = needed_end;
    }

    let mut out = vec![0u8; 40];
    out[0..4].copy_from_slice(b"PSB\0");
    out[4..6].copy_from_slice(&3u16.to_le_bytes()); // version 3
    out[8..12].copy_from_slice(&40u32.to_le_bytes()); // header len

    // 1. Names section: 3 integer arrays (values, trees, tails)
    let off_names = out.len() as u32;
    push_u16_array(&mut out, &values);
    push_u16_array(&mut out, &trees);
    push_u16_array(&mut out, &tails);

    // 2. Strings: 0="SGRE", 1="a", 2="b"
    let str_data = b"SGRE\0a\0b\0";
    let str_offsets: [u8; 3] = [0, 5, 7];
    let off_strings = out.len() as u32;
    push_u8_array(&mut out, &str_offsets);
    let off_strings_data = out.len() as u32;
    out.extend_from_slice(str_data);

    // 3. Chunks (empty)
    let off_chunk_offsets = out.len() as u32;
    push_u8_array(&mut out, &[]);
    let off_chunk_lengths = out.len() as u32;
    push_u8_array(&mut out, &[]);
    let off_chunk_data = out.len() as u32;

    // 4. Root entry: Object (0x21) with keys [0, 1, 2]
    // Values encoded into a sub-buffer first so we know exact offsets:
    let mut vals_buf = Vec::new();
    let val0_off = vals_buf.len() as u8;
    // count = 42 -> 0x05 (1-byte signed int) + 42
    vals_buf.push(0x05);
    vals_buf.push(42);

    let val1_off = vals_buf.len() as u8;
    // tags = ["a", "b"] -> List (0x20) with element offsets [0, 2] and values [String(1), String(2)]
    vals_buf.push(0x20);
    push_u8_array(&mut vals_buf, &[0, 2]);
    vals_buf.push(0x15); // StringN1
    vals_buf.push(1); // "a"
    vals_buf.push(0x15);
    vals_buf.push(2); // "b"

    let val2_off = vals_buf.len() as u8;
    // title = "SGRE" -> String(0)
    vals_buf.push(0x15);
    vals_buf.push(0);

    let off_entries = out.len() as u32;
    out.push(0x21); // Object
    push_u8_array(&mut out, &[0, 1, 2]); // sorted name IDs: count, tags, title
    push_u8_array(&mut out, &[val0_off, val1_off, val2_off]);
    out.extend_from_slice(&vals_buf);

    // Patch header offsets
    out[12..16].copy_from_slice(&off_names.to_le_bytes());
    out[16..20].copy_from_slice(&off_strings.to_le_bytes());
    out[20..24].copy_from_slice(&off_strings_data.to_le_bytes());
    out[24..28].copy_from_slice(&off_chunk_offsets.to_le_bytes());
    out[28..32].copy_from_slice(&off_chunk_lengths.to_le_bytes());
    out[32..36].copy_from_slice(&off_chunk_data.to_le_bytes());
    out[36..40].copy_from_slice(&off_entries.to_le_bytes());
    out
}

fn new_test_host(steam_os: bool) -> Host {
    let mut cfg = HostConfig::new("test_seed");
    cfg.steam_os = steam_os;
    let provider = Box::new(MemoryArchiveProvider::new());
    let store = Box::new(MemorySaveStore::new());
    Host::new(cfg, provider, store)
}

// ============================================================================
// Synthetic Unit Tests
// ============================================================================

fn t_str(tbl: &Table, k: &str) -> Option<String> {
    tbl.raw_get_str(k)
        .and_then(|v| v.as_str().map(str::to_owned))
}

fn t_int(tbl: &Table, k: &str) -> Option<i32> {
    tbl.raw_get_str(k).and_then(|v| v.as_int())
}

fn t_bool(tbl: &Table, k: &str) -> Option<bool> {
    tbl.raw_get_str(k).and_then(|v| v.as_bool())
}

#[test]
fn eval_handles_config_init_steamos_ternary() {
    let expr = r#"("isSteamOS" in ::getroottable() && isSteamOS()) ? {arcname="proton/sound",mntpath="sound"} : {arcname="sound",mntpath="sound"};"#;

    let mut host_proton = new_test_host(true);
    let val_proton =
        eval_squirrel_expr(host_proton.vm_mut(), expr, None).expect("eval steam_os=true");
    let tbl_p = val_proton.as_table().expect("table").borrow();
    assert_eq!(t_str(&tbl_p, "arcname").as_deref(), Some("proton/sound"));
    assert_eq!(t_str(&tbl_p, "mntpath").as_deref(), Some("sound"));

    let mut host_win = new_test_host(false);
    let val_win = eval_squirrel_expr(host_win.vm_mut(), expr, None).expect("eval steam_os=false");
    let tbl_w = val_win.as_table().expect("table").borrow();
    assert_eq!(t_str(&tbl_w, "arcname").as_deref(), Some("sound"));
    assert_eq!(t_str(&tbl_w, "mntpath").as_deref(), Some("sound"));
}

#[test]
fn eval_handles_varargs_and_this_slot_assignment() {
    let mut host = new_test_host(false);
    let env_tbl = m2_squirrel::Table::new_ref();
    env_tbl
        .borrow_mut()
        .new_slot(
            m2_squirrel::Value::string("languageId"),
            m2_squirrel::Value::Int(0),
        )
        .unwrap();
    let env = m2_squirrel::Value::Table(env_tbl.clone());

    let fn1 = eval_squirrel_expr(
        host.vm_mut(),
        r#"/* config.psb style */ function(...) { languageId = vargv.len(); return vargv[1]; }"#,
        Some(env.clone()),
    )
    .expect("eval varargs fn");
    let ret1 = host
        .vm_mut()
        .call_value(
            &fn1,
            env.clone(),
            &[m2_squirrel::Value::Int(10), m2_squirrel::Value::Int(20)],
        )
        .expect("call varargs fn");
    assert_eq!(ret1.as_int(), Some(20));
    assert_eq!(
        env_tbl
            .borrow()
            .raw_get_str("languageId")
            .and_then(|v| v.as_int()),
        Some(2),
        "unqualified assignment inside eval closure must update existing `this` slot"
    );

    let fn2 = eval_squirrel_expr(
        host.vm_mut(),
        r#"function(m, ...) { if (m == "show") { languageId = 42 + vargv.len(); } return languageId; }"#,
        Some(env.clone()),
    )
    .expect("eval mixed param + varargs fn");
    let ret2 = host
        .vm_mut()
        .call_value(
            &fn2,
            env,
            &[
                m2_squirrel::Value::string("show"),
                m2_squirrel::Value::Int(1),
                m2_squirrel::Value::Int(2),
                m2_squirrel::Value::Int(3),
            ],
        )
        .expect("call mixed varargs fn");
    assert_eq!(ret2.as_int(), Some(45));
    assert_eq!(
        env_tbl
            .borrow()
            .raw_get_str("languageId")
            .and_then(|v| v.as_int()),
        Some(45)
    );
}

#[test]
fn psb_object_value_navigation_exist_nexti_and_convert() {
    let psb_bytes = build_minimal_psb_v3();
    let mut provider = MemoryArchiveProvider::new();
    provider.insert("test/config.psb", Arc::<[u8]>::from(psb_bytes));

    let mut host = Host::new(
        HostConfig::new("test_seed"),
        Box::new(provider),
        Box::new(MemorySaveStore::new()),
    );

    let res = eval_squirrel_expr(
        host.vm_mut(),
        r#"
        local p = PSBFile("test/config.psb");
        local r = p.root;
        local conv = convertPSBValue(r);
        {
            typeof_root = typeof r,
            typeof_tags = typeof r.tags,
            has_title = ("title" in r),
            has_missing = ("nope" in r),
            title = r.title,
            count = r.count,
            tags_len = r.tags.len(),
            tag0 = r.tags[0],
            tag1 = r.tags[1],
            conv_count = conv.count,
            conv_tag1 = conv.tags[1]
        }
        "#,
        None,
    )
    .expect("eval psb");

    let tbl = res.as_table().expect("result table").borrow();
    assert_eq!(t_str(&tbl, "typeof_root").as_deref(), Some("table"));
    assert_eq!(t_str(&tbl, "typeof_tags").as_deref(), Some("array"));
    assert_eq!(t_bool(&tbl, "has_title"), Some(true));
    assert_eq!(t_bool(&tbl, "has_missing"), Some(false));
    assert_eq!(t_str(&tbl, "title").as_deref(), Some("SGRE"));
    assert_eq!(t_int(&tbl, "count"), Some(42));
    assert_eq!(t_int(&tbl, "tags_len"), Some(2));
    assert_eq!(t_str(&tbl, "tag0").as_deref(), Some("a"));
    assert_eq!(t_str(&tbl, "tag1").as_deref(), Some("b"));
    assert_eq!(t_int(&tbl, "conv_count"), Some(42));
    assert_eq!(t_str(&tbl, "conv_tag1").as_deref(), Some("b"));
}

#[test]
fn scheduler_fork_wait_ticks_and_notify_signal() {
    let mut host = new_test_host(true);

    // Child closure: appends 1 to ::log, calls wait("go"), appends 2 to ::log, returns 99.
    let mut child = ProtoBuilder::new("worker").stack(12);
    let k_log = child.lit_str("log");
    let k_append = child.lit_str("append");
    let k_wait = child.lit_str("wait");
    let k_go = child.lit_str("go");
    // ::log.append(1)
    child.emit(Opcode::LoadRootTable, 1, 0, 0, 0);
    child.emit(Opcode::GetK, 2, k_log, 1, 0);
    child.emit(Opcode::PrepCallK, 3, k_append, 2, 4);
    child.emit(Opcode::LoadInt, 5, 1, 0, 0);
    child.emit(Opcode::Call, 0xFF, 3, 4, 2);
    // ::wait("go")
    child.emit(Opcode::PrepCallK, 3, k_wait, 1, 4);
    child.emit(Opcode::Load, 5, k_go, 0, 0);
    child.emit(Opcode::Call, 0xFF, 3, 4, 2);
    // ::log.append(2)
    child.emit(Opcode::PrepCallK, 3, k_append, 2, 4);
    child.emit(Opcode::LoadInt, 5, 2, 0, 0);
    child.emit(Opcode::Call, 0xFF, 3, 4, 2);
    child.emit(Opcode::LoadInt, 6, 99, 0, 0);
    child.emit(Opcode::Return, 1, 6, 0, 0);

    // Main closure: creates ::log = [], forks child, waits 2 ticks, appends 10, notifies "go",
    // waits on child thread, appends child.getResult().
    let mut main = ProtoBuilder::new("main_coro").stack(16);
    let child_idx = main.add_fn(child);
    let mk_log = main.lit_str("log");
    let mk_append = main.lit_str("append");
    let mk_fork = main.lit_str("fork");
    let mk_wait = main.lit_str("wait");
    let mk_notify = main.lit_str("notify");
    let mk_go = main.lit_str("go");
    let mk_getres = main.lit_str("getResult");

    // ::log <- []
    main.emit(Opcode::LoadRootTable, 1, 0, 0, 0);
    main.emit(Opcode::Load, 2, mk_log, 0, 0);
    main.emit(Opcode::NewArray, 3, 0, 0, 0);
    main.emit(Opcode::NewSlot, 0xFF, 1, 2, 3);
    // r6 = fork(child)
    main.emit(Opcode::PrepCallK, 4, mk_fork, 1, 5);
    main.emit(Opcode::Closure, 6, child_idx, 0, 0);
    main.emit(Opcode::Call, 7, 4, 5, 2); // r7 = child Thread
    // wait(2)
    main.emit(Opcode::PrepCallK, 4, mk_wait, 1, 5);
    main.emit(Opcode::LoadInt, 6, 2, 0, 0);
    main.emit(Opcode::Call, 0xFF, 4, 5, 2);
    // ::log.append(10)
    main.emit(Opcode::PrepCallK, 4, mk_append, 3, 5);
    main.emit(Opcode::LoadInt, 6, 10, 0, 0);
    main.emit(Opcode::Call, 0xFF, 4, 5, 2);
    // notify("go")
    main.emit(Opcode::PrepCallK, 4, mk_notify, 1, 5);
    main.emit(Opcode::Load, 6, mk_go, 0, 0);
    main.emit(Opcode::Call, 0xFF, 4, 5, 2);
    // wait(r7)
    main.emit(Opcode::PrepCallK, 4, mk_wait, 1, 5);
    main.emit(Opcode::Move, 6, 7, 0, 0);
    main.emit(Opcode::Call, 0xFF, 4, 5, 2);
    // r8 = r7.getResult()
    main.emit(Opcode::PrepCallK, 4, mk_getres, 7, 5);
    main.emit(Opcode::Call, 8, 4, 5, 1);
    // ::log.append(r8)
    main.emit(Opcode::PrepCallK, 4, mk_append, 3, 5);
    main.emit(Opcode::Move, 6, 8, 0, 0);
    main.emit(Opcode::Call, 0xFF, 4, 5, 2);
    main.emit(Opcode::Return, 0, 0, 0, 0);

    // Fork `main` through Squirrel's global `fork`.
    let main_closure = Value::Closure(Rc::new(m2_squirrel::Closure {
        proto: Rc::new(main.build()),
        env: None,
        outer_values: Box::new([]),
        default_params: Box::new([]),
        root: Some(host.vm_mut().root_table()),
    }));
    let fork_fn = host.vm_global("fork").expect("fork global");
    let root = Value::Table(host.vm_mut().root_table());
    host.vm_mut()
        .call_value(&fork_fn, root, &[main_closure])
        .expect("call fork");

    // Step frames until all threads finish.
    for _ in 0..10 {
        host.step(FrameInput::default()).expect("step");
        if host.active_thread_count() == 0 {
            break;
        }
    }
    assert_eq!(host.active_thread_count(), 0);
    assert!(
        host.thread_errors().is_empty(),
        "{:?}",
        host.thread_errors()
    );

    let log_val = host.vm_global("log").expect("::log");
    let log: Vec<i32> = log_val
        .as_array()
        .expect("array")
        .borrow()
        .iter()
        .map(|v| v.as_int().expect("int"))
        .collect();
    assert_eq!(log, vec![1, 10, 2, 99]);
    assert!(host.current_tick() >= 3);
}

#[test]
fn struct_flags_serialization_and_backup_manager_roundtrip() {
    let mut host = new_test_host(true);

    // Build a schema table in Squirrel matching M2LIB Struct format:
    // { hp: ["int", 4], name: ["string", 16], seen: ["flag", 16] }
    let schema = Table::new_ref();
    {
        let mut s = schema.borrow_mut();
        s.insert_str("hp", Value::string("int"));
        s.insert_str(
            "name",
            Value::Array(Rc::new(RefCell::new(vec![
                Value::string("string"),
                Value::Int(16),
            ]))),
        );
        s.insert_str(
            "seen",
            Value::Array(Rc::new(RefCell::new(vec![
                Value::string("flag"),
                Value::Int(16),
            ]))),
        );
    }
    host.vm_mut().set_global("testSchema", Value::Table(schema));

    let res = eval_squirrel_expr(
        host.vm_mut(),
        r#"
        local st = Struct(testSchema);
        local r = st.getRoot();
        r.hp = 1337;
        r.name = "Okabe";
        r.seen[0] = true;
        r.seen[5] = true;
        local flag_count = r.seen.countFlags();
        local bin = st.serialize();

        local st2 = Struct(testSchema);
        local un_ok = st2.unserialize(bin);
        local r2 = st2.getRoot();

        local bm = BackupManager();
        bm.addSegment("slot", st);
        local seg = bm.getSegment("slot");
        local saved = seg.autosave("slot01");
        local exists_before = seg.existentcheck("slot01");

        r.hp = 0;
        r.name = "";
        local loaded = seg.autoload("slot01");
        local hp_after_load = r.hp;
        local name_after_load = r.name;

        seg.autodelete("slot01");
        local exists_after = seg.existentcheck("slot01");

        {
            flag_count = flag_count,
            un_ok = un_ok,
            hp2 = r2.hp,
            name2 = r2.name,
            seen5 = r2.seen[5],
            saved = saved,
            exists_before = exists_before,
            loaded = loaded,
            hp_after_load = hp_after_load,
            name_after_load = name_after_load,
            exists_after = exists_after
        }
        "#,
        None,
    )
    .expect("eval backup");

    let tbl = res.as_table().expect("table").borrow();
    assert_eq!(t_int(&tbl, "flag_count"), Some(2));
    assert_eq!(t_bool(&tbl, "un_ok"), Some(true));
    assert_eq!(t_int(&tbl, "hp2"), Some(1337));
    assert_eq!(t_str(&tbl, "name2").as_deref(), Some("Okabe"));
    assert_eq!(t_bool(&tbl, "seen5"), Some(true));
    assert_eq!(t_bool(&tbl, "saved"), Some(true));
    assert_eq!(t_bool(&tbl, "exists_before"), Some(true));
    assert_eq!(t_bool(&tbl, "loaded"), Some(true));
    assert_eq!(t_int(&tbl, "hp_after_load"), Some(1337));
    assert_eq!(t_str(&tbl, "name_after_load").as_deref(), Some("Okabe"));
    assert_eq!(t_bool(&tbl, "exists_after"), Some(false));
}

#[test]
fn scene_graph_input_edges_audio_and_movie_lifecycle() {
    let mut host = new_test_host(true);

    // Create Screen, Layer, Console, InputHub, Input, Sound, and MovieDecoder via eval.
    eval_squirrel_expr(
        host.vm_mut(),
        r#"
        ::hub <- InputHub();
        ::inp <- ::hub.inputAt(0);
        ::scr <- Screen(1920, 1080);
        ::lay <- Layer(::scr);
        ::lay.setOffset(100, 200);
        ::lay.setPriority(5);
        ::con <- Console(::scr);
        ::con.print("El Psy Kongroo");
        Sound.playVoice("bgm_title", 1);
        ::mov <- MovieDecoder();
        ::mov.play("movie/op.webm");
        "#,
        None,
    )
    .expect("setup scene");

    // Frame 1: press A
    let snap1 = host
        .step(FrameInput {
            keys: key::A,
            ..FrameInput::default()
        })
        .expect("frame 1");
    let down1 = eval_squirrel_expr(host.vm_mut(), "::inp.keyPressed(KEY.A)", None)
        .expect("keyPressed 1")
        .as_int();
    let held1 = eval_squirrel_expr(host.vm_mut(), "::inp.key(KEY.A)", None)
        .expect("key 1")
        .as_int();
    assert_eq!(down1, Some(key::A as i32));
    assert_eq!(held1, Some(key::A as i32));
    assert!(snap1.layers.len() >= 2);
    assert!(
        snap1
            .dialogue_log
            .iter()
            .any(|s| s.contains("El Psy Kongroo"))
    );
    assert_eq!(snap1.active_voices.len(), 1);
    assert_eq!(snap1.active_voices[0].label, "bgm_title");
    assert_eq!(snap1.movies.len(), 1);
    assert!(snap1.movies[0].playing);

    // Frame 2: keep holding A -> keyPressed must be 0, key still A
    host.step(FrameInput {
        keys: key::A,
        ..FrameInput::default()
    })
    .expect("frame 2");
    let down2 = eval_squirrel_expr(host.vm_mut(), "::inp.keyPressed(KEY.A)", None)
        .expect("keyPressed 2")
        .as_int();
    let up2 = eval_squirrel_expr(host.vm_mut(), "::inp.keyReleased(KEY.A)", None)
        .expect("keyReleased 2")
        .as_int();
    assert_eq!(down2, Some(0));
    assert_eq!(up2, Some(0));

    // Frame 3: release A -> keyReleased == KEY.A
    host.step(FrameInput::default()).expect("frame 3");
    let up3 = eval_squirrel_expr(host.vm_mut(), "::inp.keyReleased(KEY.A)", None)
        .expect("keyReleased 3")
        .as_int();
    assert_eq!(up3, Some(key::A as i32));

    // Advance enough frames for synthetic 100ms headless movie to finish cleanly.
    for _ in 0..8 {
        host.step(FrameInput::default()).expect("movie step");
    }
    let playing = eval_squirrel_expr(host.vm_mut(), "::mov.getPlaying()", None)
        .expect("getPlaying")
        .as_bool();
    assert_eq!(playing, Some(false));
    assert_eq!(
        host.thread_summaries().len(),
        0,
        "no stray threads in synthetic scene test"
    );
    let _ = ThreadStatus::None;
}

#[test]
fn tween_animations_interpolate_and_stop_cleanly() {
    let mut host = new_test_host(true);

    eval_squirrel_expr(
        host.vm_mut(),
        r#"
        ::scr <- Screen(1920, 1080);
        ::lay <- Layer(::scr);
        ::lay.setOffset(0, 0);
        ::lay.animateOffset(100, 200, 10, 0);

        ::rect <- FillRect(::scr);
        ::rect.setOpacity(0.0);
        ::rect.animateOpacity(1.0, 10, 0);

        ::mot <- Motion(::lay);
        ::mot.setVariable("alpha", 0.0);
        ::mot.animateVariable("alpha", 50.0, 10, 0);
        "#,
        None,
    )
    .expect("setup tweens");

    // Immediately after scheduling: animating must be true.
    assert_eq!(
        eval_squirrel_expr(host.vm_mut(), "::lay.getAnimating()", None)
            .expect("lay anim")
            .as_bool(),
        Some(true)
    );
    assert_eq!(
        eval_squirrel_expr(host.vm_mut(), "::mot.getAnimating()", None)
            .expect("mot anim")
            .as_bool(),
        Some(true)
    );

    // Step 5 frames (50% of 10 ticks).
    for _ in 0..5 {
        host.step(FrameInput::default()).expect("step");
    }
    let ox_mid = eval_squirrel_expr(host.vm_mut(), "::lay.getOffsetX()", None)
        .expect("ox mid")
        .to_numeric_f32()
        .unwrap();
    let oy_mid = eval_squirrel_expr(host.vm_mut(), "::lay.getOffsetY()", None)
        .expect("oy mid")
        .to_numeric_f32()
        .unwrap();
    let opa_mid = eval_squirrel_expr(host.vm_mut(), "::rect.getOpacity()", None)
        .expect("opa mid")
        .to_numeric_f32()
        .unwrap();
    let var_mid = eval_squirrel_expr(host.vm_mut(), "::mot.getVariable(\"alpha\")", None)
        .expect("var mid")
        .to_numeric_f32()
        .unwrap();
    assert!((ox_mid - 50.0).abs() < 1e-3, "ox_mid={ox_mid}");
    assert!((oy_mid - 100.0).abs() < 1e-3, "oy_mid={oy_mid}");
    assert!((opa_mid - 0.5).abs() < 1e-3, "opa_mid={opa_mid}");
    assert!((var_mid - 25.0).abs() < 1e-3, "var_mid={var_mid}");

    // Stop the layer tween early; opacity and motion variable continue to completion.
    eval_squirrel_expr(host.vm_mut(), "::lay.stopAnime()", None).expect("stopAnime");
    assert_eq!(
        eval_squirrel_expr(host.vm_mut(), "::lay.getAnimating()", None)
            .expect("lay stopped")
            .as_bool(),
        Some(false)
    );

    for _ in 0..5 {
        host.step(FrameInput::default()).expect("step");
    }
    let ox_end = eval_squirrel_expr(host.vm_mut(), "::lay.getOffsetX()", None)
        .expect("ox end")
        .to_numeric_f32()
        .unwrap();
    let opa_end = eval_squirrel_expr(host.vm_mut(), "::rect.getOpacity()", None)
        .expect("opa end")
        .to_numeric_f32()
        .unwrap();
    let var_end = eval_squirrel_expr(host.vm_mut(), "::mot.getVariable(\"alpha\")", None)
        .expect("var end")
        .to_numeric_f32()
        .unwrap();
    assert!(
        (ox_end - 50.0).abs() < 1e-3,
        "stopped layer should stay at 50"
    );
    assert!((opa_end - 1.0).abs() < 1e-3, "opa_end={opa_end}");
    assert!((var_end - 50.0).abs() < 1e-3, "var_end={var_end}");
    assert_eq!(
        eval_squirrel_expr(host.vm_mut(), "::mot.getAnimating()", None)
            .expect("mot done")
            .as_bool(),
        Some(false)
    );
}

#[test]
fn frontend_external_movie_clock_audio_drain_and_lip_sync() {
    use std::io::Read;

    let mut provider = MemoryArchiveProvider::new();
    provider.insert(
        "movie/demo.webm",
        Arc::<[u8]>::from(b"WEBM_TEST_STREAM".as_slice()),
    );

    let mut cfg = HostConfig::new("test_seed");
    cfg.external_movie_clock = true;
    cfg.headless_movie_duration_ms = 50.0;
    let mut host = Host::new(cfg, Box::new(provider), Box::new(MemorySaveStore::new()));

    // Loose file streaming via portable ReadSeek works on all targets.
    let mut stream = host
        .open_raw_stream("movie/demo.webm")
        .expect("open stream")
        .expect("present");
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).expect("read stream");
    assert_eq!(buf, b"WEBM_TEST_STREAM");

    // Read through VFS convenience helper too.
    assert_eq!(
        host.read_vfs_file("movie/demo.webm")
            .expect("read_vfs_file")
            .as_ref(),
        b"WEBM_TEST_STREAM"
    );

    eval_squirrel_expr(
        host.vm_mut(),
        r#"
        ::vh <- Sound.playVoice("se", "click", 0);
        Sound.setVoiceVolume(::vh, 0.75);
        ::em <- Emote();
        ::mov <- MovieDecoder();
        ::mov.play("movie/demo.webm");
        "#,
        None,
    )
    .expect("setup media");

    // Draining sound commands returns playVoice + setVoiceVolume, then clears queue.
    let cmds = host.drain_sound_commands();
    assert!(
        cmds.iter()
            .any(|c| c.kind == "playVoice" && c.label == "click")
    );
    assert!(
        cmds.iter()
            .any(|c| c.kind == "setVoiceVolume" && (c.volume - 0.75).abs() < 1e-3)
    );
    assert!(host.drain_sound_commands().is_empty());

    // Voice level & lip-sync feedback propagate to SoundVoice and EmoteNode.
    let vh = host.vm_global("vh").and_then(|v| v.as_int()).expect("vh");
    host.set_voice_level(vh, 0.65);
    host.set_lip_sync_level(0.8);
    {
        let sc = host.scene().borrow();
        assert!((sc.sound.voices[&vh].level - 0.65).abs() < 1e-3);
        let emote = sc.emotes.values().next().expect("emote");
        assert!((emote.lip_sync_level - 0.8).abs() < 1e-3);
    }

    // With external_movie_clock=true, stepping 20 frames must NOT auto-finish the movie.
    for _ in 0..20 {
        host.step(FrameInput::default()).expect("step");
    }
    let movie_id = host.snapshot().movies[0].id;
    assert_eq!(
        eval_squirrel_expr(host.vm_mut(), "::mov.getPlaying()", None)
            .expect("playing")
            .as_bool(),
        Some(true)
    );

    // Syncing external WebM state updates elapsed/duration and finishes cleanly.
    host.sync_movie_state(movie_id, 1500.0, 3000.0, true, false);
    assert_eq!(
        eval_squirrel_expr(host.vm_mut(), "::mov.getPosition()", None)
            .expect("pos")
            .to_numeric_f32(),
        Some(1500.0)
    );
    host.sync_movie_state(movie_id, 3000.0, 3000.0, false, true);
    assert_eq!(
        eval_squirrel_expr(host.vm_mut(), "::mov.getPlaying()", None)
            .expect("finished")
            .as_bool(),
        Some(false)
    );
    let events = host.drain_events();
    assert!(
        events
            .iter()
            .any(|e| matches!(e, m2_host::HostEvent::MovieFinished { id, .. } if *id == movie_id))
    );
}

#[test]
fn text_render_font_metrics_ruby_runs_and_typewriter() {
    let mut host = new_test_host(true);

    let res = eval_squirrel_expr(
        host.vm_mut(),
        r#"
        ::scr <- Screen(1920, 1080);
        ::tr <- TextRender(::scr);
        ::tr.setRenderSize(600, 200);
        ::tr.setStyle({ fontSize = 32, lineHeight = 40, edgeWidth = 2, delay = 2 });
        ::tr.render("Hello [World|sekai]\nLine2");
        local b = ::tr.getRenderBounds();
        local cnt = ::tr.getRenderCount();
        local lines = ::tr.getRenderLines();
        local show0 = ::tr.calcShowCount(0);
        local show4 = ::tr.calcShowCount(4);
        local showAll = ::tr.calcShowCount(1000);
        ::tr.setShowCount(show4);
        {
            bw = b.width,
            bh = b.height,
            cnt = cnt,
            lines = lines,
            show0 = show0,
            show4 = show4,
            showAll = showAll
        }
        "#,
        None,
    )
    .expect("eval text render");

    let tbl = res.as_table().expect("table").borrow();
    assert!(tbl.raw_get_str("bw").unwrap().to_numeric_f32().unwrap() > 100.0);
    assert!(tbl.raw_get_str("bh").unwrap().to_numeric_f32().unwrap() >= 80.0);
    assert_eq!(t_int(&tbl, "lines"), Some(2));
    assert_eq!(t_int(&tbl, "cnt"), Some(16)); // "Hello " (6) + "World" (5) + "Line2" (5)
    assert_eq!(t_int(&tbl, "show0"), Some(1));
    assert_eq!(t_int(&tbl, "show4"), Some(3));
    assert_eq!(t_int(&tbl, "showAll"), Some(16));

    let snap = host.snapshot();
    let tn = snap
        .text_nodes
        .iter()
        .find(|t| t.kind == "TextRender")
        .expect("TextRender");
    assert!(tn.owner_id.is_some());
    assert!((tn.edge_width - 2.0).abs() < 1e-3);
    assert_eq!(tn.visible_chars, 3);
    assert!(
        tn.runs
            .iter()
            .any(|r| r.text == "World" && r.ruby.as_deref() == Some("sekai"))
    );
}

#[test]
fn hit_check_manager_and_affine_layer_contains() {
    let mut host = new_test_host(true);

    let res = eval_squirrel_expr(
        host.vm_mut(),
        r#"
        ::scr <- Screen(1920, 1080);
        ::af <- AffineLayer(::scr);
        ::af.setXpos(100);
        ::af.setYpos(200);
        ::af.setZoomx(50);
        ::af.setZoomy(50);
        local hit_in = ::af.contains(150, 250);
        local hit_out = ::af.contains(50, 50);

        ::hcm <- HitCheckManager();
        ::hcm.registerObject(10, { left = 0, top = 0, right = 100, bottom = 100 });
        ::hcm.registerObject(20, { left = 500, top = 500, right = 600, bottom = 600 });
        ::hcm.updateObjectBounds(10, { left = 10, top = 10, right = 120, bottom = 120 });
        local found = ::hcm.findObjectsInRange({ left = 50, top = 50, right = 60, bottom = 60 });
        ::hcm.unregisterObject(10);
        local found_after = ::hcm.findObjectsInRange({ left = 50, top = 50, right = 60, bottom = 60 });
        {
            hit_in = hit_in,
            hit_out = hit_out,
            found_len = found.len(),
            found0 = found[0],
            after_len = found_after.len()
        }
        "#,
        None,
    )
    .expect("eval hit check");

    let tbl = res.as_table().expect("table").borrow();
    assert_eq!(t_bool(&tbl, "hit_in"), Some(true));
    assert_eq!(t_bool(&tbl, "hit_out"), Some(false));
    assert_eq!(t_int(&tbl, "found_len"), Some(1));
    assert_eq!(t_int(&tbl, "found0"), Some(10));
    assert_eq!(t_int(&tbl, "after_len"), Some(0));
}

#[test]
fn scene_offset_vs_coord_movie_draw_to_screen_prepend_and_drop_cleanup() {
    let mut host = new_test_host(true);
    let base_raw = host
        .vm_mut()
        .root_table()
        .borrow()
        .raw_get_str("LayerRawTex")
        .and_then(|v| v.as_class().map(Rc::clone))
        .expect("LayerRawTex class");
    let sub_cls = m2_squirrel::NativeClassBuilder::derived(base_raw)
        .method("onProcess", |vm, args| {
            let this = args.this(vm).clone();
            let mov2 = vm
                .root_table()
                .borrow()
                .raw_get_str("mov2")
                .unwrap_or(Value::Null);
            if let Ok(Some(draw_to)) = vm.get_property(&mov2, &Value::string("drawTo")) {
                let _ = vm.call_value(&draw_to, mov2, &[this]);
            }
            Ok(Value::Null)
        })
        .build();
    host.vm_mut()
        .root_table()
        .borrow_mut()
        .new_slot(Value::string("TestMovieRawTex"), Value::Class(sub_cls))
        .expect("register TestMovieRawTex");

    eval_squirrel_expr(
        host.vm_mut(),
        r#"
        ::scr_front <- Screen(1920, 1080, false);
        ::scr_back <- Screen(1920, 1080, true);
        ::lay <- LayerView(::scr_front);
        ::lay.setOffset(960, 540);
        ::lay.setCoord(12, 34);
        ::raw <- LayerRawTex(::lay, 1920, 1080);
        ::raw.setOffset(960, 540);
        ::mov <- MovieDecoder("movie/test.webm");
        ::mov.drawTo(::raw);
        ::mov2 <- MovieDecoder("movie/onprocess.webm");
        ::raw2 <- TestMovieRawTex(::lay, 1920, 1080);
        ::fill <- FillRect(::lay);
        ::mot <- Motion(::lay);
        ::ephemeral <- Layer(::lay);
        ::ephemeral.setOffset(10, 20);
        "#,
        None,
    )
    .expect("eval scene fidelity script");

    let raw_bound_before_step = host
        .scene()
        .borrow()
        .layers
        .values()
        .filter(|l| l.kind == m2_host::LayerKind::LayerRawTex && l.movie_id.is_some())
        .count();
    assert_eq!(
        raw_bound_before_step, 1,
        "only ::raw should be bound before Host::step invokes onProcess"
    );

    host.step(FrameInput::default())
        .expect("step invokes LayerRawTex::onProcess");

    let (
        back_prio,
        front_prio,
        lay_pos,
        lay_off,
        raw_bound_after_step,
        all_movies_drawn,
        fill_color,
        layers_before_drop,
        unplayed_motion_draws,
    ) = {
        let sc = host.scene().borrow();
        let screens: Vec<_> = sc
            .layers
            .values()
            .filter(|l| l.kind == m2_host::LayerKind::Screen)
            .collect();
        let back_prio = screens.iter().map(|s| s.priority).min().unwrap_or(0);
        let front_prio = screens.iter().map(|s| s.priority).max().unwrap_or(0);
        let lay = sc
            .layers
            .values()
            .find(|l| l.kind == m2_host::LayerKind::LayerView && l.offset_x == 960.0)
            .expect("main layer");
        let raw_bound_after_step = sc
            .layers
            .values()
            .filter(|l| l.kind == m2_host::LayerKind::LayerRawTex && l.movie_id.is_some())
            .count();
        let all_movies_drawn = sc.movies.len() == 2 && sc.movies.values().all(|m| m.drawn_to_layer);
        let fill = sc
            .layers
            .values()
            .find(|l| l.kind == m2_host::LayerKind::FillRect)
            .expect("fill rect");
        let mot = sc.motions.values().next().expect("motion");
        let mut dl = m2_motion::DrawList::new();
        let draws = sc.evaluate_motion_draw_list(mot.id, &mut dl);
        (
            back_prio,
            front_prio,
            (lay.x, lay.y),
            (lay.offset_x, lay.offset_y),
            raw_bound_after_step,
            all_movies_drawn,
            fill.fill_color,
            sc.layers.len(),
            draws,
        )
    };

    assert!(
        back_prio < front_prio,
        "Screen(_, _, true) should prepend behind default screens"
    );
    assert_eq!(lay_pos, (12.0, 34.0));
    assert_eq!(lay_off, (960.0, 540.0));
    assert_eq!(
        raw_bound_after_step, 2,
        "MovieDecoder::drawTo and LayerRawTex::onProcess must bind both movie_ids"
    );
    assert!(
        all_movies_drawn,
        "both direct drawTo and onProcess drawTo must mark MovieNode::drawn_to_layer"
    );
    assert_eq!(
        fill_color,
        Some(0),
        "FillRect default color must be 0 per 0x14004e2f0"
    );
    assert!(
        !unplayed_motion_draws,
        "unplayed Motion with empty clip must emit no DrawList"
    );

    // Releasing Squirrel's reference to `::ephemeral` must remove its LayerNode via Drop.
    eval_squirrel_expr(host.vm_mut(), "::ephemeral = null;", None).expect("drop ephemeral layer");
    let layers_after_drop = host.scene().borrow().layers.len();
    assert_eq!(
        layers_after_drop + 1,
        layers_before_drop,
        "dropping a Squirrel Layer handle must remove it from SceneGraph"
    );
}

// ============================================================================
// Real STEINS;GATE RE:BOOT (`SGRE_DIR`) Integration Test
// ============================================================================

#[cfg(not(target_arch = "wasm32"))]
mod sgre_real {
    use std::path::{Path, PathBuf};

    use m2_host::{FrameInput, FsArchiveProvider, Host, HostConfig, MemorySaveStore};

    fn sgre_root_dir() -> Option<PathBuf> {
        let dir = PathBuf::from(std::env::var_os("SGRE_DIR")?);
        if dir.join("wind3d11data").is_dir() {
            Some(dir)
        } else {
            None
        }
    }

    /// Reads `SGRE_KEY` from env if set, otherwise extracts the archive seed read-only from
    /// `SGRE_DIR/sgre_steam.exe` (verified at `0x140048590`: immediately follows `"-outputlog\0"`).
    fn resolve_sgre_seed(sgre_root: &Path) -> String {
        if let Ok(k) = std::env::var("SGRE_KEY") {
            if !k.is_empty() {
                return k;
            }
        }
        let exe = sgre_root.join("sgre_steam.exe");
        let bytes = std::fs::read(&exe)
            .unwrap_or_else(|e| panic!("failed to read {} (or set SGRE_KEY): {e}", exe.display()));
        let needle = b"-outputlog\0";
        let idx = bytes
            .windows(needle.len())
            .position(|w| w == needle)
            .expect("could not locate -outputlog marker in sgre_steam.exe");
        let mut pos = idx + needle.len();
        while pos < bytes.len() && bytes[pos] == 0 {
            pos += 1;
        }
        let end = bytes[pos..]
            .iter()
            .position(|&b| b == 0)
            .map(|off| pos + off)
            .expect("unterminated archive seed in sgre_steam.exe");
        std::str::from_utf8(&bytes[pos..end])
            .expect("UTF-8 archive seed")
            .to_owned()
    }

    #[test]
    fn boot_real_sgre_to_title_screen() {
        let Some(root) = sgre_root_dir() else {
            eprintln!("SGRE_DIR not set; skipping real SGRE boot test");
            return;
        };
        let seed = resolve_sgre_seed(&root);
        let data_dir = root.join("wind3d11data");

        let mut cfg = HostConfig::new(seed);
        cfg.steam_os = true;
        cfg.language = String::from("en");
        cfg.headless_movie_duration_ms = 3000.0;

        let provider = Box::new(FsArchiveProvider::new(&data_dir));
        let store = Box::new(MemorySaveStore::new());
        let mut host = Host::new(cfg, provider, store);

        host.boot().expect("boot script/main.nut");

        // Phase 1: step past Steam input init, save init, logo screens, and title screen -> New Game -> Prologue.
        let mut entered_menu = false;
        let mut started_game = false;
        for f in 0..1600 {
            let mut keys = 0u32;
            if !entered_menu {
                // Advance logos and "Press Any Key" screen.
                if f >= 200 && f % 60 == 0 {
                    keys = m2_host::key::A;
                }
                if host
                    .snapshot()
                    .motions
                    .iter()
                    .any(|m| m.chara == "topmenu" && m.motion == "show_org" && !m.playing)
                {
                    entered_menu = true;
                }
            } else if !started_game {
                // Press OK (key::A) on the focused New Game item in topmenu!
                if f % 40 == 0 {
                    keys = m2_host::key::A;
                }
                if host.snapshot().motions.iter().any(|m| {
                    m.chara != "topmenu"
                        && m.chara != "titlelogo"
                        && m.chara != "NOTIFY"
                        && m.chara != "04_mtwo"
                }) {
                    started_game = true;
                }
            } else if f % 30 == 0 {
                keys = m2_host::key::A;
            }
            host.step(FrameInput {
                keys,
                ..FrameInput::default()
            })
            .expect("step frame");
        }

        let snap = host.snapshot();
        let mounts = host.mounted_archives();
        let errors = host.thread_errors();
        let threads = host.thread_traces();
        let prints = host.print_log();

        eprintln!("=== SGRE TITLE + NEW GAME PROBE (frame {}) ===", snap.frame);
        eprintln!(
            "KEY_OK = {:?}, KEY_CANCEL = {:?}",
            host.vm_global("KEY_OK"),
            host.vm_global("KEY_CANCEL")
        );
        eprintln!("Mounted archives ({}):", mounts.len());
        for m in &mounts {
            eprintln!(
                "  mount='{}' info='{}' entries={} prio={}",
                m.mount_prefix, m.info_path, m.entry_count, m.priority
            );
        }
        eprintln!("Active threads ({}):", threads.len());
        for (id, st, lbl, tr) in &threads {
            eprintln!("  tid={id} status={st:?} label={lbl} | {}", tr.join(" <- "));
        }
        // Clean probe without script disassembly dump.
        eprintln!(
            "Scene: layers={} motions={} emotes={} text_nodes={} active_voices={} movies={} dialogue_lines={}",
            snap.layers.len(),
            snap.motions.len(),
            snap.emotes.len(),
            snap.text_nodes.len(),
            snap.active_voices.len(),
            snap.movies.len(),
            snap.dialogue_log.len()
        );
        for m in snap.motions.iter().take(20) {
            eprintln!(
                "  motion id={} chara='{}' clip='{}' playing={} vis={} tick={:.1}/{:.1}",
                m.id, m.chara, m.motion, m.playing, m.visible, m.tick_count, m.last_time
            );
        }
        for e in snap.emotes.iter().take(10) {
            eprintln!(
                "  emote id={} path='{}' playing={} vis={} timelines={:?}",
                e.id, e.resource_path, e.playing, e.visible, e.active_timelines
            );
        }
        for v in &snap.active_voices {
            eprintln!(
                "  sound handle={} archive='{}' label='{}' vol={:.2} loop={}",
                v.handle, v.archive, v.label, v.volume, v.looping
            );
        }
        for mv in &snap.movies {
            eprintln!(
                "  movie id={} path='{}' playing={} elapsed={:.1}ms",
                mv.id, mv.path, mv.playing, mv.elapsed_ms
            );
        }
        for ev in &snap.events {
            if matches!(
                ev,
                m2_host::HostEvent::MovieStarted { .. } | m2_host::HostEvent::MovieFinished { .. }
            ) {
                eprintln!("  event: {ev:?}");
            }
        }
        eprintln!("Dialogue log ({} entries):", snap.dialogue_log.len());
        for d in snap.dialogue_log.iter().take(25) {
            eprintln!("  [dlg] {d}");
        }
        eprintln!("Print log ({} entries, showing last 60):", prints.len());
        for line in prints.iter().rev().take(60).rev() {
            eprintln!("  [sq] {}", line.trim_end());
        }
        if !errors.is_empty() {
            eprintln!("Thread errors ({}):", errors.len());
            for err in &errors {
                eprintln!("  [ERR] {err}");
            }
        }

        assert!(
            mounts.iter().any(|m| m.mount_prefix == "config/"),
            "config archive should be mounted by init.nut"
        );
        assert!(
            mounts.iter().any(|m| m.info_path.contains("proton/sound")),
            "proton/sound should be mounted when steam_os=true"
        );
        assert!(
            mounts.iter().any(|m| m.info_path.contains("proton/voice")),
            "proton/voice should be mounted when steam_os=true"
        );
        assert!(
            entered_menu,
            "title screen topmenu motion should be loaded and reach show_org"
        );
        assert!(
            snap.movies
                .iter()
                .any(|mv| mv.path.ends_with("sg_titlebg.webm")),
            "title background movie should be resolved and played"
        );
        assert!(
            snap.movies
                .iter()
                .any(|mv| mv.path.contains("prologue01") && !mv.playing),
            "prologue01 movie should play and finish after starting New Game"
        );
        assert!(
            prints.iter().any(|l| l.contains("resg00_01.ks")),
            "New Game should load prologue scenario resg00_01.ks"
        );
        assert!(
            !snap.active_voices.is_empty(),
            "audio commands should be recorded during title and prologue"
        );
        let story_lines: Vec<&String> = snap
            .dialogue_log
            .iter()
            .filter(|s| !s.starts_with('%') && !s.contains("${dialog}"))
            .collect();
        assert!(
            story_lines.len() >= 5,
            "expected at least 5 rendered prologue dialogue lines, got {}",
            story_lines.len()
        );
        let sq_exceptions: Vec<&String> = prints
            .iter()
            .filter(|l| l.contains("Unknown Exception"))
            .collect();
        assert!(
            sq_exceptions.is_empty(),
            "unexpected Squirrel exceptions during boot/prologue: {sq_exceptions:?}"
        );
        let fatal_errors: Vec<&String> = errors
            .iter()
            .filter(|e| !e.contains("tips.nut:1533"))
            .collect();
        assert!(
            fatal_errors.is_empty(),
            "unexpected Squirrel thread errors during boot: {fatal_errors:?}"
        );
    }

    #[test]
    fn sgre_title_hit_test_and_prologue_scene_fidelity() {
        let Some(root) = sgre_root_dir() else {
            eprintln!("SGRE_DIR not set; skipping real SGRE Milestone 3 fidelity test");
            return;
        };
        let seed = resolve_sgre_seed(&root);
        let data_dir = root.join("wind3d11data");

        let mut cfg = HostConfig::new(seed);
        cfg.steam_os = true;
        cfg.language = String::from("en");
        cfg.headless_movie_duration_ms = 2000.0;

        let provider = Box::new(FsArchiveProvider::new(&data_dir));
        let store = Box::new(MemorySaveStore::new());
        let mut host = Host::new(cfg, provider, store);

        // Verify frontend data root & streaming access to loose WebM files.
        assert_eq!(host.archive_root().as_deref(), Some(data_dir.as_path()));
        let webm_stream = host
            .open_raw_stream("movie/sg_titlebg.webm")
            .expect("open_raw_stream");
        assert!(
            webm_stream.is_some(),
            "expected movie/sg_titlebg.webm loose stream under wind3d11data"
        );

        host.boot().expect("boot script/main.nut");

        // Phase 1: Advance to title screen `topmenu` settled at `show_org`.
        let mut reached_topmenu = false;
        for f in 0..900 {
            let keys = if f >= 200 && f % 60 == 0 {
                m2_host::key::A
            } else {
                0
            };
            host.step(FrameInput {
                keys,
                ..FrameInput::default()
            })
            .expect("step to title");
            if host
                .snapshot()
                .motions
                .iter()
                .any(|m| m.chara == "topmenu" && m.motion == "show_org" && !m.playing)
            {
                reached_topmenu = true;
                break;
            }
        }
        assert!(reached_topmenu, "failed to reach topmenu show_org");

        // Inspect real `m2-motion` evaluation & hit-testing on `topmenu`!
        let mut draw_list = m2_motion::DrawList::new();
        let mut tested_button: Option<(String, [f32; 4])> = None;
        {
            let sc = host.scene().borrow();
            let topmenu = sc
                .motions
                .values()
                .find(|m| {
                    m.chara == "topmenu" && m.motion == "show_org" && m.visible && m.data.is_some()
                })
                .expect("visible topmenu show_org motion with parsed m2_motion::MotionData");
            assert!(
                !topmenu.resource_path.is_empty(),
                "topmenu must record its VFS resource_path"
            );
            assert!(
                topmenu.layer_id.is_some(),
                "topmenu must record its owning layer_id"
            );
            let eval_ok = sc.evaluate_motion_draw_list(topmenu.id, &mut draw_list);
            assert!(eval_ok, "topmenu DrawList evaluation must succeed");
            assert!(
                !draw_list.commands().is_empty() && !draw_list.vertices().is_empty(),
                "topmenu DrawList must emit real textured draw commands"
            );

            let poff = sc.layer_world_offset(topmenu.layer_id.or(topmenu.owner_id));
            // Find any real clickable button/layer on `topmenu` and verify `contains`.
            for lname in &topmenu.layer_names {
                if let Some(rect) =
                    m2_host::motion_runtime::evaluated_layer_rect(topmenu, poff, lname)
                {
                    if rect.right > rect.left + 4.0 && rect.bottom > rect.top + 4.0 {
                        let cx = 0.5 * (rect.left + rect.right);
                        let cy = 0.5 * (rect.top + rect.bottom);
                        let hit_in = m2_host::motion_runtime::motion_layer_contains(
                            topmenu, poff, lname, cx, cy, None,
                        );
                        let hit_out = m2_host::motion_runtime::motion_layer_contains(
                            topmenu, poff, lname, -5000.0, -5000.0, None,
                        );
                        if hit_in && !hit_out {
                            tested_button = Some((
                                lname.clone(),
                                [rect.left, rect.top, rect.right, rect.bottom],
                            ));
                            break;
                        }
                    }
                }
            }
            eprintln!(
                "Title topmenu: path='{}' commands={} verts={} tested_button={:?}",
                topmenu.resource_path,
                draw_list.commands().len(),
                draw_list.vertices().len(),
                tested_button
            );
        }
        assert!(
            tested_button.is_some(),
            "expected at least one topmenu layer with real m2-motion bounds and hit-test"
        );

        // Phase 2: Move mouse onto the hit-tested button (converting centered motion coords to
        // virtual 1920x1080 screen pixels), then launch New Game and step into prologue.
        let (_, brect) = tested_button.unwrap();
        let bx = 0.5 * (brect[0] + brect[2]) + 960.0;
        let by = 0.5 * (brect[1] + brect[3]) + 540.0;
        for _ in 0..5 {
            host.step(FrameInput {
                mouse_x: bx,
                mouse_y: by,
                ..FrameInput::default()
            })
            .expect("hover title button");
        }

        let mut total_sound_cmds = host.drain_sound_commands().len();
        let mut saw_emote = false;
        let mut emote_summary = String::new();
        for f in 0..2400 {
            let keys = if f % 35 == 0 { m2_host::key::A } else { 0 };
            host.step(FrameInput {
                keys,
                ..FrameInput::default()
            })
            .expect("step prologue");
            total_sound_cmds += host.drain_sound_commands().len();

            if !saw_emote {
                let sc = host.scene().borrow();
                if let Some(em) = sc.emotes.values().find(|e| !e.resource_path.is_empty()) {
                    saw_emote = true;
                    let mut em_dl = m2_motion::DrawList::new();
                    let eval_ok = sc.evaluate_emote_draw_list(em.id, &mut em_dl);
                    emote_summary = format!(
                        "id={} path='{}' layer={:?} data={} eval_ok={} cmds={}",
                        em.id,
                        em.resource_path,
                        em.layer_id,
                        em.data.is_some(),
                        eval_ok,
                        em_dl.commands().len()
                    );
                }
            }
        }

        let snap = host.snapshot();
        let sc = host.scene().borrow();
        let layers_with_res = snap
            .layers
            .iter()
            .filter(|l| l.resource_path.is_some())
            .count();
        let motions_with_data = snap
            .motions
            .iter()
            .filter(|m| m.data.is_some() && !m.resource_path.is_empty())
            .count();
        let text_with_metrics = snap
            .text_nodes
            .iter()
            .filter(|t| !t.runs.is_empty() && t.rendered_width > 0.0)
            .count();

        eprintln!(
            "=== SGRE M3 FIDELITY: frame={} layers={} (with_res={}) motions={} (with_data={}) fonts_cached={} text_with_metrics={} sound_cmds={} emotes={} ({}) ===",
            snap.frame,
            snap.layers.len(),
            layers_with_res,
            snap.motions.len(),
            motions_with_data,
            sc.font_registry.len(),
            text_with_metrics,
            total_sound_cmds,
            snap.emotes.len(),
            if saw_emote {
                &emote_summary
            } else {
                "none yet"
            }
        );

        assert!(
            motions_with_data >= 3,
            "expected >= 3 live motions backed by parsed m2_motion::MotionData, got {motions_with_data}"
        );
        assert!(
            !sc.font_registry.is_empty(),
            "expected at least 1 real font loaded into FontRegistry from font/"
        );
        assert!(
            text_with_metrics >= 1,
            "expected at least 1 TextNode with laid-out runs and real font metrics"
        );
        assert!(
            total_sound_cmds >= 2,
            "expected drained SoundCommands during title & prologue, got {total_sound_cmds}"
        );
        if saw_emote {
            let em = snap
                .emotes
                .iter()
                .find(|e| !e.resource_path.is_empty())
                .unwrap();
            assert!(
                em.data.is_some(),
                "loaded EmoteNode should have parsed MotionData"
            );
        }
    }

    #[test]
    fn title_menu_navigation_and_caution_wipe() {
        let Some(root) = sgre_root_dir() else {
            return;
        };
        let seed = resolve_sgre_seed(&root);
        let data_dir = root.join("wind3d11data");
        let mut cfg = HostConfig::new(seed);
        cfg.steam_os = true;
        cfg.language = String::from("en");
        cfg.headless_movie_duration_ms = 60_000.0;

        let mut host = Host::new(
            cfg,
            Box::new(FsArchiveProvider::new(&data_dir)),
            Box::new(MemorySaveStore::new()),
        );
        host.boot().expect("boot");

        let mut checked_caution_wipe = false;
        let mut reached_topmenu = false;

        for f in 0..1200u32 {
            let has_topmenu = host
                .scene()
                .borrow()
                .motions
                .values()
                .any(|m| m.chara == "topmenu");
            let mut fi = FrameInput::default();
            if !has_topmenu && f >= 220 && f % 60 == 0 {
                fi.keys = m2_host::key::A;
            }
            host.step(fi).expect("step");
            let _ = host.drain_sound_commands();

            if !checked_caution_wipe && f >= 180 {
                let sc = host.scene().borrow();
                if let Some(warn) = sc
                    .motions
                    .values()
                    .find(|m| m.chara == "01_warning" && m.motion == "show" && m.tick_count >= 16.0)
                {
                    let mut dl = m2_motion::DrawList::new();
                    assert!(sc.evaluate_motion_draw_list(warn.id, &mut dl));
                    let wipe_cmd = dl
                        .commands()
                        .iter()
                        .find_map(|c| c.mask_wipe)
                        .expect("01_warning::show must emit stencil mask_wipe");
                    // Once wrt == 0.0 (t >= 15), every alpha in [0, 1] must clamp to 1.0 (no black hole).
                    assert!(
                        (0.0f32 * wipe_cmd[0] + wipe_cmd[1]).clamp(0.0, 1.0) >= 0.999,
                        "caution wipe left low-alpha pixels hidden: {wipe_cmd:?}"
                    );
                    assert!(
                        (1.0f32 * wipe_cmd[0] + wipe_cmd[1]).clamp(0.0, 1.0) >= 0.999,
                        "caution wipe left high-alpha pixels hidden: {wipe_cmd:?}"
                    );
                    checked_caution_wipe = true;
                }
            }

            if host
                .snapshot()
                .motions
                .iter()
                .any(|m| m.chara == "topmenu" && m.motion == "show_org" && !m.playing)
            {
                reached_topmenu = true;
                break;
            }
        }

        assert!(checked_caution_wipe, "never observed 01_warning::show wipe");
        assert!(reached_topmenu, "never reached title topmenu");

        // 1. Verify `isCircleButtonOK()` ground truth -> `KEY_OK = KEY.A (1)`, `KEY_CANCEL = KEY.B (2)`.
        assert_eq!(
            host.vm_global("KEY_OK").and_then(|v| v.to_numeric_i32()),
            Some(1)
        );
        assert_eq!(
            host.vm_global("KEY_CANCEL")
                .and_then(|v| v.to_numeric_i32()),
            Some(2)
        );

        // Step a few idle frames so title menu focus settles on `newgame`.
        for _ in 0..10 {
            host.step(FrameInput::default()).expect("idle");
        }
        let _ = host.drain_sound_commands();

        // 2. Verify live child motion overrides propagate into `topmenu` and `containsArea("area")`
        //    hits nested button areas (`topmenu -> newgame -> bt_newgame::disable -> select -> area`).
        let (newgame_rect, config_rect) = {
            let sc = host.scene().borrow();
            let topmenu = sc
                .motions
                .values()
                .find(|m| m.chara == "topmenu" && m.parent_motion_id.is_none())
                .expect("topmenu motion");
            assert!(
                !topmenu.child_overrides.is_empty(),
                "topmenu must sync child proxy overrides for visual button highlight"
            );
            let poff = sc.layer_world_offset(topmenu.layer_id.or(topmenu.owner_id));
            let ng_rect = m2_host::motion_runtime::evaluated_layer_rect(topmenu, poff, "newgame")
                .expect("newgame evaluated rect");
            let ng_cx = 0.5 * (ng_rect.left + ng_rect.right);
            let ng_cy = 0.5 * (ng_rect.top + ng_rect.bottom);
            let ng_child = sc.motions.values().find(|m| {
                m.parent_motion_id == Some(topmenu.id)
                    && m.parent_layer_name.as_deref() == Some("newgame")
            });
            assert!(
                m2_host::motion_runtime::motion_layer_contains_area(
                    topmenu, poff, "newgame", "area", ng_cx, ng_cy, ng_child
                ),
                "containsArea('area') must hit center of newgame button ({ng_cx}, {ng_cy})"
            );
            assert!(
                !m2_host::motion_runtime::motion_layer_contains_area(
                    topmenu, poff, "newgame", "area", -5000.0, -5000.0, ng_child
                ),
                "containsArea('area') must miss outside point"
            );
            let cfg_rect = m2_host::motion_runtime::evaluated_layer_rect(topmenu, poff, "config")
                .expect("config evaluated rect");
            (ng_rect, cfg_rect)
        };

        // 3. Verify keyboard navigation (`RIGHT`) moves focus from `newgame` -> `continue` and
        //    updates `topmenu.child_overrides` so `m2-motion` renders the highlight live.
        let sel_of = |host: &Host, btn: &str| -> f32 {
            host.scene()
                .borrow()
                .motions
                .values()
                .find(|m| m.chara == "topmenu" && m.parent_motion_id.is_none())
                .and_then(|m| m.child_overrides.get(btn))
                .and_then(|ov| ov.variables.get("select").copied())
                .unwrap_or(0.0)
        };
        assert!(
            (sel_of(&host, "newgame") - 2.0).abs() < 0.01,
            "initial title menu focus must highlight newgame (select=2), got {}",
            sel_of(&host, "newgame")
        );

        host.step(FrameInput {
            keys: m2_host::key::RIGHT,
            ..FrameInput::default()
        })
        .expect("press right");
        for _ in 0..6 {
            host.step(FrameInput::default()).expect("after right");
        }
        assert!(
            (sel_of(&host, "continue") - 2.0).abs() < 0.01,
            "pressing RIGHT must move focus highlight to continue (select=2), got {}",
            sel_of(&host, "continue")
        );

        // 4. Verify mouse hover (in virtual 1920x1080 pixels) over `config` moves focus to `config`
        //    and reflects in `topmenu.child_overrides["config"].variables["select"]`.
        let cfg_vx = 0.5 * (config_rect.left + config_rect.right) + 960.0;
        let cfg_vy = 0.5 * (config_rect.top + config_rect.bottom) + 540.0;
        let ng_vx = 0.5 * (newgame_rect.left + newgame_rect.right) + 960.0;
        let ng_vy = 0.5 * (newgame_rect.top + newgame_rect.bottom) + 540.0;
        // Move mouse first to `newgame`, then to `config` so mouse movement delta triggers focus change.
        for _ in 0..4 {
            host.step(FrameInput {
                mouse_x: ng_vx,
                mouse_y: ng_vy,
                ..FrameInput::default()
            })
            .expect("hover newgame");
        }
        for _ in 0..6 {
            host.step(FrameInput {
                mouse_x: cfg_vx,
                mouse_y: cfg_vy,
                ..FrameInput::default()
            })
            .expect("hover config");
        }
        let sc = host.scene().borrow();
        let topmenu = sc
            .motions
            .values()
            .find(|m| m.chara == "topmenu" && m.parent_motion_id.is_none())
            .expect("topmenu");
        let cfg_sel = topmenu
            .child_overrides
            .get("config")
            .and_then(|ov| ov.variables.get("select").copied())
            .unwrap_or(0.0);
        assert!(
            cfg_sel > 0.5,
            "hovering config button must highlight it (select={cfg_sel}, overrides={:?})",
            topmenu.child_overrides
        );
        drop(sc);

        // 5. Click CONFIG and verify `motion/config.psb` (`CONFIG1`) actually opens without errors.
        host.step(FrameInput {
            mouse_x: cfg_vx,
            mouse_y: cfg_vy,
            mouse_buttons: 1,
            ..FrameInput::default()
        })
        .expect("click config down");
        host.step(FrameInput {
            mouse_x: cfg_vx,
            mouse_y: cfg_vy,
            mouse_buttons: 0,
            ..FrameInput::default()
        })
        .expect("click config up");
        for _ in 0..240 {
            host.step(FrameInput {
                mouse_x: cfg_vx,
                mouse_y: cfg_vy,
                ..FrameInput::default()
            })
            .expect("step after config click");
        }
        assert!(
            !host
                .print_log()
                .iter()
                .any(|l| l.contains("failed to open menu:motion/config.psb")),
            "opening CONFIG must not fail to open motion/config.psb"
        );
        {
            let sc2 = host.scene().borrow();
            let cfg_motion = sc2
                .motions
                .values()
                .find(|m| {
                    m.visible
                        && m.resource_path == "motion/config.psb"
                        && m.chara == "CONFIG1"
                        && m.motion == "normal"
                })
                .expect("clicking CONFIG must open visible motion/config.psb (CONFIG1::normal)");
            let mut dl = m2_motion::DrawList::new();
            assert!(
                sc2.evaluate_motion_draw_list(cfg_motion.id, &mut dl),
                "CONFIG1::normal DrawList evaluation must succeed"
            );
            assert!(
                dl.commands().len() >= 30 && dl.vertices().len() >= 5000,
                "CONFIG1::normal must render its Layout-grouped tabs, options, and controls (got {} cmds, {} verts)",
                dl.commands().len(),
                dl.vertices().len()
            );
        }

        // 6. Press Escape (`key::B`) and verify CONFIG closes cleanly back to `topmenu`.
        for f in 0..180 {
            let keys = if f == 0 { m2_host::key::B } else { 0 };
            host.step(FrameInput {
                keys,
                ..FrameInput::default()
            })
            .expect("step after Escape from config");
        }
        {
            let sc3 = host.scene().borrow();
            let config_still_open = sc3
                .motions
                .values()
                .any(|m| m.visible && m.resource_path == "motion/config.psb");
            assert!(
                !config_still_open,
                "pressing Escape must close motion/config.psb and return to topmenu"
            );
        }

        // 7. Hover and click NEW GAME and verify `resg00_01.ks` loads `movie/prologue01_en.webm`
        //    bound to a visible `LayerRawTex`.
        for _ in 0..6 {
            host.step(FrameInput {
                mouse_x: ng_vx,
                mouse_y: ng_vy,
                ..FrameInput::default()
            })
            .expect("hover newgame");
        }
        host.step(FrameInput {
            mouse_x: ng_vx,
            mouse_y: ng_vy,
            mouse_buttons: 1,
            ..FrameInput::default()
        })
        .expect("click newgame down");
        host.step(FrameInput {
            mouse_x: ng_vx,
            mouse_y: ng_vy,
            mouse_buttons: 0,
            ..FrameInput::default()
        })
        .expect("click newgame up");
        for _ in 0..240 {
            host.step(FrameInput::default())
                .expect("step after newgame click");
        }
        {
            let sc4 = host.scene().borrow();
            let prologue_mv = sc4
                .movies
                .values()
                .find(|mv| mv.playing && mv.path.contains("prologue01"))
                .expect("clicking NEW GAME must start playing movie/prologue01*.webm");
            let movie_layer = sc4
                .layers
                .values()
                .find(|l| {
                    l.visible
                        && l.kind == m2_host::LayerKind::LayerRawTex
                        && l.movie_id == Some(prologue_mv.id)
                })
                .expect("prologue01 movie must be bound to a visible LayerRawTex");
            let bg_layer = sc4
                .layers
                .values()
                .find(|l| {
                    l.visible
                        && l.resource_path
                            .as_deref()
                            .is_some_and(|p| p.contains("bg_black"))
                })
                .expect("bg_black background layer");
            let movie_owner = movie_layer.owner_id.expect("movie layer owner");
            let bg_owner = bg_layer.owner_id.expect("bg_black layer owner");
            assert!(
                sc4.layer_sort_z(bg_owner) > sc4.layer_sort_z(movie_owner),
                "bg_black AffineLayer (z={}) must sort behind prologue01 AffineLayer (z={}) per sub_14005a3e0",
                sc4.layer_sort_z(bg_owner),
                sc4.layer_sort_z(movie_owner),
            );
        }
    }

    #[test]
    fn reboot_with_existing_syssave_from_new_game_reaches_title_cleanly() {
        let Some(root) = sgre_root_dir() else {
            eprintln!("SGRE_DIR not set; skipping syssave reboot regression test");
            return;
        };
        struct SharedStore(std::rc::Rc<std::cell::RefCell<MemorySaveStore>>);
        impl m2_host::SaveStore for SharedStore {
            fn load(
                &self,
                segment: &str,
                file_id: &str,
            ) -> m2_host::Result<Option<std::sync::Arc<[u8]>>> {
                self.0.borrow().load(segment, file_id)
            }
            fn save(&mut self, segment: &str, file_id: &str, data: &[u8]) -> m2_host::Result<()> {
                self.0.borrow_mut().save(segment, file_id, data)
            }
            fn delete(&mut self, segment: &str, file_id: &str) -> m2_host::Result<()> {
                self.0.borrow_mut().delete(segment, file_id)
            }
            fn exists(&self, segment: &str, file_id: &str) -> bool {
                self.0.borrow().exists(segment, file_id)
            }
        }

        let seed = resolve_sgre_seed(&root);
        let data_dir = root.join("wind3d11data");
        let shared = std::rc::Rc::new(std::cell::RefCell::new(MemorySaveStore::new()));

        // Session 1: boot cleanly, reach title (writes syssave), then start NEW GAME.
        {
            let mut cfg = HostConfig::new(&seed);
            cfg.steam_os = true;
            cfg.language = String::from("en");
            cfg.headless_movie_duration_ms = 2000.0;
            let mut host = Host::new(
                cfg,
                Box::new(FsArchiveProvider::new(&data_dir)),
                Box::new(SharedStore(std::rc::Rc::clone(&shared))),
            );
            host.boot().expect("session 1 boot");
            let mut reached = false;
            for f in 0..900 {
                let keys = if f >= 200 && f % 60 == 0 {
                    m2_host::key::A
                } else {
                    0
                };
                host.step(FrameInput {
                    keys,
                    ..FrameInput::default()
                })
                .expect("session 1 step to title");
                if host
                    .snapshot()
                    .motions
                    .iter()
                    .any(|m| m.chara == "topmenu" && m.motion == "show_org" && !m.playing)
                {
                    reached = true;
                    break;
                }
            }
            assert!(reached, "session 1 must reach title screen");
            // Press A to start NEW GAME and let it save updated syssave + enter prologue.
            for f in 0..240 {
                let keys = if f == 0 { m2_host::key::A } else { 0 };
                host.step(FrameInput {
                    keys,
                    ..FrameInput::default()
                })
                .expect("session 1 start new game");
            }
        }
        assert!(
            !shared.borrow().is_empty(),
            "session 1 must persist at least one real syssave blob before reboot"
        );

        // Session 2: cold boot a fresh Host with the populated syssave store; must never panic or hang.
        {
            let mut cfg = HostConfig::new(&seed);
            cfg.steam_os = true;
            cfg.language = String::from("en");
            cfg.headless_movie_duration_ms = 2000.0;
            let mut host2 = Host::new(
                cfg,
                Box::new(FsArchiveProvider::new(&data_dir)),
                Box::new(SharedStore(std::rc::Rc::clone(&shared))),
            );
            host2.boot().expect("session 2 boot with existing syssave");
            let mut reached = false;
            for f in 0..900 {
                let keys = if f >= 200 && f % 60 == 0 {
                    m2_host::key::A
                } else {
                    0
                };
                host2
                    .step(FrameInput {
                        keys,
                        ..FrameInput::default()
                    })
                    .expect("session 2 step to title");
                if host2
                    .snapshot()
                    .motions
                    .iter()
                    .any(|m| m.chara == "topmenu" && m.motion == "show_org" && !m.playing)
                {
                    reached = true;
                    break;
                }
            }
            assert!(
                reached,
                "session 2 with existing syssave must reach title screen without hanging"
            );
        }
    }
}
