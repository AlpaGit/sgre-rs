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
            snap.motions.iter().any(|m| m.chara == "topmenu"),
            "title screen topmenu motion should be loaded"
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
}
