//! Integration tests against the 72 real compiled `.nut.m` scripts of STEINS;GATE RE:BOOT
//! (`SGRE_DIR/wind3d11data/script_info.psb.m` + `script_body.bin`).
//!
//! Skips cleanly when `SGRE_DIR` is not set.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use m2_squirrel::{FunctionProto, Literal, Opcode, disassemble, load_bytecode};

use crate::m2_test_helper::{decrypt_m2_stream, extract_global_key, parse_script_info_psb};

fn collect_opcodes(proto: &FunctionProto, counts: &mut BTreeMap<u8, usize>) {
    for ins in &proto.instructions {
        *counts.entry(ins.op as u8).or_insert(0) += 1;
    }
    for child in &proto.functions {
        collect_opcodes(child, counts);
    }
}

/// Collects global/member names referenced by top-level `GetK` and `PrepCallK` on `r0` (`this`)
/// or `LoadRootTable` in `proto`.
fn collect_toplevel_refs(proto: &FunctionProto) -> BTreeSet<String> {
    let mut root_regs = BTreeSet::new();
    root_regs.insert(0u8); // `this` at top-level is roottable
    let mut refs = BTreeSet::new();

    for ins in &proto.instructions {
        match ins.op {
            Opcode::LoadRootTable => {
                root_regs.insert(ins.arg0);
            }
            Opcode::GetK | Opcode::PrepCallK => {
                if root_regs.contains(&ins.arg2) {
                    if let Some(Literal::String(s)) = proto.literals.get(ins.arg1 as usize) {
                        refs.insert(s.as_str().to_owned());
                    }
                }
                if ins.arg0 != 0 {
                    root_regs.remove(&ins.arg0);
                }
            }
            Opcode::Move => {
                if root_regs.contains(&(ins.arg1 as u8)) {
                    root_regs.insert(ins.arg0);
                } else if ins.arg0 != 0 {
                    root_regs.remove(&ins.arg0);
                }
            }
            _ => {}
        }
    }
    refs
}

#[test]
fn load_all_72_sgre_scripts() {
    let Ok(sgre_dir) = std::env::var("SGRE_DIR") else {
        eprintln!("SGRE_DIR not set; skipping real SGRE script archive test.");
        return;
    };
    let sgre_path = PathBuf::from(&sgre_dir);
    let data_dir = sgre_path.join("wind3d11data");
    let info_path = data_dir.join("script_info.psb.m");
    let body_path = data_dir.join("script_body.bin");

    if !info_path.exists() || !body_path.exists() {
        eprintln!(
            "SGRE script archive not found under {}; skipping.",
            data_dir.display()
        );
        return;
    }

    let global_key = extract_global_key(&sgre_path).expect("extract archive global key");
    let info_raw = std::fs::read(&info_path).expect("read script_info.psb.m");
    let info_psb = decrypt_m2_stream(&info_raw, &global_key, "script_info.psb.m")
        .expect("decrypt script_info");
    let index = parse_script_info_psb(&info_psb).expect("parse script_info.psb");
    let body = std::fs::read(&body_path).expect("read script_body.bin");

    let suffix = index
        .expire_suffixes
        .first()
        .map(String::as_str)
        .unwrap_or(".m");

    let mut file_count = 0usize;
    let mut total_functions = 0usize;
    let mut total_instructions = 0usize;
    let mut opcode_counts: BTreeMap<u8, usize> = BTreeMap::new();
    let mut main_refs = BTreeSet::new();
    let mut init_refs = BTreeSet::new();

    for (name, &(offset, size)) in &index.files {
        let entry_name = if name.ends_with(".m") {
            name.clone()
        } else {
            format!("{name}{suffix}")
        };
        let basename = entry_name.rsplit('/').next().unwrap_or(&entry_name);
        let slice = &body[offset as usize..(offset + size) as usize];
        let decrypted = decrypt_m2_stream(slice, &global_key, basename)
            .unwrap_or_else(|e| panic!("failed to decrypt {name} ({entry_name}): {e}"));

        let proto = load_bytecode(&decrypted)
            .unwrap_or_else(|e| panic!("failed to decode Squirrel bytecode for {name}: {e}"));

        file_count += 1;
        total_functions += proto.total_function_count();
        total_instructions += proto.total_instruction_count();
        collect_opcodes(&proto, &mut opcode_counts);

        if name == "main" {
            main_refs = collect_toplevel_refs(&proto);
            // Sanity-check disassembler on real main.nut bytecode.
            let text = disassemble(&proto, false);
            assert!(text.contains("function"));
        }
        if name == "init" {
            init_refs = collect_toplevel_refs(&proto);
        }
    }

    assert_eq!(
        file_count, 72,
        "expected 72 .nut.m files in script_body.bin"
    );
    assert_eq!(
        total_functions, 3_902,
        "expected 3,902 total FunctionProtos across the 72 scripts"
    );
    assert_eq!(
        total_instructions, 140_726,
        "expected 140,726 total instructions across the 72 scripts"
    );
    assert_eq!(
        opcode_counts.len(),
        59,
        "expected 59 distinct opcodes across the 72 scripts"
    );

    // Every encountered opcode byte must map to an implemented Opcode variant.
    for &op_byte in opcode_counts.keys() {
        assert!(
            Opcode::from_u8(op_byte).is_some(),
            "unimplemented opcode 0x{op_byte:02X}"
        );
    }

    assert!(
        !main_refs.is_empty(),
        "expected top-level native/global references in main.nut"
    );
    assert!(
        !init_refs.is_empty(),
        "expected top-level native/global references in init.nut"
    );
    eprintln!(
        "Loaded {file_count}/72 SGRE scripts: {total_functions} functions, {total_instructions} instructions, {} distinct opcodes (100% implemented).",
        opcode_counts.len()
    );
    eprintln!(
        "Top-level refs in main.nut ({}): {:?}",
        main_refs.len(),
        main_refs
    );
    eprintln!(
        "Top-level refs in init.nut ({}): {:?}",
        init_refs.len(),
        init_refs
    );
}
