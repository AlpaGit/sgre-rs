//! Disassembler for Squirrel 2.2.4 [`FunctionProto`] bytecode.

use std::fmt::{self, Write};

use crate::bytecode::{
    BitwiseOp, CmpOp, FunctionProto, Instruction, Literal, NEW_SLOT_ATTRIBUTES_FLAG,
    NEW_SLOT_STATIC_FLAG, Opcode,
};

/// Formats a [`FunctionProto`] and optionally all nested functions into readable text.
pub fn disassemble(proto: &FunctionProto, recursive: bool) -> String {
    // One String buffer sized roughly to instruction count to avoid repeated reallocations.
    let mut out = String::with_capacity(proto.instructions.len() * 48 + 256);
    let _ = write_function(&mut out, proto, recursive, 0);
    out
}

/// Writes a formatted disassembly of `proto` into `out`.
pub fn write_function(
    out: &mut impl Write,
    proto: &FunctionProto,
    recursive: bool,
    depth: usize,
) -> fmt::Result {
    let indent = "  ".repeat(depth);
    writeln!(
        out,
        "{indent}function {} ({}) [stack={}, params={}, varparams={}, generator={}, outers={}, instrs={}]",
        if proto.name.is_empty() {
            "<anonymous>"
        } else {
            proto.name.as_str()
        },
        proto.source_name,
        proto.stack_size,
        proto.parameters.len(),
        proto.var_params,
        proto.is_generator,
        proto.outer_values.len(),
        proto.instructions.len(),
    )?;

    if !proto.parameters.is_empty() {
        write!(out, "{indent}  params: ")?;
        for (i, p) in proto.parameters.iter().enumerate() {
            if i > 0 {
                write!(out, ", ")?;
            }
            write!(out, "{p}")?;
        }
        writeln!(out)?;
    }

    if !proto.outer_values.is_empty() {
        writeln!(out, "{indent}  outers:")?;
        for (i, ov) in proto.outer_values.iter().enumerate() {
            writeln!(
                out,
                "{indent}    [{i}] {:?} name={} src={}",
                ov.var_type,
                fmt_literal(&ov.name),
                fmt_literal(&ov.src)
            )?;
        }
    }

    for (idx, instr) in proto.instructions.iter().enumerate() {
        write!(out, "{indent}  {idx:04}: ")?;
        write_instruction(out, proto, idx, *instr)?;
        writeln!(out)?;
    }

    if recursive {
        for (i, child) in proto.functions.iter().enumerate() {
            writeln!(out, "{indent}  --- subfunction #{i} ---")?;
            write_function(out, child, true, depth + 1)?;
        }
    }

    Ok(())
}

/// Formats a single instruction with resolved literal annotations where applicable.
pub fn write_instruction(
    out: &mut impl Write,
    proto: &FunctionProto,
    pc: usize,
    ins: Instruction,
) -> fmt::Result {
    write!(out, "{:<14}", ins.op.mnemonic())?;
    match ins.op {
        Opcode::Line => write!(out, "line={}", ins.arg1),
        Opcode::Load => write!(out, "r{} <- {}", ins.arg0, fmt_lit_at(proto, ins.arg1)),
        Opcode::LoadInt => write!(out, "r{} <- {}", ins.arg0, ins.arg1),
        Opcode::LoadFloat => write!(out, "r{} <- {}", ins.arg0, ins.arg1_f32()),
        Opcode::DLoad => write!(
            out,
            "r{} <- {}, r{} <- {}",
            ins.arg0,
            fmt_lit_at(proto, ins.arg1),
            ins.arg2,
            fmt_lit_at(proto, i32::from(ins.arg3))
        ),
        Opcode::TailCall => write!(
            out,
            "fn=r{} base=r{} nargs={}",
            ins.arg1, ins.arg2, ins.arg3
        ),
        Opcode::Call => write!(
            out,
            "dst=r{} fn=r{} base=r{} nargs={}",
            ins.arg0, ins.arg1, ins.arg2, ins.arg3
        ),
        Opcode::PrepCall => write!(
            out,
            "dst=r{} key=r{} obj=r{} out_this=r{}",
            ins.arg0, ins.arg1, ins.arg2, ins.arg3
        ),
        Opcode::PrepCallK => write!(
            out,
            "dst=r{} key={} obj=r{} out_this=r{}",
            ins.arg0,
            fmt_lit_at(proto, ins.arg1),
            ins.arg2,
            ins.arg3
        ),
        Opcode::GetK => write!(
            out,
            "r{} <- r{}[{}]",
            ins.arg0,
            ins.arg2,
            fmt_lit_at(proto, ins.arg1)
        ),
        Opcode::Move => write!(out, "r{} <- r{}", ins.arg0, ins.arg1),
        Opcode::NewSlot => write!(
            out,
            "r{}[r{}] <- r{} (dst=r{})",
            ins.arg1, ins.arg2, ins.arg3, ins.arg0
        ),
        Opcode::Delete => write!(out, "r{} <- delete r{}[r{}]", ins.arg0, ins.arg1, ins.arg2),
        Opcode::Set => write!(
            out,
            "r{}[r{}] = r{} (dst=r{})",
            ins.arg1, ins.arg2, ins.arg3, ins.arg0
        ),
        Opcode::Get => write!(out, "r{} <- r{}[r{}]", ins.arg0, ins.arg1, ins.arg2),
        Opcode::Eq | Opcode::Ne => {
            if ins.arg3 != 0 {
                write!(
                    out,
                    "r{} <- (r{} {} {})",
                    ins.arg0,
                    ins.arg2,
                    if ins.op == Opcode::Eq { "==" } else { "!=" },
                    fmt_lit_at(proto, ins.arg1)
                )
            } else {
                write!(
                    out,
                    "r{} <- (r{} {} r{})",
                    ins.arg0,
                    ins.arg2,
                    if ins.op == Opcode::Eq { "==" } else { "!=" },
                    ins.arg1
                )
            }
        }
        Opcode::Arith => write!(
            out,
            "r{} <- r{} {} r{}",
            ins.arg0, ins.arg2, ins.arg3 as char, ins.arg1
        ),
        Opcode::Bitw => {
            let sym = BitwiseOp::from_u8(ins.arg3)
                .map(BitwiseOp::symbol)
                .unwrap_or("?");
            write!(out, "r{} <- r{} {sym} r{}", ins.arg0, ins.arg2, ins.arg1)
        }
        Opcode::Return => {
            if ins.arg0 == 0xFF {
                write!(out, "null")
            } else {
                write!(out, "r{}", ins.arg1)
            }
        }
        Opcode::LoadNulls => write!(out, "r{}..r{}", ins.arg0, i32::from(ins.arg0) + ins.arg1),
        Opcode::LoadRootTable => write!(out, "r{} <- roottable", ins.arg0),
        Opcode::LoadBool => write!(out, "r{} <- {}", ins.arg0, ins.arg1 != 0),
        Opcode::DMove => write!(
            out,
            "r{} <- r{}, r{} <- r{}",
            ins.arg0, ins.arg1, ins.arg2, ins.arg3
        ),
        Opcode::Jmp => write!(out, "-> {:04} ({:+})", jmp_target(pc, ins.arg1), ins.arg1),
        Opcode::Jnz | Opcode::Jz => write!(
            out,
            "r{} -> {:04} ({:+})",
            ins.arg0,
            jmp_target(pc, ins.arg1),
            ins.arg1
        ),
        Opcode::LoadFreeVar => write!(out, "r{} <- outer[{}]", ins.arg0, ins.arg1),
        Opcode::Vargc => write!(out, "r{} <- vargc", ins.arg0),
        Opcode::GetVargv => write!(out, "r{} <- vargv[r{}]", ins.arg0, ins.arg1),
        Opcode::NewTable => write!(out, "r{} <- {{}} (cap={})", ins.arg0, ins.arg1),
        Opcode::NewArray => write!(out, "r{} <- [] (len={})", ins.arg0, ins.arg1),
        Opcode::AppendArray => {
            if ins.arg3 != 0 {
                write!(out, "r{}.append({})", ins.arg0, fmt_lit_at(proto, ins.arg1))
            } else {
                write!(out, "r{}.append(r{})", ins.arg0, ins.arg1)
            }
        }
        Opcode::GetParent => write!(out, "r{} <- parent(r{})", ins.arg0, ins.arg1),
        Opcode::CompArith => {
            let obj = (ins.arg1 as u32) >> 16;
            let val = (ins.arg1 as u32) & 0xFFFF;
            write!(
                out,
                "r{} <- r{obj}[r{}] {}= r{val}",
                ins.arg0, ins.arg2, ins.arg3 as char
            )
        }
        Opcode::CompArithL => write!(
            out,
            "r{} <- (r{} {}= r{})",
            ins.arg0, ins.arg1, ins.arg3 as char, ins.arg2
        ),
        Opcode::Inc | Opcode::PInc => write!(
            out,
            "r{} <- r{}[r{}] += {}",
            ins.arg0,
            ins.arg1,
            ins.arg2,
            ins.arg3_i8()
        ),
        Opcode::IncL | Opcode::PIncL => {
            write!(out, "r{} <- (r{} += {})", ins.arg0, ins.arg1, ins.arg3_i8())
        }
        Opcode::Cmp => {
            let sym = CmpOp::from_u8(ins.arg3).map(CmpOp::symbol).unwrap_or("?");
            write!(out, "r{} <- (r{} {sym} r{})", ins.arg0, ins.arg2, ins.arg1)
        }
        Opcode::Exists => write!(out, "r{} <- (r{} in r{})", ins.arg0, ins.arg2, ins.arg1),
        Opcode::InstanceOf => {
            write!(
                out,
                "r{} <- (r{} instanceof r{})",
                ins.arg0, ins.arg2, ins.arg1
            )
        }
        Opcode::And | Opcode::Or => write!(
            out,
            "r{} <- r{} else -> {:04} ({:+})",
            ins.arg0,
            ins.arg2,
            jmp_target(pc, ins.arg1),
            ins.arg1
        ),
        Opcode::Neg => write!(out, "r{} <- -r{}", ins.arg0, ins.arg1),
        Opcode::Not => write!(out, "r{} <- !r{}", ins.arg0, ins.arg1),
        Opcode::BwNot => write!(out, "r{} <- ~r{}", ins.arg0, ins.arg1),
        Opcode::Closure => {
            let name = proto
                .functions
                .get(ins.arg1 as usize)
                .map(|f| {
                    if f.name.is_empty() {
                        "<anon>"
                    } else {
                        f.name.as_str()
                    }
                })
                .unwrap_or("<?>");
            write!(out, "r{} <- fn#{} ({name})", ins.arg0, ins.arg1)
        }
        Opcode::Yield => {
            if ins.arg0 == 0xFF {
                write!(out, "null (resume_dst=r{})", ins.arg0)
            } else {
                write!(out, "r{} (resume_dst=r{})", ins.arg1, ins.arg0)
            }
        }
        Opcode::Resume => write!(out, "r{} <- resume r{}", ins.arg0, ins.arg1),
        Opcode::ForEach => write!(
            out,
            "obj=r{} key=r{} val=r{} idx=r{} end->{:04} ({:+})",
            ins.arg0,
            ins.arg2,
            ins.arg2.wrapping_add(1),
            ins.arg2.wrapping_add(2),
            jmp_target(pc, ins.arg1),
            ins.arg1
        ),
        Opcode::PostForEach => write!(
            out,
            "gen=r{} end->{:04} ({:+})",
            ins.arg0,
            jmp_target(pc, ins.arg1 - 1),
            ins.arg1
        ),
        Opcode::Delegate => write!(
            out,
            "r{} <- delegate(r{}, r{})",
            ins.arg0, ins.arg1, ins.arg2
        ),
        Opcode::Clone => write!(out, "r{} <- clone r{}", ins.arg0, ins.arg1),
        Opcode::TypeOf => write!(out, "r{} <- typeof r{}", ins.arg0, ins.arg1),
        Opcode::PushTrap => write!(
            out,
            "ex=r{} catch->{:04} ({:+})",
            ins.arg0,
            jmp_target(pc, ins.arg1),
            ins.arg1
        ),
        Opcode::PopTrap => write!(out, "count={}", ins.arg0),
        Opcode::Throw => write!(out, "r{}", ins.arg0),
        Opcode::Class => {
            write!(out, "r{} <- class", ins.arg0)?;
            if ins.arg1 != -1 {
                write!(out, " extends r{}", ins.arg1)?;
            }
            if ins.arg2 != 0xFF {
                write!(out, " attrs=r{}", ins.arg2)?;
            }
            Ok(())
        }
        Opcode::NewSlotA => {
            let mut flags = Vec::new();
            if ins.arg0 & NEW_SLOT_STATIC_FLAG != 0 {
                flags.push("static");
            }
            if ins.arg0 & NEW_SLOT_ATTRIBUTES_FLAG != 0 {
                flags.push("attrs");
            }
            write!(
                out,
                "r{}[r{}] <- r{} [{}]",
                ins.arg1,
                ins.arg2,
                ins.arg3,
                flags.join(",")
            )
        }
    }
}

fn jmp_target(pc: usize, offset: i32) -> isize {
    pc as isize + 1 + offset as isize
}

fn fmt_lit_at(proto: &FunctionProto, index: i32) -> String {
    if index >= 0 {
        if let Some(lit) = proto.literals.get(index as usize) {
            return fmt_literal(lit);
        }
    }
    format!("lit[{index}]")
}

fn fmt_literal(lit: &Literal) -> String {
    match lit {
        Literal::Null => "null".to_owned(),
        Literal::Int(v) => v.to_string(),
        Literal::Float(v) => format!("{v:?}"),
        Literal::String(s) => format!("{:?}", s.as_str()),
    }
}
