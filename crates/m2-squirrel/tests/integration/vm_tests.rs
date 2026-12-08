//! Comprehensive unit tests for `m2-squirrel` covering bytecode decoding/disassembly,
//! all 61 Squirrel 2.2.4 opcodes, closures/outervals, classes/inheritance, delegates/metamethods,
//! generators, `try`/`catch`/`throw`, `foreach`, `weakref`, stdlib, and native bindings.

use std::cell::RefCell;
use std::rc::Rc;

use m2_squirrel::bytecode::{
    NEW_SLOT_ATTRIBUTES_FLAG, NEW_SLOT_STATIC_FLAG, SQ_BYTECODE_STREAM_TAG, SQ_CLOSURESTREAM_HEAD,
    SQ_CLOSURESTREAM_HEAD_SWAPPED, SQ_CLOSURESTREAM_PART, SQ_CLOSURESTREAM_TAIL,
};
use m2_squirrel::{
    BitwiseOp, BytecodeError, CmpOp, ExecOutcome, FunctionProto, GeneratorState, GeneratorStep,
    Instruction, LineInfo, Literal, LocalVarInfo, NativeClassBuilder, Opcode, OuterVar,
    OuterVarType, SqString, Table, Value, Vm, disassemble, load_bytecode,
};

/// Minimal Squirrel 2.2.4 binary bytecode encoder used by tests to verify `load_bytecode`
/// and construct arbitrary instruction sequences for all 61 opcodes.
struct ProtoBuilder {
    source_name: String,
    name: String,
    literals: Vec<Literal>,
    parameters: Vec<String>,
    outer_values: Vec<OuterVar>,
    local_var_infos: Vec<LocalVarInfo>,
    line_infos: Vec<LineInfo>,
    default_params: Vec<i32>,
    instructions: Vec<Instruction>,
    functions: Vec<ProtoBuilder>,
    stack_size: u32,
    is_generator: bool,
    var_params: bool,
}

impl ProtoBuilder {
    fn new(name: &str) -> Self {
        Self {
            source_name: "test.nut".to_owned(),
            name: name.to_owned(),
            literals: Vec::new(),
            parameters: vec!["this".to_owned()],
            outer_values: Vec::new(),
            local_var_infos: Vec::new(),
            line_infos: Vec::new(),
            default_params: Vec::new(),
            instructions: Vec::new(),
            functions: Vec::new(),
            stack_size: 16,
            is_generator: false,
            var_params: false,
        }
    }

    fn stack(mut self, size: u32) -> Self {
        self.stack_size = size;
        self
    }

    fn params(mut self, names: &[&str]) -> Self {
        self.parameters = vec!["this".to_owned()];
        self.parameters
            .extend(names.iter().map(|s| (*s).to_owned()));
        self
    }

    fn generator(mut self) -> Self {
        self.is_generator = true;
        self
    }

    fn varparams(mut self) -> Self {
        self.var_params = true;
        self
    }

    fn lit(&mut self, lit: Literal) -> i32 {
        let idx = self.literals.len() as i32;
        self.literals.push(lit);
        idx
    }

    fn lit_str(&mut self, s: &str) -> i32 {
        self.lit(Literal::String(SqString::new(s)))
    }

    fn emit(&mut self, op: Opcode, arg0: u8, arg1: i32, arg2: u8, arg3: u8) -> usize {
        let idx = self.instructions.len();
        self.instructions
            .push(Instruction::new(op, arg0, arg1, arg2, arg3));
        idx
    }

    fn add_fn(&mut self, child: ProtoBuilder) -> i32 {
        let idx = self.functions.len() as i32;
        self.functions.push(child);
        idx
    }

    fn encode_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&SQ_BYTECODE_STREAM_TAG.to_le_bytes());
        buf.extend_from_slice(&SQ_CLOSURESTREAM_HEAD.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes()); // sizeof(SQChar) == 1
        self.write_proto(&mut buf);
        buf.extend_from_slice(&SQ_CLOSURESTREAM_TAIL.to_le_bytes());
        buf
    }

    fn build(&self) -> Rc<FunctionProto> {
        load_bytecode(&self.encode_bytes()).expect("valid encoded test bytecode")
    }

    fn write_proto(&self, buf: &mut Vec<u8>) {
        buf.extend_from_slice(&SQ_CLOSURESTREAM_PART.to_le_bytes());
        write_obj(buf, &Literal::String(SqString::new(&self.source_name)));
        write_obj(buf, &Literal::String(SqString::new(&self.name)));

        buf.extend_from_slice(&SQ_CLOSURESTREAM_PART.to_le_bytes());
        for count in [
            self.literals.len(),
            self.parameters.len(),
            self.outer_values.len(),
            self.local_var_infos.len(),
            self.line_infos.len(),
            self.default_params.len(),
            self.instructions.len(),
            self.functions.len(),
        ] {
            buf.extend_from_slice(&(count as i32).to_le_bytes());
        }

        buf.extend_from_slice(&SQ_CLOSURESTREAM_PART.to_le_bytes());
        for l in &self.literals {
            write_obj(buf, l);
        }

        buf.extend_from_slice(&SQ_CLOSURESTREAM_PART.to_le_bytes());
        for p in &self.parameters {
            write_obj(buf, &Literal::String(SqString::new(p)));
        }

        buf.extend_from_slice(&SQ_CLOSURESTREAM_PART.to_le_bytes());
        for ov in &self.outer_values {
            buf.extend_from_slice(&(ov.var_type as u32).to_le_bytes());
            write_obj(buf, &ov.src);
            write_obj(buf, &ov.name);
        }

        buf.extend_from_slice(&SQ_CLOSURESTREAM_PART.to_le_bytes());
        for lv in &self.local_var_infos {
            write_obj(buf, &Literal::String(lv.name.share()));
            buf.extend_from_slice(&lv.pos.to_le_bytes());
            buf.extend_from_slice(&lv.start_op.to_le_bytes());
            buf.extend_from_slice(&lv.end_op.to_le_bytes());
        }

        buf.extend_from_slice(&SQ_CLOSURESTREAM_PART.to_le_bytes());
        for li in &self.line_infos {
            buf.extend_from_slice(&li.line.to_le_bytes());
            buf.extend_from_slice(&li.op.to_le_bytes());
        }

        buf.extend_from_slice(&SQ_CLOSURESTREAM_PART.to_le_bytes());
        for dp in &self.default_params {
            buf.extend_from_slice(&dp.to_le_bytes());
        }

        buf.extend_from_slice(&SQ_CLOSURESTREAM_PART.to_le_bytes());
        for ins in &self.instructions {
            buf.extend_from_slice(&ins.arg1.to_le_bytes());
            buf.push(ins.op as u8);
            buf.push(ins.arg0);
            buf.push(ins.arg2);
            buf.push(ins.arg3);
        }

        buf.extend_from_slice(&SQ_CLOSURESTREAM_PART.to_le_bytes());
        for f in &self.functions {
            f.write_proto(buf);
        }

        buf.extend_from_slice(&self.stack_size.to_le_bytes());
        buf.push(u8::from(self.is_generator));
        buf.push(u8::from(self.var_params));
    }
}

fn write_obj(buf: &mut Vec<u8>, lit: &Literal) {
    match lit {
        Literal::Null => buf.extend_from_slice(&0x0100_0001u32.to_le_bytes()),
        Literal::Int(v) => {
            buf.extend_from_slice(&0x0500_0002u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        Literal::Float(v) => {
            buf.extend_from_slice(&0x0500_0004u32.to_le_bytes());
            buf.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        Literal::String(s) => {
            buf.extend_from_slice(&0x0800_0010u32.to_le_bytes());
            buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }
    }
}

#[test]
fn bytecode_decoder_errors_and_disassembler() {
    assert!(matches!(
        load_bytecode(&[0x00, 0x00]),
        Err(BytecodeError::InvalidStreamTag(0x0000))
    ));

    let mut swapped = Vec::new();
    swapped.extend_from_slice(&SQ_BYTECODE_STREAM_TAG.to_le_bytes());
    swapped.extend_from_slice(&SQ_CLOSURESTREAM_HEAD_SWAPPED.to_le_bytes());
    assert!(matches!(
        load_bytecode(&swapped),
        Err(BytecodeError::InvalidEndian)
    ));

    let mut bad_char = Vec::new();
    bad_char.extend_from_slice(&SQ_BYTECODE_STREAM_TAG.to_le_bytes());
    bad_char.extend_from_slice(&SQ_CLOSURESTREAM_HEAD.to_le_bytes());
    bad_char.extend_from_slice(&2u32.to_le_bytes());
    assert!(matches!(
        load_bytecode(&bad_char),
        Err(BytecodeError::UnsupportedCharSize(2))
    ));

    let mut b = ProtoBuilder::new("demo");
    b.line_infos.push(LineInfo { line: 42, op: 0 });
    b.local_var_infos.push(LocalVarInfo {
        name: SqString::new("x"),
        pos: 1,
        start_op: 0,
        end_op: 2,
    });
    let k = b.lit_str("hello");
    b.emit(Opcode::Line, 0, 42, 0, 0);
    b.emit(Opcode::Load, 1, k, 0, 0);
    b.emit(Opcode::Return, 1, 1, 0, 0);

    let mut raw = b.encode_bytes();
    raw.push(0x99);
    assert!(matches!(
        load_bytecode(&raw),
        Err(BytecodeError::TrailingBytes(1))
    ));

    let proto = b.build();
    assert_eq!(proto.line_for_op(1), Some(42));
    let text = disassemble(&proto, true);
    assert!(text.contains("function demo"));
    assert!(text.contains("LOAD"));
    assert!(text.contains("\"hello\""));
    assert!(text.contains("RETURN"));
}

#[test]
fn loads_moves_arith_bitwise_cmp_and_logic() {
    let mut b = ProtoBuilder::new("math_ops").stack(24);
    let l_hi = b.lit_str("hi_");
    let l_num = b.lit(Literal::Int(7));

    b.emit(Opcode::Line, 0, 1, 0, 0);
    b.emit(Opcode::LoadInt, 1, 20, 0, 0);
    b.emit(Opcode::LoadInt, 2, 6, 0, 0);
    // r3 = r1 + r2 = 26
    b.emit(Opcode::Arith, 3, 2, 1, b'+');
    // r4 = r3 - r2 = 20
    b.emit(Opcode::Arith, 4, 2, 3, b'-');
    // r5 = r4 * r2 = 120
    b.emit(Opcode::Arith, 5, 2, 4, b'*');
    // r6 = r5 / r2 = 20
    b.emit(Opcode::Arith, 6, 2, 5, b'/');
    // r7 = r6 % r2 = 2
    b.emit(Opcode::Arith, 7, 2, 6, b'%');

    // Float arithmetic & promotion: r8 = 2.5 + 2 = 4.5
    b.emit(Opcode::LoadFloat, 8, 2.5f32.to_bits() as i32, 0, 0);
    b.emit(Opcode::Arith, 8, 7, 8, b'+');

    // DLoad, DMove, Move, LoadNulls, LoadBool
    b.emit(Opcode::DLoad, 9, l_hi, 10, l_num as u8);
    b.emit(Opcode::Arith, 11, 10, 9, b'+'); // "hi_7"
    b.emit(Opcode::Move, 12, 11, 0, 0);
    b.emit(Opcode::DMove, 13, 1, 14, 2); // r13=20, r14=6
    b.emit(Opcode::LoadNulls, 15, 2, 0, 0);
    b.emit(Opcode::LoadBool, 17, 1, 0, 0);

    // Bitwise: ((20 & 6) | 1) ^ 3 -> (4 | 1) ^ 3 = 5 ^ 3 = 6; << 2 = 24; >> 1 = 12; >>> 1 = 6; ~6 = -7
    b.emit(Opcode::Bitw, 18, 14, 13, BitwiseOp::And as u8);
    b.emit(Opcode::LoadInt, 19, 1, 0, 0);
    b.emit(Opcode::Bitw, 18, 19, 18, BitwiseOp::Or as u8);
    b.emit(Opcode::LoadInt, 19, 3, 0, 0);
    b.emit(Opcode::Bitw, 18, 19, 18, BitwiseOp::Xor as u8);
    b.emit(Opcode::LoadInt, 19, 2, 0, 0);
    b.emit(Opcode::Bitw, 18, 19, 18, BitwiseOp::ShiftL as u8);
    b.emit(Opcode::LoadInt, 19, 1, 0, 0);
    b.emit(Opcode::Bitw, 18, 19, 18, BitwiseOp::ShiftR as u8);
    b.emit(Opcode::Bitw, 18, 19, 18, BitwiseOp::UShiftR as u8);
    b.emit(Opcode::BwNot, 18, 18, 0, 0); // -7
    b.emit(Opcode::Neg, 18, 18, 0, 0); // 7

    // CompArithL, IncL, PIncL
    b.emit(Opcode::LoadInt, 20, 10, 0, 0);
    b.emit(Opcode::CompArithL, 21, 20, 7, b'+'); // r20 = r21 = 12
    b.emit(Opcode::IncL, 21, 20, 0, 3u8); // r20 = r21 = 15
    b.emit(Opcode::PIncL, 22, 20, 0, (-5i8) as u8); // r22 = 15, r20 = 10

    // Eq, Ne (reg & lit), Cmp, Not
    b.emit(Opcode::Eq, 19, l_num, 18, 1); // 7 == 7 => true
    b.emit(Opcode::Ne, 19, 20, 18, 0); // 7 != 10 => true
    b.emit(Opcode::Cmp, 19, 20, 18, CmpOp::Lt as u8); // 7 < 10 => true
    b.emit(Opcode::Not, 19, 19, 0, 0); // false

    // Pack results into an array and return it.
    b.emit(Opcode::NewArray, 23, 0, 0, 0);
    b.emit(Opcode::AppendArray, 23, 8, 0, 0); // 4.5
    b.emit(Opcode::AppendArray, 23, 12, 0, 0); // "hi_7"
    b.emit(Opcode::AppendArray, 23, 18, 0, 0); // 7
    b.emit(Opcode::AppendArray, 23, 20, 0, 0); // 10
    b.emit(Opcode::AppendArray, 23, 22, 0, 0); // 15
    b.emit(Opcode::AppendArray, 23, 19, 0, 0); // false
    b.emit(Opcode::AppendArray, 23, l_num, 0, 1); // literal 7
    b.emit(Opcode::Return, 1, 23, 0, 0);

    let mut vm = Vm::new();
    let res = vm.run_proto(b.build()).expect("run math_ops");
    let arr = res.as_array().expect("array").borrow();
    assert_eq!(arr.len(), 7);
    assert_eq!(arr[0].as_float(), Some(4.5));
    assert_eq!(arr[1].as_str(), Some("hi_7"));
    assert_eq!(arr[2].as_int(), Some(7));
    assert_eq!(arr[3].as_int(), Some(10));
    assert_eq!(arr[4].as_int(), Some(15));
    assert_eq!(arr[5].as_bool(), Some(false));
    assert_eq!(arr[6].as_int(), Some(7));
}

#[test]
fn short_circuit_and_or_jumps_and_compound_table_ops() {
    let mut b = ProtoBuilder::new("ctrl_and_tables").stack(16);
    let k_a = b.lit_str("a");
    let k_b = b.lit_str("b");

    // Table creation, NewSlot, GetK, CompArith, Inc, PInc, Exists, Delete
    b.emit(Opcode::NewTable, 1, 4, 0, 0);
    b.emit(Opcode::Load, 2, k_a, 0, 0);
    b.emit(Opcode::LoadInt, 3, 10, 0, 0);
    b.emit(Opcode::NewSlot, 0xFF, 1, 2, 3); // tbl["a"] <- 10
    b.emit(Opcode::LoadInt, 4, 5, 0, 0);
    // CompArith: tbl["a"] += 5 -> 15
    let packed = (1i32 << 16) | 4;
    b.emit(Opcode::CompArith, 5, packed, 2, b'+');
    // Inc: tbl["a"] += 2 -> 17
    b.emit(Opcode::Inc, 6, 1, 2, 2);
    // PInc: r7 = old (17), tbl["a"] = 18
    b.emit(Opcode::PInc, 7, 1, 2, 1);
    // Exists: "a" in tbl -> true; "b" in tbl -> false
    b.emit(Opcode::Exists, 8, 1, 2, 0);
    b.emit(Opcode::Load, 9, k_b, 0, 0);
    b.emit(Opcode::Exists, 10, 1, 9, 0);

    // Short-circuit And: false && <skipped>
    b.emit(Opcode::And, 11, 1, 10, 0); // r10 is false => r11=false, skip next
    b.emit(Opcode::LoadInt, 11, 999, 0, 0);
    // Short-circuit Or: true || <skipped>
    b.emit(Opcode::Or, 12, 1, 8, 0); // r8 is true => r12=true, skip next
    b.emit(Opcode::LoadInt, 12, 999, 0, 0);

    // Delete tbl["a"] -> returns 18
    b.emit(Opcode::Delete, 13, 1, 2, 0);
    // Jnz / Jz / Jmp
    b.emit(Opcode::Jz, 11, 1, 0, 0); // r11 is false => jump over LoadInt 0
    b.emit(Opcode::LoadInt, 13, 0, 0, 0);
    b.emit(Opcode::Jnz, 12, 1, 0, 0); // r12 is true => jump over LoadInt 0
    b.emit(Opcode::LoadInt, 13, 0, 0, 0);
    b.emit(Opcode::Jmp, 0, 1, 0, 0);
    b.emit(Opcode::LoadInt, 13, 0, 0, 0);

    // Return r13 + r7 = 18 + 17 = 35
    b.emit(Opcode::Arith, 14, 7, 13, b'+');
    b.emit(Opcode::Return, 1, 14, 0, 0);

    let mut vm = Vm::new();
    let res = vm.run_proto(b.build()).expect("run ctrl_and_tables");
    assert_eq!(res.as_int(), Some(35));
}

#[test]
fn closures_outervals_default_params_varargs_and_tailcall() {
    // Innermost closure captures an otOUTER from middle closure + adds default param + varargs sum.
    let mut inner = ProtoBuilder::new("inner")
        .params(&["x", "def_y"])
        .varparams()
        .stack(12);
    inner.outer_values.push(OuterVar {
        var_type: OuterVarType::Outer,
        src: Literal::Int(0),
        name: Literal::String(SqString::new("captured")),
    });
    inner.default_params.push(2); // takes default param from enclosing r2
    // r3 = outer[0], r4 = r1 + r2 + r3, r5 = vargc, r6 = vargv[0], r4 += r6
    inner.emit(Opcode::LoadFreeVar, 3, 0, 0, 0);
    inner.emit(Opcode::Arith, 4, 2, 1, b'+');
    inner.emit(Opcode::Arith, 4, 3, 4, b'+');
    inner.emit(Opcode::Vargc, 5, 0, 0, 0);
    inner.emit(Opcode::Jz, 5, 3, 0, 0);
    inner.emit(Opcode::LoadInt, 7, 0, 0, 0);
    inner.emit(Opcode::GetVargv, 6, 7, 0, 0);
    inner.emit(Opcode::Arith, 4, 6, 4, b'+');
    inner.emit(Opcode::Return, 1, 4, 0, 0);

    // Middle closure captures otLOCAL r1 ("base_val") and creates `inner` with default param r2=100.
    let mut middle = ProtoBuilder::new("middle").stack(8);
    middle.outer_values.push(OuterVar {
        var_type: OuterVarType::Local,
        src: Literal::Int(1),
        name: Literal::String(SqString::new("base_val")),
    });
    let inner_idx = middle.add_fn(inner);
    middle.emit(Opcode::LoadInt, 2, 100, 0, 0);
    middle.emit(Opcode::Closure, 3, inner_idx, 0, 0);
    middle.emit(Opcode::Return, 1, 3, 0, 0);

    // Tail-recursive countdown function: count(n, acc) { if (n == 0) return acc; return count(n - 1, acc + 1); }
    let mut countdown = ProtoBuilder::new("countdown")
        .params(&["n", "acc"])
        .stack(10);
    let k_count = countdown.lit_str("countdown");
    countdown.emit(Opcode::Jnz, 1, 1, 0, 0);
    countdown.emit(Opcode::Return, 1, 2, 0, 0);
    countdown.emit(Opcode::LoadRootTable, 3, 0, 0, 0);
    countdown.emit(Opcode::GetK, 4, k_count, 3, 0);
    countdown.emit(Opcode::Move, 5, 0, 0, 0); // this
    countdown.emit(Opcode::LoadInt, 8, 1, 0, 0);
    countdown.emit(Opcode::Arith, 6, 8, 1, b'-'); // n - 1
    countdown.emit(Opcode::Arith, 7, 8, 2, b'+'); // acc + 1
    countdown.emit(Opcode::TailCall, 0, 4, 5, 3);

    // Root script: runs middle() -> inner(5) = 5 + 100 + 40 = 145;
    // inner(5, 20, 7) = 5 + 20 + 40 + 7 = 72;
    // countdown(1000, 0) = 1000 (proves TailCall reuses frame beyond 512 call depth limit!).
    let mut root = ProtoBuilder::new("main").stack(24);
    let k_cd = root.lit_str("countdown");
    let mid_idx = root.add_fn(middle);
    let cd_idx = root.add_fn(countdown);

    // Live locals live in r1..r7; call scratch arguments start at r10 so callee frames never clobber them.
    root.emit(Opcode::LoadInt, 1, 40, 0, 0); // r1 = local captured by middle
    root.emit(Opcode::Closure, 2, mid_idx, 0, 0);
    root.emit(Opcode::Move, 10, 0, 0, 0);
    root.emit(Opcode::Call, 3, 2, 10, 1); // r3 = inner closure

    // Call inner(5) using default param 100 -> r4 = 145
    root.emit(Opcode::Move, 10, 0, 0, 0);
    root.emit(Opcode::LoadInt, 11, 5, 0, 0);
    root.emit(Opcode::Call, 4, 3, 10, 2);

    // Call inner(5, 20, 7) using explicit param + vargv[0]=7 -> r5 = 72
    root.emit(Opcode::Move, 10, 0, 0, 0);
    root.emit(Opcode::LoadInt, 11, 5, 0, 0);
    root.emit(Opcode::LoadInt, 12, 20, 0, 0);
    root.emit(Opcode::LoadInt, 13, 7, 0, 0);
    root.emit(Opcode::Call, 5, 3, 10, 4);

    // Register countdown in roottable and call countdown(1000, 0) -> r6 = 1000
    root.emit(Opcode::LoadRootTable, 7, 0, 0, 0);
    root.emit(Opcode::Load, 8, k_cd, 0, 0);
    root.emit(Opcode::Closure, 9, cd_idx, 0, 0);
    root.emit(Opcode::NewSlot, 0xFF, 7, 8, 9);
    root.emit(Opcode::Move, 10, 0, 0, 0);
    root.emit(Opcode::LoadInt, 11, 1000, 0, 0);
    root.emit(Opcode::LoadInt, 12, 0, 0, 0);
    root.emit(Opcode::Call, 6, 9, 10, 3);

    // Total = 145 + 72 + 1000 = 1217
    root.emit(Opcode::Arith, 7, 5, 4, b'+');
    root.emit(Opcode::Arith, 7, 6, 7, b'+');
    root.emit(Opcode::Return, 1, 7, 0, 0);

    let mut vm = Vm::new();
    let res = vm
        .run_proto(root.build())
        .expect("run closures and tailcall");
    assert_eq!(res.as_int(), Some(1217));
}

#[test]
fn classes_inheritance_constructors_attributes_and_base_calls() {
    // Base class A { x = 1; static tag = "A"; constructor(v) { this.x = v; } function double() { return this.x * 2; } }
    let mut a_ctor = ProtoBuilder::new("A::constructor").params(&["v"]).stack(6);
    let k_x = a_ctor.lit_str("x");
    a_ctor.emit(Opcode::Load, 2, k_x, 0, 0);
    a_ctor.emit(Opcode::Set, 0xFF, 0, 2, 1);
    a_ctor.emit(Opcode::Return, 0xFF, 0, 0, 0);

    let mut a_double = ProtoBuilder::new("A::double").stack(6);
    let k_x2 = a_double.lit_str("x");
    a_double.emit(Opcode::GetK, 1, k_x2, 0, 0);
    a_double.emit(Opcode::LoadInt, 2, 2, 0, 0);
    a_double.emit(Opcode::Arith, 3, 2, 1, b'*');
    a_double.emit(Opcode::Return, 1, 3, 0, 0);

    // Derived class B extends A { constructor(v) { base.constructor(v + 10); } }
    let mut b_ctor = ProtoBuilder::new("B::constructor").params(&["v"]).stack(8);
    let k_ctor = b_ctor.lit_str("constructor");
    let k_getclass = b_ctor.lit_str("getclass");
    // Get class of `this`, then GetParent -> A, then PrepCallK "constructor" on A (passes `this`!)
    b_ctor.emit(Opcode::PrepCallK, 2, k_getclass, 0, 3);
    b_ctor.emit(Opcode::Call, 4, 2, 3, 1); // r4 = B
    b_ctor.emit(Opcode::GetParent, 5, 4, 0, 0); // r5 = A
    b_ctor.emit(Opcode::PrepCallK, 2, k_ctor, 5, 3); // r2 = A.constructor, r3 = this (B instance!)
    b_ctor.emit(Opcode::LoadInt, 6, 10, 0, 0);
    b_ctor.emit(Opcode::Arith, 4, 6, 1, b'+'); // v + 10
    b_ctor.emit(Opcode::Call, 0xFF, 2, 3, 2);
    b_ctor.emit(Opcode::Return, 0xFF, 0, 0, 0);

    let mut root = ProtoBuilder::new("class_test").stack(16);
    let k_x_r = root.lit_str("x");
    let k_tag = root.lit_str("tag");
    let k_ctor_r = root.lit_str("constructor");
    let k_double_r = root.lit_str("double");
    let k_val_a = root.lit_str("A");
    let k_meta = root.lit_str("meta");
    let k_getattrs = root.lit_str("getattributes");
    let f_a_ctor = root.add_fn(a_ctor);
    let f_a_double = root.add_fn(a_double);
    let f_b_ctor = root.add_fn(b_ctor);

    // Build class A with class-level attribute table { meta = 77 }
    root.emit(Opcode::NewTable, 2, 2, 0, 0);
    root.emit(Opcode::Load, 3, k_meta, 0, 0);
    root.emit(Opcode::LoadInt, 4, 77, 0, 0);
    root.emit(Opcode::NewSlot, 0xFF, 2, 3, 4);
    root.emit(Opcode::Class, 1, -1, 2, 0); // r1 = class A

    // Add field x = 1 with member attribute table { meta = 88 }
    root.emit(Opcode::NewTable, 2, 2, 0, 0);
    root.emit(Opcode::Load, 3, k_meta, 0, 0);
    root.emit(Opcode::LoadInt, 4, 88, 0, 0);
    root.emit(Opcode::NewSlot, 0xFF, 2, 3, 4);
    root.emit(Opcode::Load, 3, k_x_r, 0, 0); // key at r3, attrs at r2 (key - 1!)
    root.emit(Opcode::LoadInt, 4, 1, 0, 0);
    root.emit(Opcode::NewSlotA, NEW_SLOT_ATTRIBUTES_FLAG, 1, 3, 4);

    // Add static tag = "A"
    root.emit(Opcode::Load, 3, k_tag, 0, 0);
    root.emit(Opcode::Load, 4, k_val_a, 0, 0);
    root.emit(Opcode::NewSlotA, NEW_SLOT_STATIC_FLAG, 1, 3, 4);

    // Add methods constructor & double
    root.emit(Opcode::Load, 3, k_ctor_r, 0, 0);
    root.emit(Opcode::Closure, 4, f_a_ctor, 0, 0);
    root.emit(Opcode::NewSlot, 0xFF, 1, 3, 4);

    root.emit(Opcode::Load, 3, k_double_r, 0, 0);
    root.emit(Opcode::Closure, 4, f_a_double, 0, 0);
    root.emit(Opcode::NewSlot, 0xFF, 1, 3, 4);

    // Build class B extends A
    root.emit(Opcode::Class, 5, 1, 0xFF, 0);
    root.emit(Opcode::Load, 3, k_ctor_r, 0, 0);
    root.emit(Opcode::Closure, 4, f_b_ctor, 0, 0);
    root.emit(Opcode::NewSlot, 0xFF, 5, 3, 4);

    // Instantiate inst = B(5) -> inst.x = 15, inst.double() = 30
    root.emit(Opcode::Move, 6, 0, 0, 0);
    root.emit(Opcode::LoadInt, 7, 5, 0, 0);
    root.emit(Opcode::Call, 8, 5, 6, 2); // r8 = B(5)

    // inst instanceof A => true
    root.emit(Opcode::InstanceOf, 9, 1, 8, 0);
    // inst.double() => 30
    root.emit(Opcode::PrepCallK, 10, k_double_r, 8, 11);
    root.emit(Opcode::Call, 12, 10, 11, 1);

    // A.getattributes("x").meta => 88 (tests class default delegate fallback in PrepCallK!)
    root.emit(Opcode::PrepCallK, 10, k_getattrs, 1, 11);
    root.emit(Opcode::Load, 13, k_x_r, 0, 0);
    root.emit(Opcode::Move, 14, 12, 0, 0); // save 30 in r14
    root.emit(Opcode::Move, 12, 13, 0, 0); // arg0 = "x" at r12 (r11+1)
    root.emit(Opcode::Call, 13, 10, 11, 2); // r13 = attrs table
    root.emit(Opcode::GetK, 13, k_meta, 13, 0); // r13 = 88

    // Return [r9 (true), r14 (30), r13 (88)]
    root.emit(Opcode::NewArray, 15, 0, 0, 0);
    root.emit(Opcode::AppendArray, 15, 9, 0, 0);
    root.emit(Opcode::AppendArray, 15, 14, 0, 0);
    root.emit(Opcode::AppendArray, 15, 13, 0, 0);
    root.emit(Opcode::Return, 1, 15, 0, 0);

    let mut vm = Vm::new();
    let res = vm.run_proto(root.build()).expect("run class_test");
    let arr = res.as_array().expect("array").borrow();
    assert_eq!(arr[0].as_bool(), Some(true));
    assert_eq!(arr[1].as_int(), Some(30));
    assert_eq!(arr[2].as_int(), Some(88));
}

#[test]
fn delegates_and_metamethods() {
    let mut vm = Vm::new();

    // Build delegate table with _add, _unm, _cmp, _tostring, _typeof, _get, _set, _call, _cloned, _nexti.
    let del = Table::new_ref();
    {
        let mut d = del.borrow_mut();
        d.insert_str(
            "_add",
            Value::NativeClosure(m2_squirrel::NativeClosure::new(
                "_add",
                Rc::new(|vm, args| {
                    let a = args
                        .this(vm)
                        .as_table()
                        .unwrap()
                        .borrow()
                        .raw_get_str("v")
                        .unwrap()
                        .as_int()
                        .unwrap();
                    let b = args
                        .get(vm, 0)
                        .unwrap()
                        .as_table()
                        .unwrap()
                        .borrow()
                        .raw_get_str("v")
                        .unwrap()
                        .as_int()
                        .unwrap();
                    Ok(Value::Int(a + b))
                }),
            )),
        );
        d.insert_str(
            "_unm",
            Value::NativeClosure(m2_squirrel::NativeClosure::new(
                "_unm",
                Rc::new(|vm, args| {
                    let a = args
                        .this(vm)
                        .as_table()
                        .unwrap()
                        .borrow()
                        .raw_get_str("v")
                        .unwrap()
                        .as_int()
                        .unwrap();
                    Ok(Value::Int(-a))
                }),
            )),
        );
        d.insert_str(
            "_cmp",
            Value::NativeClosure(m2_squirrel::NativeClosure::new(
                "_cmp",
                Rc::new(|vm, args| {
                    let a = args
                        .this(vm)
                        .as_table()
                        .unwrap()
                        .borrow()
                        .raw_get_str("v")
                        .unwrap()
                        .as_int()
                        .unwrap();
                    let b = args
                        .get(vm, 0)
                        .unwrap()
                        .as_table()
                        .unwrap()
                        .borrow()
                        .raw_get_str("v")
                        .unwrap()
                        .as_int()
                        .unwrap();
                    Ok(Value::Int(a - b))
                }),
            )),
        );
        d.insert_str(
            "_tostring",
            Value::NativeClosure(m2_squirrel::NativeClosure::new(
                "_tostring",
                Rc::new(|vm, args| {
                    let a = args
                        .this(vm)
                        .as_table()
                        .unwrap()
                        .borrow()
                        .raw_get_str("v")
                        .unwrap()
                        .as_int()
                        .unwrap();
                    Ok(Value::String(SqString::from_string(format!("Vec({a})"))))
                }),
            )),
        );
        d.insert_str(
            "_typeof",
            Value::NativeClosure(m2_squirrel::NativeClosure::new(
                "_typeof",
                Rc::new(|_, _| Ok(Value::string("Vec"))),
            )),
        );
        d.insert_str(
            "_get",
            Value::NativeClosure(m2_squirrel::NativeClosure::new(
                "_get",
                Rc::new(|vm, args| {
                    if args.str(vm, 0)? == "magic" {
                        Ok(Value::Int(42))
                    } else {
                        Err(m2_squirrel::VmError::runtime("not found"))
                    }
                }),
            )),
        );
        d.insert_str(
            "_call",
            Value::NativeClosure(m2_squirrel::NativeClosure::new(
                "_call",
                Rc::new(|vm, args| {
                    // args[0] is original_this, args[1] is first call argument
                    let x = args.int(vm, 1)?;
                    Ok(Value::Int(x * 3))
                }),
            )),
        );
        d.insert_str(
            "_cloned",
            Value::NativeClosure(m2_squirrel::NativeClosure::new(
                "_cloned",
                Rc::new(|vm, args| {
                    let this_tbl = args.this(vm).as_table().unwrap().clone();
                    this_tbl
                        .borrow_mut()
                        .insert_str("was_cloned", Value::Bool(true));
                    Ok(Value::Null)
                }),
            )),
        );
    }

    vm.set_global("DEL", Value::Table(del));

    let mut b = ProtoBuilder::new("mm_test").stack(16);
    let k_del = b.lit_str("DEL");
    let k_v = b.lit_str("v");
    let k_magic = b.lit_str("magic");
    let k_cloned = b.lit_str("was_cloned");
    let k_prefix = b.lit_str("val=");

    // Create t1 = { v = 10 } delegated to DEL, t2 = { v = 25 } delegated to DEL
    b.emit(Opcode::GetK, 1, k_del, 0, 0);
    b.emit(Opcode::NewTable, 2, 2, 0, 0);
    b.emit(Opcode::Load, 3, k_v, 0, 0);
    b.emit(Opcode::LoadInt, 4, 10, 0, 0);
    b.emit(Opcode::NewSlot, 0xFF, 2, 3, 4);
    b.emit(Opcode::Delegate, 2, 2, 1, 0);

    b.emit(Opcode::NewTable, 5, 2, 0, 0);
    b.emit(Opcode::LoadInt, 4, 25, 0, 0);
    b.emit(Opcode::NewSlot, 0xFF, 5, 3, 4);
    b.emit(Opcode::Delegate, 5, 5, 1, 0);

    // t1 + t2 -> 35
    b.emit(Opcode::Arith, 6, 5, 2, b'+');
    // -t1 -> -10
    b.emit(Opcode::Neg, 7, 2, 0, 0);
    // t1 < t2 -> true
    b.emit(Opcode::Cmp, 8, 5, 2, CmpOp::Lt as u8);
    // typeof t1 -> "Vec"
    b.emit(Opcode::TypeOf, 9, 2, 0, 0);
    // "val=" + t1 -> "val=Vec(10)"
    b.emit(Opcode::Load, 10, k_prefix, 0, 0);
    b.emit(Opcode::Arith, 10, 2, 10, b'+');
    // t1.magic -> 42
    b.emit(Opcode::GetK, 11, k_magic, 2, 0);
    // t1(9) -> 27 via _call
    b.emit(Opcode::Move, 12, 0, 0, 0);
    b.emit(Opcode::LoadInt, 13, 9, 0, 0);
    b.emit(Opcode::Call, 12, 2, 12, 2);
    // clone t1 -> has was_cloned == true
    b.emit(Opcode::Clone, 13, 2, 0, 0);
    b.emit(Opcode::GetK, 13, k_cloned, 13, 0);

    b.emit(Opcode::NewArray, 14, 0, 0, 0);
    for r in [6, 7, 8, 9, 10, 11, 12, 13] {
        b.emit(Opcode::AppendArray, 14, r, 0, 0);
    }
    b.emit(Opcode::Return, 1, 14, 0, 0);

    let res = vm.run_proto(b.build()).expect("run mm_test");
    let arr = res.as_array().unwrap().borrow();
    assert_eq!(arr[0].as_int(), Some(35));
    assert_eq!(arr[1].as_int(), Some(-10));
    assert_eq!(arr[2].as_bool(), Some(true));
    assert_eq!(arr[3].as_str(), Some("Vec"));
    assert_eq!(arr[4].as_str(), Some("val=Vec(10)"));
    assert_eq!(arr[5].as_int(), Some(42));
    assert_eq!(arr[6].as_int(), Some(27));
    assert_eq!(arr[7].as_bool(), Some(true));
}

#[test]
fn generators_yield_resume_and_foreach_postforeach() {
    // Generator yielding 10, 20, 30 then returning 99.
    let mut gen_fn = ProtoBuilder::new("gen3").generator().stack(6);
    gen_fn.emit(Opcode::LoadInt, 1, 10, 0, 0);
    gen_fn.emit(Opcode::Yield, 2, 1, 0, 0);
    gen_fn.emit(Opcode::LoadInt, 1, 20, 0, 0);
    gen_fn.emit(Opcode::Yield, 2, 1, 0, 0);
    gen_fn.emit(Opcode::LoadInt, 1, 30, 0, 0);
    gen_fn.emit(Opcode::Yield, 2, 1, 0, 0);
    gen_fn.emit(Opcode::LoadInt, 1, 99, 0, 0);
    gen_fn.emit(Opcode::Return, 1, 1, 0, 0);

    // Test 1: OP_RESUME directly in Squirrel
    let mut root1 = ProtoBuilder::new("resume_test").stack(12);
    let g_idx = root1.add_fn(gen_fn);
    root1.emit(Opcode::Closure, 1, g_idx, 0, 0);
    root1.emit(Opcode::Move, 2, 0, 0, 0);
    root1.emit(Opcode::Call, 3, 1, 2, 1); // r3 = generator
    root1.emit(Opcode::Resume, 4, 3, 0, 0); // 10
    root1.emit(Opcode::Resume, 5, 3, 0, 0); // 20
    root1.emit(Opcode::Resume, 6, 3, 0, 0); // 30
    root1.emit(Opcode::Resume, 7, 3, 0, 0); // 99 (dead)
    root1.emit(Opcode::NewArray, 8, 0, 0, 0);
    for r in [4, 5, 6, 7] {
        root1.emit(Opcode::AppendArray, 8, r, 0, 0);
    }
    root1.emit(Opcode::Return, 1, 8, 0, 0);

    let mut vm = Vm::new();
    let res1 = vm.run_proto(root1.build()).expect("run resume_test");
    let arr1 = res1.as_array().unwrap().borrow();
    assert_eq!(arr1[0].as_int(), Some(10));
    assert_eq!(arr1[1].as_int(), Some(20));
    assert_eq!(arr1[2].as_int(), Some(30));
    assert_eq!(arr1[3].as_int(), Some(99));

    // Test 2: FOREACH + POSTFOREACH over a generator!
    let mut gen_loop = ProtoBuilder::new("gen_loop").generator().stack(4);
    gen_loop.emit(Opcode::LoadInt, 1, 1, 0, 0);
    gen_loop.emit(Opcode::Yield, 2, 1, 0, 0);
    gen_loop.emit(Opcode::LoadInt, 1, 2, 0, 0);
    gen_loop.emit(Opcode::Yield, 2, 1, 0, 0);
    gen_loop.emit(Opcode::LoadInt, 1, 4, 0, 0);
    gen_loop.emit(Opcode::Yield, 2, 1, 0, 0);
    gen_loop.emit(Opcode::Return, 0xFF, 0, 0, 0);

    let mut root2 = ProtoBuilder::new("foreach_gen").stack(12);
    let g2 = root2.add_fn(gen_loop);
    root2.emit(Opcode::Closure, 1, g2, 0, 0);
    root2.emit(Opcode::Move, 2, 0, 0, 0);
    root2.emit(Opcode::Call, 3, 1, 2, 1); // r3 = generator
    root2.emit(Opcode::LoadInt, 4, 0, 0, 0); // sum = 0
    root2.emit(Opcode::LoadNulls, 5, 3, 0, 0); // r5=key, r6=val, r7=idx
    // pc=5: FOREACH obj=r3, exit_offset=+4 (to pc=10), key=r5
    root2.emit(Opcode::ForEach, 3, 4, 5, 0);
    // pc=6: POSTFOREACH gen=r3, exit_offset=+4 (arg1-1 = +3 => pc 7+3 = 10)
    root2.emit(Opcode::PostForEach, 3, 4, 0, 0);
    // pc=7: sum += val (r6)
    root2.emit(Opcode::Arith, 4, 6, 4, b'+');
    // pc=8: JMP back to pc=5 (offset = 5 - 9 = -4)
    root2.emit(Opcode::Jmp, 0, -4, 0, 0);
    // pc=9: pad
    root2.emit(Opcode::Line, 0, 99, 0, 0);
    // pc=10: return sum (1 + 2 + 4 = 7)
    root2.emit(Opcode::Return, 1, 4, 0, 0);

    let res2 = vm.run_proto(root2.build()).expect("run foreach_gen");
    assert_eq!(res2.as_int(), Some(7));

    // Test 3: Host API `resume_generator` + dead generator error
    let mut gen_host = ProtoBuilder::new("gen_host").generator().stack(4);
    gen_host.emit(Opcode::LoadInt, 1, 11, 0, 0);
    gen_host.emit(Opcode::Yield, 2, 1, 0, 0);
    gen_host.emit(Opcode::LoadInt, 1, 22, 0, 0);
    gen_host.emit(Opcode::Return, 1, 1, 0, 0);
    let g_val = vm.run_proto(gen_host.build()).expect("create generator");
    let g_ref = g_val.as_generator().expect("generator").clone();
    assert_eq!(g_ref.borrow().state, GeneratorState::Suspended);
    assert!(matches!(
        vm.resume_generator(&g_ref, Value::Null).unwrap(),
        GeneratorStep::Yielded(Value::Int(11))
    ));
    assert!(matches!(
        vm.resume_generator(&g_ref, Value::Null).unwrap(),
        GeneratorStep::Returned(Value::Int(22))
    ));
    assert_eq!(g_ref.borrow().state, GeneratorState::Dead);
    assert!(vm.resume_generator(&g_ref, Value::Null).is_err());

    // Test 4: `OP_YIELD` with `arg0 = 1` (standard `yield expr;` flag in Squirrel 2.2.4) must NOT
    // clobber `r1` when resumed (regression for `config.nut:drawLoop` holding a child generator in r1).
    let mut gen_preserve = ProtoBuilder::new("gen_preserve").generator().stack(4);
    gen_preserve.emit(Opcode::LoadInt, 1, 777, 0, 0);
    gen_preserve.emit(Opcode::LoadBool, 2, 1, 0, 0);
    // arg0 = 1 (has_value flag), arg1 = 2 (yield r2). Must keep r1 == 777 intact across resume!
    gen_preserve.emit(Opcode::Yield, 1, 2, 0, 0);
    gen_preserve.emit(Opcode::Return, 1, 1, 0, 0);
    let g2_val = vm
        .run_proto(gen_preserve.build())
        .expect("create gen_preserve");
    let g2_ref = g2_val.as_generator().expect("generator").clone();
    assert!(matches!(
        vm.resume_generator(&g2_ref, Value::Null).unwrap(),
        GeneratorStep::Yielded(Value::Bool(true))
    ));
    assert!(matches!(
        vm.resume_generator(&g2_ref, Value::Null).unwrap(),
        GeneratorStep::Returned(Value::Int(777))
    ));
}

#[test]
fn try_catch_throw_and_cross_frame_unwind() {
    // Helper function that throws "boom"
    let mut thrower = ProtoBuilder::new("thrower").stack(4);
    let k_boom = thrower.lit_str("boom");
    thrower.emit(Opcode::Load, 1, k_boom, 0, 0);
    thrower.emit(Opcode::Throw, 1, 0, 0, 0);

    // Main: try { thrower(); } catch (e) { return "caught:" + e; }
    let mut root = ProtoBuilder::new("try_catch").stack(10);
    let k_prefix = root.lit_str("caught:");
    let t_idx = root.add_fn(thrower);
    root.emit(Opcode::Closure, 1, t_idx, 0, 0);
    // pc=1: PUSHTRAP ex_reg=r4, catch_offset=+4 (pc 2 + 4 = 6)
    root.emit(Opcode::PushTrap, 4, 4, 0, 0);
    // pc=2: call thrower()
    root.emit(Opcode::Move, 2, 0, 0, 0);
    root.emit(Opcode::Call, 0xFF, 1, 2, 1);
    // pc=4: POPTRAP 1
    root.emit(Opcode::PopTrap, 1, 0, 0, 0);
    // pc=5: return null (should not reach)
    root.emit(Opcode::Return, 0xFF, 0, 0, 0);
    // pc=6: catch handler: r5 = "caught:" + r4
    root.emit(Opcode::Load, 5, k_prefix, 0, 0);
    root.emit(Opcode::Arith, 5, 4, 5, b'+');
    root.emit(Opcode::Return, 1, 5, 0, 0);

    let mut vm = Vm::new();
    let res = vm.run_proto(root.build()).expect("run try_catch");
    assert_eq!(res.as_str(), Some("caught:boom"));
}

#[test]
fn foreach_over_table_array_and_string() {
    let mut b = ProtoBuilder::new("foreach_containers").stack(12);
    let k_a = b.lit_str("a");
    let k_b = b.lit_str("b");

    // Table { a = 3, b = 4 } -> sum of values = 7
    b.emit(Opcode::NewTable, 1, 2, 0, 0);
    b.emit(Opcode::Load, 2, k_a, 0, 0);
    b.emit(Opcode::LoadInt, 3, 3, 0, 0);
    b.emit(Opcode::NewSlot, 0xFF, 1, 2, 3);
    b.emit(Opcode::Load, 2, k_b, 0, 0);
    b.emit(Opcode::LoadInt, 3, 4, 0, 0);
    b.emit(Opcode::NewSlot, 0xFF, 1, 2, 3);

    b.emit(Opcode::LoadInt, 4, 0, 0, 0); // sum = 0
    b.emit(Opcode::LoadNulls, 5, 3, 0, 0); // r5=k, r6=v, r7=idx
    // pc=9: FOREACH obj=r1, exit=+4 (pc=14), key=r5
    b.emit(Opcode::ForEach, 1, 4, 5, 0);
    b.emit(Opcode::PostForEach, 1, 4, 0, 0);
    b.emit(Opcode::Arith, 4, 6, 4, b'+');
    b.emit(Opcode::Jmp, 0, -4, 0, 0);
    b.emit(Opcode::Line, 0, 1, 0, 0);

    // Array [10, 20, 30] -> add to sum = 67
    b.emit(Opcode::NewArray, 1, 3, 0, 0);
    b.emit(Opcode::LoadInt, 2, 10, 0, 0);
    b.emit(Opcode::AppendArray, 1, 2, 0, 0);
    b.emit(Opcode::LoadInt, 2, 20, 0, 0);
    b.emit(Opcode::AppendArray, 1, 2, 0, 0);
    b.emit(Opcode::LoadInt, 2, 30, 0, 0);
    b.emit(Opcode::AppendArray, 1, 2, 0, 0);
    b.emit(Opcode::LoadNulls, 5, 3, 0, 0);
    let fe_pc = b.emit(Opcode::ForEach, 1, 4, 5, 0);
    b.emit(Opcode::PostForEach, 1, 4, 0, 0);
    b.emit(Opcode::Arith, 4, 6, 4, b'+');
    let jmp_pc = b.emit(Opcode::Jmp, 0, 0, 0, 0);
    b.instructions[jmp_pc].arg1 = fe_pc as i32 - (jmp_pc as i32 + 1);
    b.emit(Opcode::Line, 0, 2, 0, 0);

    b.emit(Opcode::Return, 1, 4, 0, 0);

    let mut vm = Vm::new();
    let res = vm.run_proto(b.build()).expect("run foreach_containers");
    assert_eq!(res.as_int(), Some(67));
}

#[test]
fn weakref_live_dead_and_container_deref() {
    let mut vm = Vm::new();
    let tbl = Table::new_ref();
    tbl.borrow_mut().insert_str("n", Value::Int(123));

    let strong = Value::Table(Rc::clone(&tbl));
    let weak = strong.make_weakref();
    assert_eq!(weak.raw_type_name(), "weakref");

    // Store weakref inside an array; reading via VM/raw_get auto-derefs to the strong table!
    let arr = Rc::new(RefCell::new(vec![weak.clone()]));
    let arr_val = Value::Array(arr);
    let read_live = vm.raw_get(&arr_val, &Value::Int(0)).unwrap().unwrap();
    assert!(read_live.as_table().is_some());
    assert_eq!(
        vm.call_method(&weak, "ref", &[]).unwrap().raw_type_name(),
        "table"
    );

    // Drop strong references -> weakref resolves to null!
    drop(read_live);
    drop(strong);
    drop(tbl);
    assert!(matches!(
        vm.call_method(&weak, "ref", &[]).unwrap(),
        Value::Null
    ));
    let read_dead = vm.raw_get(&arr_val, &Value::Int(0)).unwrap().unwrap();
    assert!(matches!(read_dead, Value::Null));
}

#[test]
fn native_class_userdata_and_cooperative_suspend_wakeup() {
    struct LayerData {
        x: f32,
        y: f32,
        visible: bool,
    }

    let mut vm = Vm::new();

    let layer_cls = NativeClassBuilder::new()
        .userdata(|| LayerData {
            x: 0.0,
            y: 0.0,
            visible: true,
        })
        .method("constructor", |vm, args| {
            let x = args.float(vm, 0)?;
            let y = args.float(vm, 1)?;
            let inst = args.this(vm).as_instance().expect("instance").clone();
            if let Some(data) = inst.borrow_mut().userdata_mut::<LayerData>() {
                data.x = x;
                data.y = y;
            }
            Ok(Value::Null)
        })
        .method("move", |vm, args| {
            let dx = args.float(vm, 0)?;
            let dy = args.float(vm, 1)?;
            let inst = args.this(vm).as_instance().expect("instance").clone();
            let mut guard = inst.borrow_mut();
            let data = guard.userdata_mut::<LayerData>().expect("LayerData");
            data.x += dx;
            data.y += dy;
            Ok(Value::Float(data.x + data.y))
        })
        .method("_get", |vm, args| {
            let key = args.str(vm, 0)?;
            let inst = args.this(vm).as_instance().expect("instance");
            let guard = inst.borrow();
            let data = guard.userdata_ref::<LayerData>().expect("LayerData");
            match key {
                "x" => Ok(Value::Float(data.x)),
                "y" => Ok(Value::Float(data.y)),
                "visible" => Ok(Value::Bool(data.visible)),
                _ => Err(m2_squirrel::VmError::runtime("unknown property")),
            }
        })
        .method("_set", |vm, args| {
            let key = args.str(vm, 0)?;
            let val = args.get_or_null(vm, 1).clone();
            let inst = args.this(vm).as_instance().expect("instance").clone();
            let mut guard = inst.borrow_mut();
            let data = guard.userdata_mut::<LayerData>().expect("LayerData");
            match key {
                "visible" => {
                    data.visible = val.is_truthy();
                    Ok(val)
                }
                _ => Err(m2_squirrel::VmError::runtime("unknown property")),
            }
        })
        .build();

    vm.register_class("Layer", layer_cls);
    vm.register_fn("waitFrames", |vm, args| {
        let frames = args.int(vm, 0)?;
        vm.suspend(Value::Int(frames))?;
        Ok(Value::Null)
    });

    // Script: local l = Layer(10, 20); l.visible = false; local res = waitFrames(3); l.move(res, 5); return l.x;
    let mut b = ProtoBuilder::new("thread_script").stack(12);
    let k_layer = b.lit_str("Layer");
    let k_wait = b.lit_str("waitFrames");
    let k_vis = b.lit_str("visible");
    let k_move = b.lit_str("move");
    let k_x = b.lit_str("x");

    b.emit(Opcode::GetK, 1, k_layer, 0, 0);
    b.emit(Opcode::Move, 2, 0, 0, 0);
    b.emit(Opcode::LoadInt, 3, 10, 0, 0);
    b.emit(Opcode::LoadInt, 4, 20, 0, 0);
    b.emit(Opcode::Call, 5, 1, 2, 3); // r5 = Layer(10, 20)

    b.emit(Opcode::Load, 6, k_vis, 0, 0);
    b.emit(Opcode::LoadBool, 7, 0, 0, 0);
    b.emit(Opcode::Set, 0xFF, 5, 6, 7);

    // Call waitFrames(3) -> suspends VM!
    b.emit(Opcode::PrepCallK, 6, k_wait, 0, 7);
    b.emit(Opcode::LoadInt, 8, 3, 0, 0);
    b.emit(Opcode::Call, 9, 6, 7, 2); // r9 receives wakeup value (100)!

    // Call l.move(r9, 5)
    b.emit(Opcode::PrepCallK, 6, k_move, 5, 7);
    b.emit(Opcode::Move, 8, 9, 0, 0);
    b.emit(Opcode::LoadInt, 9, 5, 0, 0);
    b.emit(Opcode::Call, 0xFF, 6, 7, 3);

    // Return l.x (10 + 100 = 110.0)
    b.emit(Opcode::GetK, 10, k_x, 5, 0);
    b.emit(Opcode::Return, 1, 10, 0, 0);

    let closure = m2_squirrel::Closure::new_root(b.build(), Some(vm.root_table()));
    let root = Value::Table(vm.root_table());

    let step1 = vm
        .call_suspendable(&Value::Closure(closure), root, &[])
        .expect("call_suspendable");
    assert!(matches!(step1, ExecOutcome::Suspended(Value::Int(3))));

    let step2 = vm.wakeup(Value::Int(100)).expect("wakeup");
    assert!(matches!(step2, ExecOutcome::Returned(Value::Float(v)) if (v - 110.0).abs() < 1e-5));
}

#[test]
fn stdlib_format_string_array_math_and_bindenv() {
    let mut vm = Vm::new();
    let printed = Rc::new(RefCell::new(Vec::<String>::new()));
    let sink = Rc::clone(&printed);
    vm.set_print_handler(move |s| sink.borrow_mut().push(s.to_owned()));

    let root = Value::Table(vm.root_table());

    // format & printf
    let fmt_fn = vm.get_global("format").unwrap();
    let s = vm
        .call_value(
            &fmt_fn,
            root.clone(),
            &[
                Value::string("%s=%04x %.2f %%"),
                Value::string("id"),
                Value::Int(0x2a),
                Value::Float(3.5),
            ],
        )
        .unwrap();
    assert_eq!(s.as_str(), Some("id=002a 3.50 %"));

    let printf_fn = vm.get_global("printf").unwrap();
    vm.call_value(
        &printf_fn,
        root.clone(),
        &[Value::string("hello %d"), Value::Int(7)],
    )
    .unwrap();
    assert_eq!(printed.borrow().as_slice(), &["hello 7"]);

    // string delegate methods
    let text = Value::string("AbCdEf");
    assert_eq!(vm.call_method(&text, "len", &[]).unwrap().as_int(), Some(6));
    assert_eq!(
        vm.call_method(&text, "tolower", &[]).unwrap().as_str(),
        Some("abcdef")
    );
    assert_eq!(
        vm.call_method(&text, "toupper", &[]).unwrap().as_str(),
        Some("ABCDEF")
    );
    assert_eq!(
        vm.call_method(&text, "slice", &[Value::Int(1), Value::Int(-1)])
            .unwrap()
            .as_str(),
        Some("bCdE")
    );
    assert_eq!(
        vm.call_method(&text, "find", &[Value::string("Cd")])
            .unwrap()
            .as_int(),
        Some(2)
    );

    // array delegate methods: push, sort, reverse, pop, find, slice
    let arr_fn = vm.get_global("array").unwrap();
    let arr = vm
        .call_value(&arr_fn, root.clone(), &[Value::Int(0)])
        .unwrap();
    for v in [30, 10, 20] {
        vm.call_method(&arr, "append", &[Value::Int(v)]).unwrap();
    }
    vm.call_method(&arr, "sort", &[]).unwrap();
    assert_eq!(vm.call_method(&arr, "top", &[]).unwrap().as_int(), Some(30));
    vm.call_method(&arr, "reverse", &[]).unwrap();
    assert_eq!(vm.call_method(&arr, "pop", &[]).unwrap().as_int(), Some(10));
    assert_eq!(
        vm.call_method(&arr, "find", &[Value::Int(20)])
            .unwrap()
            .as_int(),
        Some(1)
    );

    // math + deterministic PRNG
    let sqrt_fn = vm.get_global("sqrt").unwrap();
    let r = vm
        .call_value(&sqrt_fn, root.clone(), &[Value::Int(9)])
        .unwrap();
    assert!((r.as_float().unwrap() - 3.0).abs() < 1e-5);

    let srand_fn = vm.get_global("srand").unwrap();
    let rand_fn = vm.get_global("rand").unwrap();
    vm.call_value(&srand_fn, root.clone(), &[Value::Int(12345)])
        .unwrap();
    let a = vm.call_value(&rand_fn, root.clone(), &[]).unwrap().as_int();
    vm.call_value(&srand_fn, root.clone(), &[Value::Int(12345)])
        .unwrap();
    let b_val = vm.call_value(&rand_fn, root.clone(), &[]).unwrap().as_int();
    assert_eq!(a, b_val);

    // closure.bindenv + closure.acall
    let mut env_fn = ProtoBuilder::new("read_k").stack(4);
    let k_k = env_fn.lit_str("k");
    env_fn.emit(Opcode::GetK, 1, k_k, 0, 0);
    env_fn.emit(Opcode::Return, 1, 1, 0, 0);
    let cl = Value::Closure(m2_squirrel::Closure::new_root(
        env_fn.build(),
        Some(vm.root_table()),
    ));
    let env_tbl = Table::new_ref();
    env_tbl.borrow_mut().insert_str("k", Value::Int(555));
    let bound = vm
        .call_method(&cl, "bindenv", &[Value::Table(env_tbl)])
        .unwrap();
    let call_args = Value::Array(Rc::new(RefCell::new(vec![Value::Null])));
    let out = vm.call_method(&bound, "acall", &[call_args]).unwrap();
    assert_eq!(out.as_int(), Some(555));
}

#[test]
fn sgre_regressions_exist_metamethod_thread_state_and_regexp() {
    let mut vm = Vm::new();
    let root = Value::Table(vm.root_table());

    // 1. M2LIB `_exist` metamethod (`OP_EXISTS`, verified at `0x140251be0`).
    let cls = NativeClassBuilder::new()
        .method("_exist", |vm, args| {
            let key = args.get(vm, 0).and_then(Value::as_str).unwrap_or("");
            Ok(Value::Bool(key == "present"))
        })
        .build();
    let inst = Value::Instance(m2_squirrel::SqClass::create_instance(&cls));
    vm.set_global("OBJ", inst);

    let mut b = ProtoBuilder::new("exist_mm").stack(8);
    let k_obj = b.lit_str("OBJ");
    let k_present = b.lit_str("present");
    let k_missing = b.lit_str("missing");
    b.emit(Opcode::GetK, 1, k_obj, 0, 0);
    b.emit(Opcode::Load, 2, k_present, 0, 0);
    b.emit(Opcode::Exists, 3, 1, 2, 0);
    b.emit(Opcode::Load, 2, k_missing, 0, 0);
    b.emit(Opcode::Exists, 4, 1, 2, 0);
    b.emit(Opcode::NewArray, 5, 0, 0, 0);
    b.emit(Opcode::AppendArray, 5, 3, 0, 0);
    b.emit(Opcode::AppendArray, 5, 4, 0, 0);
    b.emit(Opcode::Return, 1, 5, 0, 0);
    let res = vm.run_proto(b.build()).expect("run exist_mm");
    let arr = res.as_array().unwrap().borrow();
    assert_eq!(arr[0].as_bool(), Some(true));
    assert_eq!(arr[1].as_bool(), Some(false));

    // 2. `ThreadState` O(1) swap allows two independent suspended coroutines on one VM.
    vm.register_fn("pause_here", |vm, args| {
        let tag = args.get_or_null(vm, 0).clone();
        vm.suspend(tag)?;
        Ok(Value::Null)
    });
    let make_coro = |tag: i32| {
        let mut p = ProtoBuilder::new("coro").stack(6);
        let k_pause = p.lit_str("pause_here");
        p.emit(Opcode::PrepCallK, 1, k_pause, 0, 2);
        p.emit(Opcode::LoadInt, 3, tag, 0, 0);
        p.emit(Opcode::Call, 4, 1, 2, 2);
        p.emit(Opcode::LoadInt, 5, tag, 0, 0);
        p.emit(Opcode::Arith, 4, 5, 4, b'+');
        p.emit(Opcode::Return, 1, 4, 0, 0);
        Value::Closure(m2_squirrel::Closure::new_root(
            p.build(),
            Some(vm.root_table()),
        ))
    };
    let c1 = make_coro(10);
    let c2 = make_coro(20);
    let mut t1 = m2_squirrel::ThreadState::new();
    let mut t2 = m2_squirrel::ThreadState::new();
    let o1 = vm
        .with_thread_state(&mut t1, |vm| vm.call_suspendable(&c1, root.clone(), &[]))
        .unwrap();
    let o2 = vm
        .with_thread_state(&mut t2, |vm| vm.call_suspendable(&c2, root.clone(), &[]))
        .unwrap();
    assert!(matches!(o1, ExecOutcome::Suspended(Value::Int(10))));
    assert!(matches!(o2, ExecOutcome::Suspended(Value::Int(20))));
    let r2 = vm
        .with_thread_state(&mut t2, |vm| vm.wakeup(Value::Int(5)))
        .unwrap();
    let r1 = vm
        .with_thread_state(&mut t1, |vm| vm.wakeup(Value::Int(3)))
        .unwrap();
    assert!(matches!(r2, ExecOutcome::Returned(Value::Int(25))));
    assert!(matches!(r1, ExecOutcome::Returned(Value::Int(13))));

    // 3. `regexp` stdlib (`match`, `search`, `capture`).
    let re_fn = vm.get_global("regexp").expect("regexp global");
    let re = vm
        .call_value(&re_fn, root, &[Value::string(r"^([a-z]+)_(\d+)$")])
        .unwrap();
    assert_eq!(
        vm.call_method(&re, "match", &[Value::string("resg_01")])
            .unwrap()
            .as_bool(),
        Some(true)
    );
    assert_eq!(
        vm.call_method(&re, "match", &[Value::string("12345")])
            .unwrap()
            .as_bool(),
        Some(false)
    );
    let caps = vm
        .call_method(&re, "capture", &[Value::string("resg_01")])
        .unwrap();
    let caps_arr = caps.as_array().expect("capture array").borrow();
    assert_eq!(caps_arr.len(), 3);
}
