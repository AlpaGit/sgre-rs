//! Squirrel 2.2.4 bytecode decoder (`0xFAFA` + `"RIQS"` closure stream).
//!
//! Verified directly against `sgre_steam.exe` (x64, `Squirrel 2.2.4 stable`):
//! - `sq_readclosure` at `0x140225380`: checks leading `u16` tag `0xFAFA`.
//! - `SQClosure::Load` at `0x14024dfa0`: checks header `0x53514952` (`"RIQS"` LE),
//!   `sizeof(SQChar) == 1`, loads root `SQFunctionProto`, and checks tail `0x5441494C` (`"LIAT"`).
//! - `SQFunctionProto::Load` at `0x14024e1d0`: loads sections delimited by `0x50415254` (`"TRAP"`),
//!   with 32-bit `SQInteger`/`SQFloat`, 8-byte `SQInstruction`, and 1-byte `bgenerator`/`varparams`.
//! - `SQVM::Execute` at `0x140256330`: dispatches opcodes `0x00..=0x3C` (61 standard Squirrel 2.2.4
//!   opcodes, zero M2 custom opcodes).

use std::collections::HashMap;
use std::fmt;
use std::rc::Rc;

use crate::error::BytecodeError;

/// Leading 16-bit tag written by `sq_writeclosure` (`0x140225380`).
pub const SQ_BYTECODE_STREAM_TAG: u16 = 0xFAFA;

/// Little-endian `'SQIR'` (`0x53514952`, bytes `b"RIQS"`), verified at `0x14024dfa0`.
pub const SQ_CLOSURESTREAM_HEAD: u32 = 0x5351_4952;

/// Swapped-endian `'SQIR'` (`0x52495153`), rejected at `0x14024dfa0`.
pub const SQ_CLOSURESTREAM_HEAD_SWAPPED: u32 = 0x5249_5153;

/// Little-endian `'PART'` (`0x50415254`, bytes `b"TRAP"`), verified at `0x14024e1d0`.
pub const SQ_CLOSURESTREAM_PART: u32 = 0x5041_5254;

/// Little-endian `'TAIL'` (`0x5441494C`, bytes `b"LIAT"`), verified at `0x14024dfa0`.
pub const SQ_CLOSURESTREAM_TAIL: u32 = 0x5441_494C;

/// Serialized `OT_NULL` tag in `ReadObject` (`0x14024f280`).
const TAG_NULL: u32 = 0x0100_0001;
/// Serialized `OT_INTEGER` tag in `ReadObject` (`0x14024f280`).
const TAG_INTEGER: u32 = 0x0500_0002;
/// Serialized `OT_FLOAT` tag in `ReadObject` (`0x14024f280`).
const TAG_FLOAT: u32 = 0x0500_0004;
/// Serialized `OT_STRING` tag in `ReadObject` (`0x14024f280`).
const TAG_STRING: u32 = 0x0800_0010;

/// Bitmask for `OP_NEWSLOTA` attributes flag (`0x140256330` case `0x3C`).
pub const NEW_SLOT_ATTRIBUTES_FLAG: u8 = 0x01;
/// Bitmask for `OP_NEWSLOTA` static member flag (`0x140256330` case `0x3C`).
pub const NEW_SLOT_STATIC_FLAG: u8 = 0x02;

/// Immutable shared UTF-8 string used by bytecode prototypes and VM values.
///
/// Cloning is a single-threaded `Rc` reference count bump, never a heap copy.
#[derive(Clone, Eq, Ord, PartialOrd)]
pub struct SqString(Rc<str>);

impl SqString {
    /// Wraps a string slice into a shared `SqString`.
    ///
    /// Allocates once into an `Rc<str>` so subsequent VM copies are zero-allocation ref bumps.
    pub fn new(s: &str) -> Self {
        Self(Rc::from(s))
    }

    /// Wraps an already-allocated `String` into a shared `SqString`.
    pub fn from_string(s: String) -> Self {
        Self(Rc::from(s))
    }

    /// Returns the underlying string slice.
    #[inline]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Returns the byte length of the string.
    #[inline]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Returns `true` if the string is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Returns a cloned handle sharing the same backing storage.
    #[inline]
    pub fn share(&self) -> Self {
        Self(Rc::clone(&self.0))
    }

    /// Creates a weak reference to this string's backing allocation.
    #[inline]
    pub fn downgrade(&self) -> std::rc::Weak<str> {
        Rc::downgrade(&self.0)
    }

    /// Wraps an upgraded `Rc<str>` back into a `SqString`.
    #[inline]
    pub fn from_rc(rc: Rc<str>) -> Self {
        Self(rc)
    }
}

impl PartialEq for SqString {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0) || *self.0 == *other.0
    }
}

impl std::hash::Hash for SqString {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}

impl PartialEq<str> for SqString {
    #[inline]
    fn eq(&self, other: &str) -> bool {
        &*self.0 == other
    }
}

impl AsRef<str> for SqString {
    #[inline]
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl std::ops::Deref for SqString {
    type Target = str;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl From<&str> for SqString {
    fn from(s: &str) -> Self {
        Self::new(s)
    }
}

impl From<String> for SqString {
    fn from(s: String) -> Self {
        Self::from_string(s)
    }
}

impl fmt::Debug for SqString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&*self.0, f)
    }
}

impl fmt::Display for SqString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&*self.0, f)
    }
}

/// Complete Squirrel 2.2.4 opcode set (`0x00..=0x3C`), verified in `sgre_steam.exe` (`0x140256330`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Opcode {
    Line = 0x00,
    Load = 0x01,
    LoadInt = 0x02,
    LoadFloat = 0x03,
    DLoad = 0x04,
    TailCall = 0x05,
    Call = 0x06,
    PrepCall = 0x07,
    PrepCallK = 0x08,
    GetK = 0x09,
    Move = 0x0A,
    NewSlot = 0x0B,
    Delete = 0x0C,
    Set = 0x0D,
    Get = 0x0E,
    Eq = 0x0F,
    Ne = 0x10,
    Arith = 0x11,
    Bitw = 0x12,
    Return = 0x13,
    LoadNulls = 0x14,
    LoadRootTable = 0x15,
    LoadBool = 0x16,
    DMove = 0x17,
    Jmp = 0x18,
    Jnz = 0x19,
    Jz = 0x1A,
    LoadFreeVar = 0x1B,
    Vargc = 0x1C,
    GetVargv = 0x1D,
    NewTable = 0x1E,
    NewArray = 0x1F,
    AppendArray = 0x20,
    GetParent = 0x21,
    CompArith = 0x22,
    CompArithL = 0x23,
    Inc = 0x24,
    IncL = 0x25,
    PInc = 0x26,
    PIncL = 0x27,
    Cmp = 0x28,
    Exists = 0x29,
    InstanceOf = 0x2A,
    And = 0x2B,
    Or = 0x2C,
    Neg = 0x2D,
    Not = 0x2E,
    BwNot = 0x2F,
    Closure = 0x30,
    Yield = 0x31,
    Resume = 0x32,
    ForEach = 0x33,
    PostForEach = 0x34,
    Delegate = 0x35,
    Clone = 0x36,
    TypeOf = 0x37,
    PushTrap = 0x38,
    PopTrap = 0x39,
    Throw = 0x3A,
    Class = 0x3B,
    NewSlotA = 0x3C,
}

impl Opcode {
    /// Total number of opcodes in Squirrel 2.2.4 (`0x00..=0x3C`).
    pub const COUNT: usize = 61;

    /// Converts a raw byte into a verified `Opcode`.
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0x00 => Some(Self::Line),
            0x01 => Some(Self::Load),
            0x02 => Some(Self::LoadInt),
            0x03 => Some(Self::LoadFloat),
            0x04 => Some(Self::DLoad),
            0x05 => Some(Self::TailCall),
            0x06 => Some(Self::Call),
            0x07 => Some(Self::PrepCall),
            0x08 => Some(Self::PrepCallK),
            0x09 => Some(Self::GetK),
            0x0A => Some(Self::Move),
            0x0B => Some(Self::NewSlot),
            0x0C => Some(Self::Delete),
            0x0D => Some(Self::Set),
            0x0E => Some(Self::Get),
            0x0F => Some(Self::Eq),
            0x10 => Some(Self::Ne),
            0x11 => Some(Self::Arith),
            0x12 => Some(Self::Bitw),
            0x13 => Some(Self::Return),
            0x14 => Some(Self::LoadNulls),
            0x15 => Some(Self::LoadRootTable),
            0x16 => Some(Self::LoadBool),
            0x17 => Some(Self::DMove),
            0x18 => Some(Self::Jmp),
            0x19 => Some(Self::Jnz),
            0x1A => Some(Self::Jz),
            0x1B => Some(Self::LoadFreeVar),
            0x1C => Some(Self::Vargc),
            0x1D => Some(Self::GetVargv),
            0x1E => Some(Self::NewTable),
            0x1F => Some(Self::NewArray),
            0x20 => Some(Self::AppendArray),
            0x21 => Some(Self::GetParent),
            0x22 => Some(Self::CompArith),
            0x23 => Some(Self::CompArithL),
            0x24 => Some(Self::Inc),
            0x25 => Some(Self::IncL),
            0x26 => Some(Self::PInc),
            0x27 => Some(Self::PIncL),
            0x28 => Some(Self::Cmp),
            0x29 => Some(Self::Exists),
            0x2A => Some(Self::InstanceOf),
            0x2B => Some(Self::And),
            0x2C => Some(Self::Or),
            0x2D => Some(Self::Neg),
            0x2E => Some(Self::Not),
            0x2F => Some(Self::BwNot),
            0x30 => Some(Self::Closure),
            0x31 => Some(Self::Yield),
            0x32 => Some(Self::Resume),
            0x33 => Some(Self::ForEach),
            0x34 => Some(Self::PostForEach),
            0x35 => Some(Self::Delegate),
            0x36 => Some(Self::Clone),
            0x37 => Some(Self::TypeOf),
            0x38 => Some(Self::PushTrap),
            0x39 => Some(Self::PopTrap),
            0x3A => Some(Self::Throw),
            0x3B => Some(Self::Class),
            0x3C => Some(Self::NewSlotA),
            _ => None,
        }
    }

    /// Returns the uppercase mnemonic for disassembly.
    pub const fn mnemonic(self) -> &'static str {
        match self {
            Self::Line => "LINE",
            Self::Load => "LOAD",
            Self::LoadInt => "LOADINT",
            Self::LoadFloat => "LOADFLOAT",
            Self::DLoad => "DLOAD",
            Self::TailCall => "TAILCALL",
            Self::Call => "CALL",
            Self::PrepCall => "PREPCALL",
            Self::PrepCallK => "PREPCALLK",
            Self::GetK => "GETK",
            Self::Move => "MOVE",
            Self::NewSlot => "NEWSLOT",
            Self::Delete => "DELETE",
            Self::Set => "SET",
            Self::Get => "GET",
            Self::Eq => "EQ",
            Self::Ne => "NE",
            Self::Arith => "ARITH",
            Self::Bitw => "BITW",
            Self::Return => "RETURN",
            Self::LoadNulls => "LOADNULLS",
            Self::LoadRootTable => "LOADROOTTABLE",
            Self::LoadBool => "LOADBOOL",
            Self::DMove => "DMOVE",
            Self::Jmp => "JMP",
            Self::Jnz => "JNZ",
            Self::Jz => "JZ",
            Self::LoadFreeVar => "LOADFREEVAR",
            Self::Vargc => "VARGC",
            Self::GetVargv => "GETVARGV",
            Self::NewTable => "NEWTABLE",
            Self::NewArray => "NEWARRAY",
            Self::AppendArray => "APPENDARRAY",
            Self::GetParent => "GETPARENT",
            Self::CompArith => "COMPARITH",
            Self::CompArithL => "COMPARITHL",
            Self::Inc => "INC",
            Self::IncL => "INCL",
            Self::PInc => "PINC",
            Self::PIncL => "PINCL",
            Self::Cmp => "CMP",
            Self::Exists => "EXISTS",
            Self::InstanceOf => "INSTANCEOF",
            Self::And => "AND",
            Self::Or => "OR",
            Self::Neg => "NEG",
            Self::Not => "NOT",
            Self::BwNot => "BWNOT",
            Self::Closure => "CLOSURE",
            Self::Yield => "YIELD",
            Self::Resume => "RESUME",
            Self::ForEach => "FOREACH",
            Self::PostForEach => "POSTFOREACH",
            Self::Delegate => "DELEGATE",
            Self::Clone => "CLONE",
            Self::TypeOf => "TYPEOF",
            Self::PushTrap => "PUSHTRAP",
            Self::PopTrap => "POPTRAP",
            Self::Throw => "THROW",
            Self::Class => "CLASS",
            Self::NewSlotA => "NEWSLOTA",
        }
    }
}

/// Exact 8-byte `SQInstruction` layout verified in `sgre_steam.exe` (`0x140256330`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Instruction {
    /// 32-bit signed operand (`_arg1` / `_farg1` / `_sarg1`).
    pub arg1: i32,
    /// Instruction opcode byte.
    pub op: Opcode,
    /// Destination / primary register (`_arg0`).
    pub arg0: u8,
    /// Secondary register / count (`_arg2`).
    pub arg2: u8,
    /// Tertiary register / sub-operator (`_arg3`).
    pub arg3: u8,
}

const _: () = assert!(std::mem::size_of::<Instruction>() == 8);

impl Instruction {
    /// Constructs an instruction from its fields.
    #[inline]
    pub const fn new(op: Opcode, arg0: u8, arg1: i32, arg2: u8, arg3: u8) -> Self {
        Self {
            arg1,
            op,
            arg0,
            arg2,
            arg3,
        }
    }

    /// Reinterprets `arg1` bits as an IEEE-754 `f32` (used by `Opcode::LoadFloat`).
    #[inline]
    pub const fn arg1_f32(self) -> f32 {
        f32::from_bits(self.arg1 as u32)
    }

    /// Returns `arg3` as a signed `i8` (used by `Inc`/`IncL`/`PInc`/`PIncL`).
    #[inline]
    pub const fn arg3_i8(self) -> i8 {
        self.arg3 as i8
    }
}

/// Bitwise sub-operations for `Opcode::Bitw` (`sgre_steam.exe` `0x140256330` case `0x12`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum BitwiseOp {
    And = 0,
    Or = 2,
    Xor = 3,
    ShiftL = 4,
    ShiftR = 5,
    UShiftR = 6,
}

impl BitwiseOp {
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::And),
            2 => Some(Self::Or),
            3 => Some(Self::Xor),
            4 => Some(Self::ShiftL),
            5 => Some(Self::ShiftR),
            6 => Some(Self::UShiftR),
            _ => None,
        }
    }

    pub const fn symbol(self) -> &'static str {
        match self {
            Self::And => "&",
            Self::Or => "|",
            Self::Xor => "^",
            Self::ShiftL => "<<",
            Self::ShiftR => ">>",
            Self::UShiftR => ">>>",
        }
    }
}

/// Comparison sub-operations for `Opcode::Cmp` (`sgre_steam.exe` `0x140256330` case `0x28`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CmpOp {
    Gt = 0,
    Ge = 2,
    Lt = 3,
    Le = 4,
}

impl CmpOp {
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Gt),
            2 => Some(Self::Ge),
            3 => Some(Self::Lt),
            4 => Some(Self::Le),
            _ => None,
        }
    }

    pub const fn symbol(self) -> &'static str {
        match self {
            Self::Gt => ">",
            Self::Ge => ">=",
            Self::Lt => "<",
            Self::Le => "<=",
        }
    }
}

/// Literal constant stored in a `FunctionProto` constant pool (`0x14024f280`).
#[derive(Debug, Clone, PartialEq)]
pub enum Literal {
    Null,
    Int(i32),
    Float(f32),
    String(SqString),
}

impl Literal {
    /// Returns the string slice if this literal is `Literal::String`.
    #[inline]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Returns the `i32` if this literal is `Literal::Int`.
    #[inline]
    pub fn as_int(&self) -> Option<i32> {
        match self {
            Self::Int(v) => Some(*v),
            _ => None,
        }
    }
}

/// Capture kind for a closure's outer (free) variable (`0x1402549a0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum OuterVarType {
    /// Stack register index in the enclosing frame (`otLOCAL = 0`).
    Local = 0,
    /// Slot name looked up on the enclosing frame's `this` (`otSYMBOL = 1`).
    Symbol = 1,
    /// Index into the enclosing closure's `outer_values` (`otOUTER = 2`).
    Outer = 2,
}

/// Outer (free) variable descriptor inside a `FunctionProto`.
#[derive(Debug, Clone, PartialEq)]
pub struct OuterVar {
    pub var_type: OuterVarType,
    pub src: Literal,
    pub name: Literal,
}

/// Local variable debug descriptor inside a `FunctionProto`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalVarInfo {
    pub name: SqString,
    pub pos: u32,
    pub start_op: u32,
    pub end_op: u32,
}

/// Source line mapping entry inside a `FunctionProto`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LineInfo {
    pub line: i32,
    pub op: i32,
}

/// Decoded Squirrel 2.2.4 function prototype (`SQFunctionProto`).
#[derive(Debug)]
pub struct FunctionProto {
    pub source_name: SqString,
    pub name: SqString,
    pub literals: Box<[Literal]>,
    pub parameters: Box<[SqString]>,
    pub outer_values: Box<[OuterVar]>,
    pub local_var_infos: Box<[LocalVarInfo]>,
    pub line_infos: Box<[LineInfo]>,
    pub default_params: Box<[i32]>,
    pub instructions: Box<[Instruction]>,
    pub functions: Box<[Rc<FunctionProto>]>,
    pub stack_size: u32,
    pub is_generator: bool,
    pub var_params: bool,
}

impl FunctionProto {
    /// Looks up the source line number for a given instruction index.
    pub fn line_for_op(&self, op_index: usize) -> Option<i32> {
        let mut line = None;
        for info in &self.line_infos {
            if info.op >= 0 && (info.op as usize) <= op_index {
                line = Some(info.line);
            } else {
                break;
            }
        }
        line
    }

    /// Recursively counts this function and all nested functions.
    pub fn total_function_count(&self) -> usize {
        1 + self
            .functions
            .iter()
            .map(|f| f.total_function_count())
            .sum::<usize>()
    }

    /// Recursively counts instructions across this function and all nested functions.
    pub fn total_instruction_count(&self) -> usize {
        self.instructions.len()
            + self
                .functions
                .iter()
                .map(|f| f.total_instruction_count())
                .sum::<usize>()
    }
}

/// Decodes a complete Squirrel 2.2.4 bytecode buffer starting with `0xFAFA` (`sq_readclosure`).
///
/// # Errors
/// Returns [`BytecodeError`] if the stream header, section markers, counts, strings, or opcodes
/// are invalid or truncated.
pub fn load_bytecode(data: &[u8]) -> Result<Rc<FunctionProto>, BytecodeError> {
    let mut reader = BytecodeReader::new(data);
    let tag = reader.read_u16()?;
    if tag != SQ_BYTECODE_STREAM_TAG {
        return Err(BytecodeError::InvalidStreamTag(tag));
    }
    reader.read_closure_stream()
}

/// Decodes a Squirrel 2.2.4 closure stream starting at `"RIQS"` (without leading `0xFAFA`).
///
/// # Errors
/// Returns [`BytecodeError`] if the closure stream is malformed or truncated.
pub fn load_closure_stream(data: &[u8]) -> Result<Rc<FunctionProto>, BytecodeError> {
    let mut reader = BytecodeReader::new(data);
    reader.read_closure_stream()
}

struct BytecodeReader<'a> {
    data: &'a [u8],
    pos: usize,
    // Interns identical string literals within one bytecode file to avoid duplicate allocations.
    interner: HashMap<&'a str, SqString>,
}

impl<'a> BytecodeReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            interner: HashMap::new(),
        }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], BytecodeError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(BytecodeError::UnexpectedEof {
                offset: self.pos,
                needed: n,
            })?;
        if end > self.data.len() {
            return Err(BytecodeError::UnexpectedEof {
                offset: self.pos,
                needed: n,
            });
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8, BytecodeError> {
        let b = self.read_bytes(1)?;
        Ok(b[0])
    }

    #[inline]
    fn read_u16(&mut self) -> Result<u16, BytecodeError> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    #[inline]
    fn read_u32(&mut self) -> Result<u32, BytecodeError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn read_i32(&mut self) -> Result<i32, BytecodeError> {
        Ok(self.read_u32()? as i32)
    }

    fn read_count(&mut self, field: &'static str) -> Result<usize, BytecodeError> {
        let offset = self.pos;
        let raw = self.read_i32()?;
        usize::try_from(raw).map_err(|_| BytecodeError::InvalidCount {
            offset,
            field,
            value: raw,
        })
    }

    fn expect_tag(&mut self, expected: u32) -> Result<(), BytecodeError> {
        let offset = self.pos;
        let actual = self.read_u32()?;
        if actual != expected {
            return Err(BytecodeError::InvalidTag {
                offset,
                expected,
                actual,
            });
        }
        Ok(())
    }

    fn intern(&mut self, s: &'a str) -> SqString {
        if let Some(existing) = self.interner.get(s) {
            return existing.share();
        }
        let sq = SqString::new(s);
        self.interner.insert(s, sq.share());
        sq
    }

    fn read_object(&mut self) -> Result<Literal, BytecodeError> {
        let offset = self.pos;
        let tag = self.read_u32()?;
        match tag {
            TAG_NULL => Ok(Literal::Null),
            TAG_INTEGER => Ok(Literal::Int(self.read_i32()?)),
            TAG_FLOAT => Ok(Literal::Float(f32::from_bits(self.read_u32()?))),
            TAG_STRING => {
                let len = self.read_count("string_len")?;
                let str_offset = self.pos;
                let bytes = self.read_bytes(len)?;
                let text =
                    std::str::from_utf8(bytes).map_err(|source| BytecodeError::InvalidUtf8 {
                        offset: str_offset,
                        source,
                    })?;
                Ok(Literal::String(self.intern(text)))
            }
            _ => Err(BytecodeError::UnsupportedObjectTag { offset, tag }),
        }
    }

    fn read_string_object(&mut self) -> Result<SqString, BytecodeError> {
        match self.read_object()? {
            Literal::String(s) => Ok(s),
            Literal::Null => Ok(self.intern("")),
            Literal::Int(v) => Ok(SqString::from_string(v.to_string())),
            Literal::Float(v) => Ok(SqString::from_string(v.to_string())),
        }
    }

    fn read_closure_stream(&mut self) -> Result<Rc<FunctionProto>, BytecodeError> {
        let head = self.read_u32()?;
        if head == SQ_CLOSURESTREAM_HEAD_SWAPPED {
            return Err(BytecodeError::InvalidEndian);
        }
        if head != SQ_CLOSURESTREAM_HEAD {
            return Err(BytecodeError::InvalidHeader(head));
        }

        let char_size = self.read_u32()?;
        if char_size != 1 {
            return Err(BytecodeError::UnsupportedCharSize(char_size));
        }

        let root = self.read_function_proto()?;
        self.expect_tag(SQ_CLOSURESTREAM_TAIL)?;

        if self.pos != self.data.len() {
            return Err(BytecodeError::TrailingBytes(self.data.len() - self.pos));
        }

        Ok(root)
    }

    fn read_function_proto(&mut self) -> Result<Rc<FunctionProto>, BytecodeError> {
        self.expect_tag(SQ_CLOSURESTREAM_PART)?;
        let source_name = self.read_string_object()?;
        let name = self.read_string_object()?;

        self.expect_tag(SQ_CLOSURESTREAM_PART)?;
        let n_literals = self.read_count("literals")?;
        let n_parameters = self.read_count("parameters")?;
        let n_outer_values = self.read_count("outer_values")?;
        let n_local_var_infos = self.read_count("local_var_infos")?;
        let n_line_infos = self.read_count("line_infos")?;
        let n_default_params = self.read_count("default_params")?;
        let n_instructions = self.read_count("instructions")?;
        let n_functions = self.read_count("functions")?;

        // Literals
        self.expect_tag(SQ_CLOSURESTREAM_PART)?;
        let mut literals = Vec::with_capacity(n_literals);
        for _ in 0..n_literals {
            literals.push(self.read_object()?);
        }

        // Parameters
        self.expect_tag(SQ_CLOSURESTREAM_PART)?;
        let mut parameters = Vec::with_capacity(n_parameters);
        for _ in 0..n_parameters {
            parameters.push(self.read_string_object()?);
        }

        // Outer values (stream order verified at 0x14024e1d0 L539-575: type, src, name)
        self.expect_tag(SQ_CLOSURESTREAM_PART)?;
        let mut outer_values = Vec::with_capacity(n_outer_values);
        for _ in 0..n_outer_values {
            let type_offset = self.pos;
            let raw_type = self.read_u32()?;
            let var_type = match raw_type {
                0 => OuterVarType::Local,
                1 => OuterVarType::Symbol,
                2 => OuterVarType::Outer,
                _ => {
                    return Err(BytecodeError::InvalidOuterVarType {
                        offset: type_offset,
                        raw: raw_type,
                    });
                }
            };
            let src = self.read_object()?;
            let var_name = self.read_object()?;
            outer_values.push(OuterVar {
                var_type,
                src,
                name: var_name,
            });
        }

        // Local var infos (stream order verified at 0x14024e1d0 L441-517: name, pos, start_op, end_op)
        self.expect_tag(SQ_CLOSURESTREAM_PART)?;
        let mut local_var_infos = Vec::with_capacity(n_local_var_infos);
        for _ in 0..n_local_var_infos {
            let var_name = self.read_string_object()?;
            let pos = self.read_u32()?;
            let start_op = self.read_u32()?;
            let end_op = self.read_u32()?;
            local_var_infos.push(LocalVarInfo {
                name: var_name,
                pos,
                start_op,
                end_op,
            });
        }

        // Line infos (8 bytes each: i32 line, i32 op)
        self.expect_tag(SQ_CLOSURESTREAM_PART)?;
        let line_bytes = self.read_bytes(n_line_infos.checked_mul(8).ok_or(
            BytecodeError::UnexpectedEof {
                offset: self.pos,
                needed: usize::MAX,
            },
        )?)?;
        let mut line_infos = Vec::with_capacity(n_line_infos);
        for chunk in line_bytes.chunks_exact(8) {
            let line = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let op = i32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            line_infos.push(LineInfo { line, op });
        }

        // Default params (4 bytes each: i32 stack slot offset)
        self.expect_tag(SQ_CLOSURESTREAM_PART)?;
        let default_bytes = self.read_bytes(n_default_params.checked_mul(4).ok_or(
            BytecodeError::UnexpectedEof {
                offset: self.pos,
                needed: usize::MAX,
            },
        )?)?;
        let mut default_params = Vec::with_capacity(n_default_params);
        for chunk in default_bytes.chunks_exact(4) {
            default_params.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }

        // Instructions (8 bytes each: i32 arg1, u8 op, u8 arg0, u8 arg2, u8 arg3)
        self.expect_tag(SQ_CLOSURESTREAM_PART)?;
        let instr_bytes = self.read_bytes(n_instructions.checked_mul(8).ok_or(
            BytecodeError::UnexpectedEof {
                offset: self.pos,
                needed: usize::MAX,
            },
        )?)?;
        let mut instructions = Vec::with_capacity(n_instructions);
        for (index, chunk) in instr_bytes.chunks_exact(8).enumerate() {
            let arg1 = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let raw_op = chunk[4];
            let op = Opcode::from_u8(raw_op).ok_or(BytecodeError::InvalidOpcode {
                index,
                opcode: raw_op,
            })?;
            instructions.push(Instruction {
                arg1,
                op,
                arg0: chunk[5],
                arg2: chunk[6],
                arg3: chunk[7],
            });
        }

        // Nested functions
        self.expect_tag(SQ_CLOSURESTREAM_PART)?;
        let mut functions = Vec::with_capacity(n_functions);
        for _ in 0..n_functions {
            functions.push(self.read_function_proto()?);
        }

        // Tail scalars verified at 0x14024e1d0 L331-340: u32 stacksize, u8 bgenerator, u8 varparams
        let stack_size = self.read_u32()?;
        let is_generator = self.read_u8()? != 0;
        let var_params = self.read_u8()? != 0;

        // Rc allocated once at bytecode load so closures share prototypes without deep copies.
        Ok(Rc::new(FunctionProto {
            source_name,
            name,
            literals: literals.into_boxed_slice(),
            parameters: parameters.into_boxed_slice(),
            outer_values: outer_values.into_boxed_slice(),
            local_var_infos: local_var_infos.into_boxed_slice(),
            line_infos: line_infos.into_boxed_slice(),
            default_params: default_params.into_boxed_slice(),
            instructions: instructions.into_boxed_slice(),
            functions: functions.into_boxed_slice(),
            stack_size,
            is_generator,
            var_params,
        }))
    }
}
