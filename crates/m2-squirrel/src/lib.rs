//! Pure-Rust Squirrel 2.2.4 bytecode loader, disassembler, and virtual machine.
//!
//! Verified against `sgre_steam.exe` (x64, `M2LIB_SPEC_WIND3D11`, `Squirrel 2.2.4 stable`) and
//! portable across desktop, `wasm32-unknown-unknown`, and `aarch64-linux-android`.

pub mod bytecode;
pub mod disasm;
pub mod error;
pub mod object;
pub mod stdlib;
pub mod vm;

pub use bytecode::{
    BitwiseOp, CmpOp, FunctionProto, Instruction, LineInfo, Literal, LocalVarInfo, Opcode,
    OuterVar, OuterVarType, SqString, load_bytecode, load_closure_stream,
};
pub use disasm::{disassemble, write_function, write_instruction};
pub use error::{BytecodeError, StackFrameInfo, VmError};
pub use object::{
    ArrayRef, ClassRef, Closure, ClosureRef, GeneratorRef, GeneratorState, InstanceRef, MetaMethod,
    NativeArgs, NativeClassBuilder, NativeClosure, NativeClosureRef, NativeFn, SqClass,
    SqGenerator, SqInstance, Table, TableRef, WeakRefValue,
};
pub use value::{TableKey, Value};
pub use vm::{ExecOutcome, GeneratorStep, ThreadState, Vm};

pub mod value;
