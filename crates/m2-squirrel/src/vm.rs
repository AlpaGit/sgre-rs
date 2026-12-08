//! Squirrel 2.2.4 virtual machine implementing all 61 opcodes (`0x00..=0x3C`) verified
//! against `sgre_steam.exe` (`0x140256330`).

use std::cell::RefCell;
use std::rc::Rc;

use crate::bytecode::{
    BitwiseOp, CmpOp, FunctionProto, NEW_SLOT_ATTRIBUTES_FLAG, NEW_SLOT_STATIC_FLAG, Opcode,
    OuterVarType, SqString, load_bytecode,
};
use crate::error::{StackFrameInfo, VmError};
use crate::object::{
    ClassRef, Closure, ClosureRef, GeneratorRef, GeneratorState, MetaMethod, NativeArgs,
    NativeClosure, SavedTrap, SqClass, SqGenerator, Table, TableRef, class_is_subclass_of,
};
use crate::stdlib::{DefaultDelegates, register_stdlib};
use crate::value::Value;

const DEFAULT_MAX_CALL_DEPTH: usize = 512;
const DEFAULT_MAX_STACK_SIZE: usize = 65_536;
const NO_TARGET: u8 = 0xFF;

/// Outcome of a suspendable VM call (for cooperative `Thread` scheduling in `m2-host`).
#[derive(Debug, Clone)]
pub enum ExecOutcome {
    /// Execution finished and returned a value.
    Returned(Value),
    /// Execution was suspended by a native call (`vm.suspend(val)`) and awaits [`Vm::wakeup`].
    Suspended(Value),
}

/// Outcome of resuming a Squirrel generator via [`Vm::resume_generator`].
#[derive(Debug, Clone)]
pub enum GeneratorStep {
    /// The generator yielded a value and remains `Suspended`.
    Yielded(Value),
    /// The generator returned a final value and is now `Dead`.
    Returned(Value),
}

struct CallFrame {
    closure: ClosureRef,
    pc: usize,
    base: usize,
    top: usize,
    out_target: Option<u8>,
    is_root: bool,
    generator: Option<GeneratorRef>,
    vargs: Vec<Value>,
    etraps: usize,
    return_override: Option<Value>,
}

/// Independent coroutine execution stack for cooperative `Thread` scheduling.
///
/// Swapped into [`Vm`] in O(1) via [`Vm::with_thread_state`] so multiple suspended
/// Squirrel threads coexist on one shared VM (root table, const table, delegates, RNG).
#[derive(Default)]
pub struct ThreadState {
    stack: Vec<Value>,
    frames: Vec<CallFrame>,
    traps: Vec<TrapEntry>,
    pending_suspend: Option<Value>,
    suspended_root_frame: Option<usize>,
    suspended_out_target: Option<u8>,
    suspended_return_override: Option<Value>,
}

impl ThreadState {
    /// Creates an empty thread execution state with small preallocated buffers.
    pub fn new() -> Self {
        Self {
            // Preallocate reusable stack/frames for a Squirrel cooperative thread.
            stack: Vec::with_capacity(64),
            frames: Vec::with_capacity(8),
            traps: Vec::with_capacity(4),
            pending_suspend: None,
            suspended_root_frame: None,
            suspended_out_target: None,
            suspended_return_override: None,
        }
    }

    /// Returns `true` if this thread is currently paused in `suspend()` awaiting `wakeup()`.
    #[inline]
    pub fn is_suspended(&self) -> bool {
        self.suspended_root_frame.is_some()
    }

    /// Clears all stack frames, values, and suspension state (e.g. on `Thread.exit()` / `stop()`).
    pub fn reset(&mut self) {
        self.stack.clear();
        self.frames.clear();
        self.traps.clear();
        self.pending_suspend = None;
        self.suspended_root_frame = None;
        self.suspended_out_target = None;
        self.suspended_return_override = None;
    }
}

struct DeferredCall {
    callee: Value,
    this_val: Value,
    args: Vec<Value>,
}

#[derive(Clone, Copy)]
struct TrapEntry {
    frame_index: usize,
    target_reg: u8,
    catch_pc: usize,
}

enum StepSignal {
    Continue,
    Returned(Value),
    Suspended(Value),
}

enum LookupOutcome {
    Found(Value),
    NotFound,
}

type PrintHandler = Box<dyn FnMut(&str)>;

/// Pure-Rust Squirrel 2.2.4 virtual machine.
pub struct Vm {
    root_table: TableRef,
    const_table: TableRef,
    delegates: DefaultDelegates,
    stack: Vec<Value>,
    frames: Vec<CallFrame>,
    traps: Vec<TrapEntry>,
    max_call_depth: usize,
    max_stack_size: usize,
    error_handler: Option<Value>,
    exception_class: Option<Value>,
    last_error_value: Option<Value>,
    pending_suspend: Option<Value>,
    suspended_root_frame: Option<usize>,
    suspended_out_target: Option<u8>,
    suspended_return_override: Option<Value>,
    pending_deferred_call: Option<DeferredCall>,
    running_depth: usize,
    rng_state: u32,
    print_handler: Option<PrintHandler>,
    null_value: Value,
}

impl Vm {
    /// Creates a new Squirrel 2.2.4 VM with standard base, string, and math libraries registered.
    pub fn new() -> Self {
        let root_table = Table::with_capacity_ref(64);
        let const_table = Table::new_ref();
        register_stdlib(&root_table);
        Self {
            root_table,
            const_table,
            delegates: DefaultDelegates::new(),
            // Preallocate reusable operand and call stacks to avoid allocations in hot loops.
            stack: Vec::with_capacity(256),
            frames: Vec::with_capacity(32),
            traps: Vec::with_capacity(8),
            max_call_depth: DEFAULT_MAX_CALL_DEPTH,
            max_stack_size: DEFAULT_MAX_STACK_SIZE,
            error_handler: None,
            exception_class: None,
            last_error_value: None,
            pending_suspend: None,
            suspended_root_frame: None,
            suspended_out_target: None,
            suspended_return_override: None,
            pending_deferred_call: None,
            running_depth: 0,
            rng_state: 1,
            print_handler: None,
            null_value: Value::Null,
        }
    }

    /// Runs `f` with this VM's active execution stack swapped with `state` in O(1).
    ///
    /// Guarantees the previous stack is always restored when `f` returns (including on error).
    pub fn with_thread_state<R>(
        &mut self,
        state: &mut ThreadState,
        f: impl FnOnce(&mut Vm) -> R,
    ) -> R {
        self.swap_thread_state(state);
        // Also clear any leftover error value from a previous thread before entering this thread.
        self.last_error_value = None;
        let res = f(self);
        self.last_error_value = None;
        self.swap_thread_state(state);
        res
    }

    fn swap_thread_state(&mut self, state: &mut ThreadState) {
        std::mem::swap(&mut self.stack, &mut state.stack);
        std::mem::swap(&mut self.frames, &mut state.frames);
        std::mem::swap(&mut self.traps, &mut state.traps);
        std::mem::swap(&mut self.pending_suspend, &mut state.pending_suspend);
        std::mem::swap(
            &mut self.suspended_root_frame,
            &mut state.suspended_root_frame,
        );
        std::mem::swap(
            &mut self.suspended_out_target,
            &mut state.suspended_out_target,
        );
        std::mem::swap(
            &mut self.suspended_return_override,
            &mut state.suspended_return_override,
        );
    }

    /// Sets the Squirrel exception class (`setexceptionclass`).
    pub fn set_exception_class(&mut self, cls: Option<Value>) {
        self.exception_class = cls;
    }

    /// Signals a Squirrel `null` exception (used by native `_get`/`_set` to mean "index not found").
    pub fn throw_null(&mut self) -> VmError {
        self.last_error_value = Some(Value::Null);
        VmError::runtime("null")
    }

    /// Queues a frame-level Squirrel call from inside a native closure (e.g. `closure.call`/`acall`)
    /// so the callee runs on the VM's own frame stack and may call `suspend()` / `wait()`.
    pub fn defer_call(&mut self, callee: Value, this_val: Value, args: Vec<Value>) {
        self.pending_deferred_call = Some(DeferredCall {
            callee,
            this_val,
            args,
        });
    }

    /// Returns a handle to the root table (`roottable`).
    pub fn root_table(&self) -> TableRef {
        Rc::clone(&self.root_table)
    }

    /// Replaces the VM root table.
    pub fn set_root_table(&mut self, table: TableRef) {
        self.root_table = table;
    }

    /// Returns a handle to the compile-time constants table (`consttable`).
    pub fn const_table(&self) -> TableRef {
        Rc::clone(&self.const_table)
    }

    /// Replaces the VM constants table.
    pub fn set_const_table(&mut self, table: TableRef) {
        self.const_table = table;
    }

    /// Configures a sink for Squirrel's `print()` built-in.
    pub fn set_print_handler(&mut self, handler: impl FnMut(&str) + 'static) {
        self.print_handler = Some(Box::new(handler));
    }

    /// Emits text to the configured print handler (no-op if none is set).
    pub(crate) fn emit_print(&mut self, text: &str) {
        if let Some(handler) = &mut self.print_handler {
            handler(text);
        }
    }

    /// Sets the Squirrel runtime error handler callback.
    pub fn set_error_handler(&mut self, handler: Option<Value>) {
        self.error_handler = handler;
    }

    /// Returns the raw Squirrel value from the most recent thrown exception.
    pub fn last_error_value(&self) -> Option<&Value> {
        self.last_error_value.as_ref()
    }

    /// Seeds the deterministic stdlib PRNG (`srand`).
    pub fn seed_rng(&mut self, seed: u32) {
        self.rng_state = seed;
    }

    /// Returns the next pseudo-random integer in `0..=0x7FFF` (`rand`, MSVC LCG).
    pub fn next_rand(&mut self) -> i32 {
        self.rng_state = self.rng_state.wrapping_mul(214_013).wrapping_add(2_531_011);
        ((self.rng_state >> 16) & 0x7FFF) as i32
    }

    /// Registers a native Rust function in the root table.
    pub fn register_fn(
        &mut self,
        name: &str,
        func: impl Fn(&mut Vm, NativeArgs) -> Result<Value, VmError> + 'static,
    ) {
        let nc = NativeClosure::new(name, Rc::new(func));
        self.root_table
            .borrow_mut()
            .insert_str(name, Value::NativeClosure(nc));
    }

    /// Registers a class (typically built with [`crate::object::NativeClassBuilder`]) in the root table.
    pub fn register_class(&mut self, name: &str, class: ClassRef) {
        self.root_table
            .borrow_mut()
            .insert_str(name, Value::Class(class));
    }

    /// Sets a global variable in the root table.
    pub fn set_global(&mut self, name: &str, value: Value) {
        self.root_table.borrow_mut().insert_str(name, value);
    }

    /// Reads a global variable directly from the root table.
    pub fn get_global(&self, name: &str) -> Option<Value> {
        self.root_table.borrow().raw_get_str(name)
    }

    /// Decodes a bytecode buffer (`0xFAFA` + `"RIQS"`) into a top-level closure bound to this VM's root.
    pub fn load_bytecode(&self, data: &[u8]) -> Result<ClosureRef, VmError> {
        let proto = load_bytecode(data)?;
        Ok(Closure::new_root(proto, Some(Rc::clone(&self.root_table))))
    }

    /// Executes a decoded [`FunctionProto`] as a top-level script with `this = roottable`.
    pub fn run_proto(&mut self, proto: Rc<FunctionProto>) -> Result<Value, VmError> {
        let closure = Closure::new_root(proto, Some(Rc::clone(&self.root_table)));
        let root = Value::Table(Rc::clone(&self.root_table));
        self.call_value(&Value::Closure(closure), root, &[])
    }

    /// Executes a bytecode buffer (`0xFAFA` + `"RIQS"`) with `this = roottable`.
    pub fn run_bytecode(&mut self, data: &[u8]) -> Result<Value, VmError> {
        let closure = self.load_bytecode(data)?;
        let root = Value::Table(Rc::clone(&self.root_table));
        self.call_value(&Value::Closure(closure), root, &[])
    }

    /// Calls any Squirrel callable (`Closure`, `NativeClosure`, `Class`, or object with `_call`).
    pub fn call_value(
        &mut self,
        callee: &Value,
        this_val: Value,
        args: &[Value],
    ) -> Result<Value, VmError> {
        match self.call_suspendable(callee, this_val, args)? {
            ExecOutcome::Returned(v) => Ok(v),
            ExecOutcome::Suspended(_) => {
                let tr: Vec<String> = self
                    .capture_trace(0)
                    .into_iter()
                    .take(16)
                    .map(|f| f.to_string())
                    .collect();
                Err(VmError::runtime(format!(
                    "cannot suspend through non-suspendable host call ({})",
                    tr.join(" <- ")
                )))
            }
        }
    }

    /// Calls a named method on an object (`obj[name](args...)`).
    pub fn call_method(
        &mut self,
        obj: &Value,
        method: &str,
        args: &[Value],
    ) -> Result<Value, VmError> {
        let key = Value::string(method);
        let func = match self.get_slot(obj, &key, false)? {
            LookupOutcome::Found(v) => v,
            LookupOutcome::NotFound => {
                return Err(VmError::runtime(format!(
                    "method '{method}' does not exist"
                )));
            }
        };
        self.call_value(&func, obj.clone(), args)
    }

    /// Calls a callable, allowing a native function inside the call to pause execution via
    /// [`Vm::suspend`] and return [`ExecOutcome::Suspended`].
    pub fn call_suspendable(
        &mut self,
        callee: &Value,
        this_val: Value,
        args: &[Value],
    ) -> Result<ExecOutcome, VmError> {
        let root_frame_idx = self.frames.len();
        let saved_stack_len = self.stack.len();
        let args_base = self.stack.len();

        let total = 1 + args.len();
        self.ensure_stack(args_base + total)?;
        self.stack[args_base] = this_val;
        for (i, arg) in args.iter().enumerate() {
            self.stack[args_base + 1 + i] = arg.clone();
        }

        let res = self.invoke_callable(callee, args_base, total, None, true);
        match res {
            Ok(Some(val)) => {
                self.stack.truncate(saved_stack_len);
                Ok(ExecOutcome::Returned(val))
            }
            Ok(None) => {
                let outcome = self.execute_loop(root_frame_idx);
                match outcome {
                    Ok(ExecOutcome::Returned(v)) => {
                        self.stack.truncate(saved_stack_len);
                        Ok(ExecOutcome::Returned(v))
                    }
                    Ok(ExecOutcome::Suspended(v)) => {
                        self.suspended_root_frame = Some(root_frame_idx);
                        Ok(ExecOutcome::Suspended(v))
                    }
                    Err(e) => {
                        self.stack.truncate(saved_stack_len);
                        Err(e)
                    }
                }
            }
            Err(e) => {
                self.stack.truncate(saved_stack_len);
                Err(e)
            }
        }
    }

    /// Requests suspension of the currently executing call from inside a native function.
    ///
    /// When the native function returns, the VM pauses and yields `ExecOutcome::Suspended(val)`
    /// back to the caller of [`Vm::call_suspendable`] or [`Vm::wakeup`].
    pub fn suspend(&mut self, value: Value) -> Result<(), VmError> {
        if self.frames.is_empty() && self.running_depth == 0 {
            return Err(VmError::runtime(
                "cannot suspend a vm that is not running any code",
            ));
        }
        self.pending_suspend = Some(value);
        Ok(())
    }

    /// Resumes a previously suspended execution started with [`Vm::call_suspendable`].
    pub fn wakeup(&mut self, resume_value: Value) -> Result<ExecOutcome, VmError> {
        let root_frame_idx = self
            .suspended_root_frame
            .take()
            .ok_or_else(|| VmError::runtime("cannot resume a vm that is not suspended"))?;
        let ret_override = self.suspended_return_override.take();
        if self.frames.len() <= root_frame_idx {
            // Suspended via a root tail-call (no bytecode frames left to resume).
            self.suspended_out_target = None;
            return Ok(ExecOutcome::Returned(ret_override.unwrap_or(resume_value)));
        }
        if let Some(dst) = self.suspended_out_target.take() {
            if let Some(frame) = self.frames.last() {
                let slot = frame.base + usize::from(dst);
                if slot < self.stack.len() {
                    self.stack[slot] = resume_value;
                }
            }
        }
        let outcome = self.execute_loop(root_frame_idx)?;
        if matches!(outcome, ExecOutcome::Suspended(_)) {
            self.suspended_root_frame = Some(root_frame_idx);
        }
        Ok(outcome)
    }

    /// Resumes a Squirrel generator from Rust, returning whether it yielded or finished.
    pub fn resume_generator(
        &mut self,
        generator: &GeneratorRef,
        resume_value: Value,
    ) -> Result<GeneratorStep, VmError> {
        let root_frame_idx = self.frames.len();
        let saved_stack_len = self.stack.len();
        self.push_generator_frame(generator, None, true, Some(resume_value))?;

        let result = self.execute_loop(root_frame_idx);
        self.stack.truncate(saved_stack_len);
        match result? {
            ExecOutcome::Returned(val) => {
                let state = generator.borrow().state;
                if state == GeneratorState::Dead {
                    Ok(GeneratorStep::Returned(val))
                } else {
                    Ok(GeneratorStep::Yielded(val))
                }
            }
            ExecOutcome::Suspended(_) => Err(VmError::runtime(
                "generator cannot be suspended via vm.suspend() inside resume_generator",
            )),
        }
    }

    /// Direct read access to an operand stack slot (used by [`NativeArgs`]).
    #[inline]
    pub(crate) fn stack_slot(&self, index: usize) -> &Value {
        self.stack.get(index).unwrap_or(&self.null_value)
    }

    /// Returns a reference to a `Value::Null` slot owned by this VM.
    #[inline]
    pub(crate) fn null_ref(&self) -> &Value {
        &self.null_value
    }

    /// Builds a `getstackinfos(level)` table for inspection by Squirrel scripts.
    pub(crate) fn stack_info_table(&self, level: usize) -> Option<TableRef> {
        if level >= self.frames.len() {
            return None;
        }
        let idx = self.frames.len() - 1 - level;
        let frame = &self.frames[idx];
        let tbl = Table::new_ref();
        {
            let mut t = tbl.borrow_mut();
            let proto = &frame.closure.proto;
            t.insert_str("func", Value::String(proto.name.share()));
            t.insert_str("src", Value::String(proto.source_name.share()));
            let op_idx = frame.pc.saturating_sub(1);
            let line = proto.line_for_op(op_idx).unwrap_or(-1);
            t.insert_str("line", Value::Int(line));
            let locals = Table::new_ref();
            {
                let mut lt = locals.borrow_mut();
                for info in &proto.local_var_infos {
                    if op_idx >= info.start_op as usize && op_idx <= info.end_op as usize {
                        let slot = frame.base + info.pos as usize;
                        if let Some(v) = self.stack.get(slot) {
                            lt.insert_str(info.name.as_str(), v.clone());
                        }
                    }
                }
            }
            t.insert_str("locals", Value::Table(locals));
        }
        Some(tbl)
    }

    /// Captures the current call stack starting at `from_frame` (most recent frame first).
    pub fn capture_trace(&self, from_frame: usize) -> Vec<StackFrameInfo> {
        let mut trace = Vec::with_capacity(self.frames.len().saturating_sub(from_frame));
        for frame in self.frames[from_frame..].iter().rev() {
            let proto = &frame.closure.proto;
            let op_idx = frame.pc.saturating_sub(1);
            trace.push(StackFrameInfo {
                function: if proto.name.is_empty() {
                    "<anonymous>".to_owned()
                } else {
                    proto.name.as_str().to_owned()
                },
                source: proto.source_name.as_str().to_owned(),
                line: proto.line_for_op(op_idx),
            });
        }
        trace
    }

    #[inline]
    fn ensure_stack(&mut self, needed: usize) -> Result<(), VmError> {
        if needed > self.max_stack_size {
            return Err(VmError::StackOverflow {
                limit: self.max_stack_size,
            });
        }
        if self.stack.len() < needed {
            self.stack.resize(needed, Value::Null);
        }
        Ok(())
    }

    #[inline]
    fn check_call_depth(&self) -> Result<(), VmError> {
        if self.frames.len() >= self.max_call_depth {
            return Err(VmError::CallStackOverflow {
                limit: self.max_call_depth,
            });
        }
        Ok(())
    }

    /// Raw slot read without delegation or metamethods (`rawget`).
    pub fn raw_get(&self, obj: &Value, key: &Value) -> Result<Option<Value>, VmError> {
        match obj {
            Value::Table(t) => Ok(t.borrow().raw_get(key)),
            Value::Class(c) => Ok(c.borrow().get(key)),
            Value::Instance(i) => Ok(i.borrow().get(key)),
            Value::Array(a) => {
                let idx = key.to_numeric_i32().ok_or_else(|| {
                    VmError::runtime(format!("indexing array with {}", key.raw_type_name()))
                })?;
                let guard = a.borrow();
                if idx < 0 || (idx as usize) >= guard.len() {
                    Ok(None)
                } else {
                    Ok(Some(guard[idx as usize].real_val()))
                }
            }
            _ => Err(VmError::runtime(
                "rawget works only on array/table/instance and class",
            )),
        }
    }

    /// Raw slot write without delegation or metamethods (`rawset`).
    pub fn raw_set(&self, obj: &Value, key: Value, val: Value) -> Result<(), VmError> {
        match obj {
            Value::Table(t) => t.borrow_mut().new_slot(key, val),
            Value::Class(c) => c.borrow_mut().new_slot(key, val, false),
            Value::Instance(i) => {
                if !i.borrow_mut().set(&key, val)? {
                    return Err(VmError::runtime(format!(
                        "the index '{}' does not exist",
                        key.default_to_string()
                    )));
                }
                Ok(())
            }
            Value::Array(a) => {
                let idx = key.to_numeric_i32().ok_or_else(|| {
                    VmError::runtime(format!("indexing array with {}", key.raw_type_name()))
                })?;
                let mut guard = a.borrow_mut();
                if idx < 0 || (idx as usize) >= guard.len() {
                    return Err(VmError::runtime("array index out of bounds"));
                }
                guard[idx as usize] = val;
                Ok(())
            }
            _ => Err(VmError::runtime(
                "rawset works only on array/table/instance and class",
            )),
        }
    }

    /// Converts a value to a string, invoking `_tostring` metamethod when available.
    pub fn value_to_string(&mut self, val: &Value) -> Result<String, VmError> {
        if let Value::String(s) = val {
            return Ok(s.as_str().to_owned());
        }
        if let Some(mm) = self.find_metamethod(val, MetaMethod::ToString) {
            let res = self.call_value(&mm, val.clone(), &[])?;
            if let Value::String(s) = res {
                return Ok(s.as_str().to_owned());
            }
            return Ok(res.default_to_string());
        }
        Ok(val.default_to_string())
    }

    /// Evaluates `typeof val`, invoking `_typeof` metamethod when available.
    pub fn value_typeof(&mut self, val: &Value) -> Result<Value, VmError> {
        if let Some(mm) = self.find_metamethod(val, MetaMethod::TypeOf) {
            return self.call_value(&mm, val.clone(), &[]);
        }
        Ok(Value::string(val.raw_type_name()))
    }

    /// Compares two values for `<` / `<=` / `>` / `>=`, invoking `_cmp` metamethod when needed.
    pub fn compare_values(&mut self, lhs: &Value, rhs: &Value) -> Result<i32, VmError> {
        if lhs.is_numeric() && rhs.is_numeric() {
            if let (Value::Int(a), Value::Int(b)) = (lhs, rhs) {
                return Ok(if a < b {
                    -1
                } else if a > b {
                    1
                } else {
                    0
                });
            }
            let a = lhs.to_numeric_f32().unwrap_or(0.0);
            let b = rhs.to_numeric_f32().unwrap_or(0.0);
            return Ok(if a < b {
                -1
            } else if a > b {
                1
            } else {
                0
            });
        }
        if let (Value::String(a), Value::String(b)) = (lhs, rhs) {
            return Ok(match a.as_str().cmp(b.as_str()) {
                std::cmp::Ordering::Less => -1,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            });
        }
        if let Some(mm) = self.find_metamethod(lhs, MetaMethod::Cmp) {
            let res = self.call_value(&mm, lhs.clone(), std::slice::from_ref(rhs))?;
            return res
                .to_numeric_i32()
                .ok_or_else(|| VmError::runtime("_cmp metamethod must return an integer"));
        }
        // Squirrel 2.2.4 `SQVM::ObjCmp` fallback (`sgre_steam.exe`):
        // compares by type rank (with `null` lowest, so e.g. `null < 0` is true when
        // `string.find` / `string.rfind` returns `null` and callers check `pos >= 0`).
        let rank = |v: &Value| -> u8 {
            match v {
                Value::Null => 0,
                Value::Bool(_) => 1,
                Value::Int(_) | Value::Float(_) => 2,
                Value::String(_) => 3,
                Value::Table(_) => 4,
                Value::Array(_) => 5,
                Value::Closure(_) | Value::NativeClosure(_) => 6,
                Value::Generator(_) => 7,
                Value::Class(_) => 8,
                Value::Instance(_) => 9,
                Value::WeakRef(_) => 10,
                Value::UserPointer(_) => 11,
            }
        };
        let ra = rank(lhs);
        let rb = rank(rhs);
        if ra != rb {
            return Ok(if ra < rb { -1 } else { 1 });
        }
        if let (Value::Bool(a), Value::Bool(b)) = (lhs, rhs) {
            return Ok(match a.cmp(b) {
                std::cmp::Ordering::Less => -1,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            });
        }
        Ok(0)
    }

    fn find_metamethod(&self, val: &Value, mm: MetaMethod) -> Option<Value> {
        match val {
            Value::Instance(inst) => inst.borrow().class.borrow().metamethod(mm),
            Value::Table(tbl) => {
                let mut cur = tbl.borrow().delegate();
                let mut hops = 0usize;
                while let Some(del) = cur {
                    hops += 1;
                    if hops > 64 {
                        break;
                    }
                    if let Some(v) = del.borrow().raw_get_str(mm.name()) {
                        return Some(v);
                    }
                    cur = del.borrow().delegate();
                }
                None
            }
            _ => None,
        }
    }

    fn default_delegate_for(&self, val: &Value) -> Option<&TableRef> {
        match val {
            Value::Table(_) => Some(&self.delegates.table),
            Value::Array(_) => Some(&self.delegates.array),
            Value::String(_) => Some(&self.delegates.string),
            Value::Int(_) | Value::Float(_) | Value::Bool(_) => Some(&self.delegates.number),
            Value::Closure(_) | Value::NativeClosure(_) => Some(&self.delegates.closure),
            Value::Generator(_) => Some(&self.delegates.generator),
            Value::Class(_) => Some(&self.delegates.class),
            Value::Instance(_) => Some(&self.delegates.instance),
            Value::WeakRef(_) => Some(&self.delegates.weakref),
            Value::Null | Value::UserPointer(_) => None,
        }
    }

    /// Looks up a property/slot on `obj`, invoking delegates and `_get` metamethods.
    pub fn get_property(&mut self, obj: &Value, key: &Value) -> Result<Option<Value>, VmError> {
        match self.get_slot(obj, key, false)? {
            LookupOutcome::Found(v) => Ok(Some(v)),
            LookupOutcome::NotFound => Ok(None),
        }
    }

    /// Squirrel 2.2.4 `SQVM::Get` (verified at `0x14025ab20`).
    fn get_slot(
        &mut self,
        obj: &Value,
        key: &Value,
        self_fallback: bool,
    ) -> Result<LookupOutcome, VmError> {
        match obj {
            Value::Table(t) => {
                if let Some(v) = t.borrow().raw_get(key) {
                    return Ok(LookupOutcome::Found(v));
                }
                // Walk delegate chain.
                let mut cur = t.borrow().delegate();
                let mut hops = 0usize;
                while let Some(del) = cur {
                    hops += 1;
                    if hops > 64 {
                        return Err(VmError::runtime("delegate cycle detected"));
                    }
                    if let Some(v) = del.borrow().raw_get(key) {
                        return Ok(LookupOutcome::Found(v));
                    }
                    if let Some(getter) = del.borrow().raw_get_str(MetaMethod::Get.name()) {
                        return self.invoke_get_metamethod(&getter, obj, key);
                    }
                    cur = del.borrow().delegate();
                }
                if let Some(v) = self.delegates.table.borrow().raw_get(key) {
                    return Ok(LookupOutcome::Found(v));
                }
            }
            Value::Array(a) => {
                if key.is_numeric() {
                    let idx = key.to_numeric_i32().unwrap_or(-1);
                    let guard = a.borrow();
                    if idx >= 0 && (idx as usize) < guard.len() {
                        return Ok(LookupOutcome::Found(guard[idx as usize].real_val()));
                    }
                    return Ok(LookupOutcome::NotFound);
                }
                if let Some(v) = self.delegates.array.borrow().raw_get(key) {
                    return Ok(LookupOutcome::Found(v));
                }
            }
            Value::String(s) => {
                if key.is_numeric() {
                    let idx = key.to_numeric_i32().unwrap_or(-1);
                    let bytes = s.as_bytes();
                    if idx >= 0 && (idx as usize) < bytes.len() {
                        return Ok(LookupOutcome::Found(Value::Int(i32::from(
                            bytes[idx as usize] as i8,
                        ))));
                    }
                    return Ok(LookupOutcome::NotFound);
                }
                if let Some(v) = self.delegates.string.borrow().raw_get(key) {
                    return Ok(LookupOutcome::Found(v));
                }
            }
            Value::Instance(inst) => {
                if let Some(v) = inst.borrow().get(key) {
                    return Ok(LookupOutcome::Found(v));
                }
                // Check built-in instance delegate (`weakref`, `getclass`, `rawget`, `rawset`,
                // `rawin`, `tostring`) before `_get` so delegated objects never hijack them.
                if let Some(v) = self.delegates.instance.borrow().raw_get(key) {
                    return Ok(LookupOutcome::Found(v));
                }
                let getter = inst.borrow().class.borrow().metamethod(MetaMethod::Get);
                if let Some(mm) = getter {
                    match self.invoke_get_metamethod(&mm, obj, key)? {
                        LookupOutcome::Found(v) => return Ok(LookupOutcome::Found(v)),
                        LookupOutcome::NotFound => {}
                    }
                }
            }
            Value::Class(cls) => {
                if let Some(v) = cls.borrow().get(key) {
                    return Ok(LookupOutcome::Found(v));
                }
                // Note: for OP_PREPCALL/K on Class, class default delegate is handled by the caller
                // so `this` stays the class rather than outer `this`. For normal `Get`/`GetK` we
                // also check class default delegate when not found.
                if !self_fallback {
                    if let Some(v) = self.delegates.class.borrow().raw_get(key) {
                        return Ok(LookupOutcome::Found(v));
                    }
                }
            }
            _ => {
                if let Some(del) = self.default_delegate_for(obj) {
                    if let Some(v) = del.borrow().raw_get(key) {
                        return Ok(LookupOutcome::Found(v));
                    }
                }
            }
        }

        // Verified at 0x14025ab20: if self_fallback is set and obj IS current `this`, fall back to roottable.
        if self_fallback {
            if let Some(frame) = self.frames.last() {
                if let Some(cur_this) = self.stack.get(frame.base) {
                    if cur_this.sq_eq(obj) {
                        let root = frame
                            .closure
                            .root
                            .as_ref()
                            .map_or_else(|| Rc::clone(&self.root_table), Rc::clone);
                        if let Some(v) = root.borrow().raw_get(key) {
                            return Ok(LookupOutcome::Found(v));
                        }
                        // Also check root table's delegate chain if any.
                        let mut cur = root.borrow().delegate();
                        let mut hops = 0usize;
                        while let Some(del) = cur {
                            hops += 1;
                            if hops > 64 {
                                break;
                            }
                            if let Some(v) = del.borrow().raw_get(key) {
                                return Ok(LookupOutcome::Found(v));
                            }
                            cur = del.borrow().delegate();
                        }
                    }
                }
            }
        }

        Ok(LookupOutcome::NotFound)
    }

    /// Calls `_get(obj, key)`; if it throws `null`, Squirrel treats that as slot-not-found.
    fn invoke_get_metamethod(
        &mut self,
        getter: &Value,
        obj: &Value,
        key: &Value,
    ) -> Result<LookupOutcome, VmError> {
        let prev_err = self.last_error_value.take();
        match self.call_value(getter, obj.clone(), std::slice::from_ref(key)) {
            Ok(val) => {
                self.last_error_value = prev_err;
                Ok(LookupOutcome::Found(val))
            }
            Err(err) => {
                if matches!(self.last_error_value, Some(Value::Null)) {
                    self.last_error_value = prev_err;
                    Ok(LookupOutcome::NotFound)
                } else {
                    Err(err)
                }
            }
        }
    }

    /// Squirrel 2.2.4 `SQVM::Set`.
    pub fn set_slot(&mut self, obj: &Value, key: &Value, val: Value) -> Result<(), VmError> {
        self.set_slot_inner(obj, key, val, false)
    }

    fn set_slot_inner(
        &mut self,
        obj: &Value,
        key: &Value,
        val: Value,
        self_fallback: bool,
    ) -> Result<(), VmError> {
        let found = match obj {
            Value::Table(t) => {
                if t.borrow_mut().set_existing(key, val.clone()) {
                    return Ok(());
                }
                let mut cur = t.borrow().delegate();
                let mut hops = 0usize;
                let mut handled = false;
                while let Some(del) = cur {
                    hops += 1;
                    if hops > 64 {
                        return Err(VmError::runtime("delegate cycle detected"));
                    }
                    if let Some(setter) = del.borrow().raw_get_str(MetaMethod::Set.name()) {
                        handled = self.invoke_set_metamethod(&setter, obj, key, val.clone())?;
                        if handled {
                            return Ok(());
                        }
                        break;
                    }
                    cur = del.borrow().delegate();
                }
                handled
            }
            Value::Array(a) => {
                let idx = key.to_numeric_i32().ok_or_else(|| {
                    VmError::runtime(format!("indexing array with {}", key.raw_type_name()))
                })?;
                let mut guard = a.borrow_mut();
                if idx < 0 || (idx as usize) >= guard.len() {
                    return Err(VmError::runtime("array index out of bounds"));
                }
                guard[idx as usize] = val;
                return Ok(());
            }
            Value::Instance(inst) => {
                if inst.borrow_mut().set(key, val.clone())? {
                    return Ok(());
                }
                let setter = inst.borrow().class.borrow().metamethod(MetaMethod::Set);
                if let Some(mm) = setter {
                    if self.invoke_set_metamethod(&mm, obj, key, val.clone())? {
                        return Ok(());
                    }
                }
                false
            }
            Value::Class(cls) => {
                if cls.borrow_mut().set(key, val.clone()) {
                    return Ok(());
                }
                false
            }
            _ => {
                return Err(VmError::runtime(format!(
                    "indexing {} with {}",
                    obj.raw_type_name(),
                    key.raw_type_name()
                )));
            }
        };
        if found {
            return Ok(());
        }
        // Squirrel 2.2.4 `SQVM::Set` (`self_fallback`): when assigning to an unqualified variable
        // inside a method (`SET r0[key] = val`), fall back to the closure's root table.
        if self_fallback {
            if let Some(frame) = self.frames.last() {
                if let Some(cur_this) = self.stack.get(frame.base) {
                    if cur_this.sq_eq(obj) {
                        let root = frame
                            .closure
                            .root
                            .as_ref()
                            .map_or_else(|| Rc::clone(&self.root_table), Rc::clone);
                        if root.borrow_mut().set_existing(key, val) {
                            return Ok(());
                        }
                    }
                }
            }
        }
        Err(VmError::runtime(format!(
            "the index '{}' does not exist",
            key.default_to_string()
        )))
    }

    fn invoke_set_metamethod(
        &mut self,
        setter: &Value,
        obj: &Value,
        key: &Value,
        val: Value,
    ) -> Result<bool, VmError> {
        let prev_err = self.last_error_value.take();
        match self.call_value(setter, obj.clone(), &[key.clone(), val]) {
            Ok(_) => {
                self.last_error_value = prev_err;
                Ok(true)
            }
            Err(err) => {
                if matches!(self.last_error_value, Some(Value::Null)) {
                    self.last_error_value = prev_err;
                    Ok(false)
                } else {
                    Err(err)
                }
            }
        }
    }

    /// Squirrel 2.2.4 `SQVM::NewSlot` (verified at `0x14025b1d0`).
    fn new_slot(
        &mut self,
        obj: &Value,
        key: Value,
        val: Value,
        is_static: bool,
    ) -> Result<(), VmError> {
        if matches!(key, Value::Null) {
            return Err(VmError::runtime("null cannot be used as index"));
        }
        match obj {
            Value::Table(t) => {
                let has_del = t.borrow().delegate().is_some();
                if has_del && !t.borrow().raw_exists(&key) {
                    if let Some(mm) = self.find_metamethod(obj, MetaMethod::NewSlot) {
                        self.call_value(&mm, obj.clone(), &[key, val])?;
                        return Ok(());
                    }
                }
                t.borrow_mut().new_slot(key, val)
            }
            Value::Class(c) => c.borrow_mut().new_slot(key, val, is_static),
            Value::Instance(_) => {
                if let Some(mm) = self.find_metamethod(obj, MetaMethod::NewSlot) {
                    self.call_value(&mm, obj.clone(), &[key, val])?;
                    Ok(())
                } else {
                    Err(VmError::runtime(
                        "class instances do not support the new slot operator",
                    ))
                }
            }
            _ => Err(VmError::runtime(format!(
                "indexing {} with {}",
                obj.raw_type_name(),
                key.raw_type_name()
            ))),
        }
    }

    /// Squirrel 2.2.4 `SQVM::DeleteSlot`.
    fn delete_slot(&mut self, obj: &Value, key: &Value) -> Result<Value, VmError> {
        match obj {
            Value::Table(t) => {
                if t.borrow().delegate().is_some() {
                    if let Some(mm) = self.find_metamethod(obj, MetaMethod::DelSlot) {
                        return self.call_value(&mm, obj.clone(), std::slice::from_ref(key));
                    }
                }
                t.borrow_mut().delete(key).ok_or_else(|| {
                    VmError::runtime(format!(
                        "the index '{}' does not exist",
                        key.default_to_string()
                    ))
                })
            }
            Value::Instance(_) => {
                if let Some(mm) = self.find_metamethod(obj, MetaMethod::DelSlot) {
                    self.call_value(&mm, obj.clone(), std::slice::from_ref(key))
                } else {
                    Err(VmError::runtime("cannot delete a slot from an instance"))
                }
            }
            _ => Err(VmError::runtime(format!(
                "cannot delete a slot from {}",
                obj.raw_type_name()
            ))),
        }
    }

    /// Squirrel 2.2.4 `SQVM::Exists` (`in` operator).
    pub fn slot_exists(&mut self, obj: &Value, key: &Value) -> Result<bool, VmError> {
        if matches!(key, Value::Null) {
            return Ok(false);
        }
        match obj {
            Value::Table(t) => {
                if t.borrow().raw_exists(key) {
                    return Ok(true);
                }
                if let Some(mm) = self.find_metamethod(obj, MetaMethod::Exist) {
                    let res = self.call_value(&mm, obj.clone(), std::slice::from_ref(key))?;
                    return Ok(res.is_truthy());
                }
                let mut cur = t.borrow().delegate();
                let mut hops = 0usize;
                while let Some(del) = cur {
                    hops += 1;
                    if hops > 64 {
                        break;
                    }
                    if del.borrow().raw_exists(key) {
                        return Ok(true);
                    }
                    cur = del.borrow().delegate();
                }
                Ok(false)
            }
            Value::Instance(i) => {
                if i.borrow().exists(key) {
                    return Ok(true);
                }
                let exist_mm = i.borrow().class.borrow().metamethod(MetaMethod::Exist);
                if let Some(mm) = exist_mm {
                    let res = self.call_value(&mm, obj.clone(), std::slice::from_ref(key))?;
                    return Ok(res.is_truthy());
                }
                Ok(false)
            }
            Value::Class(c) => Ok(c.borrow().exists(key)),
            Value::Array(a) => Ok(key
                .to_numeric_i32()
                .is_some_and(|idx| idx >= 0 && (idx as usize) < a.borrow().len())),
            _ => Ok(false),
        }
    }

    /// Squirrel 2.2.4 `SQVM::Arith` (verified at `0x140254280`).
    fn arith_op(&mut self, op: u8, lhs: &Value, rhs: &Value) -> Result<Value, VmError> {
        if lhs.is_numeric() && rhs.is_numeric() {
            if let (Value::Int(a), Value::Int(b)) = (lhs, rhs) {
                return match op {
                    b'+' => Ok(Value::Int(a.wrapping_add(*b))),
                    b'-' => Ok(Value::Int(a.wrapping_sub(*b))),
                    b'*' => Ok(Value::Int(a.wrapping_mul(*b))),
                    b'/' => {
                        if *b == 0 {
                            Err(VmError::runtime("division by zero"))
                        } else {
                            Ok(Value::Int(a.wrapping_div(*b)))
                        }
                    }
                    b'%' => {
                        if *b == 0 {
                            Err(VmError::runtime("modulo by zero"))
                        } else {
                            Ok(Value::Int(a.wrapping_rem(*b)))
                        }
                    }
                    _ => Err(VmError::runtime("invalid integer arithmetic operator")),
                };
            }
            let a = lhs.to_numeric_f32().unwrap_or(0.0);
            let b = rhs.to_numeric_f32().unwrap_or(0.0);
            return match op {
                b'+' => Ok(Value::Float(a + b)),
                b'-' => Ok(Value::Float(a - b)),
                b'*' => Ok(Value::Float(a * b)),
                b'/' => Ok(Value::Float(a / b)),
                b'%' => Ok(Value::Float(a % b)),
                _ => Err(VmError::runtime("invalid float arithmetic operator")),
            };
        }

        // String concatenation when op == '+' and either operand is a string (0x140254280).
        if op == b'+' && (matches!(lhs, Value::String(_)) || matches!(rhs, Value::String(_))) {
            let ls = self.value_to_string(lhs)?;
            let rs = self.value_to_string(rhs)?;
            let mut combined = String::with_capacity(ls.len() + rs.len());
            combined.push_str(&ls);
            combined.push_str(&rs);
            return Ok(Value::String(SqString::from_string(combined)));
        }

        // Metamethod fallback (_add, _sub, _mul, _div, _modulo).
        if let Some(mm) = MetaMethod::from_arith_op(op) {
            if let Some(func) = self.find_metamethod(lhs, mm) {
                return self.call_value(&func, lhs.clone(), std::slice::from_ref(rhs));
            }
        }

        Err(VmError::runtime(format!(
            "arith op {} between '{}' and '{}'",
            op as char,
            lhs.raw_type_name(),
            rhs.raw_type_name()
        )))
    }

    /// Prepares and pushes a frame (or executes immediately for native/constructor/generator).
    ///
    /// Returns `Ok(Some(value))` when the call completed synchronously (native function,
    /// generator creation, class instantiation, or `_call` metamethod), or `Ok(None)` when a
    /// new bytecode [`CallFrame`] was pushed for the VM loop to run.
    fn invoke_callable(
        &mut self,
        callee: &Value,
        args_base: usize,
        nparams: usize,
        out_target: Option<u8>,
        is_root: bool,
    ) -> Result<Option<Value>, VmError> {
        match callee {
            Value::Closure(closure) => {
                self.start_closure(Rc::clone(closure), args_base, nparams, out_target, is_root)
            }
            Value::NativeClosure(nc) => {
                if let Some(env) = &nc.env {
                    self.stack[args_base] = env.real_val();
                }
                let func = Rc::clone(&nc.func);
                let result = func(self, NativeArgs::new(args_base, nparams))?;
                if let Some(deferred) = self.pending_deferred_call.take() {
                    let total = 1 + deferred.args.len();
                    let next_base = self
                        .frames
                        .last()
                        .map_or(args_base, |f| f.top)
                        .max(args_base);
                    self.ensure_stack(next_base + total)?;
                    self.stack[next_base] = deferred.this_val;
                    for (i, a) in deferred.args.into_iter().enumerate() {
                        self.stack[next_base + 1 + i] = a;
                    }
                    return self.invoke_callable(
                        &deferred.callee,
                        next_base,
                        total,
                        out_target,
                        is_root,
                    );
                }
                Ok(Some(result))
            }
            Value::Class(cls) => {
                let inst = SqClass::create_instance(cls);
                let inst_val = Value::Instance(Rc::clone(&inst));
                let ctor = cls.borrow().get_str("constructor");
                if let Some(ctor_val) = ctor {
                    if let Value::Closure(closure) = ctor_val {
                        if !closure.proto.is_generator {
                            self.stack[args_base] = inst_val.clone();
                            let pushed = self
                                .start_closure(closure, args_base, nparams, out_target, is_root)?;
                            if pushed.is_none() {
                                if let Some(frame) = self.frames.last_mut() {
                                    frame.return_override = Some(inst_val);
                                }
                                return Ok(None);
                            }
                            return Ok(Some(inst_val));
                        }
                        let pos_args = self.stack[args_base + 1..args_base + nparams].to_vec();
                        self.call_value(&Value::Closure(closure), inst_val.clone(), &pos_args)?;
                    } else {
                        let pos_args = self.stack[args_base + 1..args_base + nparams].to_vec();
                        self.call_value(&ctor_val, inst_val.clone(), &pos_args)?;
                    }
                }
                Ok(Some(inst_val))
            }
            Value::Table(_) | Value::Instance(_) => {
                if let Some(mm) = self.find_metamethod(callee, MetaMethod::Call) {
                    // Squirrel 2.2.4 `_call(original_this, args...)` with `this = callee`.
                    // Invoke directly through the VM frame stack so `_call` can suspend cleanly.
                    let total = 1 + nparams;
                    let next_base = self
                        .frames
                        .last()
                        .map_or(args_base, |f| f.top)
                        .max(args_base + nparams);
                    self.ensure_stack(next_base + total)?;
                    self.stack[next_base] = callee.clone();
                    for i in 0..nparams {
                        self.stack[next_base + 1 + i] = self.stack[args_base + i].clone();
                    }
                    self.invoke_callable(&mm, next_base, total, out_target, is_root)
                } else {
                    Err(VmError::runtime(format!(
                        "attempt to call '{}'",
                        callee.raw_type_name()
                    )))
                }
            }
            _ => Err(VmError::runtime(format!(
                "attempt to call '{}'",
                callee.raw_type_name()
            ))),
        }
    }

    fn start_closure(
        &mut self,
        closure: ClosureRef,
        args_base: usize,
        nparams: usize,
        out_target: Option<u8>,
        is_root: bool,
    ) -> Result<Option<Value>, VmError> {
        self.check_call_depth()?;

        if let Some(env) = &closure.env {
            self.stack[args_base] = env.real_val();
        }

        let proto = &closure.proto;
        let n_formal = proto.parameters.len();
        let n_defaults = closure.default_params.len();
        let min_params = n_formal.saturating_sub(n_defaults);

        let vargs = if proto.var_params {
            if nparams < min_params {
                return Err(VmError::runtime(format!(
                    "wrong number of parameters (expected at least {min_params}, got {nparams})"
                )));
            }
            if nparams > n_formal {
                self.stack[args_base + n_formal..args_base + nparams].to_vec()
            } else {
                Vec::new()
            }
        } else {
            if nparams < min_params || nparams > n_formal {
                return Err(VmError::runtime(format!(
                    "wrong number of parameters (expected {min_params}..={n_formal}, got {nparams})"
                )));
            }
            Vec::new()
        };

        let frame_size = (proto.stack_size as usize).max(n_formal).max(1);
        let top = args_base + frame_size;
        self.ensure_stack(top)?;

        // Fill missing defaulted parameters.
        if nparams < n_formal {
            let missing = n_formal - nparams;
            let def_start = n_defaults - missing;
            for i in 0..missing {
                self.stack[args_base + nparams + i] = closure.default_params[def_start + i].clone();
            }
        }
        // Clear local registers beyond formal parameters.
        for slot in &mut self.stack[args_base + n_formal..top] {
            *slot = Value::Null;
        }

        if proto.is_generator {
            let gen_stack = self.stack[args_base..top].to_vec();
            let generator = SqGenerator::new(closure, gen_stack, vargs);
            return Ok(Some(Value::Generator(generator)));
        }

        self.frames.push(CallFrame {
            closure,
            pc: 0,
            base: args_base,
            top,
            out_target,
            is_root,
            generator: None,
            vargs,
            etraps: 0,
            return_override: None,
        });
        Ok(None)
    }

    fn push_generator_frame(
        &mut self,
        generator: &GeneratorRef,
        out_target: Option<u8>,
        is_root: bool,
        resume_val: Option<Value>,
    ) -> Result<(), VmError> {
        self.check_call_depth()?;
        let (closure, saved_stack, vargs, pc, saved_traps, yield_target, started) = {
            let mut g = generator.borrow_mut();
            match g.state {
                GeneratorState::Dead => return Err(VmError::runtime("resuming dead generator")),
                GeneratorState::Running => {
                    return Err(VmError::runtime("cannot resume a running generator"));
                }
                GeneratorState::Suspended => {}
            }
            g.state = GeneratorState::Running;
            let started = g.started;
            g.started = true;
            (
                Rc::clone(&g.closure),
                std::mem::take(&mut g.stack),
                std::mem::take(&mut g.vargs),
                g.pc,
                std::mem::take(&mut g.traps),
                g.yield_target.take(),
                started,
            )
        };

        let base = if is_root {
            self.stack.len()
        } else {
            self.frames.last().map_or(self.stack.len(), |f| f.top)
        };
        let top = base + saved_stack.len();
        self.ensure_stack(top)?;
        for (i, val) in saved_stack.into_iter().enumerate() {
            self.stack[base + i] = val;
        }
        if started {
            if let (Some(reg), Some(val)) = (yield_target, resume_val) {
                let slot = base + usize::from(reg);
                if slot < top {
                    self.stack[slot] = val;
                }
            }
        }

        let frame_index = self.frames.len();
        let etraps = saved_traps.len();
        for st in saved_traps {
            self.traps.push(TrapEntry {
                frame_index,
                target_reg: st.target_reg,
                catch_pc: st.catch_pc,
            });
        }

        self.frames.push(CallFrame {
            closure,
            pc,
            base,
            top,
            out_target,
            is_root,
            generator: Some(Rc::clone(generator)),
            vargs,
            etraps,
            return_override: None,
        });
        Ok(())
    }

    /// Main bytecode execution loop. Handles all 61 opcodes and exception unwinding.
    fn execute_loop(&mut self, root_frame_idx: usize) -> Result<ExecOutcome, VmError> {
        self.running_depth += 1;
        let res = self.execute_loop_inner(root_frame_idx);
        self.running_depth -= 1;
        res
    }

    fn execute_loop_inner(&mut self, root_frame_idx: usize) -> Result<ExecOutcome, VmError> {
        loop {
            match self.step_instruction() {
                Ok(StepSignal::Continue) => {}
                Ok(StepSignal::Returned(val)) => return Ok(ExecOutcome::Returned(val)),
                Ok(StepSignal::Suspended(val)) => return Ok(ExecOutcome::Suspended(val)),
                Err(err) => {
                    let thrown = self.last_error_value.take().unwrap_or_else(|| {
                        let tr = self.capture_trace(root_frame_idx);
                        if let Some(top) = tr.first() {
                            Value::string(&format!("{err} at {top}"))
                        } else {
                            Value::string(&err.to_string())
                        }
                    });
                    if !self.try_unwind_to_trap(root_frame_idx, thrown.clone()) {
                        let trace = self.capture_trace(root_frame_idx);
                        self.unwind_all(root_frame_idx);
                        // Invoke user error handler if set (never recursive).
                        if let Some(handler) = self.error_handler.clone() {
                            self.error_handler = None;
                            let _ = self.call_value(
                                &handler,
                                Value::Null,
                                std::slice::from_ref(&thrown),
                            );
                            self.error_handler = Some(handler);
                        }
                        self.last_error_value = Some(thrown);
                        let msg = match err {
                            VmError::Runtime { message, .. } => message,
                            other => other.to_string(),
                        };
                        return Err(VmError::with_trace(msg, trace));
                    }
                }
            }
        }
    }

    fn try_unwind_to_trap(&mut self, root_frame_idx: usize, thrown: Value) -> bool {
        let Some(trap) = self.traps.last().copied() else {
            return false;
        };
        if trap.frame_index < root_frame_idx {
            return false;
        }
        self.traps.pop();

        // Pop frames above the catching frame, marking unwound generators dead.
        while self.frames.len() > trap.frame_index + 1 {
            if let Some(frame) = self.frames.pop() {
                if let Some(generator) = frame.generator {
                    let mut g = generator.borrow_mut();
                    g.state = GeneratorState::Dead;
                    g.stack.clear();
                    g.traps.clear();
                }
                for _ in 0..frame.etraps {
                    self.traps.pop();
                }
            }
        }

        if let Some(frame) = self.frames.last_mut() {
            frame.etraps = frame.etraps.saturating_sub(1);
            frame.pc = trap.catch_pc;
            let dst = frame.base + usize::from(trap.target_reg);
            if dst < self.stack.len() {
                self.stack[dst] = thrown;
            }
            return true;
        }
        false
    }

    fn unwind_all(&mut self, root_frame_idx: usize) {
        while self.frames.len() > root_frame_idx {
            if let Some(frame) = self.frames.pop() {
                if let Some(generator) = frame.generator {
                    let mut g = generator.borrow_mut();
                    g.state = GeneratorState::Dead;
                    g.stack.clear();
                    g.traps.clear();
                }
                for _ in 0..frame.etraps {
                    self.traps.pop();
                }
            }
        }
    }

    #[inline]
    fn step_instruction(&mut self) -> Result<StepSignal, VmError> {
        let frame_idx = self.frames.len() - 1;
        let (base, ins) = {
            let frame = &mut self.frames[frame_idx];
            let ins = *frame
                .closure
                .proto
                .instructions
                .get(frame.pc)
                .ok_or_else(|| VmError::runtime("instruction pointer out of bounds"))?;
            frame.pc += 1;
            (frame.base, ins)
        };

        match ins.op {
            Opcode::Line => {}

            Opcode::Load => {
                let lit = self.frames[frame_idx]
                    .closure
                    .proto
                    .literals
                    .get(ins.arg1 as usize)
                    .ok_or_else(|| VmError::runtime("literal index out of bounds"))?;
                self.stack[base + usize::from(ins.arg0)] = Value::from_literal(lit);
            }

            Opcode::LoadInt => {
                self.stack[base + usize::from(ins.arg0)] = Value::Int(ins.arg1);
            }

            Opcode::LoadFloat => {
                self.stack[base + usize::from(ins.arg0)] = Value::Float(ins.arg1_f32());
            }

            Opcode::DLoad => {
                let proto = &self.frames[frame_idx].closure.proto;
                let v1 = Value::from_literal(
                    proto
                        .literals
                        .get(ins.arg1 as usize)
                        .ok_or_else(|| VmError::runtime("literal index out of bounds"))?,
                );
                let v2 = Value::from_literal(
                    proto
                        .literals
                        .get(usize::from(ins.arg3))
                        .ok_or_else(|| VmError::runtime("literal index out of bounds"))?,
                );
                self.stack[base + usize::from(ins.arg0)] = v1;
                self.stack[base + usize::from(ins.arg2)] = v2;
            }

            Opcode::Move => {
                let src = self.stack[base + ins.arg1 as usize].clone();
                self.stack[base + usize::from(ins.arg0)] = src;
            }

            Opcode::DMove => {
                let v1 = self.stack[base + ins.arg1 as usize].clone();
                let v2 = self.stack[base + usize::from(ins.arg3)].clone();
                self.stack[base + usize::from(ins.arg0)] = v1;
                self.stack[base + usize::from(ins.arg2)] = v2;
            }

            Opcode::LoadNulls => {
                let start = base + usize::from(ins.arg0);
                let count = ins.arg1.max(0) as usize;
                for slot in &mut self.stack[start..start + count] {
                    *slot = Value::Null;
                }
            }

            Opcode::LoadRootTable => {
                let root = self.frames[frame_idx]
                    .closure
                    .root
                    .as_ref()
                    .map_or_else(|| Rc::clone(&self.root_table), Rc::clone);
                self.stack[base + usize::from(ins.arg0)] = Value::Table(root);
            }

            Opcode::LoadBool => {
                self.stack[base + usize::from(ins.arg0)] = Value::Bool(ins.arg1 != 0);
            }

            Opcode::LoadFreeVar => {
                let val = self.frames[frame_idx]
                    .closure
                    .outer_values
                    .get(ins.arg1 as usize)
                    .ok_or_else(|| VmError::runtime("outer value index out of bounds"))?
                    .clone();
                self.stack[base + usize::from(ins.arg0)] = val;
            }

            Opcode::Vargc => {
                let n = self.frames[frame_idx].vargs.len() as i32;
                self.stack[base + usize::from(ins.arg0)] = Value::Int(n);
            }

            Opcode::GetVargv => {
                if !self.frames[frame_idx].closure.proto.var_params {
                    return Err(VmError::runtime("the function doesn't have var args"));
                }
                let key = &self.stack[base + ins.arg1 as usize];
                let idx = key.as_int().ok_or_else(|| {
                    VmError::runtime(format!("indexing 'vargv' with {}", key.raw_type_name()))
                })?;
                let vargs = &self.frames[frame_idx].vargs;
                if idx < 0 || (idx as usize) >= vargs.len() {
                    return Err(VmError::runtime("vargv index out of bounds"));
                }
                let val = vargs[idx as usize].clone();
                self.stack[base + usize::from(ins.arg0)] = val;
            }

            Opcode::NewTable => {
                let cap = ins.arg1.max(0) as usize;
                self.stack[base + usize::from(ins.arg0)] =
                    Value::Table(Table::with_capacity_ref(cap));
            }

            Opcode::NewArray => {
                let cap = ins.arg1.max(0) as usize;
                self.stack[base + usize::from(ins.arg0)] =
                    Value::Array(Rc::new(RefCell::new(Vec::with_capacity(cap))));
            }

            Opcode::AppendArray => {
                let val = if ins.arg3 != 0 {
                    let lit = self.frames[frame_idx]
                        .closure
                        .proto
                        .literals
                        .get(ins.arg1 as usize)
                        .ok_or_else(|| VmError::runtime("literal index out of bounds"))?;
                    Value::from_literal(lit)
                } else {
                    self.stack[base + ins.arg1 as usize].clone()
                };
                let arr = self.stack[base + usize::from(ins.arg0)]
                    .as_array()
                    .ok_or_else(|| VmError::runtime("APPENDARRAY target is not an array"))?;
                arr.borrow_mut().push(val);
            }

            Opcode::GetK => {
                let key = Value::from_literal(
                    self.frames[frame_idx]
                        .closure
                        .proto
                        .literals
                        .get(ins.arg1 as usize)
                        .ok_or_else(|| VmError::runtime("literal index out of bounds"))?,
                );
                let obj = self.stack[base + usize::from(ins.arg2)].clone();
                match self.get_slot(&obj, &key, true)? {
                    LookupOutcome::Found(val) => {
                        self.stack[base + usize::from(ins.arg0)] = val;
                    }
                    LookupOutcome::NotFound => {
                        return Err(VmError::runtime(format!(
                            "the index '{}' does not exist",
                            key.default_to_string()
                        )));
                    }
                }
            }

            Opcode::Get => {
                let obj = self.stack[base + ins.arg1 as usize].clone();
                let key = self.stack[base + usize::from(ins.arg2)].clone();
                // Verified in Squirrel 2.2.4 (`DLOAD` + `OP_GET` on `r0` = `this`):
                // free-variable lookups emitted via `OP_GET` on `r0` fall back to roottable.
                match self.get_slot(&obj, &key, ins.arg1 == 0)? {
                    LookupOutcome::Found(val) => {
                        self.stack[base + usize::from(ins.arg0)] = val;
                    }
                    LookupOutcome::NotFound => {
                        return Err(VmError::runtime(format!(
                            "the index '{}' does not exist",
                            key.default_to_string()
                        )));
                    }
                }
            }

            Opcode::Set => {
                let obj = self.stack[base + ins.arg1 as usize].clone();
                let key = self.stack[base + usize::from(ins.arg2)].clone();
                let val = self.stack[base + usize::from(ins.arg3)].clone();
                self.set_slot_inner(&obj, &key, val.clone(), ins.arg1 == 0)?;
                if ins.arg0 != NO_TARGET {
                    self.stack[base + usize::from(ins.arg0)] = val;
                }
            }

            Opcode::NewSlot => {
                let obj = self.stack[base + ins.arg1 as usize].clone();
                let key = self.stack[base + usize::from(ins.arg2)].clone();
                let val = self.stack[base + usize::from(ins.arg3)].clone();
                self.new_slot(&obj, key, val.clone(), false)?;
                if ins.arg0 != NO_TARGET {
                    self.stack[base + usize::from(ins.arg0)] = val;
                }
            }

            Opcode::NewSlotA => {
                let flags = ins.arg0;
                let has_attrs = (flags & NEW_SLOT_ATTRIBUTES_FLAG) != 0;
                let is_static = (flags & NEW_SLOT_STATIC_FLAG) != 0;
                let obj = self.stack[base + ins.arg1 as usize].clone();
                let key = self.stack[base + usize::from(ins.arg2)].clone();
                let val = self.stack[base + usize::from(ins.arg3)].clone();
                let attrs = if has_attrs {
                    self.stack[base + usize::from(ins.arg2.wrapping_sub(1))].clone()
                } else {
                    Value::Null
                };

                // Verified at 0x140256330 case 0x3C: if target is a class with `_newmember`, call it.
                if let Value::Class(ref cls) = obj {
                    let mm = cls.borrow().metamethod(MetaMethod::NewMember);
                    if let Some(newmember_fn) = mm {
                        self.call_value(&newmember_fn, obj.clone(), &[key, val, attrs])?;
                        return Ok(StepSignal::Continue);
                    }
                }

                self.new_slot(&obj, key.clone(), val, is_static)?;
                if has_attrs {
                    if let Value::Class(ref cls) = obj {
                        cls.borrow_mut().set_attributes(&key, attrs);
                    }
                }
            }

            Opcode::Delete => {
                let obj = self.stack[base + ins.arg1 as usize].clone();
                let key = self.stack[base + usize::from(ins.arg2)].clone();
                let removed = self.delete_slot(&obj, &key)?;
                if ins.arg0 != NO_TARGET {
                    self.stack[base + usize::from(ins.arg0)] = removed;
                }
            }

            Opcode::PrepCall | Opcode::PrepCallK => {
                let key = if ins.op == Opcode::PrepCallK {
                    Value::from_literal(
                        self.frames[frame_idx]
                            .closure
                            .proto
                            .literals
                            .get(ins.arg1 as usize)
                            .ok_or_else(|| VmError::runtime("literal index out of bounds"))?,
                    )
                } else {
                    self.stack[base + ins.arg1 as usize].clone()
                };
                let obj = self.stack[base + usize::from(ins.arg2)].clone();
                match self.get_slot(&obj, &key, true)? {
                    LookupOutcome::Found(func) => {
                        // Verified at 0x140256330 L839: calling a member on a Class keeps current `this`
                        // (so `base.constructor()` receives the derived instance as `this`).
                        let out_this = if matches!(obj, Value::Class(_)) {
                            self.stack[base].clone()
                        } else {
                            obj
                        };
                        self.stack[base + usize::from(ins.arg3)] = out_this;
                        self.stack[base + usize::from(ins.arg0)] = func;
                    }
                    LookupOutcome::NotFound => {
                        // Verified at 0x140256330 L882-901: fall back to class default delegate with `this = class`.
                        if matches!(obj, Value::Class(_)) {
                            if let Some(func) = self.delegates.class.borrow().raw_get(&key) {
                                self.stack[base + usize::from(ins.arg3)] = obj;
                                self.stack[base + usize::from(ins.arg0)] = func;
                                return Ok(StepSignal::Continue);
                            }
                        }
                        return Err(VmError::runtime(format!(
                            "the index '{}' does not exist",
                            key.default_to_string()
                        )));
                    }
                }
            }

            Opcode::Call => {
                let out_target = if ins.arg0 == NO_TARGET {
                    None
                } else {
                    Some(ins.arg0)
                };
                let callee = self.stack[base + ins.arg1 as usize].clone();
                let args_base = base + usize::from(ins.arg2);
                let nparams = usize::from(ins.arg3);

                if let Some(result) =
                    self.invoke_callable(&callee, args_base, nparams, out_target, false)?
                {
                    if let Some(suspend_val) = self.pending_suspend.take() {
                        self.suspended_out_target = out_target;
                        return Ok(StepSignal::Suspended(suspend_val));
                    }
                    if let Some(dst) = out_target {
                        self.stack[base + usize::from(dst)] = result;
                    }
                }
            }

            Opcode::TailCall => {
                let callee = self.stack[base + ins.arg1 as usize].clone();
                let src_base = base + usize::from(ins.arg2);
                let nparams = usize::from(ins.arg3);

                // Fast in-place tail call for non-generator bytecode closures (0x140256330 case 5).
                if let Value::Closure(closure) = &callee {
                    if !closure.proto.is_generator && self.frames[frame_idx].etraps == 0 {
                        let closure = Rc::clone(closure);
                        let proto = &closure.proto;
                        let n_formal = proto.parameters.len();
                        let n_defaults = closure.default_params.len();
                        let min_params = n_formal.saturating_sub(n_defaults);

                        if proto.var_params {
                            if nparams < min_params {
                                return Err(VmError::runtime("wrong number of parameters"));
                            }
                        } else if nparams < min_params || nparams > n_formal {
                            return Err(VmError::runtime("wrong number of parameters"));
                        }

                        // Move arguments down to `base` (always safe because src_base >= base).
                        for i in 0..nparams {
                            let val = self.stack[src_base + i].clone();
                            self.stack[base + i] = val;
                        }
                        if let Some(env) = &closure.env {
                            self.stack[base] = env.real_val();
                        }

                        let vargs = if proto.var_params && nparams > n_formal {
                            self.stack[base + n_formal..base + nparams].to_vec()
                        } else {
                            Vec::new()
                        };

                        let frame_size = (proto.stack_size as usize).max(n_formal).max(1);
                        let new_top = base + frame_size;
                        self.ensure_stack(new_top)?;

                        if nparams < n_formal {
                            let missing = n_formal - nparams;
                            let def_start = n_defaults - missing;
                            for i in 0..missing {
                                self.stack[base + nparams + i] =
                                    closure.default_params[def_start + i].clone();
                            }
                        }
                        for slot in &mut self.stack[base + n_formal..new_top] {
                            *slot = Value::Null;
                        }

                        let frame = &mut self.frames[frame_idx];
                        frame.closure = closure;
                        frame.pc = 0;
                        frame.top = new_top;
                        frame.vargs = vargs;
                        return Ok(StepSignal::Continue);
                    }
                }

                // Fallback for native closures, classes, generators, or framed tailcalls.
                let frame = self
                    .frames
                    .pop()
                    .ok_or_else(|| VmError::runtime("empty call stack"))?;
                if let Some(generator) = frame.generator {
                    generator.borrow_mut().state = GeneratorState::Dead;
                }
                for _ in 0..frame.etraps {
                    self.traps.pop();
                }

                let res = self.invoke_callable(
                    &callee,
                    src_base,
                    nparams,
                    frame.out_target,
                    frame.is_root,
                )?;
                if let Some(val) = res {
                    let effective = frame.return_override.clone().unwrap_or(val);
                    if let Some(suspend_val) = self.pending_suspend.take() {
                        self.suspended_out_target = frame.out_target;
                        self.suspended_return_override = frame.return_override;
                        return Ok(StepSignal::Suspended(suspend_val));
                    }
                    if frame.is_root {
                        return Ok(StepSignal::Returned(effective));
                    }
                    if let (Some(dst), Some(caller)) = (frame.out_target, self.frames.last()) {
                        self.stack[caller.base + usize::from(dst)] = effective;
                    }
                } else if let Some(ret_ov) = frame.return_override {
                    if let Some(new_frame) = self.frames.last_mut() {
                        new_frame.return_override = Some(ret_ov);
                    }
                }
            }

            Opcode::Return => {
                let retval = if ins.arg0 == NO_TARGET {
                    Value::Null
                } else {
                    self.stack[base + ins.arg1 as usize].clone()
                };
                let frame = self
                    .frames
                    .pop()
                    .ok_or_else(|| VmError::runtime("empty call stack"))?;
                let retval = frame.return_override.unwrap_or(retval);
                for _ in 0..frame.etraps {
                    self.traps.pop();
                }
                if let Some(generator) = frame.generator {
                    let mut g = generator.borrow_mut();
                    g.state = GeneratorState::Dead;
                    g.stack.clear();
                    g.traps.clear();
                }
                if frame.is_root {
                    return Ok(StepSignal::Returned(retval));
                }
                if let (Some(dst), Some(caller)) = (frame.out_target, self.frames.last()) {
                    self.stack[caller.base + usize::from(dst)] = retval;
                }
            }

            Opcode::Eq | Opcode::Ne => {
                let rhs = if ins.arg3 != 0 {
                    Value::from_literal(
                        self.frames[frame_idx]
                            .closure
                            .proto
                            .literals
                            .get(ins.arg1 as usize)
                            .ok_or_else(|| VmError::runtime("literal index out of bounds"))?,
                    )
                } else {
                    self.stack[base + ins.arg1 as usize].clone()
                };
                let lhs = &self.stack[base + usize::from(ins.arg2)];
                let eq = lhs.sq_eq(&rhs);
                let res = if ins.op == Opcode::Eq { eq } else { !eq };
                self.stack[base + usize::from(ins.arg0)] = Value::Bool(res);
            }

            Opcode::Arith => {
                let lhs = self.stack[base + usize::from(ins.arg2)].clone();
                let rhs = self.stack[base + ins.arg1 as usize].clone();
                let res = self.arith_op(ins.arg3, &lhs, &rhs)?;
                self.stack[base + usize::from(ins.arg0)] = res;
            }

            Opcode::Bitw => {
                let lhs = &self.stack[base + usize::from(ins.arg2)];
                let rhs = &self.stack[base + ins.arg1 as usize];
                let (Value::Int(a), Value::Int(b)) = (lhs, rhs) else {
                    return Err(VmError::runtime(format!(
                        "bitwise op between '{}' and '{}'",
                        lhs.raw_type_name(),
                        rhs.raw_type_name()
                    )));
                };
                let op = BitwiseOp::from_u8(ins.arg3)
                    .ok_or_else(|| VmError::runtime("invalid bitwise operator"))?;
                let res = match op {
                    BitwiseOp::And => a & b,
                    BitwiseOp::Or => a | b,
                    BitwiseOp::Xor => a ^ b,
                    BitwiseOp::ShiftL => a.wrapping_shl(*b as u32),
                    BitwiseOp::ShiftR => a.wrapping_shr(*b as u32),
                    BitwiseOp::UShiftR => ((*a as u32).wrapping_shr(*b as u32)) as i32,
                };
                self.stack[base + usize::from(ins.arg0)] = Value::Int(res);
            }

            Opcode::Jmp => {
                let frame = &mut self.frames[frame_idx];
                frame.pc = (frame.pc as isize + ins.arg1 as isize) as usize;
            }

            Opcode::Jnz => {
                if !self.stack[base + usize::from(ins.arg0)].is_false() {
                    let frame = &mut self.frames[frame_idx];
                    frame.pc = (frame.pc as isize + ins.arg1 as isize) as usize;
                }
            }

            Opcode::Jz => {
                if self.stack[base + usize::from(ins.arg0)].is_false() {
                    let frame = &mut self.frames[frame_idx];
                    frame.pc = (frame.pc as isize + ins.arg1 as isize) as usize;
                }
            }

            Opcode::And => {
                let lhs = self.stack[base + usize::from(ins.arg2)].clone();
                if lhs.is_false() {
                    self.stack[base + usize::from(ins.arg0)] = lhs;
                    let frame = &mut self.frames[frame_idx];
                    frame.pc = (frame.pc as isize + ins.arg1 as isize) as usize;
                }
            }

            Opcode::Or => {
                let lhs = self.stack[base + usize::from(ins.arg2)].clone();
                if !lhs.is_false() {
                    self.stack[base + usize::from(ins.arg0)] = lhs;
                    let frame = &mut self.frames[frame_idx];
                    frame.pc = (frame.pc as isize + ins.arg1 as isize) as usize;
                }
            }

            Opcode::Neg => {
                let src = self.stack[base + ins.arg1 as usize].clone();
                let res = match src {
                    Value::Int(i) => Value::Int(i.wrapping_neg()),
                    Value::Float(f) => Value::Float(-f),
                    Value::Table(_) | Value::Instance(_) => {
                        if let Some(mm) = self.find_metamethod(&src, MetaMethod::Unm) {
                            self.call_value(&mm, src, &[])?
                        } else {
                            return Err(VmError::runtime(format!(
                                "attempt to negate a {}",
                                src.raw_type_name()
                            )));
                        }
                    }
                    _ => {
                        return Err(VmError::runtime(format!(
                            "attempt to negate a {}",
                            src.raw_type_name()
                        )));
                    }
                };
                self.stack[base + usize::from(ins.arg0)] = res;
            }

            Opcode::Not => {
                let is_f = self.stack[base + ins.arg1 as usize].is_false();
                self.stack[base + usize::from(ins.arg0)] = Value::Bool(is_f);
            }

            Opcode::BwNot => {
                let src = &self.stack[base + ins.arg1 as usize];
                let Value::Int(i) = *src else {
                    return Err(VmError::runtime(format!(
                        "attempt to perform a bitwise op on a {}",
                        src.raw_type_name()
                    )));
                };
                self.stack[base + usize::from(ins.arg0)] = Value::Int(!i);
            }

            Opcode::Cmp => {
                let lhs = self.stack[base + usize::from(ins.arg2)].clone();
                let rhs = self.stack[base + ins.arg1 as usize].clone();
                let ord = self.compare_values(&lhs, &rhs)?;
                let op = CmpOp::from_u8(ins.arg3)
                    .ok_or_else(|| VmError::runtime("invalid comparison operator"))?;
                let res = match op {
                    CmpOp::Gt => ord > 0,
                    CmpOp::Ge => ord >= 0,
                    CmpOp::Lt => ord < 0,
                    CmpOp::Le => ord <= 0,
                };
                self.stack[base + usize::from(ins.arg0)] = Value::Bool(res);
            }

            Opcode::Exists => {
                let container = self.stack[base + ins.arg1 as usize].clone();
                let key = self.stack[base + usize::from(ins.arg2)].clone();
                let exists = self.slot_exists(&container, &key)?;
                self.stack[base + usize::from(ins.arg0)] = Value::Bool(exists);
            }

            Opcode::InstanceOf => {
                let rhs = &self.stack[base + ins.arg1 as usize];
                let lhs = &self.stack[base + usize::from(ins.arg2)];
                let is_inst = match (lhs, rhs) {
                    (Value::Instance(inst), Value::Class(cls)) => {
                        class_is_subclass_of(&inst.borrow().class, cls)
                    }
                    _ => false,
                };
                self.stack[base + usize::from(ins.arg0)] = Value::Bool(is_inst);
            }

            Opcode::GetParent => {
                let src = &self.stack[base + ins.arg1 as usize];
                let parent = match src {
                    Value::Class(c) => c
                        .borrow()
                        .base
                        .as_ref()
                        .map_or(Value::Null, |b| Value::Class(Rc::clone(b))),
                    Value::Table(t) => t.borrow().delegate().map_or(Value::Null, Value::Table),
                    _ => {
                        return Err(VmError::runtime(format!(
                            "the {} type doesn't have a parent slot",
                            src.raw_type_name()
                        )));
                    }
                };
                self.stack[base + usize::from(ins.arg0)] = parent;
            }

            Opcode::CompArith => {
                // Verified at 0x140256330 case 0x22: obj = arg1 >> 16, val = arg1 & 0xFFFF, key = arg2
                let obj_reg = ((ins.arg1 as u32) >> 16) as usize;
                let val_reg = ((ins.arg1 as u32) & 0xFFFF) as usize;
                let obj = self.stack[base + obj_reg].clone();
                let key = self.stack[base + usize::from(ins.arg2)].clone();
                let rhs = self.stack[base + val_reg].clone();
                let cur = match self.get_slot(&obj, &key, true)? {
                    LookupOutcome::Found(v) => v,
                    LookupOutcome::NotFound => {
                        return Err(VmError::runtime(format!(
                            "the index '{}' does not exist",
                            key.default_to_string()
                        )));
                    }
                };
                let res = self.arith_op(ins.arg3, &cur, &rhs)?;
                self.set_slot(&obj, &key, res.clone())?;
                self.stack[base + usize::from(ins.arg0)] = res;
            }

            Opcode::CompArithL => {
                let lhs = self.stack[base + ins.arg1 as usize].clone();
                let rhs = self.stack[base + usize::from(ins.arg2)].clone();
                let res = self.arith_op(ins.arg3, &lhs, &rhs)?;
                self.stack[base + ins.arg1 as usize] = res.clone();
                self.stack[base + usize::from(ins.arg0)] = res;
            }

            Opcode::Inc | Opcode::PInc => {
                let obj = self.stack[base + ins.arg1 as usize].clone();
                let key = self.stack[base + usize::from(ins.arg2)].clone();
                let delta = Value::Int(i32::from(ins.arg3_i8()));
                let cur = match self.get_slot(&obj, &key, true)? {
                    LookupOutcome::Found(v) => v,
                    LookupOutcome::NotFound => {
                        return Err(VmError::runtime(format!(
                            "the index '{}' does not exist",
                            key.default_to_string()
                        )));
                    }
                };
                let res = self.arith_op(b'+', &cur, &delta)?;
                self.set_slot(&obj, &key, res.clone())?;
                self.stack[base + usize::from(ins.arg0)] =
                    if ins.op == Opcode::PInc { cur } else { res };
            }

            Opcode::IncL | Opcode::PIncL => {
                let cur = self.stack[base + ins.arg1 as usize].clone();
                let delta = Value::Int(i32::from(ins.arg3_i8()));
                let res = self.arith_op(b'+', &cur, &delta)?;
                self.stack[base + ins.arg1 as usize] = res.clone();
                self.stack[base + usize::from(ins.arg0)] =
                    if ins.op == Opcode::PIncL { cur } else { res };
            }

            Opcode::Closure => {
                // Verified at 0x1402549a0: captures outer_values and default_params by value.
                let (child_proto, parent_closure) = {
                    let cur = &self.frames[frame_idx].closure;
                    let child =
                        Rc::clone(cur.proto.functions.get(ins.arg1 as usize).ok_or_else(|| {
                            VmError::runtime("nested function index out of bounds")
                        })?);
                    (child, Rc::clone(cur))
                };

                let mut captured_outers = Vec::with_capacity(child_proto.outer_values.len());
                for ov in &child_proto.outer_values {
                    let val = match ov.var_type {
                        OuterVarType::Local => {
                            let idx =
                                ov.src.as_int().ok_or_else(|| {
                                    VmError::runtime("invalid local outer var index")
                                })? as usize;
                            self.stack[base + idx].clone()
                        }
                        OuterVarType::Symbol => {
                            let key = Value::from_literal(&ov.src);
                            let this_val = self.stack[base].clone();
                            match self.get_slot(&this_val, &key, true)? {
                                LookupOutcome::Found(v) => v,
                                LookupOutcome::NotFound => {
                                    return Err(VmError::runtime(format!(
                                        "the index '{}' does not exist",
                                        key.default_to_string()
                                    )));
                                }
                            }
                        }
                        OuterVarType::Outer => {
                            let idx = ov
                                .src
                                .as_int()
                                .ok_or_else(|| VmError::runtime("invalid outer var index"))?
                                as usize;
                            parent_closure
                                .outer_values
                                .get(idx)
                                .ok_or_else(|| VmError::runtime("parent outer var out of bounds"))?
                                .clone()
                        }
                    };
                    captured_outers.push(val);
                }

                let mut captured_defaults = Vec::with_capacity(child_proto.default_params.len());
                for &slot_off in &child_proto.default_params {
                    captured_defaults.push(self.stack[base + slot_off as usize].clone());
                }

                let closure = Rc::new(Closure {
                    proto: child_proto,
                    env: None,
                    outer_values: captured_outers.into_boxed_slice(),
                    default_params: captured_defaults.into_boxed_slice(),
                    root: parent_closure.root.as_ref().map(Rc::clone),
                });
                self.stack[base + usize::from(ins.arg0)] = Value::Closure(closure);
            }

            Opcode::Yield => {
                // Verified at 0x140256330 case 0x31 and 0x14025bac0 (SQVM::Return).
                let frame = self
                    .frames
                    .pop()
                    .ok_or_else(|| VmError::runtime("empty call stack"))?;
                let Some(generator) = frame.generator else {
                    self.frames.push(frame);
                    return Err(VmError::runtime("trying to yield a non-generator function"));
                };

                let yielded_val = if ins.arg0 == NO_TARGET {
                    Value::Null
                } else {
                    self.stack[base + ins.arg1 as usize].clone()
                };

                // Save active traps belonging to this generator frame.
                let mut saved_traps = Vec::with_capacity(frame.etraps);
                for _ in 0..frame.etraps {
                    if let Some(t) = self.traps.pop() {
                        saved_traps.push(SavedTrap {
                            stack_offset: 0,
                            target_reg: t.target_reg,
                            catch_pc: t.catch_pc,
                        });
                    }
                }
                saved_traps.reverse();

                {
                    let mut g = generator.borrow_mut();
                    g.state = GeneratorState::Suspended;
                    g.pc = frame.pc;
                    g.stack = self.stack[frame.base..frame.top].to_vec();
                    g.vargs = frame.vargs;
                    g.traps = saved_traps;
                    g.yield_target = if ins.arg0 == NO_TARGET {
                        None
                    } else {
                        Some(ins.arg0)
                    };
                }

                if frame.is_root {
                    return Ok(StepSignal::Returned(yielded_val));
                }
                if let (Some(dst), Some(caller)) = (frame.out_target, self.frames.last()) {
                    self.stack[caller.base + usize::from(dst)] = yielded_val;
                }
            }

            Opcode::Resume => {
                let dst = if ins.arg0 == NO_TARGET {
                    None
                } else {
                    Some(ins.arg0)
                };
                let target = self.stack[base + ins.arg1 as usize].clone();
                let Value::Generator(generator) = target else {
                    return Err(VmError::runtime(format!(
                        "trying to resume a '{}', only generator can be resumed",
                        target.raw_type_name()
                    )));
                };
                self.push_generator_frame(&generator, dst, false, Some(Value::Null))?;
            }

            Opcode::ForEach => {
                // Verified at 0x140259c40 (SQVM::FOREACH_OP) and 0x140256330 case 0x33.
                // arg0 = container, arg1 = exit_jump_offset, arg2 = key_reg (val = arg2+1, idx = arg2+2)
                let obj = self.stack[base + usize::from(ins.arg0)].clone();
                let key_slot = base + usize::from(ins.arg2);
                let val_slot = base + usize::from(ins.arg2) + 1;
                let idx_slot = base + usize::from(ins.arg2) + 2;
                let cur_idx = self.stack[idx_slot].clone();

                match &obj {
                    Value::Table(tbl) => {
                        let start = cur_idx.as_int().map_or(0usize, |v| v.max(0) as usize);
                        if let Some((next, k, v)) = tbl.borrow().next_entry(start) {
                            self.stack[key_slot] = k;
                            self.stack[val_slot] = v;
                            self.stack[idx_slot] = Value::Int(next as i32);
                            // Skip POSTFOREACH (pc_delta = 1)
                            self.frames[frame_idx].pc += 1;
                        } else {
                            let frame = &mut self.frames[frame_idx];
                            frame.pc = (frame.pc as isize + ins.arg1 as isize) as usize;
                        }
                    }
                    Value::Array(arr) => {
                        let start = cur_idx.as_int().map_or(0usize, |v| v.max(0) as usize);
                        let guard = arr.borrow();
                        if start < guard.len() {
                            self.stack[key_slot] = Value::Int(start as i32);
                            self.stack[val_slot] = guard[start].real_val();
                            self.stack[idx_slot] = Value::Int((start + 1) as i32);
                            self.frames[frame_idx].pc += 1;
                        } else {
                            let frame = &mut self.frames[frame_idx];
                            frame.pc = (frame.pc as isize + ins.arg1 as isize) as usize;
                        }
                    }
                    Value::String(s) => {
                        let start = cur_idx.as_int().map_or(0usize, |v| v.max(0) as usize);
                        let bytes = s.as_bytes();
                        if start < bytes.len() {
                            self.stack[key_slot] = Value::Int(start as i32);
                            self.stack[val_slot] = Value::Int(i32::from(bytes[start] as i8));
                            self.stack[idx_slot] = Value::Int((start + 1) as i32);
                            self.frames[frame_idx].pc += 1;
                        } else {
                            let frame = &mut self.frames[frame_idx];
                            frame.pc = (frame.pc as isize + ins.arg1 as isize) as usize;
                        }
                    }
                    Value::Class(cls) => {
                        let start = cur_idx.as_int().map_or(0usize, |v| v.max(0) as usize);
                        if let Some((next, k, v)) = cls.borrow().next_member(start) {
                            self.stack[key_slot] = k;
                            self.stack[val_slot] = v;
                            self.stack[idx_slot] = Value::Int(next as i32);
                            self.frames[frame_idx].pc += 1;
                        } else {
                            let frame = &mut self.frames[frame_idx];
                            frame.pc = (frame.pc as isize + ins.arg1 as isize) as usize;
                        }
                    }
                    Value::Generator(generator) => {
                        let state = generator.borrow().state;
                        match state {
                            GeneratorState::Dead => {
                                let frame = &mut self.frames[frame_idx];
                                frame.pc = (frame.pc as isize + ins.arg1 as isize) as usize;
                            }
                            GeneratorState::Suspended => {
                                let next_i = match cur_idx {
                                    Value::Int(i) => i + 1,
                                    _ => 0,
                                };
                                self.stack[key_slot] = Value::Int(next_i);
                                self.stack[idx_slot] = Value::Int(next_i);
                                // Resume generator; its yielded value lands in val_slot (arg2 + 1).
                                // pc stays pointing at the immediately following POSTFOREACH!
                                self.push_generator_frame(
                                    generator,
                                    Some(ins.arg2.wrapping_add(1)),
                                    false,
                                    Some(Value::Null),
                                )?;
                            }
                            GeneratorState::Running => {
                                return Err(VmError::runtime("cannot iterate a running generator"));
                            }
                        }
                    }
                    Value::Instance(_) => {
                        if let Some(nexti) = self.find_metamethod(&obj, MetaMethod::NextI) {
                            let next_key = self.call_value(&nexti, obj.clone(), &[cur_idx])?;
                            self.stack[key_slot] = next_key.clone();
                            self.stack[idx_slot] = next_key.clone();
                            if matches!(next_key, Value::Null) {
                                let frame = &mut self.frames[frame_idx];
                                frame.pc = (frame.pc as isize + ins.arg1 as isize) as usize;
                            } else {
                                match self.get_slot(&obj, &next_key, false)? {
                                    LookupOutcome::Found(val) => {
                                        self.stack[val_slot] = val;
                                        self.frames[frame_idx].pc += 1;
                                    }
                                    LookupOutcome::NotFound => {
                                        return Err(VmError::runtime(
                                            "_nexti returned an invalid idx",
                                        ));
                                    }
                                }
                            }
                        } else {
                            return Err(VmError::runtime("cannot iterate instance without _nexti"));
                        }
                    }
                    _ => {
                        return Err(VmError::runtime(format!(
                            "cannot iterate {}",
                            obj.raw_type_name()
                        )));
                    }
                }
            }

            Opcode::PostForEach => {
                // Verified at 0x140256330 case 0x34: if generator is Dead, jump by `arg1 - 1`.
                if let Value::Generator(generator) = &self.stack[base + usize::from(ins.arg0)] {
                    if generator.borrow().state == GeneratorState::Dead {
                        let frame = &mut self.frames[frame_idx];
                        frame.pc = (frame.pc as isize + (ins.arg1 - 1) as isize) as usize;
                    }
                }
            }

            Opcode::Delegate => {
                // Verified at 0x140256330 case 0x35: arg1 = table, arg2 = delegate (table or null), arg0 = dst
                let target = self.stack[base + ins.arg1 as usize].clone();
                let parent = self.stack[base + usize::from(ins.arg2)].clone();
                let Value::Table(tbl) = &target else {
                    return Err(VmError::runtime(format!(
                        "delegating a '{}'",
                        target.raw_type_name()
                    )));
                };
                let del = match parent {
                    Value::Null => None,
                    Value::Table(d) => Some(d),
                    other => {
                        return Err(VmError::runtime(format!(
                            "delegate must be a table or null, got {}",
                            other.raw_type_name()
                        )));
                    }
                };
                tbl.borrow_mut().set_delegate(del);
                self.stack[base + usize::from(ins.arg0)] = target;
            }

            Opcode::Clone => {
                let src = self.stack[base + ins.arg1 as usize].clone();
                let cloned = match &src {
                    Value::Table(t) => {
                        let copy = Rc::new(RefCell::new(t.borrow().shallow_clone()));
                        let copy_val = Value::Table(copy);
                        if let Some(mm) = self.find_metamethod(&copy_val, MetaMethod::Cloned) {
                            self.call_value(&mm, copy_val.clone(), std::slice::from_ref(&src))?;
                        }
                        copy_val
                    }
                    Value::Array(a) => Value::Array(Rc::new(RefCell::new(a.borrow().clone()))),
                    Value::Instance(i) => {
                        let copy = Rc::new(RefCell::new(i.borrow().shallow_clone()));
                        let copy_val = Value::Instance(copy);
                        if let Some(mm) = self.find_metamethod(&copy_val, MetaMethod::Cloned) {
                            self.call_value(&mm, copy_val.clone(), std::slice::from_ref(&src))?;
                        }
                        copy_val
                    }
                    _ => {
                        return Err(VmError::runtime(format!(
                            "cloning a {}",
                            src.raw_type_name()
                        )));
                    }
                };
                self.stack[base + usize::from(ins.arg0)] = cloned;
            }

            Opcode::TypeOf => {
                let src = self.stack[base + ins.arg1 as usize].clone();
                let ty = self.value_typeof(&src)?;
                self.stack[base + usize::from(ins.arg0)] = ty;
            }

            Opcode::PushTrap => {
                let frame = &mut self.frames[frame_idx];
                let catch_pc = (frame.pc as isize + ins.arg1 as isize) as usize;
                frame.etraps += 1;
                self.traps.push(TrapEntry {
                    frame_index: frame_idx,
                    target_reg: ins.arg0,
                    catch_pc,
                });
            }

            Opcode::PopTrap => {
                let count = usize::from(ins.arg0);
                let frame = &mut self.frames[frame_idx];
                for _ in 0..count {
                    self.traps.pop();
                    frame.etraps = frame.etraps.saturating_sub(1);
                }
            }

            Opcode::Throw => {
                let val = self.stack[base + usize::from(ins.arg0)].clone();
                let msg = val.default_to_string();
                self.last_error_value = Some(val);
                return Err(VmError::runtime(msg));
            }

            Opcode::Class => {
                // Verified at 0x140254620: arg1 = base class reg (-1 if none), arg2 = attributes reg (0xFF if none)
                let attrs = if ins.arg2 == NO_TARGET {
                    Value::Null
                } else {
                    self.stack[base + usize::from(ins.arg2)].clone()
                };
                let cls = if ins.arg1 == -1 {
                    SqClass::new(attrs.clone()).into_ref()
                } else {
                    let base_val = self.stack[base + ins.arg1 as usize].clone();
                    let Value::Class(base_cls) = base_val else {
                        return Err(VmError::runtime(format!(
                            "cannot inherit from a {}",
                            base_val.raw_type_name()
                        )));
                    };
                    SqClass::new_derived(base_cls, attrs.clone()).into_ref()
                };

                // Call `_inherited(attributes)` metamethod if inherited from base (0x140254620 L159-194).
                let inherited_mm = cls.borrow().metamethod(MetaMethod::Inherited);
                if let Some(mm) = inherited_mm {
                    self.call_value(&mm, Value::Class(Rc::clone(&cls)), &[attrs])?;
                }
                self.stack[base + usize::from(ins.arg0)] = Value::Class(cls);
            }
        }

        Ok(StepSignal::Continue)
    }
}

impl Default for Vm {
    fn default() -> Self {
        Self::new()
    }
}
