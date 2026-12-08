//! Cooperative Squirrel `Thread` scheduler, `TaskWrapper`, and `Time` classes.
//!
//! Verified against `sgre_steam.exe`:
//! - `Thread` (`0x1402272c0`): `exec`, `exit`, `stop`, `run`, `getCurrentTick`, `getStatus`,
//!   `getExitCode`, `getResult`, `wait`, `cancelWait`, `getPriority`, `setPriority`,
//!   `getStepMode`, `setStepMode`, `step`, `cue`, `getstackinfos`.
//! - Global scheduler functions (`0x140269a00`): `getCurrentTick`, `getDiffTick`,
//!   `getCurrentThread`, `getThreadList`, `fork`, `exec`, `exit`, `system`, `wait`, `notify`,
//!   `execOnBase`, `THREAD_DEFAULT_PRIORITY = 10`, `THREADSTATUS` enum in `consttable`.
//! - Frame tick (`0x14023bce0` -> `0x1402693d0` -> `0x140268100`): advances `currentTick` by
//!   `diffTick` (1 per 60 Hz frame), sorts active threads by ascending `priority`, ticks wait
//!   counters, and resumes ready threads.
//! - `TaskWrapper` (`0x1402941c0`): `getRunning`.
//! - `Time` (`0x1402830f0`): deterministic wall/UTC calendar time object.

use std::cell::RefCell;
use std::rc::Rc;

use m2_squirrel::{
    ClassRef, ExecOutcome, InstanceRef, NativeClassBuilder, SqClass, SqString, Table, ThreadState,
    Value, Vm, VmError,
};

use crate::vfs::Vfs;

/// Default M2LIB thread priority (`THREAD_DEFAULT_PRIORITY`, `0x140269a00`).
pub const THREAD_DEFAULT_PRIORITY: i32 = 10;

/// M2LIB `THREADSTATUS` enumeration values (`consttable.THREADSTATUS`, `0x140269a00`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum ThreadStatus {
    None = 0,
    LoadingFile = 1,
    LoadingFunc = 2,
    Stop = 3,
    Run = 4,
    Wait = 5,
}

/// Unique identifier for a cooperative [`ThreadEntry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ThreadId(pub u64);

/// What a suspended thread is waiting on (`Thread::wait` at `0x1402682c0`).
#[derive(Default)]
struct WaitState {
    /// Countdown in frame ticks (`-1` = no timeout wait; `>= 0` decremented by `diff_tick`).
    timeout_ticks: i32,
    /// Optional timeout return value stored when `wait(n)` was called.
    timeout_val: Value,
    /// Specific child/target thread IDs awaited (wakes when any reaches `None`/`Stop`).
    wait_threads: Vec<ThreadId>,
    /// String signal names awaited (`notify("...")`).
    wait_signals: Vec<String>,
    /// Generic Squirrel objects awaited (polled via `getRunning()` or woken by `notify(obj)`).
    wait_objects: Vec<Value>,
    /// If true, wakes immediately on the next tick (plain `wait()` with no args).
    yield_once: bool,
    /// Pending resume value once a wait condition is satisfied.
    pending_wakeup: Option<Value>,
}

impl WaitState {
    fn clear(&mut self) {
        self.timeout_ticks = -1;
        self.timeout_val = Value::Null;
        self.wait_threads.clear();
        self.wait_signals.clear();
        self.wait_objects.clear();
        self.yield_once = false;
        self.pending_wakeup = None;
    }

    fn has_conditions(&self) -> bool {
        self.timeout_ticks >= 0
            || !self.wait_threads.is_empty()
            || !self.wait_signals.is_empty()
            || !self.wait_objects.is_empty()
            || self.yield_once
    }
}

/// Pending entry point scheduled for a thread (`exec` / `fork` / `Thread` constructor).
struct PendingExec {
    target: Value,
    callable_or_path: Value,
    args: Vec<Value>,
}

/// Internal state of one cooperative Squirrel thread.
pub struct ThreadEntry {
    pub id: ThreadId,
    /// Squirrel `Thread` instance representing this thread.
    pub instance: InstanceRef,
    /// Current lifecycle status (`THREADSTATUS`).
    pub status: ThreadStatus,
    /// Ascending scheduling priority (lower runs earlier; default `10`).
    pub priority: i32,
    /// Per-thread accumulated tick counter.
    pub tick: i32,
    /// Per-thread isolated Squirrel execution stack swapped into [`Vm`] in O(1).
    pub vm_state: ThreadState,
    /// Entry point waiting to start (or replacing current execution on `exec`).
    pending_exec: Option<PendingExec>,
    /// Wait criteria when `status == ThreadStatus::Wait`.
    wait: WaitState,
    /// Whether single-step debugging mode is enabled.
    step_mode: bool,
    /// Pending step allowance when `step_mode == true`.
    step_ready: bool,
    /// Exit code set via `exit(code)` (default `0`).
    exit_code: i32,
    /// Return value or exit value of the thread.
    result: Value,
    /// Diagnostic name (script path or closure name).
    pub label: String,
    /// Whether this thread was scheduled in the current frame pass.
    created_this_frame: bool,
}

/// Userdata stored inside every Squirrel `Thread` instance.
pub struct ThreadHandle {
    pub id: ThreadId,
}

/// Shared cooperative thread scheduler owning all live [`ThreadEntry`] coroutines.
pub struct Scheduler {
    next_id: u64,
    threads: Vec<Rc<RefCell<ThreadEntry>>>,
    /// Stack of currently executing thread IDs (supports nested calls if any).
    current_stack: Vec<ThreadId>,
    /// Global tick counter incremented each frame (`getCurrentTick`).
    current_tick: i32,
    /// Tick delta of the current frame (`getDiffTick`, 1 per 60 Hz frame).
    diff_tick: i32,
    /// Reference to the registered Squirrel `Thread` class.
    thread_class: Option<ClassRef>,
    /// Cached decoded bytecode prototypes by normalized script path (shared immutable `Rc`).
    proto_cache: std::collections::HashMap<String, Rc<m2_squirrel::FunctionProto>>,
    /// Accumulated runtime errors from background threads (non-fatal unless propagated).
    pub thread_errors: Vec<String>,
    /// Optional script paths requested via `system()` / `Thread` that were not present in VFS.
    pub missing_scripts: Vec<String>,
}

impl Default for Scheduler {
    fn default() -> Self {
        Self::new()
    }
}

impl Scheduler {
    /// Creates an empty scheduler starting at tick 0.
    pub fn new() -> Self {
        Self {
            next_id: 1,
            threads: Vec::with_capacity(16),
            current_stack: Vec::with_capacity(4),
            current_tick: 0,
            diff_tick: 1,
            thread_class: None,
            proto_cache: std::collections::HashMap::new(),
            thread_errors: Vec::new(),
            missing_scripts: Vec::new(),
        }
    }

    /// Returns the global tick counter (`getCurrentTick`).
    #[inline]
    pub fn current_tick(&self) -> i32 {
        self.current_tick
    }

    /// Returns the last frame tick delta (`getDiffTick`).
    #[inline]
    pub fn diff_tick(&self) -> i32 {
        self.diff_tick
    }

    /// Returns the number of live (non-`None`) threads.
    pub fn active_thread_count(&self) -> usize {
        self.threads
            .iter()
            .filter(|t| t.borrow().status != ThreadStatus::None)
            .count()
    }

    /// Returns diagnostic summaries `(id, status, label)` for all live threads.
    pub fn thread_summaries(&self) -> Vec<(u64, ThreadStatus, String)> {
        self.threads
            .iter()
            .map(|t| {
                let e = t.borrow();
                (e.id.0, e.status, e.label.clone())
            })
            .collect()
    }

    /// Returns diagnostic stack traces `(id, status, label, frames)` for all live threads.
    pub fn thread_traces(&self, vm: &mut Vm) -> Vec<(u64, ThreadStatus, String, Vec<String>)> {
        self.threads
            .iter()
            .map(|t| {
                let mut e = t.borrow_mut();
                let mut state = std::mem::take(&mut e.vm_state);
                let trace: Vec<String> = vm.with_thread_state(&mut state, |vm| {
                    vm.capture_trace(0)
                        .into_iter()
                        .take(12)
                        .map(|f| f.to_string())
                        .collect()
                });
                e.vm_state = state;
                (e.id.0, e.status, e.label.clone(), trace)
            })
            .collect()
    }

    /// Returns the currently executing thread ID if called from inside a thread.
    #[inline]
    pub fn current_thread_id(&self) -> Option<ThreadId> {
        self.current_stack.last().copied()
    }

    /// Looks up a thread entry by [`ThreadId`].
    pub fn get(&self, id: ThreadId) -> Option<Rc<RefCell<ThreadEntry>>> {
        self.threads
            .iter()
            .find(|t| t.try_borrow().is_ok_and(|e| e.id == id))
            .map(Rc::clone)
    }

    /// Registers a brand-new `Thread` instance and optionally schedules `pending_exec`.
    fn register_thread(
        &mut self,
        instance: InstanceRef,
        pending: Option<PendingExec>,
        priority: i32,
    ) -> ThreadId {
        let id = ThreadId(self.next_id);
        self.next_id += 1;

        let (status, label) = match &pending {
            Some(p) => {
                let lbl = describe_callable(&p.callable_or_path);
                let st = if p.callable_or_path.as_str().is_some() {
                    ThreadStatus::LoadingFile
                } else {
                    ThreadStatus::LoadingFunc
                };
                (st, lbl)
            }
            None => (ThreadStatus::None, String::from("<idle>")),
        };

        instance.borrow_mut().set_userdata(ThreadHandle { id });
        let entry = Rc::new(RefCell::new(ThreadEntry {
            id,
            instance,
            status,
            priority,
            tick: 0,
            vm_state: ThreadState::new(),
            pending_exec: pending,
            wait: WaitState {
                timeout_ticks: -1,
                ..WaitState::default()
            },
            step_mode: false,
            step_ready: false,
            exit_code: 0,
            result: Value::Null,
            label,
            created_this_frame: true,
        }));
        self.threads.push(entry);
        id
    }

    /// Spawns a new Squirrel `Thread` instance from Rust (e.g. `script/main.nut` boot).
    pub fn spawn_script(
        &mut self,
        script_path: &str,
        args: Vec<Value>,
    ) -> Result<ThreadId, VmError> {
        let cls = self
            .thread_class
            .as_ref()
            .ok_or_else(|| VmError::runtime("Thread class not registered"))?
            .clone();
        let inst = SqClass::create_instance(&cls);
        let id = self.register_thread(
            inst,
            Some(PendingExec {
                target: Value::Null,
                callable_or_path: Value::string(script_path),
                args,
            }),
            THREAD_DEFAULT_PRIORITY,
        );
        Ok(id)
    }

    /// Wakes any thread waiting on `signal` (string, `Thread`, or arbitrary Squirrel object).
    pub fn notify_value(&mut self, signal: &Value) {
        let sig_str = signal.as_str();
        let sig_tid = signal
            .as_instance()
            .and_then(|i| i.borrow().userdata_ref::<ThreadHandle>().map(|h| h.id));

        for entry_rc in &self.threads {
            let mut entry = entry_rc.borrow_mut();
            if entry.status != ThreadStatus::Wait {
                continue;
            }
            let matched = if let Some(s) = sig_str {
                entry.wait.wait_signals.iter().any(|w| w == s)
            } else if let Some(tid) = sig_tid {
                entry.wait.wait_threads.contains(&tid)
                    || entry.wait.wait_objects.iter().any(|o| o.sq_eq(signal))
            } else {
                entry.wait.wait_objects.iter().any(|o| o.sq_eq(signal))
            };
            if matched {
                entry.wait.clear();
                entry.wait.pending_wakeup = Some(signal.clone());
                entry.status = ThreadStatus::Run;
            }
        }
    }

    /// Wakes any thread waiting on a completed thread `finished_id`.
    fn notify_thread_finished(&mut self, finished_id: ThreadId, result: &Value) {
        for entry_rc in &self.threads {
            let mut entry = entry_rc.borrow_mut();
            if entry.status != ThreadStatus::Wait {
                continue;
            }
            if entry.wait.wait_threads.contains(&finished_id) {
                entry.wait.clear();
                entry.wait.pending_wakeup = Some(result.clone());
                entry.status = ThreadStatus::Run;
            }
        }
    }

    /// Advances the cooperative scheduler by one frame (`diff_ticks` >= 1, default 1 at 60 Hz).
    ///
    /// Matches `sub_1402693d0` + `sub_140268100`:
    /// 1. Advances `current_tick += diff_ticks` and ticks every waiting thread's timeout/poll.
    /// 2. Runs all ready threads in ascending `priority` order; repeats within the same frame if
    ///    a thread spawned a child (e.g. `system("script/...")`) or woke another thread via `notify`,
    ///    bounded to avoid infinite loops.
    /// 3. Prunes finished (`ThreadStatus::None`) threads.
    pub fn step(
        sched_rc: &Rc<RefCell<Self>>,
        vm: &mut Vm,
        vfs: &Rc<RefCell<Vfs>>,
        diff_ticks: i32,
    ) -> Result<usize, VmError> {
        let dt = diff_ticks.max(1);
        {
            let mut sched = sched_rc.borrow_mut();
            sched.diff_tick = dt;
            sched.current_tick = sched.current_tick.wrapping_add(dt);

            // Tick wait timers and one-frame yields on all waiting threads.
            let entries: Vec<Rc<RefCell<ThreadEntry>>> = sched.threads.clone();
            for entry_rc in &entries {
                let mut entry = entry_rc.borrow_mut();
                entry.created_this_frame = false;
                if entry.status == ThreadStatus::None {
                    continue;
                }
                entry.tick = entry.tick.wrapping_add(dt);
                if entry.status == ThreadStatus::Wait {
                    if entry.wait.yield_once {
                        entry.wait.clear();
                        entry.wait.pending_wakeup = Some(Value::Null);
                        entry.status = ThreadStatus::Run;
                    } else if entry.wait.timeout_ticks >= 0 {
                        entry.wait.timeout_ticks -= dt;
                        if entry.wait.timeout_ticks < 0 {
                            let val = entry.wait.timeout_val.clone();
                            entry.wait.clear();
                            entry.wait.pending_wakeup = Some(val);
                            entry.status = ThreadStatus::Run;
                        }
                    }
                }
            }
        }

        // Poll object waits (e.g. `wait(backupSegment)` / `wait(task)` where `getRunning()` becomes false).
        Self::poll_object_waits(sched_rc, vm);

        // Execute ready threads in priority order. Re-run within the same frame when a child
        // thread (such as `system("script/...")`) starts and completes, bounded to 64 sub-passes.
        let mut ran_total = 0usize;
        for _pass in 0..64 {
            let candidates: Vec<(i32, ThreadId, Rc<RefCell<ThreadEntry>>)> = {
                let sched = sched_rc.borrow();
                let mut list: Vec<_> = sched
                    .threads
                    .iter()
                    .filter_map(|rc| {
                        let e = rc.borrow();
                        let ready = match e.status {
                            ThreadStatus::LoadingFile
                            | ThreadStatus::LoadingFunc
                            | ThreadStatus::Run => !e.step_mode || e.step_ready,
                            _ => false,
                        };
                        if ready {
                            Some((e.priority, e.id, Rc::clone(rc)))
                        } else {
                            None
                        }
                    })
                    .collect();
                // Stable sort by ascending priority (matches RB-tree ordering in `0x1402693d0`).
                list.sort_by_key(|(prio, _, _)| *prio);
                list
            };

            if candidates.is_empty() {
                break;
            }

            let mut any_progressed = false;
            for (_, tid, entry_rc) in candidates {
                let is_still_runnable = {
                    let e = entry_rc.borrow();
                    matches!(
                        e.status,
                        ThreadStatus::LoadingFile | ThreadStatus::LoadingFunc | ThreadStatus::Run
                    ) && (!e.step_mode || e.step_ready)
                };
                if !is_still_runnable {
                    continue;
                }
                any_progressed = true;
                ran_total += 1;
                Self::run_one_thread(sched_rc, vm, vfs, tid, &entry_rc)?;
            }

            if !any_progressed {
                break;
            }
            // Re-check object waits if a thread changed object state.
            Self::poll_object_waits(sched_rc, vm);
        }

        // Prune finished threads from the active list (matches end of `0x1402693d0`).
        {
            let mut sched = sched_rc.borrow_mut();
            sched
                .threads
                .retain(|rc| rc.borrow().status != ThreadStatus::None);
        }

        Ok(ran_total)
    }

    fn poll_object_waits(sched_rc: &Rc<RefCell<Self>>, vm: &mut Vm) {
        let waiting: Vec<(ThreadId, Vec<ThreadId>, Vec<Value>)> = {
            let sched = sched_rc.borrow();
            sched
                .threads
                .iter()
                .filter_map(|rc| {
                    let e = rc.borrow();
                    if e.status == ThreadStatus::Wait
                        && (!e.wait.wait_objects.is_empty() || !e.wait.wait_threads.is_empty())
                    {
                        Some((
                            e.id,
                            e.wait.wait_threads.clone(),
                            e.wait.wait_objects.clone(),
                        ))
                    } else {
                        None
                    }
                })
                .collect()
        };

        for (tid, wait_tids, wait_objs) in waiting {
            // 1. Check if any awaited Thread already finished.
            let finished_child = {
                let sched = sched_rc.borrow();
                wait_tids.iter().find_map(|&cid| match sched.get(cid) {
                    None => Some(Value::Null),
                    Some(c) => {
                        let ce = c.borrow();
                        if ce.status == ThreadStatus::None || ce.status == ThreadStatus::Stop {
                            Some(ce.result.clone())
                        } else {
                            None
                        }
                    }
                })
            };
            if let Some(res) = finished_child {
                if let Some(entry_rc) = sched_rc.borrow().get(tid) {
                    let mut e = entry_rc.borrow_mut();
                    if e.status == ThreadStatus::Wait {
                        e.wait.clear();
                        e.wait.pending_wakeup = Some(res);
                        e.status = ThreadStatus::Run;
                    }
                }
                continue;
            }

            // 2. Poll generic objects exposing `getRunning()` (e.g. BackupManager, TaskWrapper,
            //    Console, Motion, RawTex).
            let mut woken_obj = None;
            for obj in &wait_objs {
                if let Ok(res) = vm.call_method(obj, "getRunning", &[]) {
                    if res.is_false() {
                        woken_obj = Some(obj.clone());
                        break;
                    }
                } else if let Ok(res) = vm.call_method(obj, "getPlaying", &[]) {
                    if res.is_false() {
                        woken_obj = Some(obj.clone());
                        break;
                    }
                }
            }
            if let Some(obj) = woken_obj {
                if let Some(entry_rc) = sched_rc.borrow().get(tid) {
                    let mut e = entry_rc.borrow_mut();
                    if e.status == ThreadStatus::Wait {
                        e.wait.clear();
                        e.wait.pending_wakeup = Some(obj);
                        e.status = ThreadStatus::Run;
                    }
                }
            }
        }
    }

    fn run_one_thread(
        sched_rc: &Rc<RefCell<Self>>,
        vm: &mut Vm,
        vfs: &Rc<RefCell<Vfs>>,
        tid: ThreadId,
        entry_rc: &Rc<RefCell<ThreadEntry>>,
    ) -> Result<(), VmError> {
        let (pending_exec, mut vm_state, wakeup_val) = {
            let mut e = entry_rc.borrow_mut();
            e.step_ready = false;
            let pending = e.pending_exec.take();
            let wakeup = e.wait.pending_wakeup.take().unwrap_or(Value::Null);
            let st = std::mem::take(&mut e.vm_state);
            e.status = ThreadStatus::Run;
            (pending, st, wakeup)
        };

        sched_rc.borrow_mut().current_stack.push(tid);

        let exec_res = if let Some(pending) = pending_exec {
            vm_state.reset();
            if let Some(path) = pending.callable_or_path.as_str() {
                if !vfs.borrow().exists(path) {
                    {
                        let mut e = entry_rc.borrow_mut();
                        e.vm_state = vm_state;
                        e.vm_state.reset();
                        e.status = ThreadStatus::None;
                        e.exit_code = -1;
                    }
                    sched_rc.borrow_mut().current_stack.pop();
                    sched_rc.borrow_mut().missing_scripts.push(path.to_owned());
                    sched_rc
                        .borrow_mut()
                        .notify_thread_finished(tid, &Value::Null);
                    return Ok(());
                }
            }
            let callee = Self::resolve_callable(sched_rc, vm, vfs, &pending.callable_or_path);
            match callee {
                Ok(func) => {
                    let this_val = if matches!(pending.target, Value::Null) {
                        Value::Table(vm.root_table())
                    } else {
                        pending.target
                    };
                    vm.with_thread_state(&mut vm_state, |vm| {
                        vm.call_suspendable(&func, this_val, &pending.args)
                    })
                }
                Err(e) => Err(e),
            }
        } else if vm_state.is_suspended() {
            vm.with_thread_state(&mut vm_state, |vm| vm.wakeup(wakeup_val))
        } else {
            Ok(ExecOutcome::Returned(Value::Null))
        };

        sched_rc.borrow_mut().current_stack.pop();

        match exec_res {
            Ok(ExecOutcome::Suspended(_)) => {
                let mut e = entry_rc.borrow_mut();
                e.vm_state = vm_state;
                // If `exec(...)` or `exit(...)` changed pending_exec/status during the turn:
                if e.pending_exec.is_some() {
                    e.vm_state.reset();
                    e.status = ThreadStatus::LoadingFunc;
                } else if e.status == ThreadStatus::None || e.status == ThreadStatus::Stop {
                    e.vm_state.reset();
                } else {
                    if !e.wait.has_conditions() {
                        e.wait.yield_once = true;
                    }
                    e.status = ThreadStatus::Wait;
                }
                Ok(())
            }
            Ok(ExecOutcome::Returned(val)) => {
                let finish_val = {
                    let mut e = entry_rc.borrow_mut();
                    e.vm_state = vm_state;
                    e.vm_state.reset();
                    if e.pending_exec.is_some() {
                        e.status = ThreadStatus::LoadingFunc;
                        None
                    } else {
                        if matches!(e.result, Value::Null) {
                            e.result = val.clone();
                        }
                        e.status = ThreadStatus::None;
                        Some(e.result.clone())
                    }
                };
                if let Some(res) = finish_val {
                    sched_rc.borrow_mut().notify_thread_finished(tid, &res);
                }
                Ok(())
            }
            Err(err) => {
                let label = {
                    let mut e = entry_rc.borrow_mut();
                    e.vm_state = vm_state;
                    e.vm_state.reset();
                    e.status = ThreadStatus::None;
                    e.exit_code = -1;
                    e.label.clone()
                };
                let detail = match &err {
                    VmError::Runtime { message, trace } if !trace.is_empty() => {
                        let frames: Vec<String> = trace.iter().map(ToString::to_string).collect();
                        format!("{message} | trace: {}", frames.join(" <- "))
                    }
                    other => other.to_string(),
                };
                let msg = format!("thread '{label}' failed: {detail}");
                tracing::warn!("{msg}");
                sched_rc.borrow_mut().thread_errors.push(msg);
                sched_rc
                    .borrow_mut()
                    .notify_thread_finished(tid, &Value::Null);
                Ok(())
            }
        }
    }

    fn resolve_callable(
        sched_rc: &Rc<RefCell<Self>>,
        vm: &Vm,
        vfs: &Rc<RefCell<Vfs>>,
        callable_or_path: &Value,
    ) -> Result<Value, VmError> {
        if let Some(path) = callable_or_path.as_str() {
            let norm = crate::vfs::normalize_rel_path(path);
            let cached = sched_rc.borrow().proto_cache.get(&norm).map(Rc::clone);
            let proto = if let Some(p) = cached {
                p
            } else {
                let bytes = vfs
                    .borrow_mut()
                    .read_file(path)
                    .map_err(|e| VmError::runtime(format!("cannot load script '{path}': {e}")))?;
                let loaded = m2_squirrel::load_bytecode(&bytes)?;
                sched_rc
                    .borrow_mut()
                    .proto_cache
                    .insert(norm, Rc::clone(&loaded));
                loaded
            };
            let closure = m2_squirrel::Closure::new_root(proto, Some(vm.root_table()));
            return Ok(Value::Closure(closure));
        }
        Ok(callable_or_path.clone())
    }
}

fn describe_callable(v: &Value) -> String {
    match v {
        Value::String(s) => s.as_str().to_owned(),
        Value::Closure(c) => {
            if c.proto.name.is_empty() {
                c.proto.source_name.as_str().to_owned()
            } else {
                format!("{}:{}", c.proto.source_name, c.proto.name)
            }
        }
        Value::NativeClosure(nc) => nc.name.as_str().to_owned(),
        other => other.raw_type_name().to_owned(),
    }
}

/// Applies `wait(...)` arguments to `entry` (matching `Thread::wait` at `0x1402682c0`).
fn configure_wait_args(entry: &mut ThreadEntry, sched: &Scheduler, args: &[Value]) {
    entry.wait.clear();
    if args.is_empty() {
        entry.wait.yield_once = true;
        return;
    }
    for arg in args {
        match arg {
            Value::Null => {}
            Value::Int(n) => {
                if *n >= 0 && (entry.wait.timeout_ticks < 0 || *n < entry.wait.timeout_ticks) {
                    entry.wait.timeout_ticks = *n;
                    entry.wait.timeout_val = Value::Int(*n);
                }
            }
            Value::Float(f) => {
                let n = *f as i32;
                if n >= 0 && (entry.wait.timeout_ticks < 0 || n < entry.wait.timeout_ticks) {
                    entry.wait.timeout_ticks = n;
                    entry.wait.timeout_val = Value::Float(*f);
                }
            }
            Value::String(s) => {
                entry.wait.wait_signals.push(s.as_str().to_owned());
            }
            Value::Instance(inst) => {
                if let Some(handle) = inst.borrow().userdata_ref::<ThreadHandle>() {
                    let target_done = sched.get(handle.id).is_none_or(|t| {
                        let s = t.borrow().status;
                        s == ThreadStatus::None || s == ThreadStatus::Stop
                    });
                    if !target_done {
                        entry.wait.wait_threads.push(handle.id);
                    }
                } else {
                    entry.wait.wait_objects.push(arg.clone());
                }
            }
            other => {
                entry.wait.wait_objects.push(other.clone());
            }
        }
    }
    if !entry.wait.has_conditions() {
        entry.wait.yield_once = true;
    }
}

/// Registers `Thread`, `TaskWrapper`, `Time`, and all global cooperative thread functions
/// (`fork`, `exec`, `execOnBase`, `system`, `wait`, `notify`, `exit`, `getCurrentTick`,
/// `getDiffTick`, `getCurrentThread`, `getThreadList`, `THREAD_DEFAULT_PRIORITY`, `THREADSTATUS`).
pub fn register_scheduler(vm: &mut Vm, sched: Rc<RefCell<Scheduler>>) {
    // 1. Register `THREADSTATUS` enum in consttable (`0x140269a00`).
    {
        let status_tbl = Table::new_ref();
        {
            let mut st = status_tbl.borrow_mut();
            st.insert_str("NONE", Value::Int(ThreadStatus::None as i32));
            st.insert_str("LOADING_FILE", Value::Int(ThreadStatus::LoadingFile as i32));
            st.insert_str("LOADING_FUNC", Value::Int(ThreadStatus::LoadingFunc as i32));
            st.insert_str("STOP", Value::Int(ThreadStatus::Stop as i32));
            st.insert_str("RUN", Value::Int(ThreadStatus::Run as i32));
            st.insert_str("WAIT", Value::Int(ThreadStatus::Wait as i32));
        }
        vm.const_table()
            .borrow_mut()
            .insert_str("THREADSTATUS", Value::Table(Rc::clone(&status_tbl)));
        vm.set_global("THREADSTATUS", Value::Table(status_tbl));
    }
    vm.set_global(
        "THREAD_DEFAULT_PRIORITY",
        Value::Int(THREAD_DEFAULT_PRIORITY),
    );

    // 2. Register `Thread` class (`0x1402272c0`).
    let s_ctor = Rc::clone(&sched);
    let s_exec = Rc::clone(&sched);
    let s_exit = Rc::clone(&sched);
    let s_stop = Rc::clone(&sched);
    let s_run = Rc::clone(&sched);
    let s_tick = Rc::clone(&sched);
    let s_status = Rc::clone(&sched);
    let s_exitcode = Rc::clone(&sched);
    let s_result = Rc::clone(&sched);
    let s_wait = Rc::clone(&sched);
    let s_cwait = Rc::clone(&sched);
    let s_gprio = Rc::clone(&sched);
    let s_sprio = Rc::clone(&sched);
    let s_gstep = Rc::clone(&sched);
    let s_sstep = Rc::clone(&sched);
    let s_step = Rc::clone(&sched);

    let thread_cls = NativeClassBuilder::new()
        .method("constructor", move |vm, args| {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("Thread constructor requires instance"))?
                .clone();
            let all = args.to_vec(vm);
            let pending = match all.len() {
                0 => None,
                1 => Some(PendingExec {
                    target: Value::Null,
                    callable_or_path: all[0].clone(),
                    args: Vec::new(),
                }),
                _ => Some(PendingExec {
                    target: all[0].clone(),
                    callable_or_path: all[1].clone(),
                    args: all[2..].to_vec(),
                }),
            };
            s_ctor
                .borrow_mut()
                .register_thread(inst, pending, THREAD_DEFAULT_PRIORITY);
            Ok(Value::Null)
        })
        .method("exec", move |vm, args| {
            let tid = thread_id_of(args.this(vm))?;
            let all = args.to_vec(vm);
            if all.is_empty() {
                return Err(VmError::runtime(
                    "Thread.exec expects a function or script path",
                ));
            }
            let (target, callable, call_args) = if all.len() >= 2
                && matches!(all[0], Value::Null | Value::Table(_) | Value::Instance(_))
                && (all[1].as_str().is_some()
                    || matches!(all[1], Value::Closure(_) | Value::NativeClosure(_)))
            {
                (all[0].clone(), all[1].clone(), all[2..].to_vec())
            } else {
                (Value::Null, all[0].clone(), all[1..].to_vec())
            };
            if let Some(entry_rc) = s_exec.borrow().get(tid) {
                let mut e = entry_rc.borrow_mut();
                e.label = describe_callable(&callable);
                e.pending_exec = Some(PendingExec {
                    target,
                    callable_or_path: callable,
                    args: call_args,
                });
                e.wait.clear();
                e.status = ThreadStatus::LoadingFunc;
            }
            Ok(Value::Null)
        })
        .method("exit", move |vm, args| {
            let tid = thread_id_of(args.this(vm))?;
            let code = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
            let res = args.get_or_null(vm, 0).clone();
            if let Some(entry_rc) = s_exit.borrow().get(tid) {
                let mut e = entry_rc.borrow_mut();
                e.exit_code = code;
                e.result = res.clone();
                e.status = ThreadStatus::None;
                e.wait.clear();
                e.pending_exec = None;
            }
            s_exit.borrow_mut().notify_thread_finished(tid, &res);
            Ok(Value::Null)
        })
        .method("stop", move |vm, args| {
            let tid = thread_id_of(args.this(vm))?;
            if let Some(entry_rc) = s_stop.borrow().get(tid) {
                entry_rc.borrow_mut().status = ThreadStatus::Stop;
            }
            Ok(Value::Null)
        })
        .method("run", move |vm, args| {
            let tid = thread_id_of(args.this(vm))?;
            if let Some(entry_rc) = s_run.borrow().get(tid) {
                let mut e = entry_rc.borrow_mut();
                if e.status == ThreadStatus::Stop {
                    e.status = ThreadStatus::Run;
                }
            }
            Ok(Value::Null)
        })
        .method("getCurrentTick", move |vm, args| {
            let tid = thread_id_of(args.this(vm))?;
            let tick = s_tick.borrow().get(tid).map_or(0, |e| e.borrow().tick);
            Ok(Value::Int(tick))
        })
        .method("getStatus", move |vm, args| {
            let tid = thread_id_of(args.this(vm))?;
            let status = s_status
                .borrow()
                .get(tid)
                .map_or(ThreadStatus::None, |e| e.borrow().status);
            Ok(Value::Int(status as i32))
        })
        .method("getExitCode", move |vm, args| {
            let tid = thread_id_of(args.this(vm))?;
            let code = s_exitcode
                .borrow()
                .get(tid)
                .map_or(0, |e| e.borrow().exit_code);
            Ok(Value::Int(code))
        })
        .method("getResult", move |vm, args| {
            let tid = thread_id_of(args.this(vm))?;
            let res = s_result
                .borrow()
                .get(tid)
                .map_or(Value::Null, |e| e.borrow().result.clone());
            Ok(res)
        })
        .method("wait", move |vm, args| {
            let tid = thread_id_of(args.this(vm))?;
            let wait_args = args.to_vec(vm);
            let is_current = s_wait.borrow().current_thread_id() == Some(tid);
            {
                let sched_guard = s_wait.borrow();
                if let Some(entry_rc) = sched_guard.get(tid) {
                    let mut e = entry_rc.borrow_mut();
                    configure_wait_args(&mut e, &sched_guard, &wait_args);
                    e.status = ThreadStatus::Wait;
                }
            }
            if is_current {
                vm.suspend(Value::Null)?;
            }
            Ok(Value::Null)
        })
        .method("cancelWait", move |vm, args| {
            let tid = thread_id_of(args.this(vm))?;
            if let Some(entry_rc) = s_cwait.borrow().get(tid) {
                let mut e = entry_rc.borrow_mut();
                if e.status == ThreadStatus::Wait {
                    e.wait.clear();
                    e.status = ThreadStatus::Run;
                }
            }
            Ok(Value::Null)
        })
        .method("getPriority", move |vm, args| {
            let tid = thread_id_of(args.this(vm))?;
            let prio = s_gprio
                .borrow()
                .get(tid)
                .map_or(THREAD_DEFAULT_PRIORITY, |e| e.borrow().priority);
            Ok(Value::Int(prio))
        })
        .method("setPriority", move |vm, args| {
            let tid = thread_id_of(args.this(vm))?;
            let prio = args.int(vm, 0)?;
            if let Some(entry_rc) = s_sprio.borrow().get(tid) {
                entry_rc.borrow_mut().priority = prio;
            }
            Ok(Value::Null)
        })
        .method("getStepMode", move |vm, args| {
            let tid = thread_id_of(args.this(vm))?;
            let m = s_gstep
                .borrow()
                .get(tid)
                .is_some_and(|e| e.borrow().step_mode);
            Ok(Value::Bool(m))
        })
        .method("setStepMode", move |vm, args| {
            let tid = thread_id_of(args.this(vm))?;
            let m = args.bool(vm, 0);
            if let Some(entry_rc) = s_sstep.borrow().get(tid) {
                entry_rc.borrow_mut().step_mode = m;
            }
            Ok(Value::Null)
        })
        .method("step", move |vm, args| {
            let tid = thread_id_of(args.this(vm))?;
            if let Some(entry_rc) = s_step.borrow().get(tid) {
                entry_rc.borrow_mut().step_ready = true;
            }
            Ok(Value::Bool(true))
        })
        .method("cue", |_, _| Ok(Value::Null))
        .method("getstackinfos", |_, _| Ok(Value::Null))
        .build();

    sched.borrow_mut().thread_class = Some(Rc::clone(&thread_cls));
    vm.register_class("Thread", Rc::clone(&thread_cls));

    // 3. Global scheduler functions (`0x140269a00`).
    {
        let s = Rc::clone(&sched);
        vm.register_fn("getCurrentTick", move |_, _| {
            Ok(Value::Int(s.borrow().current_tick()))
        });
    }
    {
        let s = Rc::clone(&sched);
        vm.register_fn("getDiffTick", move |_, _| {
            Ok(Value::Int(s.borrow().diff_tick()))
        });
    }
    {
        let s = Rc::clone(&sched);
        vm.register_fn("getCurrentThread", move |_, _| {
            let guard = s.borrow();
            let val = guard
                .current_thread_id()
                .and_then(|id| guard.get(id))
                .map_or(Value::Null, |e| {
                    Value::Instance(Rc::clone(&e.borrow().instance))
                });
            Ok(val)
        });
    }
    {
        let s = Rc::clone(&sched);
        vm.register_fn("getThreadList", move |_, _| {
            let list: Vec<Value> = s
                .borrow()
                .threads
                .iter()
                .filter(|e| e.borrow().status != ThreadStatus::None)
                .map(|e| Value::Instance(Rc::clone(&e.borrow().instance)))
                .collect();
            Ok(Value::Array(Rc::new(RefCell::new(list))))
        });
    }
    {
        let s = Rc::clone(&sched);
        let cls = Rc::clone(&thread_cls);
        vm.register_fn("fork", move |vm, args| {
            let all = args.to_vec(vm);
            if all.is_empty() {
                return Err(VmError::runtime("fork expects a function or script path"));
            }
            let target = args.this(vm).clone();
            let inst = SqClass::create_instance(&cls);
            let prio = s
                .borrow()
                .current_thread_id()
                .and_then(|id| s.borrow().get(id))
                .map_or(THREAD_DEFAULT_PRIORITY, |e| e.borrow().priority);
            s.borrow_mut().register_thread(
                Rc::clone(&inst),
                Some(PendingExec {
                    target,
                    callable_or_path: all[0].clone(),
                    args: all[1..].to_vec(),
                }),
                prio,
            );
            Ok(Value::Instance(inst))
        });
    }
    {
        let s = Rc::clone(&sched);
        let cls = Rc::clone(&thread_cls);
        vm.register_fn("system", move |vm, args| {
            // `sub_140269250`: fork child thread, wait for it on current thread, suspend current.
            let all = args.to_vec(vm);
            if all.is_empty() {
                return Err(VmError::runtime("system expects a script path or function"));
            }
            let cur_tid = s.borrow().current_thread_id();
            let prio = cur_tid
                .and_then(|id| s.borrow().get(id))
                .map_or(THREAD_DEFAULT_PRIORITY, |e| e.borrow().priority);
            let child_inst = SqClass::create_instance(&cls);
            let child_tid = s.borrow_mut().register_thread(
                child_inst,
                Some(PendingExec {
                    target: Value::Null,
                    callable_or_path: all[0].clone(),
                    args: all[1..].to_vec(),
                }),
                prio,
            );
            if let Some(tid) = cur_tid {
                if let Some(entry_rc) = s.borrow().get(tid) {
                    let mut e = entry_rc.borrow_mut();
                    e.wait.clear();
                    e.wait.wait_threads.push(child_tid);
                    e.status = ThreadStatus::Wait;
                }
                vm.suspend(Value::Null)?;
            }
            Ok(Value::Null)
        });
    }
    {
        let s = Rc::clone(&sched);
        vm.register_fn("exec", move |vm, args| {
            // `sub_140268da0`: replace current thread's execution with arg0 and suspend.
            let all = args.to_vec(vm);
            if all.is_empty() {
                return Err(VmError::runtime("exec expects a function or script path"));
            }
            let target = args.this(vm).clone();
            if let Some(tid) = s.borrow().current_thread_id() {
                if let Some(entry_rc) = s.borrow().get(tid) {
                    let mut e = entry_rc.borrow_mut();
                    e.label = describe_callable(&all[0]);
                    e.pending_exec = Some(PendingExec {
                        target,
                        callable_or_path: all[0].clone(),
                        args: all[1..].to_vec(),
                    });
                    e.wait.clear();
                    e.status = ThreadStatus::LoadingFunc;
                }
                vm.suspend(Value::Null)?;
            }
            Ok(Value::Null)
        });
    }
    {
        let s = Rc::clone(&sched);
        vm.register_fn("execOnBase", move |vm, args| {
            let all = args.to_vec(vm);
            if all.is_empty() {
                return Err(VmError::runtime(
                    "execOnBase expects a function or script path",
                ));
            }
            if let Some(tid) = s.borrow().current_thread_id() {
                if let Some(entry_rc) = s.borrow().get(tid) {
                    let mut e = entry_rc.borrow_mut();
                    e.label = describe_callable(&all[0]);
                    e.pending_exec = Some(PendingExec {
                        target: Value::Null,
                        callable_or_path: all[0].clone(),
                        args: all[1..].to_vec(),
                    });
                    e.wait.clear();
                    e.status = ThreadStatus::LoadingFunc;
                }
                vm.suspend(Value::Null)?;
            }
            Ok(Value::Null)
        });
    }
    {
        let s = Rc::clone(&sched);
        vm.register_fn("exit", move |vm, args| {
            let code = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
            let res = args.get_or_null(vm, 0).clone();
            if let Some(tid) = s.borrow().current_thread_id() {
                if let Some(entry_rc) = s.borrow().get(tid) {
                    let mut e = entry_rc.borrow_mut();
                    e.exit_code = code;
                    e.result = res.clone();
                    e.status = ThreadStatus::None;
                    e.wait.clear();
                    e.pending_exec = None;
                }
                s.borrow_mut().notify_thread_finished(tid, &res);
                vm.suspend(Value::Null)?;
            }
            Ok(Value::Null)
        });
    }
    {
        let s = Rc::clone(&sched);
        vm.register_fn("wait", move |vm, args| {
            let wait_args = args.to_vec(vm);
            let cur_tid = s.borrow().current_thread_id();
            if let Some(tid) = cur_tid {
                let guard = s.borrow();
                if let Some(entry_rc) = guard.get(tid) {
                    let mut e = entry_rc.borrow_mut();
                    configure_wait_args(&mut e, &guard, &wait_args);
                    e.status = ThreadStatus::Wait;
                }
                drop(guard);
                vm.suspend(Value::Null)?;
            }
            Ok(Value::Null)
        });
    }
    {
        let s = Rc::clone(&sched);
        vm.register_fn("notify", move |vm, args| {
            let sig = args.get_or_null(vm, 0).clone();
            s.borrow_mut().notify_value(&sig);
            Ok(Value::Null)
        });
    }

    // 4. TaskWrapper (`0x1402941c0`)
    let task_wrapper_cls = NativeClassBuilder::new()
        .method("constructor", |_, _| Ok(Value::Null))
        .method("getRunning", |_, _| Ok(Value::Bool(false)))
        .build();
    vm.register_class("TaskWrapper", task_wrapper_cls);

    // 5. Time (`0x1402830f0`)
    register_time_class(vm);
}

fn thread_id_of(val: &Value) -> Result<ThreadId, VmError> {
    let inst = val
        .as_instance()
        .ok_or_else(|| VmError::runtime("expected Thread instance"))?;
    inst.borrow()
        .userdata_ref::<ThreadHandle>()
        .map(|h| h.id)
        .ok_or_else(|| VmError::runtime("Thread userdata missing"))
}

/// Deterministic calendar time userdata backing M2LIB `Time` (`0x1402830f0`).
#[derive(Debug, Clone, Copy)]
struct TimeData {
    /// Seconds since Unix epoch (deterministic default: 2026-01-01 12:00:00 UTC).
    epoch_secs: i64,
    is_utc: bool,
}

impl Default for TimeData {
    fn default() -> Self {
        Self {
            epoch_secs: 1_767_268_800,
            is_utc: false,
        }
    }
}

impl TimeData {
    /// Converts `epoch_secs` to `(year, mon 1..=12, mday 1..=31, hour, min, sec, wday 0..=6, yday)`.
    fn to_calendar(self) -> (i32, i32, i32, i32, i32, i32, i32, i32) {
        let secs = self.epoch_secs;
        let days = secs.div_euclid(86_400);
        let rem = secs.rem_euclid(86_400);
        let hour = (rem / 3600) as i32;
        let min = ((rem % 3600) / 60) as i32;
        let sec = (rem % 60) as i32;
        let wday = (days + 4).rem_euclid(7) as i32;

        // Howard Hinnant civil-from-days algorithm (exact proleptic Gregorian).
        let z = days + 719_468;
        let era = z.div_euclid(146_097);
        let doe = z.rem_euclid(146_097) as u32;
        let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
        let y = (yoe as i64) + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = (doy - (153 * mp + 2) / 5 + 1) as i32;
        let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as i32;
        let year = (if m <= 2 { y + 1 } else { y }) as i32;
        let yday = doy as i32;
        (year, m, d, hour, min, sec, wday, yday)
    }

    fn from_calendar(
        year: i32,
        mon: i32,
        mday: i32,
        hour: i32,
        min: i32,
        sec: i32,
        is_utc: bool,
    ) -> Self {
        let y = i64::from(year) - if mon <= 2 { 1 } else { 0 };
        let era = y.div_euclid(400);
        let yoe = y.rem_euclid(400) as u64;
        let m = mon.clamp(1, 12) as u64;
        let d = mday.clamp(1, 31) as u64;
        let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        let days = era * 146_097 + (doe as i64) - 719_468;
        let epoch_secs =
            days * 86_400 + i64::from(hour) * 3600 + i64::from(min) * 60 + i64::from(sec);
        Self { epoch_secs, is_utc }
    }
}

fn register_time_class(vm: &mut Vm) {
    let time_cls_slot: Rc<RefCell<Option<ClassRef>>> = Rc::new(RefCell::new(None));

    let make_time = |cls_slot: &Rc<RefCell<Option<ClassRef>>>, data: TimeData| -> Value {
        if let Some(cls) = cls_slot.borrow().as_ref() {
            let inst = SqClass::create_instance(cls);
            inst.borrow_mut().set_userdata(data);
            Value::Instance(inst)
        } else {
            Value::Null
        }
    };

    let s_now = Rc::clone(&time_cls_slot);
    let s_utc = Rc::clone(&time_cls_slot);
    let s_loc = Rc::clone(&time_cls_slot);
    let s_at = Rc::clone(&time_cls_slot);
    let s_mkutc = Rc::clone(&time_cls_slot);
    let s_mkloc = Rc::clone(&time_cls_slot);
    let s_add = Rc::clone(&time_cls_slot);
    let s_sub = Rc::clone(&time_cls_slot);
    let s_toutc = Rc::clone(&time_cls_slot);
    let s_toloc = Rc::clone(&time_cls_slot);

    let time_cls = NativeClassBuilder::new()
        .userdata(TimeData::default)
        .method("constructor", |vm, args| {
            if let Some(secs) = args.get(vm, 0).and_then(Value::to_numeric_i32) {
                if let Some(inst) = args.this(vm).as_instance().cloned() {
                    inst.borrow_mut().set_userdata(TimeData {
                        epoch_secs: i64::from(secs),
                        is_utc: false,
                    });
                }
            }
            Ok(Value::Null)
        })
        .method("now", move |_, _| {
            Ok(make_time(&s_now, TimeData::default()))
        })
        .method("utctime", move |_, _| {
            Ok(make_time(
                &s_utc,
                TimeData {
                    is_utc: true,
                    ..TimeData::default()
                },
            ))
        })
        .method("localtime", move |_, _| {
            Ok(make_time(&s_loc, TimeData::default()))
        })
        .method("at", move |vm, args| {
            let secs = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
            Ok(make_time(
                &s_at,
                TimeData {
                    epoch_secs: i64::from(secs),
                    is_utc: false,
                },
            ))
        })
        .method("mkutc", move |vm, args| {
            let y = args
                .get(vm, 0)
                .and_then(Value::to_numeric_i32)
                .unwrap_or(2026);
            let mo = args.get(vm, 1).and_then(Value::to_numeric_i32).unwrap_or(1);
            let d = args.get(vm, 2).and_then(Value::to_numeric_i32).unwrap_or(1);
            let h = args.get(vm, 3).and_then(Value::to_numeric_i32).unwrap_or(0);
            let mi = args.get(vm, 4).and_then(Value::to_numeric_i32).unwrap_or(0);
            let s = args.get(vm, 5).and_then(Value::to_numeric_i32).unwrap_or(0);
            Ok(make_time(
                &s_mkutc,
                TimeData::from_calendar(y, mo, d, h, mi, s, true),
            ))
        })
        .method("mklocal", move |vm, args| {
            let y = args
                .get(vm, 0)
                .and_then(Value::to_numeric_i32)
                .unwrap_or(2026);
            let mo = args.get(vm, 1).and_then(Value::to_numeric_i32).unwrap_or(1);
            let d = args.get(vm, 2).and_then(Value::to_numeric_i32).unwrap_or(1);
            let h = args.get(vm, 3).and_then(Value::to_numeric_i32).unwrap_or(0);
            let mi = args.get(vm, 4).and_then(Value::to_numeric_i32).unwrap_or(0);
            let s = args.get(vm, 5).and_then(Value::to_numeric_i32).unwrap_or(0);
            Ok(make_time(
                &s_mkloc,
                TimeData::from_calendar(y, mo, d, h, mi, s, false),
            ))
        })
        .method("getSec", |vm, args| {
            Ok(Value::Int(time_data(args.this(vm)).to_calendar().5))
        })
        .method("getMin", |vm, args| {
            Ok(Value::Int(time_data(args.this(vm)).to_calendar().4))
        })
        .method("getHour", |vm, args| {
            Ok(Value::Int(time_data(args.this(vm)).to_calendar().3))
        })
        .method("getMday", |vm, args| {
            Ok(Value::Int(time_data(args.this(vm)).to_calendar().2))
        })
        .method("getMon", |vm, args| {
            Ok(Value::Int(time_data(args.this(vm)).to_calendar().1))
        })
        .method("getYear", |vm, args| {
            Ok(Value::Int(time_data(args.this(vm)).to_calendar().0))
        })
        .method("getWday", |vm, args| {
            Ok(Value::Int(time_data(args.this(vm)).to_calendar().6))
        })
        .method("getYday", |vm, args| {
            Ok(Value::Int(time_data(args.this(vm)).to_calendar().7))
        })
        .method("getIsdst", |_, _| Ok(Value::Bool(false)))
        .method("getIsutc", |vm, args| {
            Ok(Value::Bool(time_data(args.this(vm)).is_utc))
        })
        .method("getIslocal", |vm, args| {
            Ok(Value::Bool(!time_data(args.this(vm)).is_utc))
        })
        .method("tointeger", |vm, args| {
            Ok(Value::Int(time_data(args.this(vm)).epoch_secs as i32))
        })
        .method("toutc", move |vm, args| {
            let mut d = time_data(args.this(vm));
            d.is_utc = true;
            Ok(make_time(&s_toutc, d))
        })
        .method("tolocal", move |vm, args| {
            let mut d = time_data(args.this(vm));
            d.is_utc = false;
            Ok(make_time(&s_toloc, d))
        })
        .method("setutc", |vm, args| {
            if let Some(inst) = args.this(vm).as_instance() {
                if let Some(d) = inst.borrow_mut().userdata_mut::<TimeData>() {
                    d.is_utc = true;
                }
            }
            Ok(Value::Null)
        })
        .method("setlocal", |vm, args| {
            if let Some(inst) = args.this(vm).as_instance() {
                if let Some(d) = inst.borrow_mut().userdata_mut::<TimeData>() {
                    d.is_utc = false;
                }
            }
            Ok(Value::Null)
        })
        .method("_add", move |vm, args| {
            let mut d = time_data(args.this(vm));
            let rhs = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
            d.epoch_secs = d.epoch_secs.wrapping_add(i64::from(rhs));
            Ok(make_time(&s_add, d))
        })
        .method("_sub", move |vm, args| {
            let d = time_data(args.this(vm));
            if let Some(other) = args.get(vm, 0) {
                if other.as_instance().is_some() {
                    let od = time_data(other);
                    return Ok(Value::Int((d.epoch_secs - od.epoch_secs) as i32));
                }
                let rhs = other.to_numeric_i32().unwrap_or(0);
                return Ok(make_time(
                    &s_sub,
                    TimeData {
                        epoch_secs: d.epoch_secs.wrapping_sub(i64::from(rhs)),
                        is_utc: d.is_utc,
                    },
                ));
            }
            Ok(Value::Int(0))
        })
        .method("_cmp", |vm, args| {
            let a = time_data(args.this(vm)).epoch_secs;
            let b = time_data(args.get_or_null(vm, 0)).epoch_secs;
            Ok(Value::Int(a.cmp(&b) as i32))
        })
        .method("_tostring", |vm, args| {
            let (y, mo, d, h, mi, s, _, _) = time_data(args.this(vm)).to_calendar();
            Ok(Value::String(SqString::from_string(format!(
                "{y:04}/{mo:02}/{d:02} {h:02}:{mi:02}:{s:02}"
            ))))
        })
        .build();

    *time_cls_slot.borrow_mut() = Some(Rc::clone(&time_cls));
    vm.register_class("Time", time_cls);
}

fn time_data(val: &Value) -> TimeData {
    val.as_instance()
        .and_then(|i| i.borrow().userdata_ref::<TimeData>().copied())
        .unwrap_or_default()
}
