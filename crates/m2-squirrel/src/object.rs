//! Heap-allocated Squirrel 2.2.4 objects: tables, arrays, closures, classes, instances,
//! generators, weak references, and native bindings.

use std::any::{Any, TypeId};
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::{Rc, Weak};

use crate::bytecode::{FunctionProto, SqString};
use crate::error::VmError;
use crate::value::{TableKey, Value};
use crate::vm::Vm;

/// Shared mutable handle to a Squirrel table.
pub type TableRef = Rc<RefCell<Table>>;
/// Shared mutable handle to a Squirrel array.
pub type ArrayRef = Rc<RefCell<Vec<Value>>>;
/// Shared immutable handle to a Squirrel bytecode closure.
pub type ClosureRef = Rc<Closure>;
/// Shared immutable handle to a native Rust closure.
pub type NativeClosureRef = Rc<NativeClosure>;
/// Shared mutable handle to a Squirrel class.
pub type ClassRef = Rc<RefCell<SqClass>>;
/// Shared mutable handle to a Squirrel class instance.
pub type InstanceRef = Rc<RefCell<SqInstance>>;
/// Shared mutable handle to a Squirrel generator (coroutine).
pub type GeneratorRef = Rc<RefCell<SqGenerator>>;

/// Zero-allocation view of arguments passed to a [`NativeFn`].
///
/// The receiver (`this`) and call arguments stay directly on the VM operand stack;
/// no temporary `Vec` is allocated per call.
#[derive(Debug, Clone, Copy)]
pub struct NativeArgs {
    base: usize,
    /// Total slot count including `this` at offset 0.
    count: usize,
}

impl NativeArgs {
    #[inline]
    pub(crate) const fn new(base: usize, count: usize) -> Self {
        Self { base, count }
    }

    /// Number of arguments excluding `this`.
    #[inline]
    pub const fn len(&self) -> usize {
        self.count.saturating_sub(1)
    }

    /// Returns `true` if no arguments (other than `this`) were passed.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `this` (the call receiver / bound environment).
    #[inline]
    pub fn this<'a>(&self, vm: &'a Vm) -> &'a Value {
        vm.stack_slot(self.base)
    }

    /// Returns the `i`-th positional argument (0-based, excluding `this`), or `None`.
    #[inline]
    pub fn get<'a>(&self, vm: &'a Vm, index: usize) -> Option<&'a Value> {
        if index < self.len() {
            Some(vm.stack_slot(self.base + 1 + index))
        } else {
            None
        }
    }

    /// Returns the `i`-th positional argument or `Value::Null` if omitted.
    #[inline]
    pub fn get_or_null<'a>(&self, vm: &'a Vm, index: usize) -> &'a Value {
        self.get(vm, index).unwrap_or(vm.null_ref())
    }

    /// Extracts argument `index` as an `i32` (coercing numeric types).
    pub fn int(&self, vm: &Vm, index: usize) -> Result<i32, VmError> {
        let val = self
            .get(vm, index)
            .ok_or_else(|| VmError::runtime(format!("missing integer argument #{index}")))?;
        val.to_numeric_i32().ok_or_else(|| {
            VmError::runtime(format!(
                "expected integer for argument #{index}, got {}",
                val.raw_type_name()
            ))
        })
    }

    /// Extracts argument `index` as an `f32` (coercing numeric types).
    pub fn float(&self, vm: &Vm, index: usize) -> Result<f32, VmError> {
        let val = self
            .get(vm, index)
            .ok_or_else(|| VmError::runtime(format!("missing float argument #{index}")))?;
        val.to_numeric_f32().ok_or_else(|| {
            VmError::runtime(format!(
                "expected float for argument #{index}, got {}",
                val.raw_type_name()
            ))
        })
    }

    /// Extracts argument `index` as a `&str`.
    pub fn str<'a>(&self, vm: &'a Vm, index: usize) -> Result<&'a str, VmError> {
        let val = self
            .get(vm, index)
            .ok_or_else(|| VmError::runtime(format!("missing string argument #{index}")))?;
        val.as_str().ok_or_else(|| {
            VmError::runtime(format!(
                "expected string for argument #{index}, got {}",
                val.raw_type_name()
            ))
        })
    }

    /// Extracts argument `index` as a `bool` using Squirrel truthiness.
    pub fn bool(&self, vm: &Vm, index: usize) -> bool {
        self.get(vm, index).is_some_and(Value::is_truthy)
    }

    /// Clones all positional arguments (excluding `this`) into a `Vec<Value>`.
    pub fn to_vec(&self, vm: &Vm) -> Vec<Value> {
        let n = self.len();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(vm.stack_slot(self.base + 1 + i).clone());
        }
        out
    }
}

/// Callback type for native Rust functions exposed to Squirrel.
pub type NativeFn = Rc<dyn Fn(&mut Vm, NativeArgs) -> Result<Value, VmError>>;

/// Squirrel 2.2.4 table with O(1) lookup, deterministic insertion order, and optional delegation.
#[derive(Default)]
pub struct Table {
    /// Dense slot storage preserving insertion order for deterministic `foreach` iteration.
    entries: Vec<Option<(Value, Value)>>,
    /// Maps keys to their index in `entries`.
    index: HashMap<TableKey, usize>,
    /// Optional delegate table for fallback lookups and metamethods.
    delegate: Option<TableRef>,
}

impl Table {
    /// Creates an empty table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty table wrapped in a shared `TableRef`.
    pub fn new_ref() -> TableRef {
        Rc::new(RefCell::new(Self::new()))
    }

    /// Creates a table with preallocated capacity wrapped in a `TableRef`.
    pub fn with_capacity_ref(cap: usize) -> TableRef {
        Rc::new(RefCell::new(Self {
            entries: Vec::with_capacity(cap),
            index: HashMap::with_capacity(cap),
            delegate: None,
        }))
    }

    /// Number of live key-value slots in this table (excluding delegate).
    #[inline]
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// Returns `true` if the table has no slots.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// Returns the optional delegate table.
    #[inline]
    pub fn delegate(&self) -> Option<TableRef> {
        self.delegate.as_ref().map(Rc::clone)
    }

    /// Sets or clears the delegate table.
    #[inline]
    pub fn set_delegate(&mut self, delegate: Option<TableRef>) {
        self.delegate = delegate;
    }

    /// Looks up a key directly in this table (no delegate traversal), dereferencing weakrefs.
    pub fn raw_get(&self, key: &Value) -> Option<Value> {
        let tk = TableKey::from_value(key)?;
        let &idx = self.index.get(&tk)?;
        self.entries[idx].as_ref().map(|(_, v)| v.real_val())
    }

    /// Looks up a string key directly in this table (no delegate traversal).
    pub fn raw_get_str(&self, key: &str) -> Option<Value> {
        let tk = TableKey::String(SqString::new(key));
        let &idx = self.index.get(&tk)?;
        self.entries[idx].as_ref().map(|(_, v)| v.real_val())
    }

    /// Looks up a key directly without dereferencing `WeakRef` values.
    pub fn raw_get_verbatim(&self, key: &Value) -> Option<Value> {
        let tk = TableKey::from_value(key)?;
        let &idx = self.index.get(&tk)?;
        self.entries[idx].as_ref().map(|(_, v)| v.clone())
    }

    /// Checks whether a key exists directly in this table.
    pub fn raw_exists(&self, key: &Value) -> bool {
        TableKey::from_value(key).is_some_and(|tk| self.index.contains_key(&tk))
    }

    /// Updates an existing slot; returns `true` if the slot existed.
    pub fn set_existing(&mut self, key: &Value, val: Value) -> bool {
        let Some(tk) = TableKey::from_value(key) else {
            return false;
        };
        let Some(&idx) = self.index.get(&tk) else {
            return false;
        };
        if let Some(slot) = &mut self.entries[idx] {
            slot.1 = val;
            true
        } else {
            false
        }
    }

    /// Inserts or overwrites a slot (`newslot` / `rawset`).
    ///
    /// Returns `Err` if `key` is `Null`.
    pub fn new_slot(&mut self, key: Value, val: Value) -> Result<(), VmError> {
        let tk = TableKey::from_value(&key)
            .ok_or_else(|| VmError::runtime("null is not a valid table key"))?;
        if let Some(&idx) = self.index.get(&tk) {
            self.entries[idx] = Some((key, val));
        } else {
            let idx = self.entries.len();
            self.entries.push(Some((key, val)));
            self.index.insert(tk, idx);
        }
        Ok(())
    }

    /// Convenience helper to insert a string-keyed slot.
    pub fn insert_str(&mut self, key: &str, val: Value) {
        let sq = SqString::new(key);
        let tk = TableKey::from_sq_string(&sq);
        let key_val = Value::String(sq);
        if let Some(&idx) = self.index.get(&tk) {
            self.entries[idx] = Some((key_val, val));
        } else {
            let idx = self.entries.len();
            self.entries.push(Some((key_val, val)));
            self.index.insert(tk, idx);
        }
    }

    /// Deletes a slot by key, returning the removed value if present.
    pub fn delete(&mut self, key: &Value) -> Option<Value> {
        let tk = TableKey::from_value(key)?;
        let idx = self.index.remove(&tk)?;
        self.entries[idx].take().map(|(_, v)| v.real_val())
    }

    /// Clears all entries from the table.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.index.clear();
    }

    /// Advances a `foreach` cursor (`SQTable::Next`), returning `(next_cursor, key, value)`.
    pub fn next_entry(&self, start_idx: usize) -> Option<(usize, Value, Value)> {
        let mut idx = start_idx;
        while idx < self.entries.len() {
            if let Some((k, v)) = &self.entries[idx] {
                return Some((idx + 1, k.clone(), v.real_val()));
            }
            idx += 1;
        }
        None
    }

    /// Shallow-clones the table entries and delegate reference (`clone` operator).
    pub fn shallow_clone(&self) -> Self {
        let mut out = Self {
            entries: Vec::with_capacity(self.index.len()),
            index: HashMap::with_capacity(self.index.len()),
            delegate: self.delegate.as_ref().map(Rc::clone),
        };
        for (k, v) in self.entries.iter().flatten() {
            if let Some(tk) = TableKey::from_value(k) {
                let idx = out.entries.len();
                out.entries.push(Some((k.clone(), v.clone())));
                out.index.insert(tk, idx);
            }
        }
        out
    }

    /// Iterates live `(key, value)` pairs in insertion order.
    pub fn iter(&self) -> impl Iterator<Item = (&Value, &Value)> {
        self.entries.iter().flatten().map(|(k, v)| (k, v))
    }
}

/// Squirrel 2.2.4 bytecode closure.
///
/// Verified at `0x1402549a0`: outer values and default parameters are captured by value at
/// closure creation time and remain immutable, so `Closure` requires no `RefCell`.
pub struct Closure {
    pub proto: Rc<FunctionProto>,
    /// Optional bound environment set via `closure.bindenv(env)` (stored as `WeakRef` or strong value).
    pub env: Option<Value>,
    /// Captured free variables (`otLOCAL`, `otSYMBOL`, `otOUTER`).
    pub outer_values: Box<[Value]>,
    /// Captured default parameter values evaluated in the enclosing scope.
    pub default_params: Box<[Value]>,
    /// Root table captured when the closure was created (or `None` to use the VM's current root).
    pub root: Option<TableRef>,
}

impl Closure {
    /// Creates a top-level closure from a `FunctionProto` with no outer values or default params.
    pub fn new_root(proto: Rc<FunctionProto>, root: Option<TableRef>) -> ClosureRef {
        Rc::new(Self {
            proto,
            env: None,
            outer_values: Box::new([]),
            default_params: Box::new([]),
            root,
        })
    }

    /// Returns a cloned closure bound to `env` (`closure.bindenv(env)`).
    pub fn bind_env(&self, env: Value) -> ClosureRef {
        Rc::new(Self {
            proto: Rc::clone(&self.proto),
            env: Some(env),
            outer_values: self.outer_values.clone(),
            default_params: self.default_params.clone(),
            root: self.root.as_ref().map(Rc::clone),
        })
    }
}

/// Native Rust function exposed as a Squirrel callable (`OT_NATIVECLOSURE`).
pub struct NativeClosure {
    pub name: SqString,
    pub func: NativeFn,
    pub env: Option<Value>,
}

impl NativeClosure {
    /// Creates a new native closure.
    pub fn new(name: impl Into<SqString>, func: NativeFn) -> NativeClosureRef {
        Rc::new(Self {
            name: name.into(),
            func,
            env: None,
        })
    }

    /// Returns a cloned native closure bound to `env`.
    pub fn bind_env(&self, env: Value) -> NativeClosureRef {
        Rc::new(Self {
            name: self.name.share(),
            func: Rc::clone(&self.func),
            env: Some(env),
        })
    }
}

/// Squirrel 2.2.4 metamethods (`SQMetaMethod`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum MetaMethod {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 3,
    Unm = 4,
    Modulo = 5,
    Set = 6,
    Get = 7,
    TypeOf = 8,
    NextI = 9,
    Cmp = 10,
    Call = 11,
    Cloned = 12,
    NewSlot = 13,
    DelSlot = 14,
    ToString = 15,
    NewMember = 16,
    Inherited = 17,
    /// M2LIB Squirrel 2.2.4 custom metamethod for `in` (`OP_EXISTS`, verified at `0x140251be0`).
    Exist = 18,
}

impl MetaMethod {
    pub const COUNT: usize = 19;

    /// Returns the Squirrel slot name for this metamethod.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Add => "_add",
            Self::Sub => "_sub",
            Self::Mul => "_mul",
            Self::Div => "_div",
            Self::Unm => "_unm",
            Self::Modulo => "_modulo",
            Self::Set => "_set",
            Self::Get => "_get",
            Self::TypeOf => "_typeof",
            Self::NextI => "_nexti",
            Self::Cmp => "_cmp",
            Self::Call => "_call",
            Self::Cloned => "_cloned",
            Self::NewSlot => "_newslot",
            Self::DelSlot => "_delslot",
            Self::ToString => "_tostring",
            Self::NewMember => "_newmember",
            Self::Inherited => "_inherited",
            Self::Exist => "_exist",
        }
    }

    /// Parses a slot name into a `MetaMethod` if it matches one.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "_add" => Some(Self::Add),
            "_sub" => Some(Self::Sub),
            "_mul" => Some(Self::Mul),
            "_div" => Some(Self::Div),
            "_unm" => Some(Self::Unm),
            "_modulo" => Some(Self::Modulo),
            "_set" => Some(Self::Set),
            "_get" => Some(Self::Get),
            "_typeof" => Some(Self::TypeOf),
            "_nexti" => Some(Self::NextI),
            "_cmp" => Some(Self::Cmp),
            "_call" => Some(Self::Call),
            "_cloned" => Some(Self::Cloned),
            "_newslot" => Some(Self::NewSlot),
            "_delslot" => Some(Self::DelSlot),
            "_tostring" => Some(Self::ToString),
            "_newmember" => Some(Self::NewMember),
            "_inherited" => Some(Self::Inherited),
            "_exist" => Some(Self::Exist),
            _ => None,
        }
    }

    /// Maps an arithmetic operator byte (`+`, `-`, `*`, `/`, `%`) to its metamethod.
    pub const fn from_arith_op(op: u8) -> Option<Self> {
        match op {
            b'+' => Some(Self::Add),
            b'-' => Some(Self::Sub),
            b'*' => Some(Self::Mul),
            b'/' => Some(Self::Div),
            b'%' => Some(Self::Modulo),
            _ => None,
        }
    }
}

/// Kind of slot stored inside a [`SqClass`].
#[derive(Clone)]
pub enum ClassMemberKind {
    /// Instance field with index into `SqClass::default_values` / `SqInstance::values`.
    Field(usize),
    /// Method or static member stored directly on the class.
    Method(Value),
}

/// One member declaration in a [`SqClass`].
#[derive(Clone)]
pub struct ClassMember {
    pub key: Value,
    pub kind: ClassMemberKind,
    pub attributes: Value,
}

/// Factory function that creates default Rust userdata for a native class instance.
pub type UserdataFactory = Rc<dyn Fn() -> Box<dyn Any>>;

/// Squirrel 2.2.4 class object (`SQClass`).
pub struct SqClass {
    pub base: Option<ClassRef>,
    pub locked: bool,
    pub members: Vec<Option<ClassMember>>,
    pub member_index: HashMap<TableKey, usize>,
    pub default_values: Vec<Value>,
    pub metamethods: [Option<Value>; MetaMethod::COUNT],
    pub attributes: Value,
    pub native_type_id: Option<TypeId>,
    pub userdata_factory: Option<UserdataFactory>,
}

impl SqClass {
    /// Creates an empty root class (no base class).
    pub fn new(attributes: Value) -> Self {
        Self {
            base: None,
            locked: false,
            members: Vec::new(),
            member_index: HashMap::new(),
            default_values: Vec::new(),
            metamethods: std::array::from_fn(|_| None),
            attributes,
            native_type_id: None,
            userdata_factory: None,
        }
    }

    /// Creates a derived class inheriting all members, defaults, metamethods, and native userdata
    /// factory from `base` (matching `SQClass::Create` at `0x140264e30`).
    pub fn new_derived(base: ClassRef, attributes: Value) -> Self {
        let b = base.borrow();
        let out = Self {
            base: Some(Rc::clone(&base)),
            locked: false,
            members: b.members.clone(),
            member_index: b.member_index.clone(),
            default_values: b.default_values.clone(),
            metamethods: b.metamethods.clone(),
            attributes,
            native_type_id: b.native_type_id,
            userdata_factory: b.userdata_factory.as_ref().map(Rc::clone),
        };
        drop(b);
        out
    }

    /// Wraps a `SqClass` in a `ClassRef`.
    pub fn into_ref(self) -> ClassRef {
        Rc::new(RefCell::new(self))
    }

    /// Adds or replaces a member slot on this class (`OP_NEWSLOT` / `OP_NEWSLOTA`).
    pub fn new_slot(&mut self, key: Value, val: Value, is_static: bool) -> Result<(), VmError> {
        let tk = TableKey::from_value(&key)
            .ok_or_else(|| VmError::runtime("null is not a valid class member key"))?;

        let is_method = is_static || matches!(val, Value::Closure(_) | Value::NativeClosure(_));

        // Update cached metamethod table when a metamethod name is assigned.
        if let Value::String(s) = &key {
            if let Some(mm) = MetaMethod::from_name(s.as_str()) {
                self.metamethods[mm as usize] = Some(val.clone());
            }
        }

        if let Some(&idx) = self.member_index.get(&tk) {
            // Overriding an existing member (allowed even on derived classes or before locking).
            if let Some(member) = &mut self.members[idx] {
                match (&mut member.kind, is_method) {
                    (ClassMemberKind::Field(field_idx), false) => {
                        self.default_values[*field_idx] = val;
                    }
                    (ClassMemberKind::Method(slot), true) => {
                        *slot = val;
                    }
                    (_, true) => {
                        member.kind = ClassMemberKind::Method(val);
                    }
                    (_, false) => {
                        let field_idx = self.default_values.len();
                        self.default_values.push(val);
                        member.kind = ClassMemberKind::Field(field_idx);
                    }
                }
            }
            return Ok(());
        }

        if self.locked {
            return Err(VmError::runtime(
                "trying to add a slot to a locked class (already instantiated)",
            ));
        }

        let kind = if is_method {
            ClassMemberKind::Method(val)
        } else {
            let field_idx = self.default_values.len();
            self.default_values.push(val);
            ClassMemberKind::Field(field_idx)
        };

        let idx = self.members.len();
        self.members.push(Some(ClassMember {
            key,
            kind,
            attributes: Value::Null,
        }));
        self.member_index.insert(tk, idx);
        Ok(())
    }

    /// Sets attributes for a class member (or class-level attributes when `key` is `Null`).
    pub fn set_attributes(&mut self, key: &Value, attrs: Value) -> bool {
        if matches!(key, Value::Null) {
            self.attributes = attrs;
            return true;
        }
        let Some(tk) = TableKey::from_value(key) else {
            return false;
        };
        let Some(&idx) = self.member_index.get(&tk) else {
            return false;
        };
        if let Some(member) = &mut self.members[idx] {
            member.attributes = attrs;
            true
        } else {
            false
        }
    }

    /// Reads attributes for a class member (or class-level attributes when `key` is `Null`).
    pub fn get_attributes(&self, key: &Value) -> Option<Value> {
        if matches!(key, Value::Null) {
            return Some(self.attributes.clone());
        }
        let tk = TableKey::from_value(key)?;
        let &idx = self.member_index.get(&tk)?;
        self.members[idx].as_ref().map(|m| m.attributes.clone())
    }

    /// Looks up a member value on the class itself.
    pub fn get(&self, key: &Value) -> Option<Value> {
        let tk = TableKey::from_value(key)?;
        let &idx = self.member_index.get(&tk)?;
        let member = self.members[idx].as_ref()?;
        Some(match &member.kind {
            ClassMemberKind::Field(fidx) => self.default_values[*fidx].real_val(),
            ClassMemberKind::Method(v) => v.real_val(),
        })
    }

    /// Looks up a member value by string name.
    pub fn get_str(&self, name: &str) -> Option<Value> {
        let tk = TableKey::String(SqString::new(name));
        let &idx = self.member_index.get(&tk)?;
        let member = self.members[idx].as_ref()?;
        Some(match &member.kind {
            ClassMemberKind::Field(fidx) => self.default_values[*fidx].real_val(),
            ClassMemberKind::Method(v) => v.real_val(),
        })
    }

    /// Updates an existing member slot on the class (used for static fields or defaults).
    pub fn set(&mut self, key: &Value, val: Value) -> bool {
        let Some(tk) = TableKey::from_value(key) else {
            return false;
        };
        let Some(&idx) = self.member_index.get(&tk) else {
            return false;
        };
        if let Value::String(s) = key {
            if let Some(mm) = MetaMethod::from_name(s.as_str()) {
                self.metamethods[mm as usize] = Some(val.clone());
            }
        }
        if let Some(member) = &mut self.members[idx] {
            match &mut member.kind {
                ClassMemberKind::Field(fidx) => {
                    self.default_values[*fidx] = val;
                    true
                }
                ClassMemberKind::Method(slot) => {
                    *slot = val;
                    true
                }
            }
        } else {
            false
        }
    }

    /// Checks whether a member exists on this class.
    pub fn exists(&self, key: &Value) -> bool {
        TableKey::from_value(key).is_some_and(|tk| self.member_index.contains_key(&tk))
    }

    /// Looks up a cached metamethod on this class.
    #[inline]
    pub fn metamethod(&self, mm: MetaMethod) -> Option<Value> {
        self.metamethods[mm as usize].clone()
    }

    /// Advances a `foreach` cursor over class members (`SQClass::Next`).
    pub fn next_member(&self, start_idx: usize) -> Option<(usize, Value, Value)> {
        let mut idx = start_idx;
        while idx < self.members.len() {
            if let Some(member) = &self.members[idx] {
                let val = match &member.kind {
                    ClassMemberKind::Field(fidx) => self.default_values[*fidx].real_val(),
                    ClassMemberKind::Method(v) => v.real_val(),
                };
                return Some((idx + 1, member.key.clone(), val));
            }
            idx += 1;
        }
        None
    }

    /// Attaches `base` as the superclass of an unlocked root native class and copies any missing
    /// methods and metamethods from `base` without overwriting methods already defined on `self`.
    pub fn inherit_missing_from(&mut self, base: &ClassRef) {
        if self.base.is_none() {
            self.base = Some(Rc::clone(base));
        }
        let b = base.borrow();
        for m in b.members.iter().flatten() {
            if let ClassMemberKind::Method(val) = &m.kind {
                if let Some(tk) = TableKey::from_value(&m.key) {
                    if !self.member_index.contains_key(&tk) {
                        let idx = self.members.len();
                        self.members.push(Some(ClassMember {
                            key: m.key.clone(),
                            kind: ClassMemberKind::Method(val.clone()),
                            attributes: m.attributes.clone(),
                        }));
                        self.member_index.insert(tk, idx);
                    }
                }
            }
        }
        for (i, mm) in b.metamethods.iter().enumerate() {
            if self.metamethods[i].is_none() {
                self.metamethods[i] = mm.clone();
            }
        }
    }

    /// Creates a new [`SqInstance`] of `class_ref`, locking the class.
    pub fn create_instance(class_ref: &ClassRef) -> InstanceRef {
        let mut cls = class_ref.borrow_mut();
        cls.locked = true;
        let values = cls.default_values.clone();
        let userdata = cls.userdata_factory.as_ref().map(|f| f());
        drop(cls);
        Rc::new(RefCell::new(SqInstance {
            class: Rc::clone(class_ref),
            values,
            userdata,
            object_delegate: None,
        }))
    }
}

/// Checks if `cls` is equal to or inherits from `target` (`instanceof`).
pub fn class_is_subclass_of(cls: &ClassRef, target: &ClassRef) -> bool {
    let mut cur = Some(Rc::clone(cls));
    while let Some(c) = cur {
        if Rc::ptr_eq(&c, target) {
            return true;
        }
        cur = c.borrow().base.as_ref().map(Rc::clone);
    }
    false
}

/// Squirrel 2.2.4 class instance (`SQInstance`), optionally carrying typed Rust userdata.
pub struct SqInstance {
    pub class: ClassRef,
    pub values: Vec<Value>,
    pub userdata: Option<Box<dyn Any>>,
    /// Optional M2LIB `Object.setDelegate(obj)` delegate target (independent of typed `userdata`).
    pub object_delegate: Option<Value>,
}

impl SqInstance {
    /// Looks up a field or method on this instance.
    pub fn get(&self, key: &Value) -> Option<Value> {
        let tk = TableKey::from_value(key)?;
        let cls = self.class.borrow();
        let &idx = cls.member_index.get(&tk)?;
        let member = cls.members[idx].as_ref()?;
        Some(match &member.kind {
            ClassMemberKind::Field(fidx) => self.values[*fidx].real_val(),
            ClassMemberKind::Method(v) => v.real_val(),
        })
    }

    /// Sets an existing field on this instance. Returns `Ok(true)` if updated, `Ok(false)` if not
    /// found, or `Err` if trying to overwrite a method.
    pub fn set(&mut self, key: &Value, val: Value) -> Result<bool, VmError> {
        let Some(tk) = TableKey::from_value(key) else {
            return Ok(false);
        };
        let cls = self.class.borrow();
        let Some(&idx) = cls.member_index.get(&tk) else {
            return Ok(false);
        };
        let Some(member) = cls.members[idx].as_ref() else {
            return Ok(false);
        };
        match member.kind {
            ClassMemberKind::Field(fidx) => {
                self.values[fidx] = val;
                Ok(true)
            }
            ClassMemberKind::Method(_) => Err(VmError::runtime(
                "cannot overwrite class method on an instance",
            )),
        }
    }

    /// Returns `true` if `key` exists on this instance's class.
    pub fn exists(&self, key: &Value) -> bool {
        self.class.borrow().exists(key)
    }

    /// Checks whether this instance is an instance of `class_ref`.
    pub fn is_instance_of(&self, class_ref: &ClassRef) -> bool {
        class_is_subclass_of(&self.class, class_ref)
    }

    /// Borrows the attached Rust userdata if its type matches `T`.
    pub fn userdata_ref<T: 'static>(&self) -> Option<&T> {
        self.userdata.as_deref().and_then(|u| u.downcast_ref::<T>())
    }

    /// Mutably borrows the attached Rust userdata if its type matches `T`.
    pub fn userdata_mut<T: 'static>(&mut self) -> Option<&mut T> {
        self.userdata
            .as_deref_mut()
            .and_then(|u| u.downcast_mut::<T>())
    }

    /// Replaces the attached Rust userdata with a new value of type `T`.
    pub fn set_userdata<T: 'static>(&mut self, data: T) {
        self.userdata = Some(Box::new(data));
    }

    /// Shallow-clones the instance fields (and calls the class's userdata factory if any).
    pub fn shallow_clone(&self) -> Self {
        let userdata = self.class.borrow().userdata_factory.as_ref().map(|f| f());
        Self {
            class: Rc::clone(&self.class),
            values: self.values.clone(),
            userdata,
            object_delegate: self.object_delegate.clone(),
        }
    }
}

/// Builder for registering native Rust classes (e.g. `Layer`, `Window`, `Motion`, `Thread`)
/// into a [`Vm`].
pub struct NativeClassBuilder {
    class: SqClass,
}

impl NativeClassBuilder {
    /// Starts a new native class definition.
    pub fn new() -> Self {
        Self {
            class: SqClass::new(Value::Null),
        }
    }

    /// Starts a new native class inheriting from `base`.
    pub fn derived(base: ClassRef) -> Self {
        Self {
            class: SqClass::new_derived(base, Value::Null),
        }
    }

    /// Associates a Rust userdata type `T` initialized via `factory` on every new instance.
    pub fn userdata<T: 'static>(mut self, factory: impl Fn() -> T + 'static) -> Self {
        self.class.native_type_id = Some(TypeId::of::<T>());
        self.class.userdata_factory = Some(Rc::new(move || Box::new(factory())));
        self
    }

    /// Adds a native method (including `"constructor"`, `"_get"`, `"_set"`, `"_tostring"`, etc.).
    pub fn method(
        mut self,
        name: &str,
        func: impl Fn(&mut Vm, NativeArgs) -> Result<Value, VmError> + 'static,
    ) -> Self {
        let nc = NativeClosure::new(name, Rc::new(func));
        let _ = self
            .class
            .new_slot(Value::string(name), Value::NativeClosure(nc), false);
        self
    }

    /// Adds a default instance field.
    pub fn field(mut self, name: &str, default_val: Value) -> Self {
        let _ = self.class.new_slot(Value::string(name), default_val, false);
        self
    }

    /// Adds a static class slot (constant or static method).
    pub fn static_slot(mut self, name: &str, val: Value) -> Self {
        let _ = self.class.new_slot(Value::string(name), val, true);
        self
    }

    /// Finalizes the builder into a [`ClassRef`].
    pub fn build(self) -> ClassRef {
        self.class.into_ref()
    }
}

impl Default for NativeClassBuilder {
    fn default() -> Self {
        Self::new()
    }
}

/// Execution state of a Squirrel 2.2.4 [`SqGenerator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeneratorState {
    Running = 0,
    Suspended = 1,
    Dead = 2,
}

/// Saved exception handler (`try`/`catch` trap) belonging to a suspended generator frame.
#[derive(Debug, Clone, Copy)]
pub struct SavedTrap {
    pub stack_offset: usize,
    pub target_reg: u8,
    pub catch_pc: usize,
}

/// Squirrel 2.2.4 generator (stackless coroutine supporting `yield` / `resume` / `foreach`).
pub struct SqGenerator {
    pub state: GeneratorState,
    pub closure: ClosureRef,
    pub stack: Vec<Value>,
    pub vargs: Vec<Value>,
    pub pc: usize,
    pub traps: Vec<SavedTrap>,
    /// Register in the generator's own frame that receives a resume value if `yield` produced one.
    pub yield_target: Option<u8>,
    pub started: bool,
}

impl SqGenerator {
    /// Creates a new suspended generator ready for its first `resume`.
    pub fn new(closure: ClosureRef, stack: Vec<Value>, vargs: Vec<Value>) -> GeneratorRef {
        Rc::new(RefCell::new(Self {
            state: GeneratorState::Suspended,
            closure,
            stack,
            vargs,
            pc: 0,
            traps: Vec::new(),
            yield_target: None,
            started: false,
        }))
    }
}

/// Weak reference to any ref-counted Squirrel heap object (`OT_WEAKREF`).
#[derive(Clone)]
pub enum WeakRefValue {
    String(Weak<str>),
    Table(Weak<RefCell<Table>>),
    Array(Weak<RefCell<Vec<Value>>>),
    Closure(Weak<Closure>),
    NativeClosure(Weak<NativeClosure>),
    Class(Weak<RefCell<SqClass>>),
    Instance(Weak<RefCell<SqInstance>>),
    Generator(Weak<RefCell<SqGenerator>>),
}

impl WeakRefValue {
    /// Creates a weak reference for a `SqString`.
    pub fn from_string(s: &SqString) -> Self {
        Self::String(s.downgrade())
    }

    /// Upgrades the weak reference to its strong `Value`, or `Value::Null` if the target was freed.
    pub fn upgrade(&self) -> Value {
        match self {
            Self::String(w) => w
                .upgrade()
                .map_or(Value::Null, |rc| Value::String(SqString::from_rc(rc))),
            Self::Table(w) => w.upgrade().map_or(Value::Null, Value::Table),
            Self::Array(w) => w.upgrade().map_or(Value::Null, Value::Array),
            Self::Closure(w) => w.upgrade().map_or(Value::Null, Value::Closure),
            Self::NativeClosure(w) => w.upgrade().map_or(Value::Null, Value::NativeClosure),
            Self::Class(w) => w.upgrade().map_or(Value::Null, Value::Class),
            Self::Instance(w) => w.upgrade().map_or(Value::Null, Value::Instance),
            Self::Generator(w) => w.upgrade().map_or(Value::Null, Value::Generator),
        }
    }

    /// Checks whether two weak references point to the same underlying allocation.
    pub fn ptr_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::String(a), Self::String(b)) => Weak::ptr_eq(a, b),
            (Self::Table(a), Self::Table(b)) => Weak::ptr_eq(a, b),
            (Self::Array(a), Self::Array(b)) => Weak::ptr_eq(a, b),
            (Self::Closure(a), Self::Closure(b)) => Weak::ptr_eq(a, b),
            (Self::NativeClosure(a), Self::NativeClosure(b)) => Weak::ptr_eq(a, b),
            (Self::Class(a), Self::Class(b)) => Weak::ptr_eq(a, b),
            (Self::Instance(a), Self::Instance(b)) => Weak::ptr_eq(a, b),
            (Self::Generator(a), Self::Generator(b)) => Weak::ptr_eq(a, b),
            _ => false,
        }
    }

    /// Returns a stable pointer address for debug formatting.
    pub fn identity_addr(&self) -> usize {
        match self {
            Self::String(w) => w.as_ptr() as *const u8 as usize,
            Self::Table(w) => w.as_ptr() as usize,
            Self::Array(w) => w.as_ptr() as usize,
            Self::Closure(w) => w.as_ptr() as usize,
            Self::NativeClosure(w) => w.as_ptr() as usize,
            Self::Class(w) => w.as_ptr() as usize,
            Self::Instance(w) => w.as_ptr() as usize,
            Self::Generator(w) => w.as_ptr() as usize,
        }
    }
}
