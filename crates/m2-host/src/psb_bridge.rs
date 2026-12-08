//! Zero-copy Squirrel bridge for M2LIB PSB files (`PSBObject`, `PSBValue`, `PSBFile`, `Binary`).
//!
//! Verified against `sgre_steam.exe`:
//! - `PSBObject` (`0x14022ad60`): `getRoot`, `preparePurge`, `purgeStreamEntity`, `totalStreamEntitySize`.
//! - `PSBValue` (`0x14022b270`): `len`, `_get` (`0x14022a4d0`), `_nexti` (`0x14022a6f0`),
//!   `_exist` (`0x14022a3d0`), `_typeof` (`0x14022a980`: `"array"` / `"table"` / `"null"`),
//!   static `getValue` (`0x14022abc0`).
//! - `Binary` (`0x14022b9e0`): `at`, `size`.
//! - `PSBFile` (`0x14004e990`): `open`, `check`.
//!
//! Both `PSBObject` and `PSBValue` hold a shared [`Arc<[u8]>`] to the underlying PSB bytes with
//! zero copies of the PSB buffer; nested `PSBValue` views store only a compact navigation path.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use m2_archive::{PsbRef, ValueRef};
use m2_squirrel::{
    ClassRef, NativeArgs, NativeClassBuilder, SqClass, SqString, Table, Value, Vm, VmError,
};

use crate::vfs::Vfs;

/// Compact navigation step inside a PSB tree (zero string allocation).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PsbStep {
    /// Object key lookup by interned PSB name ID.
    Key(u32),
    /// List element lookup by 0-based index.
    Index(usize),
}

/// Shared userdata attached to a Squirrel `PSBObject` or `PSBFile` instance.
pub struct PsbObjectData {
    // Shared immutable PSB buffer (never copied when creating child PSBValue handles).
    pub bytes: Arc<[u8]>,
    pub path: String,
}

impl PsbObjectData {
    /// Parses a zero-copy [`PsbRef`] view over the stored bytes.
    pub fn psb(&self) -> Result<PsbRef<'_>, VmError> {
        PsbRef::parse(&self.bytes).map_err(|e| VmError::runtime(format!("invalid PSB: {e}")))
    }
}

/// Shared userdata attached to a Squirrel `PSBValue` instance.
pub struct PsbValueData {
    // Shared immutable PSB buffer from parent PSBObject.
    pub bytes: Arc<[u8]>,
    // Navigation steps from PSB root to this value (typically depth 0..4).
    pub steps: Vec<PsbStep>,
    // Cached sorted key names populated lazily on the first `_nexti` iteration of an object.
    pub iter_keys: Option<Vec<String>>,
}

impl PsbValueData {
    /// Resolves this handle to a borrowed [`ValueRef`] inside the underlying PSB buffer.
    pub fn resolve<'a>(&'a self) -> Result<(PsbRef<'a>, ValueRef<'a>), VmError> {
        let psb = PsbRef::parse(&self.bytes)
            .map_err(|e| VmError::runtime(format!("invalid PSB: {e}")))?;
        let mut cur = psb
            .root()
            .map_err(|e| VmError::runtime(format!("invalid PSB root: {e}")))?;
        for &step in &self.steps {
            cur = match (cur, step) {
                (ValueRef::Object(obj), PsbStep::Key(name_id)) => obj
                    .get_by_name_id(name_id)
                    .map_err(|e| VmError::runtime(format!("PSB object lookup failed: {e}")))?
                    .ok_or_else(|| VmError::runtime("PSB key disappeared"))?,
                (ValueRef::List(list), PsbStep::Index(idx)) => list
                    .get(idx)
                    .map_err(|e| VmError::runtime(format!("PSB list lookup failed: {e}")))?
                    .ok_or_else(|| VmError::runtime("PSB index out of bounds"))?,
                _ => return Err(VmError::runtime("invalid PSB navigation path")),
            };
        }
        Ok((psb, cur))
    }

    /// Returns the raw byte slice if this `PSBValue` points to a `Resource` or `ExtraResource`.
    pub fn as_resource_bytes(&self) -> Result<Option<&[u8]>, VmError> {
        let (psb, val) = self.resolve()?;
        match val {
            ValueRef::Resource(id) => psb
                .get_chunk(id)
                .map(Some)
                .map_err(|e| VmError::runtime(format!("PSB chunk {id}: {e}"))),
            ValueRef::ExtraResource(id) => psb
                .get_extra_chunk(id)
                .map(Some)
                .map_err(|e| VmError::runtime(format!("PSB extra chunk {id}: {e}"))),
            _ => Ok(None),
        }
    }
}

/// Shared userdata attached to a Squirrel `Binary` instance (`0x14022b9e0`).
pub struct BinaryData {
    // Shared immutable byte slice (backed by VFS/PSB or save buffer).
    pub bytes: Arc<[u8]>,
    pub offset: usize,
    pub len: usize,
}

impl BinaryData {
    /// Creates a `BinaryData` covering an entire shared buffer.
    pub fn from_arc(bytes: Arc<[u8]>) -> Self {
        let len = bytes.len();
        Self {
            bytes,
            offset: 0,
            len,
        }
    }

    /// Returns the active slice view.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        let end = self.offset.saturating_add(self.len).min(self.bytes.len());
        let start = self.offset.min(end);
        &self.bytes[start..end]
    }
}

/// Registered class handles for PSB/Binary types so other host subsystems can instantiate them.
#[derive(Clone)]
pub struct PsbClasses {
    pub psb_object: ClassRef,
    pub psb_value: ClassRef,
    pub psb_file: ClassRef,
    pub binary: ClassRef,
}

impl PsbClasses {
    /// Wraps an already-validated PSB buffer in a `PSBObject` Squirrel instance.
    pub fn wrap_psb_object(&self, bytes: Arc<[u8]>, path: String) -> Value {
        let inst = SqClass::create_instance(&self.psb_object);
        inst.borrow_mut()
            .set_userdata(PsbObjectData { bytes, path });
        Value::Instance(inst)
    }

    /// Wraps a PSB root or nested node in a `PSBValue` Squirrel instance.
    pub fn wrap_psb_value(&self, bytes: Arc<[u8]>, steps: Vec<PsbStep>) -> Value {
        let inst = SqClass::create_instance(&self.psb_value);
        inst.borrow_mut().set_userdata(PsbValueData {
            bytes,
            steps,
            iter_keys: None,
        });
        Value::Instance(inst)
    }

    /// Wraps a byte buffer in a `Binary` Squirrel instance.
    pub fn wrap_binary(&self, bytes: Arc<[u8]>) -> Value {
        let inst = SqClass::create_instance(&self.binary);
        inst.borrow_mut().set_userdata(BinaryData::from_arc(bytes));
        Value::Instance(inst)
    }
}

/// Converts a PSB [`ValueRef`] into a Squirrel [`Value`], returning a lazy zero-copy `PSBValue`
/// wrapper for lists, objects, and resources (matching `PSBValue::_get` at `0x14022a4d0`).
pub fn psb_value_to_sq_lazy(
    classes: &PsbClasses,
    bytes: &Arc<[u8]>,
    steps: Vec<PsbStep>,
    val: ValueRef<'_>,
) -> Value {
    match val {
        ValueRef::Null => Value::Null,
        ValueRef::Bool(b) => Value::Bool(b),
        ValueRef::Int(i) => Value::Int(i as i32),
        ValueRef::Float(f) => Value::Float(f),
        ValueRef::Double(d) => Value::Float(d as f32),
        ValueRef::String(s) => Value::string(s),
        ValueRef::List(_)
        | ValueRef::Object(_)
        | ValueRef::Resource(_)
        | ValueRef::ExtraResource(_) => classes.wrap_psb_value(Arc::clone(bytes), steps),
    }
}

/// Eagerly converts a `PSBValue` (or raw PSB tree) into native Squirrel `Table`/`Array` values.
///
/// Used when scripts call `convertPSBValue` or need mutable Squirrel containers from PSB config.
pub fn psb_value_to_sq_eager(
    classes: &PsbClasses,
    psb: PsbRef<'_>,
    val: ValueRef<'_>,
) -> Result<Value, VmError> {
    match val {
        ValueRef::Null => Ok(Value::Null),
        ValueRef::Bool(b) => Ok(Value::Bool(b)),
        ValueRef::Int(i) => Ok(Value::Int(i as i32)),
        ValueRef::Float(f) => Ok(Value::Float(f)),
        ValueRef::Double(d) => Ok(Value::Float(d as f32)),
        ValueRef::String(s) => Ok(Value::string(s)),
        ValueRef::Resource(id) => {
            let chunk = psb
                .get_chunk(id)
                .map_err(|e| VmError::runtime(format!("PSB chunk {id}: {e}")))?;
            Ok(classes.wrap_binary(Arc::from(chunk)))
        }
        ValueRef::ExtraResource(id) => {
            let chunk = psb
                .get_extra_chunk(id)
                .map_err(|e| VmError::runtime(format!("PSB extra chunk {id}: {e}")))?;
            Ok(classes.wrap_binary(Arc::from(chunk)))
        }
        ValueRef::List(list) => {
            let mut arr = Vec::with_capacity(list.len());
            for item in list.iter() {
                let child = item.map_err(|e| VmError::runtime(format!("PSB list: {e}")))?;
                arr.push(psb_value_to_sq_eager(classes, psb, child)?);
            }
            Ok(Value::Array(Rc::new(RefCell::new(arr))))
        }
        ValueRef::Object(obj) => {
            let tbl = Table::with_capacity_ref(obj.len());
            {
                let mut t = tbl.borrow_mut();
                let mut key_buf = String::new();
                for slot in 0..obj.len() {
                    if let Some((name_id, child)) = obj
                        .entry_by_slot(slot)
                        .map_err(|e| VmError::runtime(format!("PSB object: {e}")))?
                    {
                        psb.resolve_name_into(name_id, &mut key_buf)
                            .map_err(|e| VmError::runtime(format!("PSB key: {e}")))?;
                        let sq_child = psb_value_to_sq_eager(classes, psb, child)?;
                        t.insert_str(&key_buf, sq_child);
                    }
                }
            }
            Ok(Value::Table(tbl))
        }
    }
}

/// Registers `Binary`, `PSBValue`, `PSBObject`, and `PSBFile` classes into `vm`.
pub fn register_psb_classes(vm: &mut Vm, vfs: Rc<RefCell<Vfs>>) -> PsbClasses {
    // 1. Binary (`0x14022b9e0`)
    let binary_cls = NativeClassBuilder::new()
        .userdata(|| BinaryData {
            bytes: Arc::from([] as [u8; 0]),
            offset: 0,
            len: 0,
        })
        .method("constructor", |vm, args| {
            // Optional size argument creates a zero-filled binary buffer.
            if let Some(sz) = args.get(vm, 0).and_then(Value::to_numeric_i32) {
                let len = sz.max(0) as usize;
                if let Some(inst) = args.this(vm).as_instance().cloned() {
                    let buf: Arc<[u8]> = Arc::from(vec![0u8; len].into_boxed_slice());
                    inst.borrow_mut().set_userdata(BinaryData::from_arc(buf));
                }
            }
            Ok(Value::Null)
        })
        .method("at", |vm, args| {
            let idx = args.int(vm, 0)?;
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("Binary.at requires instance"))?;
            let guard = inst.borrow();
            let data = guard
                .userdata_ref::<BinaryData>()
                .ok_or_else(|| VmError::runtime("Binary userdata missing"))?;
            let slice = data.as_slice();
            if idx < 0 || idx as usize >= slice.len() {
                return Err(VmError::runtime("Binary.at index out of bounds"));
            }
            Ok(Value::Int(i32::from(slice[idx as usize])))
        })
        .method("size", |vm, args| {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("Binary.size requires instance"))?;
            let guard = inst.borrow();
            let size = guard
                .userdata_ref::<BinaryData>()
                .map_or(0, |d| d.as_slice().len() as i32);
            Ok(Value::Int(size))
        })
        .method("len", |vm, args| {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("Binary.len requires instance"))?;
            let guard = inst.borrow();
            let size = guard
                .userdata_ref::<BinaryData>()
                .map_or(0, |d| d.as_slice().len() as i32);
            Ok(Value::Int(size))
        })
        .build();

    // 2. PSBValue (`0x14022b270`)
    // We build a placeholder Rc<RefCell<Option<PsbClasses>>> so PSBValue::_get can wrap nested
    // PSBValue instances without cyclic construction issues.
    let classes_slot: Rc<RefCell<Option<PsbClasses>>> = Rc::new(RefCell::new(None));

    let get_impl = {
        let classes_slot = Rc::clone(&classes_slot);
        move |vm: &mut Vm, args: NativeArgs| -> Result<Value, VmError> {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("PSBValue._get requires instance"))?
                .clone();
            let key = args.get_or_null(vm, 0).clone();
            let guard = inst.borrow();
            let data = guard
                .userdata_ref::<PsbValueData>()
                .ok_or_else(|| VmError::runtime("PSBValue userdata missing"))?;
            let (psb, cur) = data.resolve()?;
            let classes_opt = classes_slot.borrow();
            let classes = classes_opt
                .as_ref()
                .ok_or_else(|| VmError::runtime("PsbClasses uninitialized"))?;

            match cur {
                ValueRef::List(list) => {
                    let Some(idx) = key.to_numeric_i32() else {
                        return Err(vm.throw_null());
                    };
                    if idx < 0 || idx as usize >= list.len() {
                        return Err(vm.throw_null());
                    }
                    let child = list
                        .get(idx as usize)
                        .map_err(|e| VmError::runtime(format!("PSB list get: {e}")))?
                        .ok_or_else(|| vm.throw_null())?;
                    let mut next_steps = Vec::with_capacity(data.steps.len() + 1);
                    next_steps.extend_from_slice(&data.steps);
                    next_steps.push(PsbStep::Index(idx as usize));
                    Ok(psb_value_to_sq_lazy(
                        classes,
                        &data.bytes,
                        next_steps,
                        child,
                    ))
                }
                ValueRef::Object(obj) => {
                    let Some(key_str) = key.as_str() else {
                        return Err(vm.throw_null());
                    };
                    let Some(name_id) = psb.find_name_id(key_str) else {
                        return Err(vm.throw_null());
                    };
                    let Some(child) = obj
                        .get_by_name_id(name_id)
                        .map_err(|e| VmError::runtime(format!("PSB object get: {e}")))?
                    else {
                        return Err(vm.throw_null());
                    };
                    let mut next_steps = Vec::with_capacity(data.steps.len() + 1);
                    next_steps.extend_from_slice(&data.steps);
                    next_steps.push(PsbStep::Key(name_id));
                    Ok(psb_value_to_sq_lazy(
                        classes,
                        &data.bytes,
                        next_steps,
                        child,
                    ))
                }
                _ => Err(vm.throw_null()),
            }
        }
    };

    let get_value_impl = {
        let classes_slot = Rc::clone(&classes_slot);
        move |vm: &mut Vm, args: NativeArgs| -> Result<Value, VmError> {
            // Static/instance PSBValue.getValue(psbval, key) or psbval.getValue(key) (`0x14022abc0`)
            let (target_val, key) = if args.this(vm).as_instance().is_some() {
                (args.this(vm).clone(), args.get_or_null(vm, 0).clone())
            } else {
                (
                    args.get_or_null(vm, 0).clone(),
                    args.get_or_null(vm, 1).clone(),
                )
            };
            let Some(inst) = target_val.as_instance().cloned() else {
                return Ok(Value::Null);
            };
            let guard = inst.borrow();
            let Some(data) = guard.userdata_ref::<PsbValueData>() else {
                return Ok(Value::Null);
            };
            let (psb, cur) = data.resolve()?;
            let classes_opt = classes_slot.borrow();
            let classes = classes_opt
                .as_ref()
                .ok_or_else(|| VmError::runtime("PsbClasses uninitialized"))?;
            match cur {
                ValueRef::List(list) => {
                    let Some(idx) = key.to_numeric_i32() else {
                        return Ok(Value::Null);
                    };
                    if idx < 0 || idx as usize >= list.len() {
                        return Ok(Value::Null);
                    }
                    let Some(child) = list
                        .get(idx as usize)
                        .map_err(|e| VmError::runtime(format!("PSB list getValue: {e}")))?
                    else {
                        return Ok(Value::Null);
                    };
                    let mut next_steps = Vec::with_capacity(data.steps.len() + 1);
                    next_steps.extend_from_slice(&data.steps);
                    next_steps.push(PsbStep::Index(idx as usize));
                    Ok(psb_value_to_sq_lazy(
                        classes,
                        &data.bytes,
                        next_steps,
                        child,
                    ))
                }
                ValueRef::Object(obj) => {
                    let Some(key_str) = key.as_str() else {
                        return Ok(Value::Null);
                    };
                    let Some(name_id) = psb.find_name_id(key_str) else {
                        return Ok(Value::Null);
                    };
                    let Some(child) = obj
                        .get_by_name_id(name_id)
                        .map_err(|e| VmError::runtime(format!("PSB object getValue: {e}")))?
                    else {
                        return Ok(Value::Null);
                    };
                    let mut next_steps = Vec::with_capacity(data.steps.len() + 1);
                    next_steps.extend_from_slice(&data.steps);
                    next_steps.push(PsbStep::Key(name_id));
                    Ok(psb_value_to_sq_lazy(
                        classes,
                        &data.bytes,
                        next_steps,
                        child,
                    ))
                }
                _ => Ok(Value::Null),
            }
        }
    };

    let psb_value_cls = NativeClassBuilder::new()
        .method("len", |vm, args| {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("PSBValue.len requires instance"))?;
            let guard = inst.borrow();
            let data = guard
                .userdata_ref::<PsbValueData>()
                .ok_or_else(|| VmError::runtime("PSBValue userdata missing"))?;
            let (_, cur) = data.resolve()?;
            let len = match cur {
                ValueRef::List(l) => l.len(),
                ValueRef::Object(o) => o.len(),
                ValueRef::String(s) => s.len(),
                _ => 0,
            };
            Ok(Value::Int(len as i32))
        })
        .method("_get", get_impl)
        .method("getValue", get_value_impl)
        .method("_exist", |vm, args| {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("PSBValue._exist requires instance"))?;
            let key = args.get_or_null(vm, 0).clone();
            let guard = inst.borrow();
            let data = guard
                .userdata_ref::<PsbValueData>()
                .ok_or_else(|| VmError::runtime("PSBValue userdata missing"))?;
            let (psb, cur) = data.resolve()?;
            let exists = match cur {
                ValueRef::List(list) => key
                    .to_numeric_i32()
                    .is_some_and(|i| i >= 0 && (i as usize) < list.len()),
                ValueRef::Object(obj) => key.as_str().is_some_and(|k| {
                    psb.find_name_id(k)
                        .is_some_and(|id| matches!(obj.get_by_name_id(id), Ok(Some(_))))
                }),
                _ => false,
            };
            Ok(Value::Bool(exists))
        })
        .method("_nexti", |vm, args| {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("PSBValue._nexti requires instance"))?
                .clone();
            let prev_idx = args.get_or_null(vm, 0).clone();
            let mut guard = inst.borrow_mut();
            let data = guard
                .userdata_mut::<PsbValueData>()
                .ok_or_else(|| VmError::runtime("PSBValue userdata missing"))?;
            let (psb, cur) = data.resolve()?;
            match cur {
                ValueRef::List(list) => {
                    let next = if matches!(prev_idx, Value::Null) {
                        0
                    } else {
                        prev_idx.to_numeric_i32().unwrap_or(-1) + 1
                    };
                    if next >= 0 && (next as usize) < list.len() {
                        Ok(Value::Int(next))
                    } else {
                        Ok(Value::Null)
                    }
                }
                ValueRef::Object(obj) => {
                    if matches!(prev_idx, Value::Null) || data.iter_keys.is_none() {
                        let mut keys = Vec::with_capacity(obj.len());
                        let mut key_buf = String::new();
                        for slot in 0..obj.len() {
                            if let Some((name_id, _)) = obj
                                .entry_by_slot(slot)
                                .map_err(|e| VmError::runtime(format!("PSB _nexti: {e}")))?
                            {
                                psb.resolve_name_into(name_id, &mut key_buf)
                                    .map_err(|e| VmError::runtime(format!("PSB key: {e}")))?;
                                keys.push(key_buf.clone());
                            }
                        }
                        data.iter_keys = Some(keys);
                    }
                    let keys = data.iter_keys.as_deref().unwrap_or(&[]);
                    if matches!(prev_idx, Value::Null) {
                        return Ok(keys.first().map_or(Value::Null, |k| Value::string(k)));
                    }
                    let Some(prev_str) = prev_idx.as_str() else {
                        return Ok(Value::Null);
                    };
                    if let Some(pos) = keys.iter().position(|k| k == prev_str) {
                        Ok(keys.get(pos + 1).map_or(Value::Null, |k| Value::string(k)))
                    } else {
                        Ok(Value::Null)
                    }
                }
                _ => Ok(Value::Null),
            }
        })
        .method("_typeof", |vm, args| {
            // Verified at `0x14022a980`: list -> "array", object -> "table", else "null".
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("PSBValue._typeof requires instance"))?;
            let guard = inst.borrow();
            let data = guard
                .userdata_ref::<PsbValueData>()
                .ok_or_else(|| VmError::runtime("PSBValue userdata missing"))?;
            let (_, cur) = data.resolve()?;
            let name = match cur {
                ValueRef::List(_) => "array",
                ValueRef::Object(_) => "table",
                _ => "null",
            };
            Ok(Value::string(name))
        })
        .build();

    // 3. PSBObject (`0x14022ad60`)
    let psb_object_cls = {
        let classes_slot = Rc::clone(&classes_slot);
        NativeClassBuilder::new()
            .method("getRoot", move |vm, args| {
                let inst = args
                    .this(vm)
                    .as_instance()
                    .ok_or_else(|| VmError::runtime("PSBObject.getRoot requires instance"))?;
                let guard = inst.borrow();
                let data = guard
                    .userdata_ref::<PsbObjectData>()
                    .ok_or_else(|| VmError::runtime("PSBObject userdata missing"))?;
                let classes_opt = classes_slot.borrow();
                let classes = classes_opt
                    .as_ref()
                    .ok_or_else(|| VmError::runtime("PsbClasses uninitialized"))?;
                Ok(classes.wrap_psb_value(Arc::clone(&data.bytes), Vec::new()))
            })
            .method("preparePurge", |_, _| Ok(Value::Null))
            .method("purgeStreamEntity", |_, _| Ok(Value::Null))
            .method("totalStreamEntitySize", |vm, args| {
                let inst = args
                    .this(vm)
                    .as_instance()
                    .ok_or_else(|| VmError::runtime("PSBObject requires instance"))?;
                let sz = inst
                    .borrow()
                    .userdata_ref::<PsbObjectData>()
                    .map_or(0, |d| d.bytes.len() as i32);
                Ok(Value::Int(sz))
            })
            .build()
    };

    // 4. PSBFile (`0x14004e990`, derived from PSBObject)
    let psb_file_cls = {
        let vfs_open = Rc::clone(&vfs);
        let vfs_ctor = Rc::clone(&vfs);
        NativeClassBuilder::derived(Rc::clone(&psb_object_cls))
            .method("constructor", move |vm, args| {
                if let Some(path) = args.get(vm, 0).and_then(Value::as_str).map(str::to_owned) {
                    if let Ok(bytes) = vfs_ctor.borrow_mut().read_file(&path) {
                        if let Some(inst) = args.this(vm).as_instance().cloned() {
                            inst.borrow_mut()
                                .set_userdata(PsbObjectData { bytes, path });
                        }
                    }
                }
                Ok(Value::Null)
            })
            .method("open", move |vm, args| {
                let path = args.str(vm, 0)?.to_owned();
                let inst = args
                    .this(vm)
                    .as_instance()
                    .ok_or_else(|| VmError::runtime("PSBFile.open requires instance"))?
                    .clone();
                match vfs_open.borrow_mut().read_file(&path) {
                    Ok(bytes) => {
                        if PsbRef::parse(&bytes).is_ok() {
                            inst.borrow_mut()
                                .set_userdata(PsbObjectData { bytes, path });
                            Ok(Value::Bool(true))
                        } else {
                            Ok(Value::Bool(false))
                        }
                    }
                    Err(_) => Ok(Value::Bool(false)),
                }
            })
            .method("check", |vm, args| {
                let inst = args
                    .this(vm)
                    .as_instance()
                    .ok_or_else(|| VmError::runtime("PSBFile.check requires instance"))?;
                let ok = inst.borrow().userdata_ref::<PsbObjectData>().is_some();
                Ok(Value::Bool(ok))
            })
            .build()
    };

    vm.register_class("Binary", Rc::clone(&binary_cls));
    vm.register_class("PSBValue", Rc::clone(&psb_value_cls));
    vm.register_class("PSBObject", Rc::clone(&psb_object_cls));
    vm.register_class("PSBFile", Rc::clone(&psb_file_cls));

    let classes = PsbClasses {
        psb_object: psb_object_cls,
        psb_value: psb_value_cls,
        psb_file: psb_file_cls,
        binary: binary_cls,
    };
    *classes_slot.borrow_mut() = Some(classes.clone());

    // Convenience helper to eagerly convert a PSBValue to Squirrel Table/Array if called directly.
    let convert_classes = classes.clone();
    vm.register_fn("convertPSBValue", move |vm, args| {
        let val = args.get_or_null(vm, 0).clone();
        if let Some(inst) = val.as_instance() {
            let guard = inst.borrow();
            if let Some(data) = guard.userdata_ref::<PsbValueData>() {
                let (psb, cur) = data.resolve()?;
                return psb_value_to_sq_eager(&convert_classes, psb, cur);
            }
            if let Some(data) = guard.userdata_ref::<PsbObjectData>() {
                let psb = data.psb()?;
                let root = psb
                    .root()
                    .map_err(|e| VmError::runtime(format!("PSB root: {e}")))?;
                return psb_value_to_sq_eager(&convert_classes, psb, root);
            }
        }
        Ok(val)
    });

    // Ensure SqString import is used cleanly when constructing string keys.
    let _ = SqString::new("");
    classes
}
