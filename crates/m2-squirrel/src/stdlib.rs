//! Standard library functions and default type delegates for Squirrel 2.2.4.
//!
//! Mirrors `sqbaselib.cpp`, `sqstdmath.cpp`, and `sqstdstring.cpp` present in `sgre_steam.exe`
//! (`0x14096a200..0x14096b600`).

use std::cell::RefCell;
use std::rc::Rc;

use crate::bytecode::SqString;
use crate::error::VmError;
use crate::object::{
    ClassRef, GeneratorState, NativeArgs, NativeClassBuilder, NativeClosure, SqClass, Table,
    TableRef,
};
use crate::value::Value;
use crate::vm::Vm;

/// Built-in default delegate tables attached to Squirrel primitive and container types.
pub struct DefaultDelegates {
    pub table: TableRef,
    pub array: TableRef,
    pub string: TableRef,
    pub number: TableRef,
    pub closure: TableRef,
    pub generator: TableRef,
    pub class: TableRef,
    pub instance: TableRef,
    pub weakref: TableRef,
}

impl DefaultDelegates {
    /// Builds all standard Squirrel 2.2.4 default delegates.
    pub fn new() -> Self {
        Self {
            table: build_table_delegate(),
            array: build_array_delegate(),
            string: build_string_delegate(),
            number: build_number_delegate(),
            closure: build_closure_delegate(),
            generator: build_generator_delegate(),
            class: build_class_delegate(),
            instance: build_instance_delegate(),
            weakref: build_weakref_delegate(),
        }
    }
}

impl Default for DefaultDelegates {
    fn default() -> Self {
        Self::new()
    }
}

fn reg(
    table: &mut Table,
    name: &'static str,
    func: impl Fn(&mut Vm, NativeArgs) -> Result<Value, VmError> + 'static,
) {
    table.insert_str(
        name,
        Value::NativeClosure(NativeClosure::new(name, Rc::new(func))),
    );
}

/// Registers base, string, and math standard functions into `root`.
pub fn register_stdlib(root: &TableRef) {
    let mut t = root.borrow_mut();

    // Base library (sqbaselib.cpp, 0x14096b1b0)
    reg(&mut t, "getroottable", |vm, _| {
        Ok(Value::Table(vm.root_table()))
    });
    reg(&mut t, "setroottable", |vm, args| {
        let prev = vm.root_table();
        let next = args
            .get(vm, 0)
            .and_then(Value::as_table)
            .ok_or_else(|| VmError::runtime("setroottable expects a table"))?;
        vm.set_root_table(Rc::clone(next));
        Ok(Value::Table(prev))
    });
    reg(&mut t, "getconsttable", |vm, _| {
        Ok(Value::Table(vm.const_table()))
    });
    reg(&mut t, "setconsttable", |vm, args| {
        let prev = vm.const_table();
        let next = args
            .get(vm, 0)
            .and_then(Value::as_table)
            .ok_or_else(|| VmError::runtime("setconsttable expects a table"))?;
        vm.set_const_table(Rc::clone(next));
        Ok(Value::Table(prev))
    });
    reg(&mut t, "assert", |vm, args| {
        if !args.bool(vm, 0) {
            let msg = if let Some(m) = args.get(vm, 1).cloned() {
                vm.value_to_string(&m)?
            } else {
                "assertion failed".to_owned()
            };
            return Err(VmError::runtime(msg));
        }
        Ok(Value::Null)
    });
    reg(&mut t, "print", |vm, args| {
        let val = args.get_or_null(vm, 0).clone();
        let text = vm.value_to_string(&val)?;
        vm.emit_print(&text);
        Ok(Value::Null)
    });
    reg(&mut t, "errprint", |vm, args| {
        let val = args.get_or_null(vm, 0).clone();
        let text = vm.value_to_string(&val)?;
        vm.emit_print(&text);
        Ok(Value::Null)
    });
    reg(&mut t, "setexceptionclass", |vm, args| {
        let cls = args.get_or_null(vm, 0).clone();
        vm.set_exception_class(if matches!(cls, Value::Null) {
            None
        } else {
            Some(cls)
        });
        Ok(Value::Null)
    });
    reg(&mut t, "suspend", |vm, args| {
        let val = args.get_or_null(vm, 0).clone();
        vm.suspend(val)?;
        Ok(Value::Null)
    });
    reg(&mut t, "type", |vm, args| {
        let val = args.get_or_null(vm, 0).clone();
        vm.value_typeof(&val)
    });
    reg(&mut t, "collectgarbage", |_, _| Ok(Value::Int(0)));
    reg(&mut t, "enabledebuginfo", |_, _| Ok(Value::Null));
    reg(&mut t, "seterrorhandler", |vm, args| {
        let handler = args.get_or_null(vm, 0).clone();
        vm.set_error_handler(if matches!(handler, Value::Null) {
            None
        } else {
            Some(handler)
        });
        Ok(Value::Null)
    });
    reg(&mut t, "setdebughook", |_, _| Ok(Value::Null));
    reg(&mut t, "dummy", |_, _| Ok(Value::Null));
    reg(&mut t, "getstackinfos", |vm, args| {
        let level = args.int(vm, 0)?;
        if level < 0 {
            return Ok(Value::Null);
        }
        Ok(vm
            .stack_info_table(level as usize)
            .map_or(Value::Null, Value::Table))
    });
    reg(&mut t, "array", |vm, args| {
        let size = args.int(vm, 0)?;
        if size < 0 {
            return Err(VmError::runtime("array size cannot be negative"));
        }
        let fill = args.get_or_null(vm, 1).clone();
        let vec = vec![fill; size as usize];
        Ok(Value::Array(Rc::new(RefCell::new(vec))))
    });

    // Raw table/object helpers (sometimes invoked globally via roottable)
    reg(&mut t, "rawget", rawget_impl);
    reg(&mut t, "rawset", rawset_impl);
    reg(&mut t, "rawdelete", rawdelete_impl);
    reg(&mut t, "rawin", rawin_impl);

    // String stdlib (sqstdstring.cpp + M2 printf/errprintf at 0x140969fe0)
    reg(&mut t, "format", std_format);
    let printf_fn = |vm: &mut Vm, args: NativeArgs| -> Result<Value, VmError> {
        let formatted = std_format(vm, args)?;
        if let Value::String(s) = formatted {
            vm.emit_print(s.as_str());
        }
        Ok(Value::Null)
    };
    reg(&mut t, "printf", printf_fn);
    reg(&mut t, "errprintf", printf_fn);
    reg(&mut t, "strip", |vm, args| {
        let s = args.str(vm, 0)?;
        Ok(Value::string(s.trim()))
    });
    reg(&mut t, "lstrip", |vm, args| {
        let s = args.str(vm, 0)?;
        Ok(Value::string(s.trim_start()))
    });
    reg(&mut t, "rstrip", |vm, args| {
        let s = args.str(vm, 0)?;
        Ok(Value::string(s.trim_end()))
    });
    reg(&mut t, "split", |vm, args| {
        let s = args.str(vm, 0)?.to_owned();
        let sep = args.str(vm, 1)?.to_owned();
        let mut parts = Vec::new();
        if sep.is_empty() {
            parts.push(Value::String(SqString::from_string(s)));
        } else {
            let mut start = 0;
            for (idx, ch) in s.char_indices() {
                if sep.contains(ch) {
                    if idx > start {
                        parts.push(Value::string(&s[start..idx]));
                    }
                    start = idx + ch.len_utf8();
                }
            }
            if start < s.len() {
                parts.push(Value::string(&s[start..]));
            }
        }
        Ok(Value::Array(Rc::new(RefCell::new(parts))))
    });

    // Math stdlib (sqstdmath.cpp, 0x14096a200)
    t.insert_str("PI", Value::Float(std::f32::consts::PI));
    t.insert_str("RAND_MAX", Value::Int(0x7FFF));
    reg(&mut t, "abs", |vm, args| {
        let v = args.get_or_null(vm, 0);
        if let Value::Float(f) = *v {
            Ok(Value::Float(f.abs()))
        } else {
            Ok(Value::Int(args.int(vm, 0)?.wrapping_abs()))
        }
    });
    reg(&mut t, "iabs", |vm, args| {
        Ok(Value::Int(args.int(vm, 0)?.wrapping_abs()))
    });
    reg(&mut t, "min", |vm, args| {
        if args.is_empty() {
            return Ok(Value::Null);
        }
        let mut best = args.get_or_null(vm, 0).clone();
        for i in 1..args.len() {
            let cand = args.get_or_null(vm, i).clone();
            if vm.compare_values(&cand, &best)? < 0 {
                best = cand;
            }
        }
        Ok(best)
    });
    reg(&mut t, "max", |vm, args| {
        if args.is_empty() {
            return Ok(Value::Null);
        }
        let mut best = args.get_or_null(vm, 0).clone();
        for i in 1..args.len() {
            let cand = args.get_or_null(vm, i).clone();
            if vm.compare_values(&cand, &best)? > 0 {
                best = cand;
            }
        }
        Ok(best)
    });
    reg(&mut t, "fabs", |vm, args| {
        Ok(Value::Float(args.float(vm, 0)?.abs()))
    });
    reg(&mut t, "sin", |vm, args| {
        Ok(Value::Float(args.float(vm, 0)?.sin()))
    });
    reg(&mut t, "cos", |vm, args| {
        Ok(Value::Float(args.float(vm, 0)?.cos()))
    });
    reg(&mut t, "tan", |vm, args| {
        Ok(Value::Float(args.float(vm, 0)?.tan()))
    });
    reg(&mut t, "asin", |vm, args| {
        Ok(Value::Float(args.float(vm, 0)?.asin()))
    });
    reg(&mut t, "acos", |vm, args| {
        Ok(Value::Float(args.float(vm, 0)?.acos()))
    });
    reg(&mut t, "atan", |vm, args| {
        Ok(Value::Float(args.float(vm, 0)?.atan()))
    });
    reg(&mut t, "atan2", |vm, args| {
        Ok(Value::Float(args.float(vm, 0)?.atan2(args.float(vm, 1)?)))
    });
    reg(&mut t, "sinh", |vm, args| {
        Ok(Value::Float(args.float(vm, 0)?.sinh()))
    });
    reg(&mut t, "cosh", |vm, args| {
        Ok(Value::Float(args.float(vm, 0)?.cosh()))
    });
    reg(&mut t, "tanh", |vm, args| {
        Ok(Value::Float(args.float(vm, 0)?.tanh()))
    });
    reg(&mut t, "sqrt", |vm, args| {
        Ok(Value::Float(args.float(vm, 0)?.sqrt()))
    });
    reg(&mut t, "pow", |vm, args| {
        Ok(Value::Float(args.float(vm, 0)?.powf(args.float(vm, 1)?)))
    });
    reg(&mut t, "exp", |vm, args| {
        Ok(Value::Float(args.float(vm, 0)?.exp()))
    });
    reg(&mut t, "log", |vm, args| {
        Ok(Value::Float(args.float(vm, 0)?.ln()))
    });
    reg(&mut t, "log10", |vm, args| {
        Ok(Value::Float(args.float(vm, 0)?.log10()))
    });
    reg(&mut t, "ceil", |vm, args| {
        Ok(Value::Float(args.float(vm, 0)?.ceil()))
    });
    reg(&mut t, "floor", |vm, args| {
        Ok(Value::Float(args.float(vm, 0)?.floor()))
    });
    reg(&mut t, "srand", |vm, args| {
        let seed = args.int(vm, 0)? as u32;
        vm.seed_rng(seed);
        Ok(Value::Null)
    });
    reg(&mut t, "rand", |vm, _| Ok(Value::Int(vm.next_rand())));
    t.insert_str("regexp", Value::Class(build_regexp_class()));
}

fn default_tonumber(vm: &mut Vm, args: NativeArgs) -> Result<Value, VmError> {
    match args.this(vm) {
        Value::Bool(b) => Ok(Value::Int(i32::from(*b))),
        Value::Int(i) => Ok(Value::Int(*i)),
        Value::Float(f) => Ok(Value::Float(*f)),
        Value::String(s) => {
            let trimmed = s.as_str().trim();
            if let Some(hex) = trimmed
                .strip_prefix("0x")
                .or_else(|| trimmed.strip_prefix("0X"))
            {
                if let Ok(v) = i64::from_str_radix(hex, 16) {
                    return Ok(Value::Int(v as i32));
                }
            }
            if let Ok(v) = trimmed.parse::<i32>() {
                return Ok(Value::Int(v));
            }
            if let Ok(v) = trimmed.parse::<f32>() {
                return Ok(Value::Float(v));
            }
            Ok(Value::Int(0))
        }
        _ => Ok(Value::Int(0)),
    }
}

fn default_weakref(vm: &mut Vm, args: NativeArgs) -> Result<Value, VmError> {
    Ok(args.this(vm).make_weakref())
}

fn default_tostring(vm: &mut Vm, args: NativeArgs) -> Result<Value, VmError> {
    let this = args.this(vm).clone();
    let s = vm.value_to_string(&this)?;
    Ok(Value::String(SqString::from_string(s)))
}

fn rawget_impl(vm: &mut Vm, args: NativeArgs) -> Result<Value, VmError> {
    let target = args.this(vm).clone();
    let key = args
        .get(vm, 0)
        .ok_or_else(|| VmError::runtime("rawget expects a key"))?
        .clone();
    vm.raw_get(&target, &key)?.ok_or_else(|| {
        VmError::runtime(format!(
            "the index '{}' does not exist",
            key.default_to_string()
        ))
    })
}

fn rawset_impl(vm: &mut Vm, args: NativeArgs) -> Result<Value, VmError> {
    let target = args.this(vm).clone();
    let key = args
        .get(vm, 0)
        .ok_or_else(|| VmError::runtime("rawset expects a key"))?
        .clone();
    let val = args
        .get(vm, 1)
        .ok_or_else(|| VmError::runtime("rawset expects a value"))?
        .clone();
    vm.raw_set(&target, key, val.clone())?;
    Ok(val)
}

fn rawdelete_impl(vm: &mut Vm, args: NativeArgs) -> Result<Value, VmError> {
    let target = args.this(vm).clone();
    let key = args
        .get(vm, 0)
        .ok_or_else(|| VmError::runtime("rawdelete expects a key"))?
        .clone();
    match target {
        Value::Table(t) => Ok(t.borrow_mut().delete(&key).unwrap_or(Value::Null)),
        _ => Err(VmError::runtime("rawdelete works only on tables")),
    }
}

fn rawin_impl(vm: &mut Vm, args: NativeArgs) -> Result<Value, VmError> {
    let target = args.this(vm).clone();
    let key = args
        .get(vm, 0)
        .ok_or_else(|| VmError::runtime("rawin expects a key"))?
        .clone();
    let exists = match &target {
        Value::Table(t) => t.borrow().raw_exists(&key),
        Value::Class(c) => c.borrow().exists(&key),
        Value::Instance(i) => i.borrow().exists(&key),
        Value::Array(a) => key
            .to_numeric_i32()
            .is_some_and(|idx| idx >= 0 && (idx as usize) < a.borrow().len()),
        _ => false,
    };
    Ok(Value::Bool(exists))
}

fn build_table_delegate() -> TableRef {
    let tbl = Table::new_ref();
    let mut t = tbl.borrow_mut();
    reg(&mut t, "len", |vm, args| {
        let target = args
            .this(vm)
            .as_table()
            .ok_or_else(|| VmError::runtime("table.len requires a table"))?;
        Ok(Value::Int(target.borrow().len() as i32))
    });
    reg(&mut t, "rawget", rawget_impl);
    reg(&mut t, "rawset", rawset_impl);
    reg(&mut t, "rawdelete", rawdelete_impl);
    reg(&mut t, "rawin", rawin_impl);
    reg(&mut t, "clear", |vm, args| {
        let target = args
            .this(vm)
            .as_table()
            .ok_or_else(|| VmError::runtime("table.clear requires a table"))?;
        target.borrow_mut().clear();
        Ok(Value::Null)
    });
    reg(&mut t, "setdelegate", |vm, args| {
        let target = args
            .this(vm)
            .as_table()
            .ok_or_else(|| VmError::runtime("table.setdelegate requires a table"))?
            .clone();
        let del = match args.get_or_null(vm, 0) {
            Value::Null => None,
            Value::Table(d) => Some(Rc::clone(d)),
            other => {
                return Err(VmError::runtime(format!(
                    "table delegate must be a table or null, got {}",
                    other.raw_type_name()
                )));
            }
        };
        target.borrow_mut().set_delegate(del);
        Ok(Value::Table(target))
    });
    reg(&mut t, "getdelegate", |vm, args| {
        let target = args
            .this(vm)
            .as_table()
            .ok_or_else(|| VmError::runtime("table.getdelegate requires a table"))?;
        let del = target.borrow().delegate();
        Ok(del.map_or(Value::Null, Value::Table))
    });
    reg(&mut t, "keys", |vm, args| {
        let target = args
            .this(vm)
            .as_table()
            .ok_or_else(|| VmError::runtime("table.keys requires a table"))?;
        let keys: Vec<Value> = target.borrow().iter().map(|(k, _)| k.clone()).collect();
        Ok(Value::Array(Rc::new(RefCell::new(keys))))
    });
    reg(&mut t, "values", |vm, args| {
        let target = args
            .this(vm)
            .as_table()
            .ok_or_else(|| VmError::runtime("table.values requires a table"))?;
        let vals: Vec<Value> = target.borrow().iter().map(|(_, v)| v.real_val()).collect();
        Ok(Value::Array(Rc::new(RefCell::new(vals))))
    });
    reg(&mut t, "filter", |vm, args| {
        let target = args
            .this(vm)
            .as_table()
            .ok_or_else(|| VmError::runtime("table.filter requires a table"))?
            .clone();
        let pred = args
            .get(vm, 0)
            .ok_or_else(|| VmError::runtime("table.filter expects a predicate closure"))?
            .clone();
        let entries: Vec<(Value, Value)> = target
            .borrow()
            .iter()
            .map(|(k, v)| (k.clone(), v.real_val()))
            .collect();
        let out = Table::new_ref();
        for (k, v) in entries {
            let keep = vm.call_value(
                &pred,
                Value::Table(Rc::clone(&target)),
                &[k.clone(), v.clone()],
            )?;
            if keep.is_truthy() {
                out.borrow_mut().new_slot(k, v)?;
            }
        }
        Ok(Value::Table(out))
    });
    reg(&mut t, "find", |vm, args| {
        let target = args
            .this(vm)
            .as_table()
            .ok_or_else(|| VmError::runtime("table.find requires a table"))?;
        let needle = args.get_or_null(vm, 0);
        for (k, v) in target.borrow().iter() {
            if v.real_val().sq_eq(needle) {
                return Ok(k.clone());
            }
        }
        Ok(Value::Null)
    });
    reg(&mut t, "findall", |vm, args| {
        let target = args
            .this(vm)
            .as_table()
            .ok_or_else(|| VmError::runtime("table.findall requires a table"))?;
        let needle = args.get_or_null(vm, 0);
        let matches: Vec<Value> = target
            .borrow()
            .iter()
            .filter(|(_, v)| v.real_val().sq_eq(needle))
            .map(|(k, _)| k.clone())
            .collect();
        Ok(Value::Array(Rc::new(RefCell::new(matches))))
    });
    reg(&mut t, "includes", |vm, args| {
        let target = args
            .this(vm)
            .as_table()
            .ok_or_else(|| VmError::runtime("table.includes requires a table"))?;
        let needle = args.get_or_null(vm, 0);
        let found = target
            .borrow()
            .iter()
            .any(|(_, v)| v.real_val().sq_eq(needle));
        Ok(Value::Bool(found))
    });
    reg(&mut t, "includeCount", |vm, args| {
        let target = args
            .this(vm)
            .as_table()
            .ok_or_else(|| VmError::runtime("table.includeCount requires a table"))?;
        let needle = args.get_or_null(vm, 0);
        let count = target
            .borrow()
            .iter()
            .filter(|(_, v)| v.real_val().sq_eq(needle))
            .count();
        Ok(Value::Int(count as i32))
    });
    reg(&mut t, "weakref", default_weakref);
    reg(&mut t, "tostring", default_tostring);
    reg(&mut t, "tonumber", default_tonumber);
    drop(t);
    tbl
}

fn build_array_delegate() -> TableRef {
    let tbl = Table::new_ref();
    let mut t = tbl.borrow_mut();
    reg(&mut t, "len", |vm, args| {
        let arr = args
            .this(vm)
            .as_array()
            .ok_or_else(|| VmError::runtime("array.len requires an array"))?;
        Ok(Value::Int(arr.borrow().len() as i32))
    });
    let append_fn = |vm: &mut Vm, args: NativeArgs| -> Result<Value, VmError> {
        let arr = args
            .this(vm)
            .as_array()
            .ok_or_else(|| VmError::runtime("array.append requires an array"))?
            .clone();
        let val = args.get_or_null(vm, 0).clone();
        arr.borrow_mut().push(val);
        Ok(Value::Null)
    };
    reg(&mut t, "append", append_fn);
    reg(&mut t, "push", append_fn);
    reg(&mut t, "extend", |vm, args| {
        let arr = args
            .this(vm)
            .as_array()
            .ok_or_else(|| VmError::runtime("array.extend requires an array"))?
            .clone();
        let other = args
            .get(vm, 0)
            .and_then(Value::as_array)
            .ok_or_else(|| VmError::runtime("array.extend expects an array"))?
            .clone();
        let items: Vec<Value> = other.borrow().clone();
        arr.borrow_mut().extend(items);
        Ok(Value::Null)
    });
    reg(&mut t, "pop", |vm, args| {
        let arr = args
            .this(vm)
            .as_array()
            .ok_or_else(|| VmError::runtime("array.pop requires an array"))?;
        arr.borrow_mut()
            .pop()
            .map(|v| v.real_val())
            .ok_or_else(|| VmError::runtime("cannot pop from an empty array"))
    });
    reg(&mut t, "top", |vm, args| {
        let arr = args
            .this(vm)
            .as_array()
            .ok_or_else(|| VmError::runtime("array.top requires an array"))?;
        arr.borrow()
            .last()
            .map(Value::real_val)
            .ok_or_else(|| VmError::runtime("cannot get top of an empty array"))
    });
    reg(&mut t, "insert", |vm, args| {
        let arr = args
            .this(vm)
            .as_array()
            .ok_or_else(|| VmError::runtime("array.insert requires an array"))?
            .clone();
        let idx = args.int(vm, 0)?;
        let val = args.get_or_null(vm, 1).clone();
        let mut guard = arr.borrow_mut();
        let len = guard.len() as i32;
        let pos = if idx < 0 { len + idx } else { idx };
        if pos < 0 || pos > len {
            return Err(VmError::runtime("array.insert index out of bounds"));
        }
        guard.insert(pos as usize, val);
        Ok(Value::Null)
    });
    reg(&mut t, "remove", |vm, args| {
        let arr = args
            .this(vm)
            .as_array()
            .ok_or_else(|| VmError::runtime("array.remove requires an array"))?;
        let idx = args.int(vm, 0)?;
        let mut guard = arr.borrow_mut();
        let len = guard.len() as i32;
        let pos = if idx < 0 { len + idx } else { idx };
        if pos < 0 || pos >= len {
            return Err(VmError::runtime("array.remove index out of bounds"));
        }
        Ok(guard.remove(pos as usize).real_val())
    });
    reg(&mut t, "resize", |vm, args| {
        let arr = args
            .this(vm)
            .as_array()
            .ok_or_else(|| VmError::runtime("array.resize requires an array"))?
            .clone();
        let new_size = args.int(vm, 0)?;
        if new_size < 0 {
            return Err(VmError::runtime("array.resize size cannot be negative"));
        }
        let fill = args.get_or_null(vm, 1).clone();
        arr.borrow_mut().resize(new_size as usize, fill);
        Ok(Value::Null)
    });
    reg(&mut t, "reverse", |vm, args| {
        let arr = args
            .this(vm)
            .as_array()
            .ok_or_else(|| VmError::runtime("array.reverse requires an array"))?
            .clone();
        arr.borrow_mut().reverse();
        Ok(Value::Array(arr))
    });
    reg(&mut t, "clear", |vm, args| {
        let arr = args
            .this(vm)
            .as_array()
            .ok_or_else(|| VmError::runtime("array.clear requires an array"))?;
        arr.borrow_mut().clear();
        Ok(Value::Null)
    });
    reg(&mut t, "slice", |vm, args| {
        let arr = args
            .this(vm)
            .as_array()
            .ok_or_else(|| VmError::runtime("array.slice requires an array"))?;
        let guard = arr.borrow();
        let len = guard.len() as i32;
        let start = resolve_slice_index(args.int(vm, 0)?, len);
        let end = if args.len() >= 2 {
            resolve_slice_index(args.int(vm, 1)?, len)
        } else {
            len
        };
        if start < 0 || end < start || end > len {
            return Err(VmError::runtime("array.slice index out of bounds"));
        }
        let slice = guard[start as usize..end as usize].to_vec();
        Ok(Value::Array(Rc::new(RefCell::new(slice))))
    });
    reg(&mut t, "sort", |vm, args| {
        let arr = args
            .this(vm)
            .as_array()
            .ok_or_else(|| VmError::runtime("array.sort requires an array"))?
            .clone();
        let cmp_fn = args.get(vm, 0).cloned();
        let mut items = arr.borrow().clone();
        // Insertion/merge-safe sort that propagates VM comparison errors cleanly.
        let mut err: Option<VmError> = None;
        let n = items.len();
        for i in 1..n {
            if err.is_some() {
                break;
            }
            let mut j = i;
            while j > 0 {
                let ord = if let Some(ref f) = cmp_fn {
                    match vm.call_value(f, Value::Null, &[items[j - 1].clone(), items[j].clone()]) {
                        Ok(v) => v.to_numeric_i32().unwrap_or(0),
                        Err(e) => {
                            err = Some(e);
                            break;
                        }
                    }
                } else {
                    match vm.compare_values(&items[j - 1], &items[j]) {
                        Ok(o) => o,
                        Err(e) => {
                            err = Some(e);
                            break;
                        }
                    }
                };
                if ord > 0 {
                    items.swap(j - 1, j);
                    j -= 1;
                } else {
                    break;
                }
            }
        }
        if let Some(e) = err {
            return Err(e);
        }
        *arr.borrow_mut() = items;
        Ok(Value::Array(arr))
    });
    reg(&mut t, "map", |vm, args| {
        let arr = args
            .this(vm)
            .as_array()
            .ok_or_else(|| VmError::runtime("array.map requires an array"))?
            .clone();
        let func = args
            .get(vm, 0)
            .ok_or_else(|| VmError::runtime("array.map expects a function"))?
            .clone();
        let items = arr.borrow().clone();
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            let res = vm.call_value(&func, Value::Array(Rc::clone(&arr)), &[item.real_val()])?;
            out.push(res);
        }
        Ok(Value::Array(Rc::new(RefCell::new(out))))
    });
    reg(&mut t, "apply", |vm, args| {
        let arr = args
            .this(vm)
            .as_array()
            .ok_or_else(|| VmError::runtime("array.apply requires an array"))?
            .clone();
        let func = args
            .get(vm, 0)
            .ok_or_else(|| VmError::runtime("array.apply expects a function"))?
            .clone();
        let len = arr.borrow().len();
        for i in 0..len {
            let item = arr.borrow()[i].real_val();
            let res = vm.call_value(&func, Value::Array(Rc::clone(&arr)), &[item])?;
            arr.borrow_mut()[i] = res;
        }
        Ok(Value::Array(arr))
    });
    reg(&mut t, "filter", |vm, args| {
        let arr = args
            .this(vm)
            .as_array()
            .ok_or_else(|| VmError::runtime("array.filter requires an array"))?
            .clone();
        let func = args
            .get(vm, 0)
            .ok_or_else(|| VmError::runtime("array.filter expects a function"))?
            .clone();
        let items = arr.borrow().clone();
        let mut out = Vec::new();
        for (idx, item) in items.into_iter().enumerate() {
            let v = item.real_val();
            let keep = vm.call_value(
                &func,
                Value::Array(Rc::clone(&arr)),
                &[Value::Int(idx as i32), v.clone()],
            )?;
            if keep.is_truthy() {
                out.push(v);
            }
        }
        Ok(Value::Array(Rc::new(RefCell::new(out))))
    });
    reg(&mut t, "reduce", |vm, args| {
        let arr = args
            .this(vm)
            .as_array()
            .ok_or_else(|| VmError::runtime("array.reduce requires an array"))?
            .clone();
        let func = args
            .get(vm, 0)
            .ok_or_else(|| VmError::runtime("array.reduce expects a function"))?
            .clone();
        let items = arr.borrow().clone();
        if items.is_empty() {
            return Ok(Value::Null);
        }
        let mut acc = items[0].real_val();
        for item in items.into_iter().skip(1) {
            acc = vm.call_value(
                &func,
                Value::Array(Rc::clone(&arr)),
                &[acc, item.real_val()],
            )?;
        }
        Ok(acc)
    });
    reg(&mut t, "find", |vm, args| {
        let arr = args
            .this(vm)
            .as_array()
            .ok_or_else(|| VmError::runtime("array.find requires an array"))?;
        let needle = args.get_or_null(vm, 0);
        for (idx, item) in arr.borrow().iter().enumerate() {
            if item.real_val().sq_eq(needle) {
                return Ok(Value::Int(idx as i32));
            }
        }
        Ok(Value::Null)
    });
    reg(&mut t, "erase", |vm, args| {
        let arr = args
            .this(vm)
            .as_array()
            .ok_or_else(|| VmError::runtime("array.erase requires an array"))?
            .clone();
        let idx = args.int(vm, 0)?;
        let mut guard = arr.borrow_mut();
        if idx < 0 || idx as usize >= guard.len() {
            return Err(VmError::runtime("array.erase index out of bounds"));
        }
        Ok(guard.remove(idx as usize))
    });
    reg(&mut t, "removeValue", |vm, args| {
        let arr = args
            .this(vm)
            .as_array()
            .ok_or_else(|| VmError::runtime("array.removeValue requires an array"))?
            .clone();
        let needle = args.get_or_null(vm, 0).clone();
        let remove_all = args.len() >= 2 && args.bool(vm, 1);
        let mut guard = arr.borrow_mut();
        if remove_all {
            let before = guard.len();
            guard.retain(|v| !v.real_val().sq_eq(&needle));
            Ok(Value::Int((before - guard.len()) as i32))
        } else if let Some(pos) = guard.iter().position(|v| v.real_val().sq_eq(&needle)) {
            guard.remove(pos);
            Ok(Value::Int(1))
        } else {
            Ok(Value::Int(0))
        }
    });
    reg(&mut t, "splice", |vm, args| {
        let arr = args
            .this(vm)
            .as_array()
            .ok_or_else(|| VmError::runtime("array.splice requires an array"))?
            .clone();
        let len = arr.borrow().len() as i32;
        let start = if !args.is_empty() {
            resolve_slice_index(args.int(vm, 0)?, len).clamp(0, len) as usize
        } else {
            0
        };
        let count = if args.len() >= 2 {
            args.int(vm, 1)?.max(0) as usize
        } else {
            (len as usize).saturating_sub(start)
        };
        let end = (start + count).min(len as usize);
        let mut guard = arr.borrow_mut();
        let removed: Vec<Value> = guard.drain(start..end).collect();
        Ok(Value::Array(Rc::new(RefCell::new(removed))))
    });
    reg(&mut t, "join", |vm, args| {
        let arr = args
            .this(vm)
            .as_array()
            .ok_or_else(|| VmError::runtime("array.join requires an array"))?
            .clone();
        let sep = if !args.is_empty() {
            args.str(vm, 0)?.to_owned()
        } else {
            String::new()
        };
        let items: Vec<Value> = arr.borrow().clone();
        let mut out = String::new();
        for (i, item) in items.iter().enumerate() {
            if i > 0 {
                out.push_str(&sep);
            }
            out.push_str(&vm.value_to_string(item)?);
        }
        Ok(Value::String(SqString::from_string(out)))
    });
    reg(&mut t, "findall", |vm, args| {
        let arr = args
            .this(vm)
            .as_array()
            .ok_or_else(|| VmError::runtime("array.findall requires an array"))?;
        let needle = args.get_or_null(vm, 0);
        let out: Vec<Value> = arr
            .borrow()
            .iter()
            .enumerate()
            .filter(|(_, v)| v.real_val().sq_eq(needle))
            .map(|(i, _)| Value::Int(i as i32))
            .collect();
        Ok(Value::Array(Rc::new(RefCell::new(out))))
    });
    reg(&mut t, "includes", |vm, args| {
        let arr = args
            .this(vm)
            .as_array()
            .ok_or_else(|| VmError::runtime("array.includes requires an array"))?;
        let needle = args.get_or_null(vm, 0);
        let found = arr.borrow().iter().any(|v| v.real_val().sq_eq(needle));
        Ok(Value::Bool(found))
    });
    reg(&mut t, "includeCount", |vm, args| {
        let arr = args
            .this(vm)
            .as_array()
            .ok_or_else(|| VmError::runtime("array.includeCount requires an array"))?;
        let needle = args.get_or_null(vm, 0);
        let count = arr
            .borrow()
            .iter()
            .filter(|v| v.real_val().sq_eq(needle))
            .count();
        Ok(Value::Int(count as i32))
    });
    reg(&mut t, "weakref", default_weakref);
    reg(&mut t, "tostring", default_tostring);
    reg(&mut t, "tonumber", default_tonumber);
    drop(t);
    tbl
}

fn build_string_delegate() -> TableRef {
    let tbl = Table::new_ref();
    let mut t = tbl.borrow_mut();
    reg(&mut t, "len", |vm, args| {
        let s = args
            .this(vm)
            .as_str()
            .ok_or_else(|| VmError::runtime("string.len requires a string"))?;
        Ok(Value::Int(s.len() as i32))
    });
    reg(&mut t, "tointeger", |vm, args| {
        let s = args
            .this(vm)
            .as_str()
            .ok_or_else(|| VmError::runtime("string.tointeger requires a string"))?;
        let base = if !args.is_empty() {
            args.int(vm, 0)? as u32
        } else {
            10
        };
        let trimmed = s.trim();
        let parsed = if base == 10 && (trimmed.starts_with("0x") || trimmed.starts_with("0X")) {
            i64::from_str_radix(&trimmed[2..], 16)
        } else if (2..=36).contains(&base) {
            i64::from_str_radix(trimmed, base)
        } else {
            return Err(VmError::runtime("invalid base for tointeger"));
        };
        let val =
            parsed.map_err(|_| VmError::runtime(format!("cannot convert '{s}' to integer")))?;
        Ok(Value::Int(val as i32))
    });
    reg(&mut t, "tofloat", |vm, args| {
        let s = args
            .this(vm)
            .as_str()
            .ok_or_else(|| VmError::runtime("string.tofloat requires a string"))?;
        let val: f32 = s
            .trim()
            .parse()
            .map_err(|_| VmError::runtime(format!("cannot convert '{s}' to float")))?;
        Ok(Value::Float(val))
    });
    reg(&mut t, "tostring", |vm, args| Ok(args.this(vm).clone()));
    reg(&mut t, "slice", |vm, args| {
        let s = args
            .this(vm)
            .as_str()
            .ok_or_else(|| VmError::runtime("string.slice requires a string"))?;
        let len = s.len() as i32;
        let start = resolve_slice_index(args.int(vm, 0)?, len);
        let end = if args.len() >= 2 {
            resolve_slice_index(args.int(vm, 1)?, len)
        } else {
            len
        };
        if start < 0 || end < start || end > len {
            return Err(VmError::runtime("string.slice index out of bounds"));
        }
        let bytes = &s.as_bytes()[start as usize..end as usize];
        let text = String::from_utf8_lossy(bytes).into_owned();
        Ok(Value::String(SqString::from_string(text)))
    });
    reg(&mut t, "find", |vm, args| {
        let s = args
            .this(vm)
            .as_str()
            .ok_or_else(|| VmError::runtime("string.find requires a string"))?;
        let substr = args.str(vm, 0)?;
        let start = if args.len() >= 2 {
            let raw = args.int(vm, 1)?;
            let idx = resolve_slice_index(raw, s.len() as i32);
            if idx < 0 || idx as usize > s.len() {
                return Ok(Value::Null);
            }
            idx as usize
        } else {
            0
        };
        let hay = &s.as_bytes()[start..];
        let needle = substr.as_bytes();
        if needle.is_empty() {
            return Ok(Value::Int(start as i32));
        }
        if let Some(pos) = hay.windows(needle.len()).position(|w| w == needle) {
            Ok(Value::Int((start + pos) as i32))
        } else {
            Ok(Value::Null)
        }
    });
    reg(&mut t, "tolower", |vm, args| {
        let s = args
            .this(vm)
            .as_str()
            .ok_or_else(|| VmError::runtime("string.tolower requires a string"))?;
        Ok(Value::String(SqString::from_string(s.to_ascii_lowercase())))
    });
    reg(&mut t, "toupper", |vm, args| {
        let s = args
            .this(vm)
            .as_str()
            .ok_or_else(|| VmError::runtime("string.toupper requires a string"))?;
        Ok(Value::String(SqString::from_string(s.to_ascii_uppercase())))
    });
    reg(&mut t, "rfind", |vm, args| {
        let s = args
            .this(vm)
            .as_str()
            .ok_or_else(|| VmError::runtime("string.rfind requires a string"))?;
        let needle = args.str(vm, 0)?;
        let limit = if args.len() >= 2 {
            let raw = args.int(vm, 1)?;
            let idx = resolve_slice_index(raw, s.len() as i32);
            if idx < 0 {
                return Ok(Value::Null);
            }
            (idx as usize).min(s.len())
        } else {
            s.len()
        };
        let needle_bytes = needle.as_bytes();
        if needle_bytes.is_empty() {
            return Ok(Value::Int(limit as i32));
        }
        let hay = &s.as_bytes()[..limit];
        if let Some(pos) = hay
            .windows(needle_bytes.len())
            .rposition(|w| w == needle_bytes)
        {
            Ok(Value::Int(pos as i32))
        } else {
            Ok(Value::Null)
        }
    });
    reg(&mut t, "substr", |vm, args| {
        let s = args
            .this(vm)
            .as_str()
            .ok_or_else(|| VmError::runtime("string.substr requires a string"))?;
        let len = s.len() as i32;
        let start = if !args.is_empty() {
            resolve_slice_index(args.int(vm, 0)?, len)
        } else {
            0
        };
        if start < 0 || start > len {
            return Err(VmError::runtime("slice out of range"));
        }
        let start_u = start as usize;
        let end_u = if args.len() >= 2 {
            let count = args.int(vm, 1)?;
            if count <= 0 {
                start_u
            } else {
                start_u.saturating_add(count as usize).min(s.len())
            }
        } else {
            s.len()
        };
        let text = String::from_utf8_lossy(&s.as_bytes()[start_u..end_u]).into_owned();
        Ok(Value::String(SqString::from_string(text)))
    });
    reg(&mut t, "charAt", |vm, args| {
        let s = args
            .this(vm)
            .as_str()
            .ok_or_else(|| VmError::runtime("string.charAt requires a string"))?;
        let len = s.len() as i32;
        let idx = if !args.is_empty() {
            resolve_slice_index(args.int(vm, 0)?, len)
        } else {
            0
        };
        if idx < 0 || idx >= len {
            return Err(VmError::runtime("slice out of range"));
        }
        let b = &s.as_bytes()[idx as usize..idx as usize + 1];
        let text = String::from_utf8_lossy(b).into_owned();
        Ok(Value::String(SqString::from_string(text)))
    });
    reg(&mut t, "replace", |vm, args| {
        let s = args
            .this(vm)
            .as_str()
            .ok_or_else(|| VmError::runtime("string.replace requires a string"))?
            .to_owned();
        let from = args.str(vm, 0)?.to_owned();
        let to = args.str(vm, 1)?.to_owned();
        if from.is_empty() {
            return Ok(Value::String(SqString::from_string(s)));
        }
        Ok(Value::String(SqString::from_string(s.replace(&from, &to))))
    });
    reg(&mut t, "split", |vm, args| {
        let s = args
            .this(vm)
            .as_str()
            .ok_or_else(|| VmError::runtime("string.split requires a string"))?
            .to_owned();
        let sep = args.str(vm, 0)?.to_owned();
        let parts: Vec<Value> = if sep.is_empty() {
            vec![Value::String(SqString::from_string(s))]
        } else {
            s.split(&sep).map(Value::string).collect()
        };
        Ok(Value::Array(Rc::new(RefCell::new(parts))))
    });
    reg(&mut t, "mbnext", |vm, args| {
        let s = args
            .this(vm)
            .as_str()
            .ok_or_else(|| VmError::runtime("string.mbnext requires a string"))?;
        let pos = if !args.is_empty() {
            args.int(vm, 0)?.max(0) as usize
        } else {
            0
        };
        if pos >= s.len() {
            return Ok(Value::Int(0));
        }
        let b = s.as_bytes()[pos];
        let step = if b < 0x80 {
            1
        } else if (b & 0xE0) == 0xC0 {
            2
        } else if (b & 0xF0) == 0xE0 {
            3
        } else if (b & 0xF8) == 0xF0 {
            4
        } else {
            1
        };
        Ok(Value::Int(step.min(s.len() - pos) as i32))
    });
    reg(&mut t, "mblen", |vm, args| {
        let s = args
            .this(vm)
            .as_str()
            .ok_or_else(|| VmError::runtime("string.mblen requires a string"))?;
        Ok(Value::Int(s.chars().count() as i32))
    });
    reg(&mut t, "mbsubstr", |vm, args| {
        let s = args
            .this(vm)
            .as_str()
            .ok_or_else(|| VmError::runtime("string.mbsubstr requires a string"))?;
        let char_count = s.chars().count() as i32;
        let start = if !args.is_empty() {
            resolve_slice_index(args.int(vm, 0)?, char_count).clamp(0, char_count) as usize
        } else {
            0
        };
        let text: String = if args.len() >= 2 {
            let cnt = args.int(vm, 1)?.max(0) as usize;
            s.chars().skip(start).take(cnt).collect()
        } else {
            s.chars().skip(start).collect()
        };
        Ok(Value::String(SqString::from_string(text)))
    });
    reg(&mut t, "tonumber", default_tonumber);
    reg(&mut t, "weakref", default_weakref);
    drop(t);
    tbl
}

fn build_number_delegate() -> TableRef {
    let tbl = Table::new_ref();
    let mut t = tbl.borrow_mut();
    reg(&mut t, "tointeger", |vm, args| {
        let v = args
            .this(vm)
            .to_numeric_i32()
            .ok_or_else(|| VmError::runtime("tointeger requires a number"))?;
        Ok(Value::Int(v))
    });
    reg(&mut t, "tofloat", |vm, args| {
        let v = args
            .this(vm)
            .to_numeric_f32()
            .ok_or_else(|| VmError::runtime("tofloat requires a number"))?;
        Ok(Value::Float(v))
    });
    reg(&mut t, "tostring", default_tostring);
    reg(&mut t, "tonumber", default_tonumber);
    reg(&mut t, "tochar", |vm, args| {
        let v = args
            .this(vm)
            .to_numeric_i32()
            .ok_or_else(|| VmError::runtime("tochar requires a number"))?;
        let ch = char::from_u32(v as u32).unwrap_or('\0');
        Ok(Value::String(SqString::from_string(ch.to_string())))
    });
    reg(&mut t, "weakref", default_weakref);
    drop(t);
    tbl
}

fn build_closure_delegate() -> TableRef {
    let tbl = Table::new_ref();
    let mut t = tbl.borrow_mut();
    let call_impl = |vm: &mut Vm, args: NativeArgs| -> Result<Value, VmError> {
        let callee = args.this(vm).clone();
        if args.is_empty() {
            return Err(VmError::runtime(
                "closure.call requires at least a 'this' argument",
            ));
        }
        let target_this = args.get_or_null(vm, 0).clone();
        let all = args.to_vec(vm);
        vm.defer_call(callee, target_this, all[1..].to_vec());
        Ok(Value::Null)
    };
    reg(&mut t, "call", call_impl);
    reg(&mut t, "pcall", call_impl);
    let acall_impl = |vm: &mut Vm, args: NativeArgs| -> Result<Value, VmError> {
        let callee = args.this(vm).clone();
        let arr = args
            .get(vm, 0)
            .and_then(Value::as_array)
            .ok_or_else(|| VmError::runtime("closure.acall expects an array"))?
            .clone();
        let items = arr.borrow().clone();
        if items.is_empty() {
            return Err(VmError::runtime(
                "closure.acall array must contain at least 'this'",
            ));
        }
        let rest: Vec<Value> = items[1..].iter().map(Value::real_val).collect();
        vm.defer_call(callee, items[0].real_val(), rest);
        Ok(Value::Null)
    };
    reg(&mut t, "acall", acall_impl);
    reg(&mut t, "pacall", acall_impl);
    reg(&mut t, "bindenv", |vm, args| {
        let env = args.get_or_null(vm, 0).clone();
        match args.this(vm) {
            Value::Closure(c) => Ok(Value::Closure(c.bind_env(env))),
            Value::NativeClosure(nc) => Ok(Value::NativeClosure(nc.bind_env(env))),
            _ => Err(VmError::runtime("bindenv requires a closure")),
        }
    });
    reg(&mut t, "getenv", |vm, args| match args.this(vm) {
        Value::Closure(c) => Ok(c.env.as_ref().map_or(Value::Null, Value::real_val)),
        Value::NativeClosure(nc) => Ok(nc.env.as_ref().map_or(Value::Null, Value::real_val)),
        _ => Err(VmError::runtime("getenv requires a closure")),
    });
    reg(&mut t, "getroot", |vm, args| match args.this(vm) {
        Value::Closure(c) => Ok(Value::Table(
            c.root.as_ref().map_or_else(|| vm.root_table(), Rc::clone),
        )),
        Value::NativeClosure(_) => Ok(Value::Table(vm.root_table())),
        _ => Err(VmError::runtime("getroot requires a closure")),
    });
    reg(&mut t, "setroot", |vm, args| {
        let _new_root = args
            .get(vm, 0)
            .and_then(Value::as_table)
            .ok_or_else(|| VmError::runtime("setroot expects a table"))?;
        Ok(args.this(vm).clone())
    });
    reg(&mut t, "getinfos", |vm, args| {
        let info = Table::new_ref();
        match args.this(vm) {
            Value::Closure(c) => {
                let mut t = info.borrow_mut();
                t.insert_str("native", Value::Bool(false));
                t.insert_str("name", Value::String(c.proto.name.share()));
                t.insert_str("src", Value::String(c.proto.source_name.share()));
                let params: Vec<Value> = c
                    .proto
                    .parameters
                    .iter()
                    .map(|p| Value::String(p.share()))
                    .collect();
                t.insert_str("parameters", Value::Array(Rc::new(RefCell::new(params))));
                t.insert_str("varargs", Value::Int(i32::from(c.proto.var_params)));
                t.insert_str(
                    "defparams",
                    Value::Array(Rc::new(RefCell::new(c.default_params.to_vec()))),
                );
            }
            Value::NativeClosure(nc) => {
                let mut t = info.borrow_mut();
                t.insert_str("native", Value::Bool(true));
                t.insert_str("name", Value::String(nc.name.share()));
            }
            _ => return Err(VmError::runtime("getinfos requires a closure")),
        }
        Ok(Value::Table(info))
    });
    reg(&mut t, "weakref", default_weakref);
    reg(&mut t, "tostring", default_tostring);
    reg(&mut t, "tonumber", default_tonumber);
    drop(t);
    tbl
}

fn build_generator_delegate() -> TableRef {
    let tbl = Table::new_ref();
    let mut t = tbl.borrow_mut();
    reg(&mut t, "getstatus", |vm, args| {
        let generator = args
            .this(vm)
            .as_generator()
            .ok_or_else(|| VmError::runtime("generator.getstatus requires a generator"))?;
        let status = match generator.borrow().state {
            GeneratorState::Running => "running",
            GeneratorState::Suspended => "suspended",
            GeneratorState::Dead => "dead",
        };
        Ok(Value::string(status))
    });
    reg(&mut t, "weakref", default_weakref);
    reg(&mut t, "tostring", default_tostring);
    reg(&mut t, "tonumber", default_tonumber);
    drop(t);
    tbl
}

fn build_class_delegate() -> TableRef {
    let tbl = Table::new_ref();
    let mut t = tbl.borrow_mut();
    reg(&mut t, "instance", |vm, args| {
        let cls = args
            .this(vm)
            .as_class()
            .ok_or_else(|| VmError::runtime("class.instance requires a class"))?;
        Ok(Value::Instance(SqClass::create_instance(cls)))
    });
    reg(&mut t, "getattributes", |vm, args| {
        let cls = args
            .this(vm)
            .as_class()
            .ok_or_else(|| VmError::runtime("class.getattributes requires a class"))?;
        let key = args.get_or_null(vm, 0);
        Ok(cls.borrow().get_attributes(key).unwrap_or(Value::Null))
    });
    reg(&mut t, "setattributes", |vm, args| {
        let cls = args
            .this(vm)
            .as_class()
            .ok_or_else(|| VmError::runtime("class.setattributes requires a class"))?
            .clone();
        let key = args.get_or_null(vm, 0).clone();
        let attrs = args.get_or_null(vm, 1).clone();
        let prev = cls.borrow().get_attributes(&key).unwrap_or(Value::Null);
        cls.borrow_mut().set_attributes(&key, attrs);
        Ok(prev)
    });
    reg(&mut t, "getbase", |vm, args| {
        let cls = args
            .this(vm)
            .as_class()
            .ok_or_else(|| VmError::runtime("class.getbase requires a class"))?;
        Ok(cls
            .borrow()
            .base
            .as_ref()
            .map_or(Value::Null, |b| Value::Class(Rc::clone(b))))
    });
    reg(&mut t, "rawin", rawin_impl);
    reg(&mut t, "rawget", rawget_impl);
    reg(&mut t, "rawset", rawset_impl);
    reg(&mut t, "weakref", default_weakref);
    reg(&mut t, "tostring", default_tostring);
    reg(&mut t, "tonumber", default_tonumber);
    drop(t);
    tbl
}

fn build_instance_delegate() -> TableRef {
    let tbl = Table::new_ref();
    let mut t = tbl.borrow_mut();
    reg(&mut t, "getclass", |vm, args| {
        let inst = args
            .this(vm)
            .as_instance()
            .ok_or_else(|| VmError::runtime("instance.getclass requires an instance"))?;
        Ok(Value::Class(Rc::clone(&inst.borrow().class)))
    });
    reg(&mut t, "rawin", rawin_impl);
    reg(&mut t, "rawget", rawget_impl);
    reg(&mut t, "rawset", rawset_impl);
    reg(&mut t, "weakref", default_weakref);
    reg(&mut t, "tostring", default_tostring);
    reg(&mut t, "tonumber", default_tonumber);
    drop(t);
    tbl
}

fn build_weakref_delegate() -> TableRef {
    let tbl = Table::new_ref();
    let mut t = tbl.borrow_mut();
    reg(&mut t, "ref", |vm, args| match args.this(vm) {
        Value::WeakRef(w) => Ok(w.upgrade()),
        other => Ok(other.clone()),
    });
    reg(&mut t, "weakref", default_weakref);
    reg(&mut t, "tostring", default_tostring);
    reg(&mut t, "tonumber", default_tonumber);
    drop(t);
    tbl
}

#[inline]
fn resolve_slice_index(idx: i32, len: i32) -> i32 {
    if idx < 0 { len + idx } else { idx }
}

/// Implements C/Squirrel `format(fmt, ...)` supporting `%d`, `%i`, `%u`, `%x`, `%X`, `%o`,
/// `%f`, `%g`, `%e`, `%s`, `%c`, `%%` with flags (`-`, `+`, `0`, ` `), width, and precision.
fn std_format(vm: &mut Vm, args: NativeArgs) -> Result<Value, VmError> {
    let fmt_str = args.str(vm, 0)?.to_owned();
    let bytes = fmt_str.as_bytes();
    let mut out = String::with_capacity(fmt_str.len() + 32);
    let mut i = 0usize;
    let mut arg_idx = 1usize;

    while i < bytes.len() {
        if bytes[i] != b'%' {
            let start = i;
            while i < bytes.len() && bytes[i] != b'%' {
                i += 1;
            }
            out.push_str(&fmt_str[start..i]);
            continue;
        }
        i += 1;
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'%' {
            out.push('%');
            i += 1;
            continue;
        }

        // Parse flags
        let mut left_align = false;
        let mut zero_pad = false;
        let mut show_plus = false;
        let mut space_sign = false;
        while i < bytes.len() {
            match bytes[i] {
                b'-' => left_align = true,
                b'0' => zero_pad = true,
                b'+' => show_plus = true,
                b' ' => space_sign = true,
                b'#' => {}
                _ => break,
            }
            i += 1;
        }

        // Parse width
        let mut width: Option<usize> = None;
        if i < bytes.len() && bytes[i] == b'*' {
            i += 1;
            let w = args.int(vm, arg_idx)?;
            arg_idx += 1;
            if w < 0 {
                left_align = true;
                width = Some((-w) as usize);
            } else {
                width = Some(w as usize);
            }
        } else {
            let w_start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i > w_start {
                width = fmt_str[w_start..i].parse().ok();
            }
        }

        // Parse precision
        let mut precision: Option<usize> = None;
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            if i < bytes.len() && bytes[i] == b'*' {
                i += 1;
                let p = args.int(vm, arg_idx)?;
                arg_idx += 1;
                if p >= 0 {
                    precision = Some(p as usize);
                }
            } else {
                let p_start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                precision = if i > p_start {
                    fmt_str[p_start..i].parse().ok()
                } else {
                    Some(0)
                };
            }
        }

        // Optional length modifiers (l, h)
        while i < bytes.len() && matches!(bytes[i], b'l' | b'h') {
            i += 1;
        }

        if i >= bytes.len() {
            break;
        }
        let spec = bytes[i] as char;
        i += 1;

        let formatted = match spec {
            'd' | 'i' => {
                let v = args.int(vm, arg_idx)?;
                arg_idx += 1;
                let sign = if v < 0 {
                    "-"
                } else if show_plus {
                    "+"
                } else if space_sign {
                    " "
                } else {
                    ""
                };
                let digits = (v as i64).unsigned_abs().to_string();
                format_padded(sign, &digits, width, zero_pad && !left_align, left_align)
            }
            'u' => {
                let v = args.int(vm, arg_idx)? as u32;
                arg_idx += 1;
                format_padded(
                    "",
                    &v.to_string(),
                    width,
                    zero_pad && !left_align,
                    left_align,
                )
            }
            'x' => {
                let v = args.int(vm, arg_idx)? as u32;
                arg_idx += 1;
                format_padded(
                    "",
                    &format!("{v:x}"),
                    width,
                    zero_pad && !left_align,
                    left_align,
                )
            }
            'X' => {
                let v = args.int(vm, arg_idx)? as u32;
                arg_idx += 1;
                format_padded(
                    "",
                    &format!("{v:X}"),
                    width,
                    zero_pad && !left_align,
                    left_align,
                )
            }
            'o' => {
                let v = args.int(vm, arg_idx)? as u32;
                arg_idx += 1;
                format_padded(
                    "",
                    &format!("{v:o}"),
                    width,
                    zero_pad && !left_align,
                    left_align,
                )
            }
            'f' | 'F' => {
                let v = f64::from(args.float(vm, arg_idx)?);
                arg_idx += 1;
                let prec = precision.unwrap_or(6);
                let sign = if v.is_sign_negative() {
                    "-"
                } else if show_plus {
                    "+"
                } else if space_sign {
                    " "
                } else {
                    ""
                };
                let body = format!("{:.prec$}", v.abs());
                format_padded(sign, &body, width, zero_pad && !left_align, left_align)
            }
            'g' | 'G' | 'e' | 'E' => {
                let v = f64::from(args.float(vm, arg_idx)?);
                arg_idx += 1;
                let body = if matches!(spec, 'e' | 'E') {
                    let prec = precision.unwrap_or(6);
                    if spec == 'e' {
                        format!("{:.prec$e}", v.abs())
                    } else {
                        format!("{:.prec$E}", v.abs())
                    }
                } else if let Some(prec) = precision {
                    format!("{:.prec$}", v.abs())
                } else {
                    format!("{}", v.abs())
                };
                let sign = if v.is_sign_negative() {
                    "-"
                } else if show_plus {
                    "+"
                } else if space_sign {
                    " "
                } else {
                    ""
                };
                format_padded(sign, &body, width, zero_pad && !left_align, left_align)
            }
            'c' => {
                let v = args.int(vm, arg_idx)?;
                arg_idx += 1;
                let ch = char::from_u32(v as u32).unwrap_or('\0');
                format_padded("", &ch.to_string(), width, false, left_align)
            }
            's' => {
                let val = args.get_or_null(vm, arg_idx).clone();
                arg_idx += 1;
                let mut s = vm.value_to_string(&val)?;
                if let Some(max_len) = precision {
                    if s.len() > max_len {
                        let mut cut = max_len;
                        while cut > 0 && !s.is_char_boundary(cut) {
                            cut -= 1;
                        }
                        s.truncate(cut);
                    }
                }
                format_padded("", &s, width, false, left_align)
            }
            other => format!("%{other}"),
        };
        out.push_str(&formatted);
    }

    Ok(Value::String(SqString::from_string(out)))
}

fn format_padded(
    sign: &str,
    body: &str,
    width: Option<usize>,
    zero_pad: bool,
    left_align: bool,
) -> String {
    let total_len = sign.len() + body.len();
    let Some(w) = width else {
        let mut s = String::with_capacity(total_len);
        s.push_str(sign);
        s.push_str(body);
        return s;
    };
    if total_len >= w {
        let mut s = String::with_capacity(total_len);
        s.push_str(sign);
        s.push_str(body);
        return s;
    }
    let pad = w - total_len;
    let mut s = String::with_capacity(w);
    if left_align {
        s.push_str(sign);
        s.push_str(body);
        for _ in 0..pad {
            s.push(' ');
        }
    } else if zero_pad {
        s.push_str(sign);
        for _ in 0..pad {
            s.push('0');
        }
        s.push_str(body);
    } else {
        for _ in 0..pad {
            s.push(' ');
        }
        s.push_str(sign);
        s.push_str(body);
    }
    s
}

// ============================================================================
// Pure-Rust Squirrel 2.2.4 `regexp` (`SQStdREX`, `0x140969f00`)
// ============================================================================

#[derive(Clone)]
enum RexNode {
    Any,
    Lit(u8),
    Class {
        negated: bool,
        ranges: Vec<(u8, u8)>,
    },
    AnchorStart,
    AnchorEnd,
    Seq(Vec<RexNode>),
    Alt(Vec<RexNode>),
    Repeat {
        node: Box<RexNode>,
        min: usize,
        max: Option<usize>,
        greedy: bool,
    },
    Group {
        id: usize,
        inner: Box<RexNode>,
    },
}

struct CompiledRegexp {
    root: RexNode,
    group_count: usize,
}

impl CompiledRegexp {
    fn compile(pattern: &str) -> Result<Self, VmError> {
        let mut p = RexParser {
            bytes: pattern.as_bytes(),
            pos: 0,
            groups: 1,
        };
        let node = p.parse_alt()?;
        if p.pos != p.bytes.len() {
            return Err(VmError::runtime("regexp: unexpected trailing ')'"));
        }
        Ok(Self {
            root: node,
            group_count: p.groups,
        })
    }

    fn search(&self, text: &[u8], start: usize) -> Option<Vec<Option<(usize, usize)>>> {
        let mut pos = start;
        while pos <= text.len() {
            let mut caps = vec![None; self.group_count];
            if let Some(end) = self.match_from(text, pos, &mut caps) {
                caps[0] = Some((pos, end));
                return Some(caps);
            }
            pos += 1;
        }
        None
    }

    fn full_match(&self, text: &[u8]) -> bool {
        let mut caps = vec![None; self.group_count];
        matches!(self.match_from(text, 0, &mut caps), Some(end) if end == text.len())
    }

    fn match_from(
        &self,
        text: &[u8],
        pos: usize,
        caps: &mut [Option<(usize, usize)>],
    ) -> Option<usize> {
        eval_node(&self.root, text, pos, caps, &|end, _| Some(end))
    }
}

struct RexParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    groups: usize,
}

impl<'a> RexParser<'a> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn parse_alt(&mut self) -> Result<RexNode, VmError> {
        let mut branches = vec![self.parse_seq()?];
        while self.peek() == Some(b'|') {
            self.pos += 1;
            branches.push(self.parse_seq()?);
        }
        if branches.len() == 1 {
            Ok(branches.pop().unwrap_or(RexNode::Seq(Vec::new())))
        } else {
            Ok(RexNode::Alt(branches))
        }
    }

    fn parse_seq(&mut self) -> Result<RexNode, VmError> {
        let mut items = Vec::new();
        while let Some(b) = self.peek() {
            if b == b')' || b == b'|' {
                break;
            }
            let atom = self.parse_atom()?;
            items.push(self.parse_quantifier(atom));
        }
        if items.len() == 1 {
            Ok(items.pop().unwrap_or(RexNode::Seq(Vec::new())))
        } else {
            Ok(RexNode::Seq(items))
        }
    }

    fn parse_atom(&mut self) -> Result<RexNode, VmError> {
        match self.next() {
            Some(b'.') => Ok(RexNode::Any),
            Some(b'^') => Ok(RexNode::AnchorStart),
            Some(b'$') => Ok(RexNode::AnchorEnd),
            Some(b'(') => {
                let id = self.groups;
                self.groups += 1;
                let inner = self.parse_alt()?;
                if self.next() != Some(b')') {
                    return Err(VmError::runtime("regexp: unclosed '('"));
                }
                Ok(RexNode::Group {
                    id,
                    inner: Box::new(inner),
                })
            }
            Some(b'[') => self.parse_class(),
            Some(b'\\') => self.parse_escape(),
            Some(b) => Ok(RexNode::Lit(b)),
            None => Ok(RexNode::Seq(Vec::new())),
        }
    }

    fn parse_quantifier(&mut self, atom: RexNode) -> RexNode {
        let (min, max) = match self.peek() {
            Some(b'*') => {
                self.pos += 1;
                (0, None)
            }
            Some(b'+') => {
                self.pos += 1;
                (1, None)
            }
            Some(b'?') => {
                self.pos += 1;
                (0, Some(1))
            }
            _ => return atom,
        };
        let greedy = if self.peek() == Some(b'?') {
            self.pos += 1;
            false
        } else {
            true
        };
        RexNode::Repeat {
            node: Box::new(atom),
            min,
            max,
            greedy,
        }
    }

    fn parse_escape(&mut self) -> Result<RexNode, VmError> {
        let Some(c) = self.next() else {
            return Err(VmError::runtime("regexp: trailing backslash"));
        };
        Ok(match c {
            b'd' => RexNode::Class {
                negated: false,
                ranges: vec![(b'0', b'9')],
            },
            b'D' => RexNode::Class {
                negated: true,
                ranges: vec![(b'0', b'9')],
            },
            b'w' => RexNode::Class {
                negated: false,
                ranges: vec![(b'a', b'z'), (b'A', b'Z'), (b'0', b'9'), (b'_', b'_')],
            },
            b'W' => RexNode::Class {
                negated: true,
                ranges: vec![(b'a', b'z'), (b'A', b'Z'), (b'0', b'9'), (b'_', b'_')],
            },
            b's' => RexNode::Class {
                negated: false,
                ranges: vec![(b' ', b' '), (b'\t', b'\r')],
            },
            b'S' => RexNode::Class {
                negated: true,
                ranges: vec![(b' ', b' '), (b'\t', b'\r')],
            },
            b'a' => RexNode::Class {
                negated: false,
                ranges: vec![(b'a', b'z'), (b'A', b'Z')],
            },
            b'x' => RexNode::Class {
                negated: false,
                ranges: vec![(b'0', b'9'), (b'a', b'f'), (b'A', b'F')],
            },
            b'n' => RexNode::Lit(b'\n'),
            b'r' => RexNode::Lit(b'\r'),
            b't' => RexNode::Lit(b'\t'),
            other => RexNode::Lit(other),
        })
    }

    fn parse_class(&mut self) -> Result<RexNode, VmError> {
        let negated = if self.peek() == Some(b'^') {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut ranges = Vec::new();
        while let Some(c) = self.next() {
            if c == b']' && !ranges.is_empty() {
                return Ok(RexNode::Class { negated, ranges });
            }
            if c == b'\\' {
                match self.parse_escape()? {
                    RexNode::Lit(ch) => ranges.push((ch, ch)),
                    RexNode::Class {
                        negated: false,
                        ranges: r,
                    } => ranges.extend(r),
                    _ => {}
                }
                continue;
            }
            if self.peek() == Some(b'-') && self.bytes.get(self.pos + 1).is_some_and(|&n| n != b']')
            {
                self.pos += 1;
                if let Some(end) = self.next() {
                    ranges.push((c, end));
                }
            } else {
                ranges.push((c, c));
            }
        }
        Err(VmError::runtime("regexp: unclosed '['"))
    }
}

type RexCap = Option<(usize, usize)>;
type RexCont<'c> = &'c dyn Fn(usize, &mut [RexCap]) -> Option<usize>;

fn eval_node(
    node: &RexNode,
    text: &[u8],
    pos: usize,
    caps: &mut [RexCap],
    cont: RexCont<'_>,
) -> Option<usize> {
    match node {
        RexNode::Any => {
            if pos < text.len() {
                cont(pos + 1, caps)
            } else {
                None
            }
        }
        RexNode::Lit(b) => {
            if text.get(pos) == Some(b) {
                cont(pos + 1, caps)
            } else {
                None
            }
        }
        RexNode::Class { negated, ranges } => {
            let ch = *text.get(pos)?;
            let matched = ranges.iter().any(|&(lo, hi)| ch >= lo && ch <= hi);
            if matched != *negated {
                cont(pos + 1, caps)
            } else {
                None
            }
        }
        RexNode::AnchorStart => {
            if pos == 0 {
                cont(pos, caps)
            } else {
                None
            }
        }
        RexNode::AnchorEnd => {
            if pos == text.len() {
                cont(pos, caps)
            } else {
                None
            }
        }
        RexNode::Seq(items) => eval_seq(items, text, pos, caps, cont),
        RexNode::Alt(branches) => {
            for branch in branches {
                let saved = caps.to_vec();
                if let Some(end) = eval_node(branch, text, pos, caps, cont) {
                    return Some(end);
                }
                caps.copy_from_slice(&saved);
            }
            None
        }
        RexNode::Group { id, inner } => {
            let group_id = *id;
            let start = pos;
            eval_node(inner, text, pos, caps, &|end, c| {
                let prev = c[group_id];
                c[group_id] = Some((start, end));
                if let Some(res) = cont(end, c) {
                    Some(res)
                } else {
                    c[group_id] = prev;
                    None
                }
            })
        }
        RexNode::Repeat {
            node: inner,
            min,
            max,
            greedy,
        } => eval_repeat(inner, *min, *max, *greedy, 0, text, pos, caps, cont),
    }
}

fn eval_seq(
    items: &[RexNode],
    text: &[u8],
    pos: usize,
    caps: &mut [RexCap],
    cont: RexCont<'_>,
) -> Option<usize> {
    let Some((first, rest)) = items.split_first() else {
        return cont(pos, caps);
    };
    eval_node(first, text, pos, caps, &|next_pos, c| {
        eval_seq(rest, text, next_pos, c, cont)
    })
}

#[allow(clippy::too_many_arguments)]
fn eval_repeat(
    inner: &RexNode,
    min: usize,
    max: Option<usize>,
    greedy: bool,
    count: usize,
    text: &[u8],
    pos: usize,
    caps: &mut [RexCap],
    cont: RexCont<'_>,
) -> Option<usize> {
    let can_more = max.is_none_or(|m| count < m);
    if !greedy && count >= min {
        let saved = caps.to_vec();
        if let Some(end) = cont(pos, caps) {
            return Some(end);
        }
        caps.copy_from_slice(&saved);
    }
    if can_more {
        let saved = caps.to_vec();
        let res = eval_node(inner, text, pos, caps, &|next_pos, c| {
            if next_pos == pos && count >= min {
                return None;
            }
            eval_repeat(inner, min, max, greedy, count + 1, text, next_pos, c, cont)
        });
        if res.is_some() {
            return res;
        }
        caps.copy_from_slice(&saved);
    }
    if greedy && count >= min {
        return cont(pos, caps);
    }
    None
}

fn build_regexp_class() -> ClassRef {
    NativeClassBuilder::new()
        .userdata(|| Option::<CompiledRegexp>::None)
        .method("constructor", |vm, args| {
            let pattern = args.str(vm, 0)?.to_owned();
            let compiled = CompiledRegexp::compile(&pattern)?;
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("regexp constructor requires instance"))?
                .clone();
            if let Some(slot) = inst.borrow_mut().userdata_mut::<Option<CompiledRegexp>>() {
                *slot = Some(compiled);
            }
            Ok(Value::Null)
        })
        .method("search", |vm, args| {
            let text = args.str(vm, 0)?.to_owned();
            let start = if args.len() >= 2 {
                args.int(vm, 1)?.max(0) as usize
            } else {
                0
            };
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("regexp.search requires instance"))?
                .clone();
            let guard = inst.borrow();
            let Some(re) = guard
                .userdata_ref::<Option<CompiledRegexp>>()
                .and_then(Option::as_ref)
            else {
                return Ok(Value::Null);
            };
            let Some(caps) = re.search(text.as_bytes(), start.min(text.len())) else {
                return Ok(Value::Null);
            };
            let Some((begin, end)) = caps.first().copied().flatten() else {
                return Ok(Value::Null);
            };
            let tbl = Table::new_ref();
            {
                let mut t = tbl.borrow_mut();
                t.insert_str("begin", Value::Int(begin as i32));
                t.insert_str("end", Value::Int(end as i32));
            }
            Ok(Value::Table(tbl))
        })
        .method("match", |vm, args| {
            let text = args.str(vm, 0)?.to_owned();
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("regexp.match requires instance"))?
                .clone();
            let guard = inst.borrow();
            let matched = guard
                .userdata_ref::<Option<CompiledRegexp>>()
                .and_then(Option::as_ref)
                .is_some_and(|re| re.full_match(text.as_bytes()));
            Ok(Value::Bool(matched))
        })
        .method("capture", |vm, args| {
            let text = args.str(vm, 0)?.to_owned();
            let start = if args.len() >= 2 {
                args.int(vm, 1)?.max(0) as usize
            } else {
                0
            };
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("regexp.capture requires instance"))?
                .clone();
            let guard = inst.borrow();
            let Some(re) = guard
                .userdata_ref::<Option<CompiledRegexp>>()
                .and_then(Option::as_ref)
            else {
                return Ok(Value::Null);
            };
            let Some(caps) = re.search(text.as_bytes(), start.min(text.len())) else {
                return Ok(Value::Null);
            };
            let arr: Vec<Value> = caps
                .into_iter()
                .map(|c| {
                    let tbl = Table::new_ref();
                    let (b, e) = c.unwrap_or((0, 0));
                    {
                        let mut t = tbl.borrow_mut();
                        t.insert_str("begin", Value::Int(b as i32));
                        t.insert_str("end", Value::Int(e as i32));
                    }
                    Value::Table(tbl)
                })
                .collect();
            Ok(Value::Array(Rc::new(RefCell::new(arr))))
        })
        .method("subexpcount", |vm, args| {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("regexp.subexpcount requires instance"))?
                .clone();
            let count = inst
                .borrow()
                .userdata_ref::<Option<CompiledRegexp>>()
                .and_then(Option::as_ref)
                .map_or(0, |re| re.group_count as i32);
            Ok(Value::Int(count))
        })
        .method("_typeof", |_, _| Ok(Value::string("regexp")))
        .build()
}
