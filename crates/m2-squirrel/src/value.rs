//! Runtime value representation and table key hashing for Squirrel 2.2.4.

use std::fmt;
use std::hash::{Hash, Hasher};
use std::rc::Rc;

use crate::bytecode::{Literal, SqString};
use crate::object::{
    ArrayRef, ClassRef, ClosureRef, GeneratorRef, InstanceRef, NativeClosureRef, TableRef,
    WeakRefValue,
};

/// A dynamically typed Squirrel 2.2.4 value.
///
/// Heap objects are shared via single-threaded `Rc` handles so cloning a `Value`
/// never deep-copies containers or strings.
#[derive(Clone, Default)]
pub enum Value {
    #[default]
    Null,
    Bool(bool),
    Int(i32),
    Float(f32),
    String(SqString),
    Table(TableRef),
    Array(ArrayRef),
    Closure(ClosureRef),
    NativeClosure(NativeClosureRef),
    Class(ClassRef),
    Instance(InstanceRef),
    Generator(GeneratorRef),
    WeakRef(WeakRefValue),
    UserPointer(usize),
}

impl Value {
    /// Converts a bytecode [`Literal`] into a runtime [`Value`].
    #[inline]
    pub fn from_literal(lit: &Literal) -> Self {
        match lit {
            Literal::Null => Self::Null,
            Literal::Int(v) => Self::Int(*v),
            Literal::Float(v) => Self::Float(*v),
            Literal::String(s) => Self::String(s.share()),
        }
    }

    /// Creates a `Value::String` from a `&str`.
    #[inline]
    pub fn string(s: &str) -> Self {
        Self::String(SqString::new(s))
    }

    /// Returns the Squirrel `typeof` name (without metamethod dispatch).
    pub const fn raw_type_name(&self) -> &'static str {
        match self {
            Self::Null => "null",
            Self::Bool(_) => "bool",
            Self::Int(_) => "integer",
            Self::Float(_) => "float",
            Self::String(_) => "string",
            Self::Table(_) => "table",
            Self::Array(_) => "array",
            Self::Closure(_) | Self::NativeClosure(_) => "function",
            Self::Class(_) => "class",
            Self::Instance(_) => "instance",
            Self::Generator(_) => "generator",
            Self::WeakRef(_) => "weakref",
            Self::UserPointer(_) => "userpointer",
        }
    }

    /// Squirrel 2.2.4 truthiness (`SQVM::IsFalse` verified in `0x140256330` cases `0x19`, `0x1A`).
    ///
    /// Only `null`, `false`, `0`, `0.0`, and `UserPointer(0)` are falsy; all other values
    /// (including `""`, `[]`, `{}`) are truthy.
    #[inline]
    pub fn is_false(&self) -> bool {
        match *self {
            Self::Null => true,
            Self::Bool(b) => !b,
            Self::Int(i) => i == 0,
            Self::Float(f) => f == 0.0,
            Self::UserPointer(p) => p == 0,
            _ => false,
        }
    }

    /// Returns `!self.is_false()`.
    #[inline]
    pub fn is_truthy(&self) -> bool {
        !self.is_false()
    }

    /// Returns `true` for numeric types in Squirrel 2.2.4 (`Int`, `Float`, `Bool`).
    ///
    /// Verified in `0x140254280`: `SQOBJECT_NUMERIC` covers `OT_INTEGER`, `OT_FLOAT`, and `OT_BOOL`.
    #[inline]
    pub fn is_numeric(&self) -> bool {
        matches!(self, Self::Int(_) | Self::Float(_) | Self::Bool(_))
    }

    /// Converts a numeric value (`Int`, `Float`, `Bool`) to `f32`, matching `tofloat` (`0x140254280`).
    #[inline]
    pub fn to_numeric_f32(&self) -> Option<f32> {
        match *self {
            Self::Int(i) => Some(i as f32),
            Self::Float(f) => Some(f),
            Self::Bool(b) => Some(if b { 1.0 } else { 0.0 }),
            _ => None,
        }
    }

    /// Converts a numeric value (`Int`, `Float`, `Bool`) to `i32`.
    #[inline]
    pub fn to_numeric_i32(&self) -> Option<i32> {
        match *self {
            Self::Int(i) => Some(i),
            Self::Float(f) => Some(f as i32),
            Self::Bool(b) => Some(i32::from(b)),
            _ => None,
        }
    }

    /// Dereferences `Value::WeakRef` to its underlying strong `Value` (or `Value::Null` if dead),
    /// matching Squirrel 2.2.4 `_realval` (verified at `0x140259c40` line 204).
    #[inline]
    pub fn real_val(&self) -> Self {
        match self {
            Self::WeakRef(w) => w.upgrade(),
            other => other.clone(),
        }
    }

    /// Creates a `WeakRef` for ref-counted heap types, or returns `self` for value types
    /// (matching Squirrel 2.2.4 `sq_weakref`).
    pub fn make_weakref(&self) -> Self {
        match self {
            Self::String(s) => Self::WeakRef(WeakRefValue::from_string(s)),
            Self::Table(t) => Self::WeakRef(WeakRefValue::Table(Rc::downgrade(t))),
            Self::Array(a) => Self::WeakRef(WeakRefValue::Array(Rc::downgrade(a))),
            Self::Closure(c) => Self::WeakRef(WeakRefValue::Closure(Rc::downgrade(c))),
            Self::NativeClosure(nc) => {
                Self::WeakRef(WeakRefValue::NativeClosure(Rc::downgrade(nc)))
            }
            Self::Class(c) => Self::WeakRef(WeakRefValue::Class(Rc::downgrade(c))),
            Self::Instance(i) => Self::WeakRef(WeakRefValue::Instance(Rc::downgrade(i))),
            Self::Generator(g) => Self::WeakRef(WeakRefValue::Generator(Rc::downgrade(g))),
            Self::WeakRef(w) => Self::WeakRef(w.clone()),
            Self::Null | Self::Bool(_) | Self::Int(_) | Self::Float(_) | Self::UserPointer(_) => {
                self.clone()
            }
        }
    }

    /// Returns the integer if `Value::Int`.
    #[inline]
    pub fn as_int(&self) -> Option<i32> {
        match *self {
            Self::Int(v) => Some(v),
            _ => None,
        }
    }

    /// Returns the float if `Value::Float`, or coerces `Value::Int` to `f32`.
    #[inline]
    pub fn as_float(&self) -> Option<f32> {
        match *self {
            Self::Float(v) => Some(v),
            Self::Int(v) => Some(v as f32),
            _ => None,
        }
    }

    /// Returns the boolean if `Value::Bool`.
    #[inline]
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    /// Returns the string slice if `Value::String`.
    #[inline]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Returns the table handle if `Value::Table`.
    #[inline]
    pub fn as_table(&self) -> Option<&TableRef> {
        match self {
            Self::Table(t) => Some(t),
            _ => None,
        }
    }

    /// Returns the array handle if `Value::Array`.
    #[inline]
    pub fn as_array(&self) -> Option<&ArrayRef> {
        match self {
            Self::Array(a) => Some(a),
            _ => None,
        }
    }

    /// Returns the class handle if `Value::Class`.
    #[inline]
    pub fn as_class(&self) -> Option<&ClassRef> {
        match self {
            Self::Class(c) => Some(c),
            _ => None,
        }
    }

    /// Returns the instance handle if `Value::Instance`.
    #[inline]
    pub fn as_instance(&self) -> Option<&InstanceRef> {
        match self {
            Self::Instance(i) => Some(i),
            _ => None,
        }
    }

    /// Returns the generator handle if `Value::Generator`.
    #[inline]
    pub fn as_generator(&self) -> Option<&GeneratorRef> {
        match self {
            Self::Generator(g) => Some(g),
            _ => None,
        }
    }

    /// Squirrel `==` equality (`SQVM::IsEqual`, without metamethods).
    ///
    /// Numeric values (`Int`, `Float`, `Bool`) compare numerically; strings compare by content;
    /// heap objects compare by pointer identity.
    pub fn sq_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Null, Self::Null) => true,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::Float(a), Self::Float(b)) => a == b,
            (Self::Int(a), Self::Float(b)) => (*a as f32) == *b,
            (Self::Float(a), Self::Int(b)) => *a == (*b as f32),
            (Self::Bool(a), Self::Int(b)) => i32::from(*a) == *b,
            (Self::Int(a), Self::Bool(b)) => *a == i32::from(*b),
            (Self::Bool(a), Self::Float(b)) => (if *a { 1.0 } else { 0.0 }) == *b,
            (Self::Float(a), Self::Bool(b)) => *a == (if *b { 1.0 } else { 0.0 }),
            (Self::String(a), Self::String(b)) => a == b,
            (Self::Table(a), Self::Table(b)) => Rc::ptr_eq(a, b),
            (Self::Array(a), Self::Array(b)) => Rc::ptr_eq(a, b),
            (Self::Closure(a), Self::Closure(b)) => Rc::ptr_eq(a, b),
            (Self::NativeClosure(a), Self::NativeClosure(b)) => Rc::ptr_eq(a, b),
            (Self::Class(a), Self::Class(b)) => Rc::ptr_eq(a, b),
            (Self::Instance(a), Self::Instance(b)) => Rc::ptr_eq(a, b),
            (Self::Generator(a), Self::Generator(b)) => Rc::ptr_eq(a, b),
            (Self::WeakRef(a), Self::WeakRef(b)) => a.ptr_eq(b),
            (Self::UserPointer(a), Self::UserPointer(b)) => a == b,
            _ => false,
        }
    }

    /// Formats a value using Squirrel's default string conversion (no `_tostring` metamethod).
    pub fn default_to_string(&self) -> String {
        match self {
            Self::Null => "(null : 0x00000000)".to_owned(),
            Self::Bool(true) => "true".to_owned(),
            Self::Bool(false) => "false".to_owned(),
            Self::Int(v) => v.to_string(),
            Self::Float(v) => format_sq_float(*v),
            Self::String(s) => s.as_str().to_owned(),
            Self::Table(t) => format!("(table : {:p})", Rc::as_ptr(t)),
            Self::Array(a) => format!("(array : {:p})", Rc::as_ptr(a)),
            Self::Closure(c) => format!("(closure : {:p})", Rc::as_ptr(c)),
            Self::NativeClosure(nc) => format!("(closure : {:p})", Rc::as_ptr(nc)),
            Self::Class(c) => format!("(class : {:p})", Rc::as_ptr(c)),
            Self::Instance(i) => format!("(instance : {:p})", Rc::as_ptr(i)),
            Self::Generator(g) => format!("(generator : {:p})", Rc::as_ptr(g)),
            Self::WeakRef(w) => format!("(weakref : 0x{:x})", w.identity_addr()),
            Self::UserPointer(p) => format!("(userpointer : 0x{p:x})"),
        }
    }
}

/// Formats an `f32` the way Squirrel 2.2.4's `%g` formatting does (`1.5`, `0`, etc.).
pub(crate) fn format_sq_float(v: f32) -> String {
    if v.is_nan() {
        "nan".to_owned()
    } else if v.is_infinite() {
        if v.is_sign_positive() {
            "inf".to_owned()
        } else {
            "-inf".to_owned()
        }
    } else {
        format!("{v}")
    }
}

impl fmt::Debug for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Null => write!(f, "Null"),
            Self::Bool(b) => write!(f, "Bool({b})"),
            Self::Int(i) => write!(f, "Int({i})"),
            Self::Float(v) => write!(f, "Float({v})"),
            Self::String(s) => write!(f, "String({:?})", s.as_str()),
            Self::Table(t) => write!(f, "Table({:p})", Rc::as_ptr(t)),
            Self::Array(a) => write!(f, "Array({:p}, len={})", Rc::as_ptr(a), a.borrow().len()),
            Self::Closure(c) => write!(f, "Closure({})", c.proto.name),
            Self::NativeClosure(nc) => write!(f, "NativeClosure({})", nc.name),
            Self::Class(c) => write!(f, "Class({:p})", Rc::as_ptr(c)),
            Self::Instance(i) => write!(f, "Instance({:p})", Rc::as_ptr(i)),
            Self::Generator(g) => write!(f, "Generator({:p})", Rc::as_ptr(g)),
            Self::WeakRef(w) => write!(f, "WeakRef(0x{:x})", w.identity_addr()),
            Self::UserPointer(p) => write!(f, "UserPointer(0x{p:x})"),
        }
    }
}

impl From<i32> for Value {
    #[inline]
    fn from(v: i32) -> Self {
        Self::Int(v)
    }
}

impl From<f32> for Value {
    #[inline]
    fn from(v: f32) -> Self {
        Self::Float(v)
    }
}

impl From<bool> for Value {
    #[inline]
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}

impl From<&str> for Value {
    #[inline]
    fn from(s: &str) -> Self {
        Self::String(SqString::new(s))
    }
}

impl From<String> for Value {
    #[inline]
    fn from(s: String) -> Self {
        Self::String(SqString::from_string(s))
    }
}

impl From<SqString> for Value {
    #[inline]
    fn from(s: SqString) -> Self {
        Self::String(s)
    }
}

/// Hashable key for Squirrel [`Table`](crate::object::Table) and [`SqClass`](crate::object::SqClass)
/// slot lookups.
///
/// Mirrors `SQTable::_Get`: keys match by exact Squirrel type and value (strings by content,
/// floats by bit pattern, heap objects by pointer identity). `Null` is rejected as a key.
#[derive(Clone, Debug)]
pub enum TableKey {
    Bool(bool),
    Int(i32),
    Float(u32),
    String(SqString),
    Object { tag: u8, addr: usize },
}

impl TableKey {
    /// Converts a `Value` into a `TableKey`, returning `None` for `Null` (or dead weakref).
    #[inline]
    pub fn from_value(val: &Value) -> Option<Self> {
        match val {
            Value::Null => None,
            Value::Bool(b) => Some(Self::Bool(*b)),
            Value::Int(i) => Some(Self::Int(*i)),
            Value::Float(f) => {
                // Canonicalize -0.0 to +0.0 so table lookups remain consistent with equality.
                let bits = if *f == 0.0 {
                    0.0f32.to_bits()
                } else {
                    f.to_bits()
                };
                Some(Self::Float(bits))
            }
            Value::String(s) => Some(Self::String(s.share())),
            Value::Table(t) => Some(Self::Object {
                tag: 1,
                addr: Rc::as_ptr(t) as usize,
            }),
            Value::Array(a) => Some(Self::Object {
                tag: 2,
                addr: Rc::as_ptr(a) as usize,
            }),
            Value::Closure(c) => Some(Self::Object {
                tag: 3,
                addr: Rc::as_ptr(c) as usize,
            }),
            Value::NativeClosure(nc) => Some(Self::Object {
                tag: 4,
                addr: Rc::as_ptr(nc) as usize,
            }),
            Value::Class(c) => Some(Self::Object {
                tag: 5,
                addr: Rc::as_ptr(c) as usize,
            }),
            Value::Instance(i) => Some(Self::Object {
                tag: 6,
                addr: Rc::as_ptr(i) as usize,
            }),
            Value::Generator(g) => Some(Self::Object {
                tag: 7,
                addr: Rc::as_ptr(g) as usize,
            }),
            Value::WeakRef(w) => {
                let real = w.upgrade();
                Self::from_value(&real)
            }
            Value::UserPointer(p) => Some(Self::Object { tag: 8, addr: *p }),
        }
    }

    /// Creates a string key directly from a `SqString`.
    #[inline]
    pub fn from_sq_string(s: &SqString) -> Self {
        Self::String(s.share())
    }
}

impl PartialEq for TableKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::Float(a), Self::Float(b)) => a == b,
            (Self::String(a), Self::String(b)) => a == b,
            (Self::Object { tag: t1, addr: a1 }, Self::Object { tag: t2, addr: a2 }) => {
                t1 == t2 && a1 == a2
            }
            _ => false,
        }
    }
}

impl Eq for TableKey {}

impl Hash for TableKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Bool(b) => b.hash(state),
            Self::Int(i) => i.hash(state),
            Self::Float(bits) => bits.hash(state),
            Self::String(s) => s.as_str().hash(state),
            Self::Object { tag, addr } => {
                tag.hash(state);
                addr.hash(state);
            }
        }
    }
}
