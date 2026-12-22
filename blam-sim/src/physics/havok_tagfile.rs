//! Havok's binary tagfile, version 3 (the form Halo 4 stores its structure
//! BSPs' `Serialized Static Havok Data` in): a stream of tags, each a
//! varint, with each class's layout written once before its first object.
//!
//! The layout, as the reader below takes it (read against Halo 4's valhalla
//! BSP, whose four blobs parse to their last byte):
//!
//! - header: `1E 0D B0 CA`, `CE FA 11 D0` (magics `0xCAB00D1E`,
//!   `0xD011FACE`);
//! - an int is a varint: the first byte holds the sign in bit 0 and six bits
//!   of magnitude, every byte with bit 7 set is followed by seven more bits;
//! - a string is an int: positive, a new string of that many bytes (and
//!   remembered); otherwise the remembered string at its negated index (0 is
//!   empty, 1 is none);
//! - tags: 1 file info (the version), 2 a class (name, version, parent class
//!   index, member count, then per member its name and type: the type int,
//!   then a tuple count when bit 0x20 is set, then a class name for object
//!   and struct members), 3 / 4 an object (its class index, then its body),
//!   7 the end;
//! - an object body: a bitfield over all the class's members (inherited
//!   first), one bit per member, then each present member's value;
//! - values: a byte raw, an int a varint, a real four raw bytes, a vector
//!   its four, eight, twelve or sixteen raw reals, an object reference an
//!   int (the object's number in write order from 1; 0 is none), a struct an
//!   inline body, a string a string;
//! - an array: its count, then the items. Bytes, reals and vectors other
//!   than 4-vectors are raw. Ints start with an int (4: the width marker every
//!   array here carries). 4-vectors start with an int, the components kept
//!   per item (3 here), and then hold only those. A struct array is stored by
//!   column: a bitfield over the struct's members, then each present member's
//!   values for every item in turn. An empty array has nothing after its
//!   count.
//!
//! The reader takes the blob where it lies in the tag. A class's members,
//! inherited ones included, are put together once, and every object shares
//! their names.

use std::fmt;
use std::sync::Arc;

/// Basic types (the low four bits of a member type).
pub const TYPE_VOID: u8 = 0;
pub const TYPE_BYTE: u8 = 1;
pub const TYPE_INT: u8 = 2;
pub const TYPE_REAL: u8 = 3;
pub const TYPE_VEC4: u8 = 4;
pub const TYPE_VEC8: u8 = 5;
pub const TYPE_VEC12: u8 = 6;
pub const TYPE_VEC16: u8 = 7;
pub const TYPE_OBJECT: u8 = 8;
pub const TYPE_STRUCT: u8 = 9;
pub const TYPE_CSTRING: u8 = 10;
/// Modifier bits.
pub const TYPE_ARRAY: u32 = 0x10;
pub const TYPE_TUPLE: u32 = 0x20;

const MAGIC: [u32; 2] = [0xCAB0_0D1E, 0xD011_FACE];

#[derive(Debug, Clone, PartialEq)]
pub enum TagfileError {
    BadMagic,
    UnsupportedVersion(i64),
    Truncated(usize),
    BadTag(i64, usize),
    BadString(usize),
    BadClass(i64, usize),
    UnknownClass(String),
    BadType(u32, usize),
    /// No end tag before the data ran out, or bytes after it.
    NoEnd(usize),
}

impl fmt::Display for TagfileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TagfileError::BadMagic => write!(f, "not a Havok binary tagfile"),
            TagfileError::UnsupportedVersion(v) => write!(f, "tagfile version {v} (only 3 is read)"),
            TagfileError::Truncated(p) => write!(f, "truncated at {p}"),
            TagfileError::BadTag(t, p) => write!(f, "unexpected tag {t} at {p}"),
            TagfileError::BadString(p) => write!(f, "bad string at {p}"),
            TagfileError::BadClass(c, p) => write!(f, "bad class index {c} at {p}"),
            TagfileError::UnknownClass(n) => write!(f, "member of unknown class {n}"),
            TagfileError::BadType(t, p) => write!(f, "unsupported member type {t:#x} at {p}"),
            TagfileError::NoEnd(p) => write!(f, "no end tag (stopped at {p})"),
        }
    }
}

impl std::error::Error for TagfileError {}

/// A member's type.
#[derive(Debug, Clone, PartialEq)]
pub struct MemberType {
    pub bits: u32,
    pub tuple: u32,
    pub class: Option<Arc<str>>,
}

impl MemberType {
    pub fn base(&self) -> u8 {
        (self.bits & 0xF) as u8
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Member {
    pub name: Arc<str>,
    pub ty: MemberType,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Class {
    pub name: Arc<str>,
    pub version: i64,
    /// Index into [`Tagfile::classes`].
    pub parent: Option<usize>,
    /// Its members in the order an object stores them: the inherited ones
    /// first.
    pub members: Arc<[Member]>,
}

/// A value. Arrays of one basic type keep that type's vector.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Byte(u8),
    Int(i64),
    Real(f32),
    Vector(Vec<f32>),
    /// An object's number (1-based, in write order).
    Ref(u32),
    Struct(Object),
    String(Option<Arc<str>>),
    Bytes(Vec<u8>),
    Ints(Vec<i64>),
    Reals(Vec<f32>),
    Vectors(Vec<Vec<f32>>),
    Refs(Vec<u32>),
    Structs(Vec<Object>),
    Strings(Vec<Option<Arc<str>>>),
    /// An array of arrays (a struct array's array member).
    Arrays(Vec<Value>),
}

/// An object or struct: its class and the members it holds.
#[derive(Debug, Clone, PartialEq)]
pub struct Object {
    pub class: usize,
    pub members: Vec<(Arc<str>, Value)>,
}

impl Object {
    pub fn get(&self, name: &str) -> Option<&Value> {
        self.members.iter().find(|(n, _)| **n == *name).map(|(_, v)| v)
    }

    pub fn int(&self, name: &str) -> Option<i64> {
        match self.get(name)? {
            Value::Int(v) => Some(*v),
            Value::Byte(v) => Some(i64::from(*v)),
            _ => None,
        }
    }

    pub fn reference(&self, name: &str) -> Option<u32> {
        match self.get(name)? {
            Value::Ref(r) => Some(*r),
            _ => None,
        }
    }

    pub fn object(&self, name: &str) -> Option<&Object> {
        match self.get(name)? {
            Value::Struct(o) => Some(o),
            _ => None,
        }
    }

    pub fn vector(&self, name: &str) -> Option<&[f32]> {
        match self.get(name)? {
            Value::Vector(v) => Some(v),
            _ => None,
        }
    }
}

/// A read tagfile: its classes and objects in write order (object `n` is
/// `objects[n - 1]`).
#[derive(Debug, Clone, Default)]
pub struct Tagfile {
    pub version: i64,
    pub classes: Vec<Class>,
    pub objects: Vec<Object>,
}

impl Tagfile {
    /// Object `id` (1-based; 0 is none).
    pub fn object(&self, id: u32) -> Option<&Object> {
        id.checked_sub(1).and_then(|i| self.objects.get(i as usize))
    }

    pub fn class_name(&self, o: &Object) -> &str {
        self.classes.get(o.class).map_or("", |c| &*c.name)
    }

    /// Whether `o`'s class is `name` or derives from it.
    pub fn is_a(&self, o: &Object, name: &str) -> bool {
        let mut c = Some(o.class);
        while let Some(i) = c {
            let Some(class) = self.classes.get(i) else { return false };
            if *class.name == *name {
                return true;
            }
            c = class.parent;
        }
        false
    }

    pub fn read(bytes: &[u8]) -> Result<Tagfile, TagfileError> {
        Reader::new(bytes)?.run()
    }
}

struct Reader<'a> {
    b: &'a [u8],
    p: usize,
    strings: Vec<Option<Arc<str>>>,
    out: Tagfile,
}

impl<'a> Reader<'a> {
    fn new(b: &'a [u8]) -> Result<Self, TagfileError> {
        let word = |i: usize| b.get(i * 4..i * 4 + 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]));
        if word(0) != Some(MAGIC[0]) || word(1) != Some(MAGIC[1]) {
            return Err(TagfileError::BadMagic);
        }
        Ok(Reader { b, p: 8, strings: vec![Some(Arc::from("")), None], out: Tagfile::default() })
    }

    /// The next `n` bytes.
    fn take(&mut self, n: usize) -> Result<&'a [u8], TagfileError> {
        let s = self.b.get(self.p..).and_then(|rest| rest.get(..n)).ok_or(TagfileError::Truncated(self.p))?;
        self.p += n;
        Ok(s)
    }

    fn byte(&mut self) -> Result<u8, TagfileError> {
        Ok(self.take(1)?[0])
    }

    fn int(&mut self) -> Result<i64, TagfileError> {
        let mut b = self.byte()?;
        let negative = b & 1 != 0;
        let mut u = u64::from((b >> 1) & 0x3F);
        let mut shift = 6;
        while b & 0x80 != 0 {
            b = self.byte()?;
            if shift < 64 {
                u |= u64::from(b & 0x7F) << shift;
            }
            shift += 7;
        }
        let v = u as i64;
        Ok(if negative { v.wrapping_neg() } else { v })
    }

    /// A count of things the file holds. One above the file's own size is
    /// no count: the file is broken, and nothing is set aside for it.
    fn count(&mut self) -> Result<usize, TagfileError> {
        let at = self.p;
        let n = usize::try_from(self.int()?.max(0)).unwrap_or(usize::MAX);
        if n > self.b.len() { Err(TagfileError::Truncated(at)) } else { Ok(n) }
    }

    fn real(&mut self) -> Result<f32, TagfileError> {
        let s = self.take(4)?;
        Ok(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn reals(&mut self, n: usize) -> Result<Vec<f32>, TagfileError> {
        (0..n).map(|_| self.real()).collect()
    }

    fn string(&mut self) -> Result<Option<Arc<str>>, TagfileError> {
        let at = self.p;
        let n = self.int()?;
        if n <= 0 {
            return self.strings.get(n.unsigned_abs() as usize).cloned().ok_or(TagfileError::BadString(at));
        }
        let s = self.take(n as usize)?;
        let s: Arc<str> = std::str::from_utf8(s).map_err(|_| TagfileError::BadString(at))?.into();
        self.strings.push(Some(Arc::clone(&s)));
        Ok(Some(s))
    }

    fn class_index(&self, name: &str) -> Result<usize, TagfileError> {
        self.out.classes.iter().position(|c| *c.name == *name).ok_or_else(|| TagfileError::UnknownClass(name.to_string()))
    }

    fn metadata(&mut self) -> Result<(), TagfileError> {
        let name = self.string()?.unwrap_or_default();
        let version = self.int()?;
        let at = self.p;
        let parent = self.int()?;
        let parent = match parent {
            0 => None,
            p if p > 0 && (p as usize) <= self.out.classes.len() => Some(p as usize - 1),
            p => return Err(TagfileError::BadClass(p, at)),
        };
        let n = self.count()?;
        let mut members = parent.map_or_else(Vec::new, |p| self.out.classes[p].members.to_vec());
        members.reserve_exact(n);
        for _ in 0..n {
            let name = self.string()?.unwrap_or_default();
            let bits = self.int()? as u32;
            let tuple = if bits & TYPE_TUPLE != 0 { self.count()? as u32 } else { 0 };
            let base = (bits & 0xF) as u8;
            let class = if base == TYPE_OBJECT || base == TYPE_STRUCT { self.string()? } else { None };
            members.push(Member { name, ty: MemberType { bits, tuple, class } });
        }
        self.out.classes.push(Class { name, version, parent, members: members.into() });
        Ok(())
    }

    /// One bit per member of a class: whether the body that follows holds it.
    fn bitfield(&mut self, members: usize) -> Result<impl Fn(usize) -> bool + use<'a>, TagfileError> {
        let s = self.take(members.div_ceil(8))?;
        Ok(move |i: usize| s[i >> 3] >> (i & 7) & 1 != 0)
    }

    fn body(&mut self, class: usize) -> Result<Object, TagfileError> {
        let members = Arc::clone(&self.out.classes[class].members);
        let present = self.bitfield(members.len())?;
        let mut out = Object { class, members: Vec::new() };
        for (i, m) in members.iter().enumerate() {
            if present(i) {
                let v = self.member(&m.ty)?;
                out.members.push((Arc::clone(&m.name), v));
            }
        }
        Ok(out)
    }

    fn member(&mut self, ty: &MemberType) -> Result<Value, TagfileError> {
        if ty.bits & TYPE_TUPLE != 0 {
            return self.items(ty, ty.tuple as usize);
        }
        if ty.bits & TYPE_ARRAY != 0 {
            let n = self.count()?;
            return self.items(ty, n);
        }
        self.basic(ty)
    }

    fn basic(&mut self, ty: &MemberType) -> Result<Value, TagfileError> {
        let at = self.p;
        Ok(match ty.base() {
            TYPE_BYTE => Value::Byte(self.byte()?),
            TYPE_INT => Value::Int(self.int()?),
            TYPE_REAL => Value::Real(self.real()?),
            b @ TYPE_VEC4..=TYPE_VEC16 => Value::Vector(self.reals(4 * usize::from(b - TYPE_VEC4 + 1))?),
            TYPE_OBJECT => Value::Ref(self.int()?.max(0) as u32),
            TYPE_STRUCT => {
                let c = self.class_index(ty.class.as_deref().unwrap_or(""))?;
                Value::Struct(self.body(c)?)
            }
            TYPE_CSTRING => Value::String(self.string()?),
            _ => return Err(TagfileError::BadType(ty.bits, at)),
        })
    }

    /// `n` items of `ty`'s basic type.
    fn items(&mut self, ty: &MemberType, n: usize) -> Result<Value, TagfileError> {
        let at = self.p;
        if n > self.b.len() {
            // Tuples of a struct array: broken as in `count`.
            return Err(TagfileError::Truncated(at));
        }
        Ok(match ty.base() {
            TYPE_BYTE => Value::Bytes(self.take(n)?.to_vec()),
            TYPE_INT => {
                if n > 0 {
                    // The width marker.
                    self.int()?;
                }
                Value::Ints((0..n).map(|_| self.int()).collect::<Result<_, _>>()?)
            }
            TYPE_REAL => Value::Reals(self.reals(n)?),
            TYPE_VEC4 => {
                let k = if n > 0 { self.int()?.clamp(0, 4) as usize } else { 4 };
                Value::Vectors((0..n).map(|_| self.reals(k)).collect::<Result<_, _>>()?)
            }
            b @ TYPE_VEC8..=TYPE_VEC16 => {
                let k = 4 * usize::from(b - TYPE_VEC4 + 1);
                Value::Vectors((0..n).map(|_| self.reals(k)).collect::<Result<_, _>>()?)
            }
            TYPE_OBJECT => Value::Refs((0..n).map(|_| self.int().map(|v| v.max(0) as u32)).collect::<Result<_, _>>()?),
            TYPE_CSTRING => Value::Strings((0..n).map(|_| self.string()).collect::<Result<_, _>>()?),
            TYPE_STRUCT => {
                let c = self.class_index(ty.class.as_deref().unwrap_or(""))?;
                let members = Arc::clone(&self.out.classes[c].members);
                let present = self.bitfield(members.len())?;
                let mut rows: Vec<Object> = (0..n).map(|_| Object { class: c, members: Vec::new() }).collect();
                for (i, m) in members.iter().enumerate() {
                    if !present(i) {
                        continue;
                    }
                    let column: Vec<Value> = if m.ty.bits & TYPE_TUPLE != 0 {
                        let k = m.ty.tuple as usize;
                        let all = self.items(&m.ty, k * n)?;
                        split_tuple(all, k, n)
                    } else if m.ty.bits & TYPE_ARRAY != 0 {
                        (0..n)
                            .map(|_| {
                                let len = self.count()?;
                                self.items(&m.ty, len)
                            })
                            .collect::<Result<_, _>>()?
                    } else {
                        singles(self.items(&m.ty, n)?)
                    };
                    for (row, v) in rows.iter_mut().zip(column) {
                        row.members.push((Arc::clone(&m.name), v));
                    }
                }
                Value::Structs(rows)
            }
            _ => return Err(TagfileError::BadType(ty.bits, at)),
        })
    }

    fn run(mut self) -> Result<Tagfile, TagfileError> {
        loop {
            let at = self.p;
            match self.int()? {
                1 => {
                    self.out.version = self.int()?;
                    if self.out.version != 3 {
                        return Err(TagfileError::UnsupportedVersion(self.out.version));
                    }
                }
                2 => self.metadata()?,
                3 | 4 => {
                    let at = self.p;
                    let c = self.int()?;
                    if c < 1 || c as usize > self.out.classes.len() {
                        return Err(TagfileError::BadClass(c, at));
                    }
                    let o = self.body(c as usize - 1)?;
                    self.out.objects.push(o);
                }
                7 => {
                    return if self.p == self.b.len() { Ok(self.out) } else { Err(TagfileError::NoEnd(self.p)) };
                }
                t => return Err(TagfileError::BadTag(t, at)),
            }
        }
    }
}

/// An array of `k·n` items as `n` arrays of `k`.
fn split_tuple(all: Value, k: usize, n: usize) -> Vec<Value> {
    fn chunks<T: Clone>(v: &[T], k: usize, n: usize, wrap: fn(Vec<T>) -> Value) -> Vec<Value> {
        if k == 0 {
            return (0..n).map(|_| wrap(Vec::new())).collect();
        }
        v.chunks(k).map(|c| wrap(c.to_vec())).collect()
    }
    match all {
        Value::Bytes(v) => chunks(&v, k, n, Value::Bytes),
        Value::Ints(v) => chunks(&v, k, n, Value::Ints),
        Value::Reals(v) => chunks(&v, k, n, Value::Reals),
        Value::Vectors(v) => chunks(&v, k, n, Value::Vectors),
        Value::Refs(v) => chunks(&v, k, n, Value::Refs),
        Value::Strings(v) => chunks(&v, k, n, Value::Strings),
        Value::Structs(v) => chunks(&v, k, n, Value::Structs),
        other => vec![other],
    }
}

/// An array's items, each as a value.
fn singles(all: Value) -> Vec<Value> {
    match all {
        Value::Bytes(v) => v.into_iter().map(Value::Byte).collect(),
        Value::Ints(v) => v.into_iter().map(Value::Int).collect(),
        Value::Reals(v) => v.into_iter().map(Value::Real).collect(),
        Value::Vectors(v) => v.into_iter().map(Value::Vector).collect(),
        Value::Refs(v) => v.into_iter().map(Value::Ref).collect(),
        Value::Strings(v) => v.into_iter().map(Value::String).collect(),
        Value::Structs(v) => v.into_iter().map(Value::Struct).collect(),
        other => vec![other],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn varint(v: i64) -> Vec<u8> {
        let (neg, mut u) = (v < 0, v.unsigned_abs());
        let mut out = vec![((u & 0x3F) << 1) as u8 | u8::from(neg)];
        u >>= 6;
        while u != 0 {
            *out.last_mut().unwrap() |= 0x80;
            out.push((u & 0x7F) as u8);
            u >>= 7;
        }
        out
    }

    fn s(text: &str) -> Vec<u8> {
        let mut v = varint(text.len() as i64);
        v.extend_from_slice(text.as_bytes());
        v
    }

    #[test]
    fn varints_carry_the_sign_in_bit_zero() {
        let mut r = Reader { b: &[0x9c, 0x0c, 0x03, 0x08], p: 0, strings: Vec::new(), out: Tagfile::default() };
        assert_eq!(r.int().unwrap(), 782);
        assert_eq!(r.int().unwrap(), -1);
        assert_eq!(r.int().unwrap(), 4);
    }

    /// A class with an int array, a 4-vector array and a column-stored struct
    /// array, written as the format stores them. Control: without the int
    /// width marker the same bytes do not reach the end tag.
    #[test]
    fn arrays_and_struct_columns() {
        let mut b = Vec::new();
        b.extend_from_slice(&0xCAB0_0D1Eu32.to_le_bytes());
        b.extend_from_slice(&0xD011_FACEu32.to_le_bytes());
        b.extend(varint(1));
        b.extend(varint(3));
        // class 1: Item { a: int, v: vec12 }
        b.extend(varint(2));
        b.extend(s("Item"));
        b.extend([varint(0), varint(0), varint(2)].concat());
        b.extend(s("a"));
        b.extend(varint(i64::from(TYPE_INT)));
        b.extend(s("v"));
        b.extend(varint(i64::from(TYPE_VEC12)));
        // class 2: Top { ints: int[], vecs: vec4[], items: Item[] }
        b.extend(varint(2));
        b.extend(s("Top"));
        b.extend([varint(0), varint(0), varint(3)].concat());
        b.extend(s("ints"));
        b.extend(varint(i64::from(TYPE_INT) | 0x10));
        b.extend(s("vecs"));
        b.extend(varint(i64::from(TYPE_VEC4) | 0x10));
        b.extend(s("items"));
        b.extend(varint(i64::from(TYPE_STRUCT) | 0x10));
        b.extend(varint(-2)); // "Item", the second remembered string
        // object of class 2
        b.extend(varint(4));
        b.extend(varint(2));
        b.push(0b111);
        b.extend([varint(2), varint(4), varint(5), varint(-7)].concat());
        b.extend([varint(1), varint(3)].concat());
        for f in [1.0f32, 2.0, 3.0] {
            b.extend(f.to_le_bytes());
        }
        b.extend(varint(2));
        b.push(0b11);
        b.extend([varint(4), varint(10), varint(11)].concat());
        for i in 0..24 {
            b.extend((i as f32).to_le_bytes());
        }
        b.extend(varint(7));
        let t = Tagfile::read(&b).unwrap();
        let top = &t.objects[0];
        assert_eq!(top.get("ints"), Some(&Value::Ints(vec![5, -7])));
        assert_eq!(top.get("vecs"), Some(&Value::Vectors(vec![vec![1.0, 2.0, 3.0]])));
        let Some(Value::Structs(items)) = top.get("items") else { panic!() };
        assert_eq!(items[1].int("a"), Some(11));
        assert_eq!(items[1].vector("v").unwrap()[0], 12.0);
        // Control: drop the width marker byte.
        let mut broken = b.clone();
        let first_marker = b.windows(3).position(|w| w == [varint(2)[0], varint(4)[0], varint(5)[0]]).unwrap() + 1;
        broken.remove(first_marker);
        assert!(Tagfile::read(&broken).is_err());
    }

    /// A class two levels down stores its parents' members first, and an
    /// object reads them all. A count above the file's size is an error, not
    /// a reservation.
    #[test]
    fn inherited_members_come_first_and_a_wild_count_is_refused() {
        let mut b = Vec::new();
        b.extend_from_slice(&0xCAB0_0D1Eu32.to_le_bytes());
        b.extend_from_slice(&0xD011_FACEu32.to_le_bytes());
        b.extend([varint(1), varint(3)].concat());
        for (class, parent, member) in [("A", 0, "x"), ("B", 1, "y"), ("C", 2, "z")] {
            b.extend(varint(2));
            b.extend(s(class));
            b.extend([varint(0), varint(parent), varint(1)].concat());
            b.extend(s(member));
            b.extend(varint(i64::from(TYPE_INT)));
        }
        let classes = b.len();
        b.extend([varint(4), varint(3)].concat());
        b.push(0b111);
        b.extend([varint(10), varint(20), varint(30), varint(7)].concat());
        let t = Tagfile::read(&b).unwrap();
        let o = &t.objects[0];
        assert_eq!(o.members.iter().map(|(n, _)| &**n).collect::<Vec<_>>(), ["x", "y", "z"]);
        assert_eq!((o.int("x"), o.int("y"), o.int("z")), (Some(10), Some(20), Some(30)));
        assert!(t.is_a(o, "A") && t.is_a(o, "C") && !t.is_a(o, "D"));
        // A class with 2^50 members.
        b.truncate(classes);
        b.extend(varint(2));
        b.extend(s("D"));
        b.extend([varint(0), varint(0), varint(1 << 50)].concat());
        assert_eq!(Tagfile::read(&b).unwrap_err(), TagfileError::Truncated(b.len() - varint(1 << 50).len()));
    }
}
