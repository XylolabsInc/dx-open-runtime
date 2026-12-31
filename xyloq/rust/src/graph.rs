use crate::{
    reader::{Rows, tensor},
    schema::*,
};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
pub struct Signature {
    pub inputs: Vec<Type>,
    pub outputs: Vec<Type>,
    height: usize,
}

pub type Functions<'a> = BTreeMap<&'a str, Signature>;

fn axis(v: &Value) -> Result<()> {
    check(v.as_i64().is_some_and(|n| (-8..=7).contains(&n)), "axis")
}

fn core(op: &str, args: &[Type], attrs: &[Value]) -> Result<Type> {
    let float = |t: &str| matches!(t, "f16" | "bf16" | "f32" | "f64");
    Ok(match (op, args, attrs) {
        ("bit_and" | "bit_or" | "bit_xor" | "shl" | "shr", [x, y], [])
            if x == y && matches!(*x, "u32" | "u64") =>
        {
            x
        }
        ("prefix", [x], [a, kind])
            if *x != "bool" && matches!(text(kind)?, "add" | "min" | "max") =>
        {
            axis(a)?;
            x
        }
        ("scatter", [x, "i64", y], [a, kind])
            if x == y && *x != "bool" && matches!(text(kind)?, "add" | "min" | "max") =>
        {
            axis(a)?;
            x
        }
        ("lit", [], [t, n]) if n.is_i64() => dtype(t)?,
        ("cast", [_], [t]) => dtype(t)?,
        ("add" | "sub" | "mul" | "min" | "max", [x, y], []) if x == y && *x != "bool" => x,
        ("div", [x, y], []) if x == y && float(x) => x,
        ("floor_div" | "mod", [x, y], []) if x == y && !float(x) && *x != "bool" => x,
        ("eq", [x, y], []) if x == y => "bool",
        ("lt", [x, y], []) if x == y && *x != "bool" => "bool",
        ("and" | "or", ["bool", "bool"], []) => "bool",
        ("select", ["bool", x, y], []) if x == y => x,
        ("exp" | "log" | "sin" | "cos" | "tanh" | "erf" | "sqrt" | "round", [x], [])
            if float(x) =>
        {
            x
        }
        ("sum" | "largest" | "prefix", [x], [a]) if *x != "bool" => {
            axis(a)?;
            x
        }
        ("order", [x], [a]) if *x != "bool" => {
            axis(a)?;
            "i64"
        }
        ("dim", [_], [a]) => {
            axis(a)?;
            "i64"
        }
        ("range", ["i64"], []) => "i64",
        ("expand" | "squeeze", [x], [a]) => {
            axis(a)?;
            x
        }
        ("swap", [x], [a, b]) => {
            axis(a)?;
            axis(b)?;
            x
        }
        ("reshape", [x, rest @ ..], []) if rest.len() <= 8 && rest.iter().all(|&t| t == "i64") => x,
        ("cat", [x, rest @ ..], [a]) if rest.iter().all(|t| t == x) => {
            axis(a)?;
            x
        }
        ("take" | "along", [x, "i64"], [a]) => {
            axis(a)?;
            x
        }
        ("bits", ["u8", "i64"], [width, signed]) if uint(width, 32)? > 0 && signed.is_boolean() => {
            "i64"
        }
        _ => return Err(Invalid("operator, argument types or attributes")),
    })
}

fn resolve(
    v: &Value,
    locals: &BTreeMap<&str, Type>,
    rows: &Rows<'_>,
    extension: bool,
) -> Result<Type> {
    let name = text(v)?;
    if let Some(key) = name.strip_prefix('$') {
        check(!extension, "row in qualified function")?;
        Ok(tensor(rows, key)?.dtype)
    } else {
        locals
            .get(name)
            .copied()
            .ok_or(Invalid("unbound local reference"))
    }
}

// Infer callees first. Both the active path and a reused suffix count towards 32.
fn infer<'a>(
    key: &'a str,
    depth: usize,
    defs: &'a Object,
    rows: &Rows<'_>,
    done: &mut Functions<'a>,
) -> Result<usize> {
    check(depth <= 32, "cyclic or overlong call path")?;
    if let Some(sig) = done.get(key) {
        check(sig.height != 0, "recursive call")?;
        check(depth + sig.height <= 33, "overlong call path")?;
        return Ok(sig.height);
    }
    let f = defs.get(key).ok_or(Invalid("missing function"))?;
    // A zero height marks an active call until the signature has been inferred.
    done.insert(key, Signature::default());
    let extension = qualified(key);
    let mut height = 1;
    let mut locals = BTreeMap::new();
    let mut inputs = vec![];
    for param in list(&f["in"])? {
        let [k, t] = tuple(param)?;
        let t = dtype(t)?;
        check(locals.insert(id(k)?, t).is_none(), "duplicate parameter")?;
        inputs.push(t);
    }
    for node in list(&f["body"])? {
        let [results, op, refs, attrs] = tuple(node)?;
        let results = list(results)?;
        let op = text(op)?;
        let args = list(refs)?
            .iter()
            .map(|v| resolve(v, &locals, rows, extension))
            .collect::<Result<Vec<_>>>()?;
        let attrs = list(attrs)?;
        let mut visit = |callee| -> Result<()> {
            height = height.max(1 + infer(callee, depth + 1, defs, rows, done)?);
            Ok(())
        };
        let outputs = match (op, args.as_slice(), attrs) {
            ("nonzero", ["bool"], [n]) => {
                uint(n, 2147483647)?;
                vec!["i64", "i64"]
            }
            ("if", ["bool", rest @ ..], [a, b]) => {
                let (a, b) = (text(a)?, text(b)?);
                visit(a)?;
                visit(b)?;
                let (a, b) = (&done[a], &done[b]);
                check(
                    a.inputs == rest
                        && b.inputs == rest
                        && a.outputs.len() == results.len()
                        && a.outputs == b.outputs,
                    "if signature",
                )?;
                a.outputs.clone()
            }
            ("loop", ["i64", carries @ ..], [body, cap]) if !carries.is_empty() => {
                uint(cap, 2147483647)?;
                let body = text(body)?;
                visit(body)?;
                let sig = &done[body];
                check(
                    sig.inputs == args && sig.outputs.split_last() == Some((&"bool", carries)),
                    "loop signature",
                )?;
                let mut out = carries.to_vec();
                out.push("i64");
                out
            }
            ("call", _, [_]) | (_, _, []) if op == "call" || qualified(op) => {
                let target = if op == "call" {
                    let [target] = attrs else {
                        return Err(Invalid("call target"));
                    };
                    text(target)?
                } else {
                    op
                };
                visit(target)?;
                let sig = &done[target];
                check(
                    sig.inputs == args && sig.outputs.len() == results.len(),
                    "call signature",
                )?;
                sig.outputs.clone()
            }
            _ => vec![core(op, &args, attrs)?],
        };
        check(results.len() == outputs.len(), "result count")?;
        for (k, t) in results.iter().zip(outputs) {
            check(locals.insert(id(k)?, t).is_none(), "duplicate local")?;
        }
    }
    let outputs = list(&f["out"])?
        .iter()
        .map(|v| resolve(v, &locals, rows, extension))
        .collect::<Result<Vec<_>>>()?;
    check(!outputs.is_empty(), "function without output")?;
    done.insert(
        key,
        Signature {
            inputs,
            outputs,
            height,
        },
    );
    Ok(height)
}

fn shape(dims: &Value, bounds: &BTreeMap<&str, u64>, t: Type) -> Result<Vec<u64>> {
    let dims = list(dims)?;
    check(dims.len() <= 8, "shape rank")?;
    let mut maximum = vec![];
    for d in dims {
        maximum.push(match d.as_str() {
            Some(s) => *bounds.get(s).ok_or(Invalid("unknown dimension symbol"))?,
            None => uint(d, 2147483647)?,
        });
    }
    size(t, &maximum)?;
    Ok(maximum)
}

fn ports(
    v: &Value,
    bound: &BTreeMap<&str, u64>,
    state_names: &Value,
    states: &BTreeMap<&str, Type>,
) -> Result<Vec<Type>> {
    let mut seen = BTreeSet::new();
    let mut types = vec![];
    for port in list(v)? {
        let [name, t, dims, unit] = tuple(port)?;
        check(seen.insert(id(name)?), "duplicate port")?;
        text(unit)?;
        let t = dtype(t)?;
        shape(dims, bound, t)?;
        types.push(t);
    }
    seen.clear();
    for key in list(state_names)? {
        let k = id(key)?;
        check(seen.insert(k), "duplicate state")?;
        types.push(*states.get(k).ok_or(Invalid("unknown state"))?);
    }
    Ok(types)
}

fn state_shape(v: &Value, bounded: bool, t: Type) -> Result<(Vec<u64>, Vec<u64>)> {
    let dims = list(v)?;
    check(dims.len() <= 8, "state rank")?;
    let (mut lo, mut hi) = (vec![], vec![]);
    for dim in dims {
        let (a, b) = if dim.is_array() {
            check(bounded, "state-bounds required")?;
            let [a, b] = tuple(dim)?;
            let pair = (uint(a, 2147483647)?, uint(b, 2147483647)?);
            check(pair.0 < pair.1, "bounded state dimension")?;
            pair
        } else {
            let d = uint(dim, 2147483647)?;
            (d, d)
        };
        lo.push(a);
        hi.push(b);
    }
    size(t, &hi)?;
    Ok((lo, hi))
}

pub fn reset(g: &Value, req: &Value) -> Result<()> {
    fields(req, &["reset"])?;
    let mut seen = BTreeSet::new();
    for name in list(&req["reset"])? {
        let k = id(name)?;
        check(
            seen.insert(k) && g["entries"].get(k).is_some(),
            "reset entry",
        )?;
    }
    check(!seen.is_empty(), "empty reset")
}

/// A state extent or an inclusive range of extents. The lower bound is the
/// extent restored on reset.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StateAxis {
    Fixed(u32),
    Bounded { initial: u32, maximum: u32 },
}

impl StateAxis {
    pub fn maximum(self) -> u32 {
        match self {
            Self::Fixed(n) => n,
            Self::Bounded { maximum, .. } => maximum,
        }
    }
}

/// A state in the entry's ordered function signature.
#[derive(Clone, Copy, Debug)]
pub struct StateBinding<'a> {
    pub name: &'a str,
    pub dtype: Type,
    pub initializer: Option<&'a str>,
    pub position: usize,
    /// The selected variant's slot when the entry has been bound to a program.
    pub slot: Option<u32>,
    dims: &'a [Value],
}

impl<'a> StateBinding<'a> {
    pub fn shape(self) -> impl ExactSizeIterator<Item = StateAxis> + Send + Sync + 'a {
        self.dims.iter().map(|dim| {
            let extent = |n: &Value| n.as_u64().expect("validated state extent") as u32;
            match dim.as_array() {
                Some(bounds) => StateAxis::Bounded {
                    initial: extent(&bounds[0]),
                    maximum: extent(&bounds[1]),
                },
                None => StateAxis::Fixed(extent(dim)),
            }
        })
    }

    /// Maximum dense tensor size. A permanently empty state has zero bytes.
    pub fn maximum_bytes(self) -> u64 {
        let mut dims = [0; 8];
        for (dest, axis) in dims.iter_mut().zip(self.shape()) {
            *dest = u64::from(axis.maximum());
        }
        size(self.dtype, &dims[..self.dims.len()]).expect("validated state capacity")
    }

    /// Required size of a bound device slot, including the empty-state reservation.
    pub fn reserved_bytes(self) -> u64 {
        self.maximum_bytes().max(1)
    }
}

/// A borrowed entry, optionally bound to one checked dispatch variant.
#[derive(Clone, Copy, Debug)]
pub struct Entry<'a> {
    pub name: &'a str,
    pub function: &'a str,
    doc: &'a Value,
    states: &'a Value,
    variant: Option<&'a crate::dispatch::Variant>,
}

impl<'a> Entry<'a> {
    pub(crate) fn new(graph: &'a Value, name: &str) -> Option<Self> {
        let (name, doc) = graph["entries"].as_object()?.get_key_value(name)?;
        Some(Self {
            name,
            function: doc["fn"].as_str().expect("validated entry function"),
            doc,
            states: &graph["states"],
            variant: None,
        })
    }

    pub fn variant_key(self) -> Option<u32> {
        self.variant.map(|variant| variant.key)
    }

    pub fn state_reads(self) -> impl ExactSizeIterator<Item = StateBinding<'a>> + Send + Sync + 'a {
        self.bindings("read", "in", self.variant.map(|v| v.inputs.as_slice()))
    }

    pub fn state_writes(
        self,
    ) -> impl ExactSizeIterator<Item = StateBinding<'a>> + Send + Sync + 'a {
        self.bindings("write", "out", self.variant.map(|v| v.outputs.as_slice()))
    }

    fn bindings(
        self,
        effect: &str,
        ports: &str,
        slots: Option<&'a [u32]>,
    ) -> impl ExactSizeIterator<Item = StateBinding<'a>> + Send + Sync + 'a {
        let first = self.doc[ports]
            .as_array()
            .expect("validated entry ports")
            .len();
        let names = self.doc[effect]
            .as_array()
            .expect("validated entry state list");
        names.iter().enumerate().map(move |(i, name)| {
            let name = name.as_str().expect("validated state name");
            let state = self.states[name].as_array().expect("validated state");
            let position = first + i;
            StateBinding {
                name,
                dtype: dtype(&state[0]).expect("validated state dtype"),
                dims: state[1].as_array().expect("validated state shape"),
                initializer: state[2].as_str(),
                position,
                slot: slots.map(|ids| ids[position]),
            }
        })
    }

    pub(crate) fn bind(
        mut self,
        function: &str,
        schedule: &'a crate::dispatch::Schedule,
        key: u32,
    ) -> Result<Self> {
        check(self.function == function, "entry function")?;
        self.variant = Some(schedule.variant(key).ok_or(Invalid("unknown variant"))?);
        for binding in self.state_reads().chain(self.state_writes()) {
            let id = binding.slot.expect("bound entry") as usize;
            check(
                schedule.slots[id].length == binding.reserved_bytes(),
                "state capacity",
            )?;
        }
        Ok(self)
    }
}

// Validate an actual proposed replacement, without running graph code.
pub fn replacement(g: &Value, proposal: &Value) -> Result<()> {
    fields(proposal, &["state", "dtype", "shape"])?;
    let [t, dims, _] = tuple(&g["states"][id(&proposal["state"])?])?;
    let (lo, hi) = state_shape(dims, true, dtype(t)?)?;
    let shape = list(&proposal["shape"])?;
    check(
        t == &proposal["dtype"] && shape.len() == lo.len(),
        "state type or rank",
    )?;
    for (i, d) in shape.iter().enumerate() {
        check(
            uint(d, 2147483647)? >= lo[i] && uint(d, 2147483647)? <= hi[i],
            "state extent",
        )?;
    }
    Ok(())
}

pub fn validate<'a>(g: &'a Value, rows: &Rows<'_>, bounded: bool) -> Result<Functions<'a>> {
    fields(g, &["sets", "functions", "entries", "states", "resources"])?;
    let sets = object(&g["sets"])?;
    for (name, v) in sets {
        check(
            qualified(name) && g["functions"].get(name).is_some(),
            "function version",
        )?;
        version(v)?;
    }
    let defs = object(&g["functions"])?;

    for (name, f) in defs {
        check(
            is_id(name) || sets.contains_key(name),
            "function key or namespace",
        )?;
        fields(f, &["in", "body", "out"])?;
        list(&f["body"])?;
    }
    let mut functions = BTreeMap::new();
    for name in defs.keys() {
        infer(name, 1, defs, rows, &mut functions)?;
    }

    for (name, r) in object(&g["resources"])? {
        let [format, v, row] = tuple(r)?;
        check(is_id(name) && qualified(text(format)?), "resource record")?;
        version(v)?;
        tensor(rows, text(row)?)?;
    }
    let mut states = BTreeMap::new();
    for (name, s) in object(&g["states"])? {
        check(is_id(name), "state id")?;
        let [t, dims, init] = tuple(s)?;
        let t = dtype(t)?;
        let (dims, _) = state_shape(dims, bounded, t)?;
        if !init.is_null() {
            let r = tensor(rows, text(init)?)?;
            check(
                r.dtype == t && r.shape().map(u64::from).eq(dims),
                "state initializer",
            )?;
        }
        states.insert(name.as_str(), t);
    }
    let entries = object(&g["entries"])?;
    check(!entries.is_empty(), "empty entries")?;
    for (name, e) in entries {
        check(is_id(name), "entry id")?;
        fields(e, &["fn", "in", "out", "bounds", "read", "write"])?;
        let sig = functions
            .get(text(&e["fn"])?)
            .ok_or(Invalid("entry function"))?;
        let mut bounds = BTreeMap::new();
        for (symbol, b) in object(&e["bounds"])? {
            let [lo, hi] = tuple(b)?;
            let hi = uint(hi, 2147483647)?;
            check(is_id(symbol), "dimension name")?;
            uint(lo, hi)?;
            bounds.insert(symbol.as_str(), hi);
        }
        check(
            sig.inputs == ports(&e["in"], &bounds, &e["read"], &states)?
                && sig.outputs == ports(&e["out"], &bounds, &e["write"], &states)?,
            "entry signature",
        )?;
    }
    Ok(functions)
}
