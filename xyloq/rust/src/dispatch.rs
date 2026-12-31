//! Section 10. Decoding never invokes a backend or allocates a device slot.
use crate::{
    graph::{Functions, Signature},
    programs::{Site, Sites},
    reader::{Reader, Rows},
    schema::*,
};
use std::collections::{BTreeMap, BTreeSet};

mod encoding;

const NONE: u32 = u32::MAX;
type Set = BTreeSet<u32>;

#[derive(Default)]
pub struct Counts {
    pub bytes: usize,
    pub slots: usize,
    pub patches: usize,
    pub tables: usize,
    pub keys: usize,
    pub variants: usize,
    pub steps: usize,
    pub members: usize,
    pub credits: usize,
}

impl Counts {
    fn charge(&mut self, n: usize) -> Result<()> {
        self.credits = self
            .credits
            .checked_sub(n)
            .ok_or(Limit("implicit schedule references"))?;
        Ok(())
    }
}

struct Cursor<'a>(&'a [u8]);
impl<'a> Cursor<'a> {
    fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let (head, tail) = self
            .0
            .split_at_checked(n)
            .ok_or(Invalid("truncated schedule"))?;
        self.0 = tail;
        Ok(head)
    }
    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.bytes(N)?.try_into().unwrap())
    }
    fn byte(&mut self) -> Result<u8> {
        Ok(self.array::<1>()?[0])
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }
    fn count(&mut self, min_record: usize) -> Result<usize> {
        let n = self.u32()? as usize;
        check(n <= self.0.len() / min_record, "schedule count")?;
        Ok(n)
    }
    fn ids(&mut self) -> Result<Vec<u32>> {
        (0..self.count(4)?).map(|_| self.u32()).collect()
    }
    fn name(&mut self, limit: usize) -> Result<&'a str> {
        let n = self.u32()? as usize;
        check(n <= limit, "schedule identifier length")?;
        let s = std::str::from_utf8(self.bytes(n)?).map_err(|_| Invalid("schedule identifier"))?;
        check(s.is_ascii(), "schedule ASCII")?;
        Ok(s)
    }
}

/// The address space encoded for a slot.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
#[repr(u8)]
pub enum Space {
    Host = 0,
    Device = 1,
    Local = 2,
}

impl TryFrom<u8> for Space {
    type Error = Error;

    fn try_from(value: u8) -> Result<Self> {
        match value {
            0 => Ok(Self::Host),
            1 => Ok(Self::Device),
            2 => Ok(Self::Local),
            _ => Err(Invalid("slot space")),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Slot {
    pub space: Space,
    pub device: u16,
    pub domain: u16,
    pub offset: u64,
    pub length: u64,
    /// Empty for a slot without an initializer.
    pub row: String,
}

impl Slot {
    fn device(&self, device: u32) -> bool {
        self.space != Space::Host && u32::from(self.device) == device
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Patch {
    pub image: u32,
    pub at: u64,
    pub word: u8,
    pub relative: bool,
    pub dst: u8,
    pub width: u8,
    pub src: u8,
    pub shift: u8,
    pub source: u32,
    pub delta: i64,
    pub expected: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Column {
    pub slot: u32,
    pub row: String,
    pub offset: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Binding {
    pub key: u32,
    pub columns: Vec<Column>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Phase {
    pub tag: u16,
    pub image: u32,
    pub entry: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Member {
    pub instance: u32,
    pub parent: Option<u32>,
    pub phases: Vec<Phase>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum Collective {
    Sum = 0,
    Min = 1,
    Max = 2,
    Gather = 3,
}

impl TryFrom<u32> for Collective {
    type Error = Error;

    fn try_from(value: u32) -> Result<Self> {
        match value {
            0 => Ok(Self::Sum),
            1 => Ok(Self::Min),
            2 => Ok(Self::Max),
            3 => Ok(Self::Gather),
            _ => Err(Invalid("collective mode")),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Engine {
    Launch {
        device: u32,
        table: Option<u32>,
        members: Vec<Member>,
    },
    Copy,
    Host {
        function: String,
    },
    Collective {
        mode: Collective,
        dtype: Type,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Step {
    pub reads: Vec<u32>,
    pub writes: Vec<u32>,
    pub after: Vec<u32>,
    pub engine: Engine,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Variant {
    pub key: u32,
    pub inputs: Vec<u32>,
    pub outputs: Vec<u32>,
    pub steps: Vec<Step>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Schedule {
    pub slots: Vec<Slot>,
    pub patches: Vec<Patch>,
    pub tables: Vec<Vec<Binding>>,
    pub variants: Vec<Variant>,
}

impl Variant {
    /// Steps in execution order.
    pub fn steps(&self) -> std::slice::Iter<'_, Step> {
        self.steps.iter()
    }
}

impl Schedule {
    pub fn variants(&self) -> std::slice::Iter<'_, Variant> {
        self.variants.iter()
    }

    pub fn patches(&self) -> std::slice::Iter<'_, Patch> {
        self.patches.iter()
    }

    pub fn tables(&self) -> impl ExactSizeIterator<Item = &[Binding]> + Send + Sync + '_ {
        self.tables.iter().map(Vec::as_slice)
    }

    pub fn variant(&self, key: u32) -> Option<&Variant> {
        self.variants
            .binary_search_by_key(&key, |v| v.key)
            .ok()
            .map(|i| &self.variants[i])
    }

    pub fn binding(&self, table: u32, key: u32) -> Option<&Binding> {
        let bindings = self.tables.get(table as usize)?;
        bindings
            .binary_search_by_key(&key, |b| b.key)
            .ok()
            .map(|i| &bindings[i])
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Promise<'a> {
    Exact,
    Measured {
        kind: &'a str,
        input_digest: &'a str,
        reference_digest: &'a str,
        count: u64,
        first_metric: u64,
        second_metric: u64,
    },
    Unpromised,
}

impl<'a> Promise<'a> {
    pub(crate) fn from_value(value: &'a Value) -> Self {
        if value.is_null() {
            return Self::Unpromised;
        }
        if value == "exact" {
            return Self::Exact;
        }
        Self::Measured {
            kind: value[1].as_str().expect("validated promise kind"),
            input_digest: value[2].as_str().expect("validated input digest"),
            reference_digest: value[3].as_str().expect("validated reference digest"),
            count: value[4].as_u64().expect("validated corpus count"),
            first_metric: value[5].as_u64().expect("validated metric"),
            second_metric: value[6].as_u64().expect("validated metric"),
        }
    }
}

/// Numerical eligibility under a caller-selected policy. The caller still
/// checks target trust, capabilities, layout and resource requirements.
#[derive(Clone, Copy, Debug, Default)]
pub enum PromisePolicy<'a> {
    #[default]
    PortableOnly,
    ExactOnly,
    Measured {
        kind: &'a str,
        input_digest: &'a str,
        reference_digest: &'a str,
        min_count: u64,
        max_first: u64,
        max_second: u64,
    },
}

impl PromisePolicy<'_> {
    pub fn allows(self, promise: Promise<'_>) -> bool {
        match (self, promise) {
            (Self::PortableOnly, _) => false,
            (_, Promise::Exact) => true,
            (
                Self::Measured {
                    kind,
                    input_digest,
                    reference_digest,
                    min_count,
                    max_first,
                    max_second,
                },
                Promise::Measured {
                    kind: k,
                    input_digest: i,
                    reference_digest: r,
                    count,
                    first_metric,
                    second_metric,
                },
            ) => {
                kind == k
                    && input_digest == i
                    && reference_digest == r
                    && count >= min_count
                    && first_metric <= max_first
                    && second_metric <= max_second
            }
            _ => false,
        }
    }
}

struct Table {
    keys: Set,
    columns: Vec<u32>,
}
struct Live {
    slots: Set,
    tables: Set,
    images: Set,
}

pub(crate) struct Plan {
    pub(crate) schedule: Schedule,
    sources: BTreeMap<u32, Set>,
    patch_indices: BTreeMap<u32, Vec<usize>>,
    tables: Vec<Table>,
    variants: BTreeMap<u32, Live>,
    devices: u32,
}

impl Plan {
    fn slot(&self, id: u32) -> Result<&Slot> {
        self.schedule
            .slots
            .get(id as usize)
            .ok_or(Invalid("slot reference"))
    }
    fn patch(
        &mut self,
        c: &mut Cursor<'_>,
        rows: &Rows<'_>,
        masks: &mut BTreeMap<(u32, u64), u8>,
        sites: &mut Sites,
    ) -> Result<()> {
        let (image, off) = (c.u32()?, c.u64()?);
        let (word, mode, dst, width, src, shift) = (
            c.byte()? as u64,
            c.byte()?,
            c.byte()? as u32,
            c.byte()? as u32,
            c.byte()? as u32,
            c.byte()?,
        );
        let (source, delta, expected) = (c.u32()?, c.u64()? as i64, c.u64()?);
        let im = self.slot(image)?;
        let from = self.slot(source)?;
        check(
            im.space != Space::Host
                && rows.get(&im.row).is_some_and(|r| r.dtype == "blob")
                && from.device(im.device.into()),
            "patch slots",
        )?;
        check(
            matches!(word, 1 | 2 | 4 | 8)
                && mode <= 1
                && off.is_multiple_of(word)
                && im.length >= word
                && off <= im.length - word,
            "patch range",
        )?;
        check(
            width > 0 && dst + width <= 8 * word as u32 && src + width <= 64 && shift < 64,
            "patch fields",
        )?;
        let low = u64::MAX >> (64 - width);
        check(expected <= low, "patch expected width")?;
        let mask = low << dst;
        for j in 0..word {
            let bits = (mask >> (8 * j)) as u8;
            if bits != 0 {
                let used = masks.entry((image, off + j)).or_default();
                check(*used & bits == 0, "patch overlap")?;
                *used |= bits;
            }
        }
        sites.entry(im.row.clone()).or_default().push(Site {
            at: off,
            bytes: word as usize,
            mask,
            expected: expected << dst,
        });
        self.sources.entry(image).or_default().insert(source);
        self.patch_indices
            .entry(image)
            .or_default()
            .push(self.schedule.patches.len());
        self.schedule.patches.push(Patch {
            image,
            at: off,
            word: word as u8,
            relative: mode != 0,
            dst: dst as u8,
            width: width as u8,
            src: src as u8,
            shift,
            source,
            delta,
            expected,
        });
        Ok(())
    }

    fn table(&self, c: &mut Cursor<'_>, rows: &Rows<'_>) -> Result<(Table, Vec<Binding>)> {
        let count = c.count(8)?;
        check(count != 0, "empty binding table")?;
        let mut table = Table {
            keys: Set::new(),
            columns: vec![],
        };
        let mut bindings = Vec::new();
        for i in 0..count {
            let key = c.u32()?;
            check(
                table.keys.last().is_none_or(|&prev| key > prev),
                "binding key order",
            )?;
            table.keys.insert(key);
            let mut columns = vec![];
            let mut binding = Binding {
                key,
                columns: Vec::new(),
            };
            for _ in 0..c.count(16)? {
                let id = c.u32()?;
                let s = self.slot(id)?;
                let orig = rows.get(&s.row).ok_or(Invalid("binding initializer"))?;
                let name = c.name(511)?;
                let row = rows.get(name).ok_or(Invalid("replacement row"))?;
                let off = c.u64()?;
                let align = if row.dtype == "blob" {
                    1
                } else {
                    size(row.dtype, &[])?
                };
                check(
                    s.space != Space::Host
                        && !self.sources.contains_key(&id)
                        && orig.dtype == row.dtype
                        && off % align == 0
                        && off <= row.len
                        && s.length <= row.len - off,
                    "binding span or type",
                )?;
                columns.push(id);
                binding.columns.push(Column {
                    slot: id,
                    row: name.to_owned(),
                    offset: off,
                });
            }
            if i == 0 {
                check(
                    !columns.is_empty() && distinct(&columns),
                    "empty or duplicate binding column",
                )?;
                table.columns = columns;
            } else {
                check(table.columns == columns, "binding columns")?;
            }
            bindings.push(binding);
        }
        Ok((table, bindings))
    }

    fn variant(
        &self,
        c: &mut Cursor<'_>,
        key: u32,
        rows: &Rows<'_>,
        functions: &Functions<'_>,
        sig: &Signature,
        counts: &mut Counts,
    ) -> Result<(Live, Variant)> {
        let (inputs, outputs) = (c.ids()?, c.ids()?);
        check(
            inputs.len() == sig.inputs.len()
                && outputs.len() == sig.outputs.len()
                && distinct(&inputs)
                && distinct(&outputs),
            "port binding",
        )?;
        let ports: BTreeMap<_, _> = inputs.iter().copied().zip(&sig.inputs).collect();
        let final_ids: Set = outputs.iter().copied().collect();
        let mut life = BTreeMap::new();
        for &k in &inputs {
            check(self.slot(k)?.row.is_empty(), "input initializer")?;
            life.insert(k, (0, 0));
        }
        for (&k, d) in outputs.iter().zip(&sig.outputs) {
            check(
                self.slot(k)?.row.is_empty() && ports.get(&k).is_none_or(|&ty| ty == d),
                "output initializer or in-place dtype",
            )?;
        }
        let mut live = Live {
            slots: inputs.iter().chain(&outputs).copied().collect(),
            tables: Set::new(),
            images: Set::new(),
        };
        let mut written = Set::new();
        let mut launched = false;
        let steps = c.count(16)?;
        counts.steps += steps;
        let mut schedule = Vec::new();
        for i in 0..steps {
            let mut touch = |id: u32| -> Result<&Slot> {
                let slot = self.slot(id)?;
                life.entry(id).or_insert((i, i)).1 = i;
                Ok(slot)
            };
            let op = c.u32()?;
            let (reads, writes, after) = (c.ids()?, c.ids()?, c.ids()?);
            check(
                distinct(&after) && after.iter().all(|&x| (x as usize) < i),
                "step dependencies",
            )?;
            check(distinct(&reads), "duplicate read")?;
            for &key in &reads {
                check(
                    !touch(key)?.row.is_empty()
                        || ports.contains_key(&key)
                        || written.contains(&key),
                    "unready read",
                )?;
            }
            for &key in &writes {
                check(
                    touch(key)?.row.is_empty()
                        && (!ports.contains_key(&key) || final_ids.contains(&key))
                        && written.insert(key),
                    "non-fresh write",
                )?;
            }
            live.slots.extend(&reads);
            live.slots.extend(&writes);
            let io = reads
                .iter()
                .chain(&writes)
                .map(|&k| &self.schedule.slots[k as usize]);
            let engine = match op {
                0 => {
                    launched = true;
                    let (device, table) = (c.u32()?, c.u32()?);
                    check(
                        device < self.devices && io.into_iter().all(|s| s.device(device)),
                        "launch ports",
                    )?;
                    if table != NONE {
                        check(
                            (table as usize) < self.tables.len(),
                            "binding table reference",
                        )?;
                        counts.charge(self.tables[table as usize].columns.len())?;
                        for &id in &self.tables[table as usize].columns {
                            check(touch(id)?.device(device), "binding device")?;
                        }
                        live.tables.insert(table);
                    }
                    let n = c.count(12)?;
                    check(n != 0, "empty launch group")?;
                    counts.members += n;
                    let mut instances = Set::new();
                    let mut members = Vec::new();
                    for _ in 0..n {
                        let (id, parent) = (c.u32()?, c.u32()?);
                        check(
                            id != NONE
                                && (parent == NONE || instances.contains(&parent))
                                && instances.insert(id),
                            "member instance",
                        )?;
                        let phases = c.count(14)?;
                        check(phases > 0, "empty phase list")?;
                        let mut tags = BTreeSet::new();
                        let mut launch_phases = Vec::new();
                        for _ in 0..phases {
                            let (tag, image, entry) =
                                (u16::from_le_bytes(c.array()?), c.u32()?, c.u64()?);
                            let s = touch(image)?;
                            check(
                                tags.insert(tag)
                                    && s.device(device)
                                    && rows.get(&s.row).is_some_and(|r| r.dtype == "blob")
                                    && entry < s.length,
                                "phase",
                            )?;
                            launch_phases.push(Phase { tag, image, entry });
                            live.images.insert(image);
                            live.slots.insert(image);
                            if let Some(src) = self.sources.get(&image) {
                                counts.charge(src.len())?;
                                for &k in src {
                                    touch(k)?;
                                }
                            }
                        }
                        members.push(Member {
                            instance: id,
                            parent: (parent != NONE).then_some(parent),
                            phases: launch_phases,
                        });
                    }
                    Engine::Launch {
                        device,
                        table: (table != NONE).then_some(table),
                        members,
                    }
                }
                1 => {
                    check(
                        reads.len() == 1
                            && writes.len() == 1
                            && self.slot(reads[0])?.length == self.slot(writes[0])?.length,
                        "copy slots",
                    )?;
                    Engine::Copy
                }
                2 => {
                    let function = c.name(511)?;
                    let sig = functions.get(function).ok_or(Invalid("host function"))?;
                    check(
                        io.into_iter().all(|s| s.space == Space::Host)
                            && sig.inputs.len() == reads.len()
                            && sig.outputs.len() == writes.len(),
                        "host ports",
                    )?;
                    Engine::Host {
                        function: function.to_owned(),
                    }
                }
                3 => {
                    let mode = Collective::try_from(c.u32()?)?;
                    let d = dtype(&Value::from(c.name(255)?))?;
                    let width = size(d, &[])?;
                    check(
                        d != "bool"
                            && reads.len() >= 2
                            && reads.len() <= self.devices as usize
                            && reads.len() == writes.len(),
                        "collective",
                    )?;
                    let len = self.slot(reads[0])?.length;
                    let lanes = if mode == Collective::Gather {
                        reads.len() as u64
                    } else {
                        1
                    };
                    let result_len = len.checked_mul(lanes).ok_or(Invalid("collective extent"))?;
                    let mut devices = Set::new();
                    for (&r, &w) in reads.iter().zip(&writes) {
                        let (a, b) = (self.slot(r)?, self.slot(w)?);
                        check(
                            a.space != Space::Host
                                && b.device(a.device.into())
                                && devices.insert(a.device.into())
                                && a.length == len
                                && len % width == 0
                                && b.length == result_len,
                            "collective lanes",
                        )?;
                    }
                    Engine::Collective { mode, dtype: d }
                }
                _ => return Err(Invalid("unknown compact engine")),
            };
            schedule.push(Step {
                reads,
                writes,
                after,
                engine,
            });
        }
        check(
            launched && outputs.iter().all(|k| written.contains(k)),
            "missing launch or output",
        )?;
        // A patch addresses already declared storage. Table columns reserve
        // storage for replacements but cannot supply a missing operand.
        for &slot in &live.images {
            if let Some(sources) = self.sources.get(&slot) {
                check(sources.is_subset(&live.slots), "undeclared patch source")?;
            }
        }
        for &table in &live.tables {
            live.slots.extend(&self.tables[table as usize].columns);
        }
        for output in &outputs {
            life.get_mut(output).ok_or(Invalid("unwritten output"))?.1 = steps - 1;
        }
        self.disjoint(&life)?;
        Ok((
            live,
            Variant {
                key,
                inputs,
                outputs,
                steps: schedule,
            },
        ))
    }

    fn disjoint(&self, used: &BTreeMap<u32, (usize, usize)>) -> Result<()> {
        // Retire a slot before other slots start on the next step.
        let cap = used.len().checked_mul(2).ok_or(Limit("event count"))?;
        let mut events = Vec::with_capacity(cap);
        for (&id, &(first, last)) in used {
            let s = self.slot(id)?;
            let k = ((s.space, s.device, s.domain), s.offset);
            events.push((first as u64, true, k, s.offset + s.length));
            events.push((last as u64 + 1, false, k, s.offset + s.length));
        }
        events.sort_unstable();
        let mut active: BTreeMap<((Space, u16, u16), u64), u64> = BTreeMap::new();
        for (_, start, k, end) in events {
            if !start {
                active.remove(&k);
                continue;
            }
            check(
                active
                    .range(..=k)
                    .next_back()
                    .is_none_or(|(prior, &e)| prior.0 != k.0 || e <= k.1)
                    && active
                        .range(k..)
                        .next()
                        .is_none_or(|(next, _)| next.0 != k.0 || next.1 >= end),
                "live slot overlap",
            )?;
            active.insert(k, end);
        }
        Ok(())
    }

    // Caller-supplied request. This checks selection, never authorizes execution.
    pub fn admit(&self, request: &Value, prog: &Value, g: &Value) -> Result<()> {
        let mut names = vec!["program", "variants", "keys", "measurement"];
        let entry = if let Some(entry) = request.get("entry") {
            names.push("entry");
            Some(crate::graph::Entry::new(g, id(entry)?).ok_or(Invalid("unknown entry"))?)
        } else {
            None
        };
        fields(request, &names)?;
        let allow = request["measurement"]
            .as_bool()
            .ok_or(Invalid("measurement permission"))?;
        if prog["promise"].is_null() && !allow {
            return Err(Policy("unpromised program"));
        }
        let mut selected = Set::new();
        let mut required = Set::new();
        let chosen = list(&request["variants"])?;
        check(!chosen.is_empty(), "no variant")?;
        // First merge exact byte intervals. Cross-variant reuse requires one immutable row.
        let mut ranges = BTreeMap::new();
        for v in chosen {
            let k = uint(v, NONE as u64)? as u32;
            let live = self.variants.get(&k).ok_or(Invalid("unknown variant"))?;
            check(selected.insert(k), "repeated variant")?;
            if let Some(entry) = entry {
                entry.bind(text(&prog["fn"])?, &self.schedule, k)?;
            }
            required.extend(&live.tables);
            let mut bound = Set::new();
            for &t in &live.tables {
                bound.extend(&self.tables[t as usize].columns);
            }
            for &id in &live.slots {
                let s = self.slot(id)?;
                let region = ((s.space, s.device, s.domain), s.offset, s.offset + s.length);
                let fixed = if bound.contains(&id) || self.sources.contains_key(&id) {
                    ""
                } else {
                    s.row.as_str()
                };
                let (owner, row) = ranges.entry(region).or_insert((Some(k), fixed));
                if *row != fixed {
                    *row = "";
                }
                if *owner != Some(k) {
                    check(!row.is_empty(), "simultaneous byte use")?;
                    *owner = None;
                }
            }
        }
        let mut prev = None;
        for ((domain, start, end), (owner, _)) in ranges {
            if let Some((prior, stop, last)) = prev
                && domain == prior
                && start < stop
            {
                check(owner.is_some() && owner == last, "simultaneous overlap")?;
                prev = Some((domain, stop.max(end), owner));
            } else {
                prev = Some((domain, end, owner));
            }
        }
        for pair in list(&request["keys"])? {
            let [t, k] = tuple(pair)?;
            let id = uint(t, NONE as u64)? as u32;
            let key = uint(k, NONE as u64)? as u32;
            check(
                required.remove(&id) && self.tables[id as usize].keys.contains(&key),
                "binding key",
            )?;
        }
        check(required.is_empty(), "missing binding key")
    }
}

fn distinct(v: &[u32]) -> bool {
    v.iter().copied().collect::<Set>().len() == v.len()
}

pub(crate) fn parse(
    data: &[u8],
    rows: &Rows<'_>,
    functions: &Functions<'_>,
    sig: &Signature,
    devices: u32,
    sites: &mut Sites,
    counts: &mut Counts,
) -> Result<Plan> {
    let mut c = Cursor(data);
    let mut plan = Plan {
        schedule: Schedule::default(),
        sources: BTreeMap::new(),
        patch_indices: BTreeMap::new(),
        tables: vec![],
        variants: BTreeMap::new(),
        devices,
    };
    counts.bytes += data.len();
    let n = c.count(25)?;
    counts.slots += n;
    for _ in 0..n {
        let (space, device, domain) = (
            Space::try_from(c.byte()?)?,
            u16::from_le_bytes(c.array()?),
            u16::from_le_bytes(c.array()?),
        );
        let (start, len, init) = (c.u64()?, c.u64()?, c.name(511)?);
        start.checked_add(len).ok_or(Invalid("slot end overflow"))?;
        check(
            u32::from(device) < devices
                && (space != Space::Host || (domain == 0 && device == 0))
                && (1..=1 << 40).contains(&len),
            "slot definition",
        )?;
        check(
            init.is_empty() || rows.get(init).is_some_and(|r| r.len == len),
            "slot initializer",
        )?;
        plan.schedule.slots.push(Slot {
            space,
            device,
            domain,
            offset: start,
            length: len,
            row: init.to_owned(),
        });
    }
    let mut masks = BTreeMap::new();
    let patches = c.count(38)?;
    counts.patches += patches;
    for _ in 0..patches {
        plan.patch(&mut c, rows, &mut masks, sites)?;
    }
    let tables = c.count(4)?;
    counts.tables += tables;
    for _ in 0..tables {
        let (table, bindings) = plan.table(&mut c, rows)?;
        counts.keys += table.keys.len();
        plan.tables.push(table);
        plan.schedule.tables.push(bindings);
    }
    let variants = c.count(16)?;
    counts.variants += variants;
    check(variants > 0, "no variants")?;
    let mut images = Set::new();
    for _ in 0..variants {
        let key = c.u32()?;
        check(
            plan.variants
                .last_key_value()
                .is_none_or(|(&prev, _)| prev < key),
            "variant order",
        )?;
        let (live, variant) = plan.variant(&mut c, key, rows, functions, sig, counts)?;
        images.extend(&live.images);
        plan.variants.insert(key, live);
        plan.schedule.variants.push(variant);
    }
    check(
        plan.sources.keys().all(|k| images.contains(k))
            && plan
                .tables
                .iter()
                .all(|table| table.columns.iter().all(|k| !images.contains(k))),
        "unused patch or image binding",
    )?;
    check(c.0.is_empty(), "trailing schedule bytes")?;
    Ok(plan)
}

impl Plan {
    pub(crate) fn relocate_into(
        &self,
        reader: &Reader,
        variant: u32,
        image: u32,
        placed: &impl Fn(u32) -> Option<u64>,
        output: &mut [u8],
    ) -> Result<()> {
        let live = self
            .variants
            .get(&variant)
            .ok_or(Invalid("unknown variant"))?;
        check(live.images.contains(&image), "image not used by variant")?;
        self.write_image(reader, image, placed, output)
    }

    pub(crate) fn relocate(
        &self,
        reader: &Reader,
        variant: u32,
        placed: &BTreeMap<u32, u64>,
        budget: usize,
    ) -> Result<BTreeMap<u32, Vec<u8>>> {
        let live = self
            .variants
            .get(&variant)
            .ok_or(Invalid("unknown variant"))?;
        let mut remaining = budget;
        let mut images = BTreeMap::new();
        let placement = |slot| placed.get(&slot).copied();
        for &id in self
            .patch_indices
            .keys()
            .filter(|id| live.images.contains(id))
        {
            let len =
                usize::try_from(self.slot(id)?.length).map_err(|_| Limit("relocation images"))?;
            remaining = remaining
                .checked_sub(len)
                .ok_or(Limit("relocation images"))?;
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(len)
                .map_err(|_| Limit("relocation allocation"))?;
            bytes.resize(len, 0);
            self.write_image(reader, id, &placement, &mut bytes)?;
            images.insert(id, bytes);
        }
        Ok(images)
    }

    fn write_image(
        &self,
        reader: &Reader,
        image: u32,
        placed: &impl Fn(u32) -> Option<u64>,
        output: &mut [u8],
    ) -> Result<()> {
        let slot = self.slot(image)?;
        check(output.len() as u64 == slot.length, "image buffer length")?;
        reader.read_image(&slot.row, output)?;
        for &index in self.patch_indices.get(&image).into_iter().flatten() {
            apply_patch(self.schedule.patches[index], placed, output)?;
        }
        Ok(())
    }
}

fn apply_patch(
    patch: Patch,
    placed: &impl Fn(u32) -> Option<u64>,
    output: &mut [u8],
) -> Result<()> {
    let at = patch.at as usize;
    let target = &mut output[at..at + patch.word as usize];
    let mut word = [0u8; 8];
    word[..target.len()].copy_from_slice(target);
    let old = u64::from_le_bytes(word);
    let mask = u64::MAX >> (64 - patch.width);
    check(
        (old >> patch.dst) & mask == patch.expected,
        "patch template",
    )?;
    let placement = |id| placed(id).ok_or(Invalid("missing placement"));
    let dest = placement(patch.source)?
        .checked_add_signed(patch.delta)
        .ok_or(Invalid("placed displacement"))?;
    let site = placement(patch.image)?
        .checked_add(patch.at)
        .ok_or(Invalid("placed site"))?;
    let value = if patch.relative {
        i64::try_from(i128::from(dest) - i128::from(site))
            .map_err(|_| Invalid("relative displacement"))? as u64
    } else {
        dest
    };
    check(value.is_multiple_of(1 << patch.shift), "patch alignment")?;
    let new = (old & !(mask << patch.dst)) | (((value >> patch.src) & mask) << patch.dst);
    target.copy_from_slice(&new.to_le_bytes()[..target.len()]);
    Ok(())
}
