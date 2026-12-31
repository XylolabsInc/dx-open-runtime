use super::*;

fn unsigned<T: TryFrom<u64>>(value: &Value) -> Result<T> {
    T::try_from(uint(value, u64::MAX)?).map_err(|_| Invalid("schedule integer width"))
}

fn many<T>(value: &Value, decode: impl Fn(&Value) -> Result<T>) -> Result<Vec<T>> {
    list(value)?.iter().map(decode).collect()
}

fn name(value: &Value) -> Result<String> {
    let name = value.as_str().ok_or(Invalid("schedule name"))?;
    check(name.is_ascii() && name.len() <= 511, "schedule name")?;
    Ok(name.to_owned())
}

fn optional(value: &Value) -> Result<Option<u32>> {
    let value = unsigned(value)?;
    Ok((value != NONE).then_some(value))
}

impl Schedule {
    /// Decode the schedule object described in section 10.1.
    /// The writer checks the schedule against the containing model when it finishes.
    pub fn from_text(value: &Value) -> Result<Self> {
        fields(value, &["slots", "patches", "tables", "variants"])?;
        Ok(Self {
            slots: many(&value["slots"], |v| {
                let [space, device, domain, offset, length, row] = tuple(v)?;
                Ok(Slot {
                    space: Space::try_from(unsigned::<u8>(space)?)?,
                    device: unsigned(device)?,
                    domain: unsigned(domain)?,
                    offset: unsigned(offset)?,
                    length: unsigned(length)?,
                    row: name(row)?,
                })
            })?,
            patches: many(&value["patches"], |v| {
                let [
                    image,
                    at,
                    dst,
                    width,
                    src,
                    shift,
                    source,
                    delta,
                    expected,
                    word,
                    relative,
                ] = tuple(v)?;
                Ok(Patch {
                    image: unsigned(image)?,
                    at: unsigned(at)?,
                    dst: unsigned(dst)?,
                    width: unsigned(width)?,
                    src: unsigned(src)?,
                    shift: unsigned(shift)?,
                    source: unsigned(source)?,
                    delta: delta.as_i64().ok_or(Invalid("signed patch displacement"))?,
                    expected: unsigned(expected)?,
                    word: unsigned(word)?,
                    relative: uint(relative, 1)? != 0,
                })
            })?,
            tables: many(&value["tables"], |table| {
                many(table, |v| {
                    let [key, columns] = tuple(v)?;
                    Ok(Binding {
                        key: unsigned(key)?,
                        columns: many(columns, |v| {
                            let [slot, row, offset] = tuple(v)?;
                            Ok(Column {
                                slot: unsigned(slot)?,
                                row: name(row)?,
                                offset: unsigned(offset)?,
                            })
                        })?,
                    })
                })
            })?,
            variants: many(&value["variants"], |v| {
                let [key, inputs, outputs, steps] = tuple(v)?;
                Ok(Variant {
                    key: unsigned(key)?,
                    inputs: many(inputs, unsigned)?,
                    outputs: many(outputs, unsigned)?,
                    steps: many(steps, step)?,
                })
            })?,
        })
    }

    /// Serialize the typed records using the compact dispatch encoding.
    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut out = Encoder::default();
        out.many(&self.slots, |out, slot| {
            out.raw(&[slot.space as u8]);
            out.raw(&slot.device.to_le_bytes());
            out.raw(&slot.domain.to_le_bytes());
            out.raw(&slot.offset.to_le_bytes());
            out.raw(&slot.length.to_le_bytes());
            out.name(&slot.row)
        })?;
        out.many(&self.patches, |out, p| {
            out.u32(p.image);
            out.raw(&p.at.to_le_bytes());
            out.raw(&[p.word, u8::from(p.relative), p.dst, p.width, p.src, p.shift]);
            out.u32(p.source);
            out.raw(&p.delta.to_le_bytes());
            out.raw(&p.expected.to_le_bytes());
            Ok(())
        })?;
        out.many(&self.tables, |out, table| {
            out.many(table, |out, binding| {
                out.u32(binding.key);
                out.many(&binding.columns, |out, col| {
                    out.u32(col.slot);
                    out.name(&col.row)?;
                    out.raw(&col.offset.to_le_bytes());
                    Ok(())
                })
            })
        })?;
        out.many(&self.variants, |out, variant| {
            out.u32(variant.key);
            out.ids(&variant.inputs)?;
            out.ids(&variant.outputs)?;
            out.many(&variant.steps, Encoder::step)
        })?;
        Ok(out.0)
    }
}

fn step(value: &Value) -> Result<Step> {
    let [engine, reads, writes, after, detail] = tuple(value)?;
    let engine = match uint(engine, 3)? {
        0 => {
            let [device, table, members] = tuple(detail)?;
            Engine::Launch {
                device: unsigned(device)?,
                table: optional(table)?,
                members: many(members, |member| {
                    let [instance, parent, phases] = tuple(member)?;
                    Ok(Member {
                        instance: unsigned(instance)?,
                        parent: optional(parent)?,
                        phases: many(phases, |phase| {
                            let [tag, image, entry] = tuple(phase)?;
                            Ok(Phase {
                                tag: unsigned(tag)?,
                                image: unsigned(image)?,
                                entry: unsigned(entry)?,
                            })
                        })?,
                    })
                })?,
            }
        }
        1 => {
            check(detail.is_null(), "copy detail")?;
            Engine::Copy
        }
        2 => Engine::Host {
            function: name(detail)?,
        },
        3 => {
            let [mode, ty] = tuple(detail)?;
            Engine::Collective {
                mode: Collective::try_from(unsigned::<u32>(mode)?)?,
                dtype: dtype(ty)?,
            }
        }
        _ => unreachable!("engine width checked"),
    };
    Ok(Step {
        reads: many(reads, unsigned)?,
        writes: many(writes, unsigned)?,
        after: many(after, unsigned)?,
        engine,
    })
}

#[derive(Default)]
struct Encoder(Vec<u8>);

impl Encoder {
    fn raw(&mut self, bytes: &[u8]) {
        self.0.extend_from_slice(bytes);
    }

    fn u32(&mut self, value: u32) {
        self.raw(&value.to_le_bytes());
    }

    fn count(&mut self, count: usize) -> Result<()> {
        self.u32(u32::try_from(count).map_err(|_| Limit("schedule count"))?);
        Ok(())
    }

    fn name(&mut self, s: &str) -> Result<()> {
        check(s.is_ascii() && s.len() <= 511, "schedule name")?;
        self.count(s.len())?;
        self.raw(s.as_bytes());
        Ok(())
    }

    fn many<T>(&mut self, items: &[T], write: impl Fn(&mut Self, &T) -> Result<()>) -> Result<()> {
        self.count(items.len())?;
        for item in items {
            write(self, item)?;
        }
        Ok(())
    }

    fn ids(&mut self, items: &[u32]) -> Result<()> {
        self.many(items, |out, &id| {
            out.u32(id);
            Ok(())
        })
    }

    fn step(&mut self, step: &Step) -> Result<()> {
        self.u32(match step.engine {
            Engine::Launch { .. } => 0,
            Engine::Copy => 1,
            Engine::Host { .. } => 2,
            Engine::Collective { .. } => 3,
        });
        self.ids(&step.reads)?;
        self.ids(&step.writes)?;
        self.ids(&step.after)?;
        match &step.engine {
            Engine::Launch {
                device,
                table,
                members,
            } => {
                self.u32(*device);
                self.u32(table.unwrap_or(NONE));
                self.many(members, |out, m| {
                    out.u32(m.instance);
                    out.u32(m.parent.unwrap_or(NONE));
                    out.many(&m.phases, |out, phase| {
                        out.raw(&phase.tag.to_le_bytes());
                        out.u32(phase.image);
                        out.raw(&phase.entry.to_le_bytes());
                        Ok(())
                    })
                })?;
            }
            Engine::Copy => (),
            Engine::Host { function } => self.name(function)?,
            Engine::Collective { mode, dtype } => {
                self.u32(*mode as u32);
                self.name(dtype)?;
            }
        }
        Ok(())
    }
}
