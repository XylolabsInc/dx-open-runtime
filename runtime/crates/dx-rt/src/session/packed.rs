// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Request groups whose outputs lie next to each other. A graph's OUTPUT region holds its output
//! first and scratch behind it, and the driver reads a group back in one copy from the first
//! member's output to the last one's, so plain groups copy every scratch area but the last. Here each member runs a copy
//! of its command list in which the scratch addresses are moved behind the outputs of all members.
//! A list can also read its input further into the group's input, so that members need not share one.

use super::{Error, Model, Result};

/// Words of a command record; the last one that counts is the XOR of all before it.
const WORDS: usize = super::COMMAND_BYTES as usize / 4;
const CHECKSUM: usize = 237;

/// Where one member of a packed group lies, in bytes from the group's input or from its first output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    /// The member's own input inside the group's input.
    pub input: u64,
    pub output: u64,
    /// The member's scratch, behind every member's output.
    pub scratch: u64,
}

/// Bytes of `m`'s output up to the next 64-byte unit; its scratch starts there.
fn output_len(m: &Model) -> u64 {
    u64::from(m.output_bytes).next_multiple_of(64)
}

/// The places of `members`, whose inputs start at `inputs`.
pub fn packed_places(members: &[(&Model, u64)]) -> Vec<Place> {
    let mut output = 0;
    let mut scratch = members.iter().map(|(m, _)| output_len(m)).sum::<u64>();
    members
        .iter()
        .map(|&(m, input)| {
            let p = Place { input, output, scratch };
            output += output_len(m);
            scratch += u64::from(m.output_arena).saturating_sub(output_len(m));
            p
        })
        .collect()
}

/// The records `list` of `m` as the member at `place` runs them. The driver binds the member's OUTPUT to
/// `place.output` and INPUT to the group's input, so only scratch and INPUT addresses change.
/// Refuses a damaged record, a transfer outside the graph's regions and one that lies across the end of the output.
pub fn packed_commands(list: &[u8], m: &Model, place: Place) -> Result<Vec<u8>> {
    let bad = |i: usize, what: &str| Error::invalid(format!("command {i}: {what}"));
    if list.len() != m.commands as usize * 4 * WORDS || list.is_empty() {
        return Err(Error::invalid("a command list of another length than the graph's"));
    }
    let own = output_len(m);
    let scratch = place.output.checked_add(own).and_then(|end| place.scratch.checked_sub(end));
    let scratch = scratch.ok_or_else(|| Error::invalid("a member's scratch must lie behind its output"))?;
    if !(scratch | place.input).is_multiple_of(64) {
        return Err(Error::invalid("packed places must be multiples of 64 bytes"));
    }
    let mut out = Vec::with_capacity(list.len());
    for (i, record) in list.as_chunks::<{ 4 * WORDS }>().0.iter().enumerate() {
        let mut w = [0u32; WORDS];
        for (w, b) in w.iter_mut().zip(record.as_chunks::<4>().0) {
            *w = u32::from_le_bytes(*b);
        }
        let sum = |w: &[u32; WORDS]| w[..CHECKSUM].iter().fold(0, |a, b| a ^ b);
        if sum(&w) != w[CHECKSUM] {
            return Err(bad(i, "wrong checksum"));
        }
        for (at, reads_input, units) in transfers(&w).map_err(|e| bad(i, &e.message))? {
            let (first, len) = (64 * u64::from(w[at]), 64 * units);
            let end = first + len;
            let by = if reads_input {
                if end > u64::from(m.input_bytes) {
                    return Err(bad(i, "a load passes the end of INPUT"));
                }
                place.input
            } else if end <= own {
                0
            } else if first >= own && end <= u64::from(m.output_arena) {
                scratch
            } else {
                return Err(bad(i, "a transfer lies across the end of the output or of OUTPUT"));
            };
            let moved = first.checked_add(by).and_then(|at| u32::try_from(at / 64).ok());
            w[at] = moved.ok_or_else(|| bad(i, "an address passes 32 bits"))?;
        }
        w[CHECKSUM] = sum(&w);
        out.extend(w.iter().flat_map(|w| w.to_le_bytes()));
    }
    Ok(out)
}

/// Refuse a group in which two members touch the same bytes: they run at the same time, so one would destroy the
/// other's output or scratch. Reads the finished lists, not the places they were made from: `lists` holds each member's
/// list and where the driver binds its OUTPUT, counted from the group's first output. `sent` is the group's input, behind
/// which no member may read, and `room` is what the group has for outputs and scratch.
/// WEIGHT addresses are those of the graph's own list and are not looked at.
pub fn check_packed(lists: &[(&[u8], u64)], sent: u64, room: u64) -> Result<()> {
    let mut spans = Vec::new();
    for (member, &(list, output)) in lists.iter().enumerate() {
        let (records, []) = list.as_chunks::<{ 4 * WORDS }>() else {
            return Err(Error::invalid(format!("member {member} of a packed group has a partial command record")));
        };
        for record in records {
            let mut w = [0u32; WORDS];
            for (w, b) in w.iter_mut().zip(record.as_chunks::<4>().0) {
                *w = u32::from_le_bytes(*b);
            }
            for (at, reads_input, units) in transfers(&w)?.into_iter().filter(|t| t.2 > 0) {
                let (base, limit) = if reads_input { (0, sent) } else { (output, room) };
                let first = base.checked_add(64 * u64::from(w[at]));
                let span = first.and_then(|first| Some((first, first.checked_add(64 * units)?)));
                let Some((first, end)) = span.filter(|s| s.1 <= limit) else {
                    return Err(Error::invalid(format!("member {member} of a packed group passes its {limit} bytes")));
                };
                if !reads_input {
                    spans.push((first, end, member));
                }
            }
        }
    }
    spans.sort_unstable();
    // The span that reaches furthest so far, and the furthest one of any other member.
    let (mut far, mut other) = ((0, usize::MAX), 0);
    for (first, end, member) in spans {
        let taken = if member == far.1 { other } else { far.0 };
        if first < taken {
            return Err(Error::invalid(format!(
                "member {member} of a packed group shares bytes at {first} with another"
            )));
        }
        if member == far.1 {
            far.0 = far.0.max(end);
        } else if end > far.0 {
            (other, far) = (far.0, (end, member));
        } else {
            other = other.max(end);
        }
    }
    Ok(())
}

/// The DRAM side of every INPUT and OUTPUT transfer of a record, as `dxcc_command::slots` reads them: the word with
/// the first 64-byte unit, whether it lies in INPUT, and the units it spans.
fn transfers(w: &[u32; WORDS]) -> Result<Vec<(usize, bool, u64)>> {
    let mut out = Vec::new();
    let mut add = |base: usize, count: u32, input: bool| {
        let (len, stride) = (u64::from(w[base] & 0xFFFF), u64::from(w[base + 1]));
        out.push((base + 2, input, if count > 1 { u64::from(count - 1) * stride + len } else { len }));
    };
    // Loads: bit 15 selects OUTPUT; 0xD0xx copies inside SRAM.
    for base in [134, 219] {
        let h = w[base] >> 16;
        if h != 0 && h >> 8 != 0xD0 {
            add(base, h & 0x3FFF, h & 0x8000 == 0);
        }
    }
    // Loads of a second operand from OUTPUT are 0x03nn. Another form may read INPUT (0x0101 does), and moving its
    // address as an OUTPUT one would give wrong values without an error.
    if let Some(base) = [126, 211].into_iter().find(|&b| w[b] != 0 && !(0x301..=0x3FF).contains(&(w[b] >> 16))) {
        return Err(Error::invalid(format!("word {base}: unknown load of a second operand, {:#010x}", w[base])));
    }
    // Loads of a second operand, then stores.
    for (base, mask) in [(126, 0xFF), (211, 0xFF), (139, 0x3FFF), (224, 0x3FFF)] {
        let h = w[base] >> 16;
        if h != 0 {
            add(base, h & mask, false);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(commands: u32) -> Model {
        Model { commands, input_bytes: 256, output_bytes: 128, output_arena: 512, ..Default::default() }
    }

    fn record(set: &[(usize, u32)]) -> Vec<u8> {
        let mut w = [0u32; WORDS];
        w[0] = 0x2008;
        for &(i, v) in set {
            w[i] = v;
        }
        w[CHECKSUM] = w[..CHECKSUM].iter().fold(0, |a, b| a ^ b);
        w.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn word(list: &[u8], r: usize, i: usize) -> u32 {
        u32::from_le_bytes(list[4 * (r * WORDS + i)..][..4].try_into().unwrap())
    }

    #[test]
    fn outputs_lie_together_and_scratch_behind_them() {
        let (a, b) = (model(1), Model { output_bytes: 100, output_arena: 128, ..model(1) });
        let p = packed_places(&[(&a, 0), (&b, 256), (&a, 0)]);
        assert_eq!(p.iter().map(|p| p.output).collect::<Vec<_>>(), [0, 128, 256]);
        // The second graph has no scratch.
        assert_eq!(p.iter().map(|p| p.scratch).collect::<Vec<_>>(), [384, 768, 768]);
        assert_eq!(p[1].input, 256);
    }

    #[test]
    fn only_scratch_and_input_addresses_move() {
        // INPUT load of 4 units, scratch store at unit 2; scratch load, second operand from the output, store to it;
        // an SRAM copy, whose address word is not a DRAM address, and a store of two segments.
        let list = [
            record(&[(134, 0x4001_0004), (136, 0), (139, 0x4001_0002), (141, 2)]),
            record(&[(134, 0xC001_0002), (136, 6), (126, 0x0301_0001), (128, 1), (224, 0x4001_0002), (226, 0)]),
            record(&[(134, 0xD001_0004), (136, 77), (139, 0x4002_0001), (140, 3), (141, 4)]),
        ]
        .concat();
        let m = model(3);
        let place = Place { input: 256, output: 128, scratch: 1024 };
        let out = packed_commands(&list, &m, place).unwrap();
        let by = (1024 - 128 - 128) / 64;
        let got = |r, i| word(&out, r, i);
        assert_eq!((got(0, 136), got(0, 141)), (4, 2 + by));
        assert_eq!((got(1, 136), got(1, 128), got(1, 226)), (6 + by, 1, 0));
        assert_eq!((got(2, 136), got(2, 141)), (77, 4 + by));
        // Nothing else but the checksum differs.
        for r in 0..3 {
            for i in (0..WORDS).filter(|i| ![128, 136, 141, 226, CHECKSUM].contains(i)) {
                assert_eq!(got(r, i), word(&list, r, i), "record {r} word {i}");
            }
            assert_eq!((0..CHECKSUM).fold(0, |a, i| a ^ got(r, i)), got(r, CHECKSUM));
        }
        // The first place of a group of one is the graph's own layout.
        assert_eq!(packed_commands(&list, &m, packed_places(&[(&m, 0)])[0]).unwrap(), list);
    }

    #[test]
    fn members_that_share_bytes_are_refused() {
        // Output units 0..2 and scratch units 2..8, all of it written.
        let list = [record(&[(139, 0x4001_0002), (141, 0)]), record(&[(139, 0x4001_0006), (141, 2)])].concat();
        let m = model(2);
        let places = packed_places(&[(&m, 0); 3]);
        let run = |places: &[Place], room: u64| {
            let lists: Vec<_> = places.iter().map(|&p| packed_commands(&list, &m, p).unwrap()).collect();
            check_packed(&lists.iter().zip(places).map(|(l, p)| (&l[..], p.output)).collect::<Vec<_>>(), 256, room)
        };
        run(&places, 3 * 512).unwrap();
        assert!(run(&places, 3 * 512 - 64).unwrap_err().message.contains("passes"));
        // One unit is enough: scratch on scratch, scratch on an output, output on output.
        let moved = |i: usize, f: fn(&mut Place)| {
            let mut p = places.clone();
            f(&mut p[i]);
            run(&p, 4096).unwrap_err().message
        };
        assert!(moved(1, |p| p.scratch -= 64).contains("shares bytes"));
        assert!(moved(1, |p| p.scratch += 64).contains("shares bytes"));
        assert!(moved(0, |p| p.scratch -= 64).contains("shares bytes"));
        assert!(moved(1, |p| p.output -= 64).contains("shares bytes"));
        // The graph's own list in every place, as a plain group binds it, only 128 bytes apart.
        assert!(check_packed(&[(&list, 0), (&list, 128)], 256, 4096).unwrap_err().message.contains("shares bytes"));
        check_packed(&[(&list, 0), (&list, 512)], 256, 1024).unwrap();
        // A member may use its own bytes again, also while another one's lie behind them.
        let twice = [list.clone(), list.clone()].concat();
        check_packed(&[(&twice, 0), (&twice, 512)], 256, 1024).unwrap();
        // An input read past what the group sends: behind it lie the outputs of the others.
        let one = model(1);
        let load = record(&[(134, 0x4001_0004), (136, 0)]);
        let far = packed_commands(&load, &one, Place { input: 256, output: 0, scratch: 128 }).unwrap();
        check_packed(&[(&load, 0), (&far, 512)], 512, 1024).unwrap();
        assert!(check_packed(&[(&load, 0), (&far, 512)], 256, 1024).unwrap_err().message.contains("passes"));
        // Part of a record, and an address that would wrap round.
        assert!(check_packed(&[(&list[..1900], 0)], 256, 1024).is_err());
        assert!(check_packed(&[(&list, u64::MAX - 63)], 256, u64::MAX).is_err());
    }

    #[test]
    fn unreadable_lists_are_refused() {
        let (m, place) = (model(1), Place { input: 0, output: 0, scratch: 128 });
        let refused = |r: &[u8]| packed_commands(r, &m, place).unwrap_err().message;
        // Across the end of the output, past OUTPUT, past INPUT.
        assert!(refused(&record(&[(139, 0x4001_0002), (141, 1)])).contains("across the end"));
        assert!(refused(&record(&[(139, 0x4001_0002), (141, 7)])).contains("across the end"));
        assert!(refused(&record(&[(134, 0x4001_0004), (136, 1)])).contains("INPUT"));
        // A second operand from INPUT, in the rewriter and in the check of finished lists.
        let input = record(&[(126, 0x0101_0001), (139, 0x4001_0002)]);
        assert!(refused(&input).contains("second operand"));
        assert!(refused(&record(&[(211, 0x0101_0001)])).contains("second operand"));
        assert!(check_packed(&[(&input, 0)], 256, 512).unwrap_err().message.contains("second operand"));
        let mut damaged = record(&[(139, 0x4001_0002)]);
        damaged[8] ^= 1;
        assert!(refused(&damaged).contains("checksum"));
        assert!(refused(&[]).contains("length") && refused(&[0; 1920]).contains("length"));
        let good = record(&[(139, 0x4001_0002)]);
        assert!(packed_commands(&good, &m, Place { scratch: 64, ..place }).is_err());
        assert!(packed_commands(&good, &m, Place { input: 32, ..place }).is_err());
    }
}
