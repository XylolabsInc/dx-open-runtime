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
    if m.output_bytes == 0 || !m.output_arena.is_multiple_of(64) || own > u64::from(m.output_arena) {
        return Err(Error::invalid("a graph with an invalid output region"));
    }
    let scratch = place.output.checked_add(own).and_then(|end| place.scratch.checked_sub(end));
    let scratch = scratch.ok_or_else(|| Error::invalid("a member's scratch must lie behind its output"))?;
    if !(scratch | place.input | place.output).is_multiple_of(64) {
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
            let end = first.checked_add(len).ok_or_else(|| bad(i, "a transfer size overflows"))?;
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
            let moved_start = first.checked_add(by).filter(|&at| u32::try_from(at).is_ok());
            let moved_end = end.checked_add(by).filter(|&end| u32::try_from(end).is_ok());
            let Some((moved_start, _)) = moved_start.zip(moved_end) else {
                return Err(bad(i, "an address passes 32 bits"));
            };
            w[at] = (moved_start / 64) as u32;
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
        for (i, record) in records.iter().enumerate() {
            let mut w = [0u32; WORDS];
            for (w, b) in w.iter_mut().zip(record.as_chunks::<4>().0) {
                *w = u32::from_le_bytes(*b);
            }
            if w[..CHECKSUM].iter().fold(0, |a, b| a ^ b) != w[CHECKSUM] {
                return Err(Error::invalid(format!("member {member} command {i}: wrong checksum")));
            }
            for (at, reads_input, units) in transfers(&w)? {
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

/// The known DRAM transfers of a record: the address word, whether it reads INPUT, and the span in 64-byte units.
fn transfers(w: &[u32; WORDS]) -> Result<Vec<(usize, bool, u64)>> {
    let mut out = Vec::new();
    let mut add = |base: usize, count: u32, input: bool| -> Result<()> {
        let len = u64::from(w[base] & 0xFFFF);
        if count == 0 || len == 0 {
            return Err(Error::invalid(format!("word {base}: zero transfer count or length, {:#010x}", w[base])));
        }
        let stride = u64::from(w[base + 1]);
        let units = if count > 1 { u64::from(count - 1) * stride + len } else { len };
        out.push((base + 2, input, units));
        Ok(())
    };
    // Primary loads: 0x4nnn reads INPUT, 0xCnnn reads OUTPUT, 0xD0nn copies inside SRAM.
    for base in [134, 219] {
        if w[base] == 0 {
            continue;
        }
        let h = w[base] >> 16;
        let len = w[base] & 0xFFFF;
        match h >> 12 {
            0x4 => add(base, h & 0x0FFF, true)?,
            0xC => add(base, h & 0x0FFF, false)?,
            0xD if h >> 8 == 0xD0 && h & 0xFF != 0 && len != 0 => {}
            _ => return Err(Error::invalid(format!("word {base}: unknown load header, {:#010x}", w[base]))),
        }
    }
    // Second-operand loads: 0x03nn reads OUTPUT. Another form may read INPUT (0x0101 does), and moving its
    // address as an OUTPUT one would give wrong values without an error.
    for base in [126, 211] {
        if w[base] == 0 {
            continue;
        }
        let h = w[base] >> 16;
        if !(0x0301..=0x03FF).contains(&h) {
            return Err(Error::invalid(format!("word {base}: unknown load of a second operand, {:#010x}", w[base])));
        }
        add(base, h & 0xFF, false)?;
    }
    // OUTPUT stores: bits 15:14 are 01; the low 14 bits give the segment count.
    for base in [139, 224] {
        if w[base] == 0 {
            continue;
        }
        let h = w[base] >> 16;
        if h >> 14 != 1 {
            return Err(Error::invalid(format!("word {base}: unknown store header, {:#010x}", w[base])));
        }
        add(base, h & 0x3FFF, false)?;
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
    fn slot_two_and_strided_transfers_are_relocated_and_checked() {
        // Slot 2 INPUT load (219), slot 2 strided scratch load (219), slot 2 second-op scratch load (211),
        // slot 2 SRAM copy (219 = 0xD001), and slot 2 strided scratch store (224).
        let list = [
            record(&[(219, 0x4002_0001), (220, 2), (221, 1), (224, 0x4002_0001), (225, 2), (226, 3)]),
            record(&[(219, 0xC002_0001), (220, 2), (221, 3), (211, 0x0302_0001), (212, 2), (213, 2)]),
            record(&[(219, 0xD001_0004), (221, 91), (211, 0x0301_0001), (213, 1), (224, 0x4001_0002), (226, 0)]),
        ]
        .concat();
        let m = model(3);
        let place = Place { input: 256, output: 128, scratch: 1024 };
        let out = packed_commands(&list, &m, place).unwrap();
        let by = (1024 - 128 - 128) / 64;
        let got = |r, i| word(&out, r, i);
        assert_eq!((got(0, 221), got(0, 226)), (1 + 4, 3 + by));
        assert_eq!((got(1, 221), got(1, 213)), (3 + by, 2 + by));
        assert_eq!((got(2, 221), got(2, 213), got(2, 226)), (91, 1, 0));
        for r in 0..3 {
            for i in (0..WORDS).filter(|i| ![213, 221, 226, CHECKSUM].contains(i)) {
                assert_eq!(got(r, i), word(&list, r, i), "record {r} word {i}");
            }
            assert_eq!((0..CHECKSUM).fold(0, |a, i| a ^ got(r, i)), got(r, CHECKSUM));
        }
        // Strided second segment crossing own output boundary or output_arena is refused.
        let cross_own = record(&[(211, 0x0302_0001), (212, 2), (213, 0)]);
        assert!(packed_commands(&cross_own, &model(1), place).unwrap_err().message.contains("across the end"));
        let past_arena = record(&[(219, 0xC002_0001), (220, 5), (221, 3)]);
        assert!(packed_commands(&past_arena, &model(1), place).unwrap_err().message.contains("across the end"));
        let past_input = record(&[(219, 0x4002_0001), (220, 3), (221, 1)]);
        assert!(packed_commands(&past_input, &model(1), place).unwrap_err().message.contains("INPUT"));
        // Multi-byte 12-bit counts (count = 257 > 255) with 0x4nnn / 0xCnnn are allowed.
        let wide_count = record(&[(134, 0x4101_0001), (135, 0), (136, 0), (139, 0x4101_0001), (140, 0), (141, 2)]);
        let relocated = packed_commands(&wide_count, &model(1), place).unwrap();
        assert_eq!((word(&relocated, 0, 136), word(&relocated, 0, 141)), (4, 2 + by));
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
        // Part of a record, bad checksum, and an address that would wrap round.
        assert!(check_packed(&[(&list[..1900], 0)], 256, 1024).is_err());
        let mut damaged = list.clone();
        damaged[8] ^= 1;
        assert!(check_packed(&[(&damaged, 0)], 256, 1024).unwrap_err().message.contains("checksum"));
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
        assert!(packed_commands(&good, &m, Place { output: 32, scratch: 160, ..place }).is_err());
    }

    #[test]
    fn unknown_mode_tags_and_zero_counts_or_lengths_are_refused() {
        let (m, place) = (model(1), Place { input: 0, output: 0, scratch: 384 });
        let cases = [
            // Unallowlisted load tags (134 and 219): SRAM count > 255, zero header with nonzero len, wrong nibbles.
            (134, 0xD101_0004, 2),
            (219, 0xD101_0004, 2),
            (134, 0x0000_0004, 0),
            (219, 0x0000_0004, 0),
            (134, 0x5001_0004, 0),
            (134, 0x6001_0004, 0),
            (134, 0x8001_0004, 0),
            (219, 0xE001_0004, 2),
            // Zero count or zero length on loads (134 and 219).
            (134, 0x4000_0004, 0),
            (219, 0xC000_0002, 2),
            (134, 0xD000_0004, 7),
            (134, 0x4001_0000, 0),
            (219, 0xC001_0000, 2),
            (134, 0xD001_0000, 7),
            // Zero header, zero count, or zero length on second-operand loads (126 and 211).
            (126, 0x0000_0001, 0),
            (211, 0x0300_0001, 0),
            (126, 0x0301_0000, 2),
            (211, 0x0301_0000, 2),
            // Unallowlisted store tags, zero header, zero count, or zero length on stores (139 and 224).
            (139, 0xD001_0002, 2),
            (224, 0xD001_0002, 2),
            (139, 0xC001_0002, 2),
            (224, 0x0000_0002, 0),
            (139, 0x4000_0002, 2),
            (224, 0x4000_0002, 2),
            (139, 0x4001_0000, 2),
            (224, 0x4001_0000, 2),
        ];
        for (base, header, addr) in cases {
            let rec = record(&[(base, header), (base + 2, addr)]);
            assert!(
                packed_commands(&rec, &m, place).is_err(),
                "packed_commands accepted word {base}={header:#010x} addr={addr}"
            );
            assert!(
                check_packed(&[(&rec, 0)], 256, 512).is_err(),
                "check_packed accepted word {base}={header:#010x} addr={addr}"
            );
        }
        // Zero length with count > 1 and nonzero stride is also refused.
        let strided_zero = record(&[(139, 0x4002_0000), (140, 1), (141, 2)]);
        assert!(packed_commands(&strided_zero, &m, place).is_err());
        assert!(check_packed(&[(&strided_zero, 0)], 256, 512).is_err());
    }

    #[test]
    fn stores_use_the_full_fourteen_bit_segment_count() {
        let m = Model { output_arena: 5000 * 64, ..model(1) };
        let place = Place { input: 0, output: 0, scratch: 192 };
        let list = record(&[(139, 0x5001_0001), (140, 1), (141, 2)]);
        let out = packed_commands(&list, &m, place).unwrap();
        assert_eq!(word(&out, 0, 141), 3);
        assert!(check_packed(&[(&out, 0)], 256, 4099 * 64).is_err());
        check_packed(&[(&out, 0)], 256, 4100 * 64).unwrap();
    }

    #[test]
    fn relocated_addresses_enforce_a_32_bit_byte_bound() {
        let m = model(1);
        // INPUT relocated to 4 GiB: at / 64 fits u32, but at in bytes passes u32::MAX.
        let load = record(&[(134, 0x4001_0004), (136, 0)]);
        let err = packed_commands(&load, &m, Place { input: 1 << 32, output: 0, scratch: 128 }).unwrap_err();
        assert!(err.message.contains("32 bits"), "{}", err.message);
        // Start fits in u32 (4 GiB - 64), but a 2-unit (128-byte) transfer ends past 32 bits.
        let load2 = record(&[(134, 0x4001_0002), (136, 0)]);
        let err = packed_commands(&load2, &m, Place { input: (1 << 32) - 64, output: 0, scratch: 128 }).unwrap_err();
        assert!(err.message.contains("32 bits"), "{}", err.message);
        // Scratch relocated past 4 GiB.
        let store = record(&[(139, 0x4001_0002), (141, 2)]);
        let err = packed_commands(&store, &m, Place { input: 0, output: 0, scratch: (1 << 32) + 128 }).unwrap_err();
        assert!(err.message.contains("32 bits"), "{}", err.message);
        // One unit ending at 0xFFFF_FFC0 <= u32::MAX is accepted.
        let load1 = record(&[(134, 0x4001_0001), (136, 0)]);
        let ok = packed_commands(&load1, &m, Place { input: (1 << 32) - 128, output: 0, scratch: 128 }).unwrap();
        assert_eq!(word(&ok, 0, 136), (((1u64 << 32) - 128) / 64) as u32);
    }
}
