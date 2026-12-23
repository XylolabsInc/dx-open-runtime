// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::*;

const PAGE_BYTES: usize = PAGE as usize;

// One row copied through scratch, adding the last byte of WEIGHT and of the command list.
#[derive(Debug)]
struct RowProgram {
    layout: Layout,
    input: usize,
    scratch: usize,
    add: u8,
}

impl Program for RowProgram {
    fn decode(commands: &[u8], layout: Layout) -> io::Result<Self> {
        let input = usize::from(commands[0]) * UNIT;
        let scratch = usize::from(commands[1]) * UNIT;
        range(input, UNIT, layout.input_bytes, "INPUT")?;
        range(scratch, UNIT, layout.output_bytes, "OUTPUT scratch")?;
        assert_eq!(layout.input_kind, InputKind::F32);
        Ok(Self { layout, input, scratch, add: *commands.last().unwrap() })
    }

    fn run(&self, weights: &[u8], input: &[u8], unknown: &[u64]) -> io::Result<Output> {
        assert_eq!((weights.len(), input.len()), (self.layout.weight_bytes, self.layout.input_bytes));
        let mut bytes = vec![0; self.layout.output_bytes];
        for (dst, src) in bytes[self.scratch..self.scratch + UNIT].iter_mut().zip(&input[self.input..][..UNIT]) {
            *dst = src + self.add + weights.last().unwrap();
        }
        bytes.copy_within(self.scratch..self.scratch + UNIT, 0);
        let mut mask = vec![u64::MAX; bytes.len() / UNIT];
        mask[0] = unknown.get(self.input / UNIT).copied().unwrap_or(0);
        mask[self.scratch / UNIT] = mask[0];
        Ok(Output { bytes, unknown: mask })
    }

    fn estimated_us(&self) -> u32 {
        u32::from(self.add)
    }
}

fn commands(count: u32, input: u8, scratch: u8, add: u8) -> Vec<u8> {
    let mut bytes = vec![0; count as usize * crate::COMMAND_BYTES as usize];
    bytes[..2].copy_from_slice(&[input, scratch]);
    *bytes.last_mut().unwrap() = add;
    bytes
}

fn device() -> OsDevice {
    static REGISTER: Once = Once::new();
    REGISTER.call_once(|| sim::register::<RowProgram>().unwrap());
    let mut device = OsDevice::open(Path::new("simulated DX-M1")).unwrap();
    device.map_window(2 * PAGE_BYTES).unwrap();
    device
}

#[test]
fn unwritten_device_memory_is_unknown() {
    let mut dram = Dram::new().unwrap();
    let unknown = |d: &Dram, area| d.unknown(area).collect::<Vec<_>>();
    assert_eq!(unknown(&dram, 0..UNIT + 4), [(0, u64::MAX), (1, 0xf)]);
    // A write in the middle of a unit leaves the rest of that unit unknown.
    dram.write(60..72, &[1; 12]);
    assert_eq!(unknown(&dram, 0..2 * UNIT), [(0, (1 << 60) - 1), (1, !0xff)]);
    assert_eq!(unknown(&dram, 60..72), []);
    dram.write(0..60, &[1; 60]);
    assert_eq!(unknown(&dram, 0..3 * UNIT), [(2, u64::MAX), (1, !0xff)]);
    dram.write(UNIT..3 * UNIT, &[1; 2 * UNIT]);
    assert_eq!(unknown(&dram, 0..3 * UNIT), []);
    dram.write(MEMORY_BYTES - 1..MEMORY_BYTES, &[1]);
    assert_eq!(unknown(&dram, MEMORY_BYTES - UNIT..MEMORY_BYTES), [(0, u64::MAX >> 1)]);
}

#[test]
fn packed_plan_uses_arena_lists_and_keeps_each_members_scratch() {
    let mut device = device();
    let mut plan = Plan { count: 2, input_offset: PAGE as u32, input_bytes: 2 * UNIT as u32, ..Plan::default() };
    for (i, (cmd, weight, count, arena)) in
        [(3 * PAGE, 5 * PAGE, 1, 1), (4 * PAGE, 6 * PAGE, 2, 3)].into_iter().enumerate()
    {
        let g = FastGraph {
            cmd_offset: cmd as u32,
            commands: count,
            weight_offset: weight as u32,
            weight_bytes: count * UNIT as u32,
            output_bytes: UNIT as u32,
            output_arena: arena * UNIT as u32,
        };
        plan.graph[i] = g;
        device.write_mem_from(&commands(g.commands, i as u8, 2, 1 + i as u8), 0, g.cmd_offset).unwrap();
        let mut weights = vec![0; g.weight_bytes as usize];
        *weights.last_mut().unwrap() = 3 + i as u8;
        device.write_mem_from(&weights, 0, g.weight_offset).unwrap();
    }
    let input = PAGE_BYTES;
    let output = input + plan.input_bytes as usize;
    let scratch = output + 2 * UNIT;
    device.window_mut()[input..input + UNIT].fill(2);
    device.window_mut()[input + UNIT..output].fill(8);
    device.window_mut()[output..scratch + 2 * UNIT].fill(0xee);
    device.install_plan(&plan, None).unwrap();
    device.exec(plan.slot, true).unwrap();
    assert_eq!(&device.window()[output..scratch], [[6; UNIT], [14; UNIT]].concat());
    assert_eq!(&device.window()[scratch..scratch + 2 * UNIT], &[0xee; 2 * UNIT]);

    let result: &[u8; 40] = device.window()[40..80].try_into().unwrap();
    assert_eq!(Response::from_bytes(result).inf_time, 2);
    device.read_mem(Host::Window(scratch), 0, scratch as u32, 2 * UNIT as u32).unwrap();
    assert_eq!(&device.window()[scratch..scratch + 2 * UNIT], [[6; UNIT], [14; UNIT]].concat());

    let padding = 0xfu64 << (UNIT - 4);
    device.dram.unknown.insert((input + UNIT) / UNIT, padding);
    plan.flags = SKIP_IN;
    device.install_plan(&plan, None).unwrap();
    device.exec(plan.slot, true).unwrap();
    assert_eq!(&device.window()[output + UNIT..scratch - 4], &[14; UNIT - 4]);
    assert_eq!(&device.window()[scratch - 4..scratch], &[0xff; 4]);
    assert_eq!(device.dram.unknown(scratch + UNIT..scratch + 2 * UNIT).next(), Some((0, padding)));

    let g = plan.graph[0];
    device.write_mem_from(&commands(g.commands, 0, 3, 1), 0, g.cmd_offset).unwrap();
    let err = device.exec(plan.slot, true).unwrap_err().to_string();
    assert!(err.contains("cmd_offset 0x4000") && err.contains("OUTPUT overlaps"), "{err}");
}

#[test]
fn exec_chain_links_resident_io_and_returns_both_responses() {
    let mut device = device();
    let g = FastGraph {
        cmd_offset: 3 * PAGE as u32,
        commands: 1,
        weight_offset: 4 * PAGE as u32,
        weight_bytes: UNIT as u32,
        output_bytes: UNIT as u32,
        output_arena: UNIT as u32,
    };
    device.graphs.insert(
        g.cmd_offset,
        GraphMeta { path: PathBuf::from("row.dxnn"), input_kind: InputKind::F32, fast: g, outputs: Vec::new() },
    );
    device.write_mem_from(&commands(1, 0, 0, 1), 0, g.cmd_offset).unwrap();
    device.write_mem_from(&[2; UNIT], 0, g.weight_offset).unwrap();
    let mut plan =
        Plan { count: 1, flags: SKIP_OUT, input_offset: PAGE as u32, input_bytes: UNIT as u32, ..Plan::default() };
    plan.graph[0] = g;
    device.install_plan(&plan, None).unwrap();
    plan.slot = 1;
    plan.flags = SKIP_IN;
    plan.input_offset += UNIT as u32;
    device.install_plan(&plan, None).unwrap();
    let chain = Chain { count: 2, slots: [0, 1, 0, 0, 0, 0, 0, 0] };
    device.window_mut()[PAGE_BYTES..PAGE_BYTES + UNIT].fill(2);
    device.exec_chain(&chain).unwrap();
    assert_eq!(&device.window()[PAGE_BYTES + UNIT..PAGE_BYTES + 2 * UNIT], &[8; UNIT]);
    let result: &[u8; 40] = device.window()[40..80].try_into().unwrap();
    assert_eq!(Response::from_bytes(result).dma_ch, 1);
}
