// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
//! Assemble the CustomVoice streaming input from text IDs. The full, static
//! text projection is folded into the lookup table by tools/llm/tts_text.py.
use super::*;

const TEXT: usize = 151936;
const PAD: u32 = 151671;
const SEQUENCE_START: u32 = 151672;
const END: u32 = 151673;
pub(super) const PREFIX: usize = 10;

#[derive(Clone, Copy, Debug)]
pub enum Voice {
    Serena,
    Sohee,
}

#[derive(Debug)]
pub struct Conditioning {
    calls: Vec<ArenaCall>,
    pub(super) prompt: u64,
    pub(super) trail: u64,
    pub(super) pad: u64,
    pub(super) trailing: usize,
    scratch: u64,
    movement: usize,
}

impl Conditioning {
    pub(super) fn plan(
        plan: &SessionPlan,
        mem: &mut Layout,
        dir: &Path,
        movement: usize,
        add: usize,
        ids: &[u32],
        voice: Voice,
    ) -> Result<Self> {
        check(
            (9..=72).contains(&ids.len())
                && ids.starts_with(&[151644, 77091, 198])
                && ids.ends_with(&[151645, 198, 151644, 77091, 198])
                && ids.iter().all(|&id| (id as usize) < TEXT),
            "invalid TTS streaming text prompt",
        )?;
        let (language, speaker) = match voice {
            Voice::Serena => (2050, 3066),
            Voice::Sohee => (2064, 2864),
        };
        let m = plan.models();
        check_move_graph(&m[movement], D, "TTS text row")?;
        check_flat_graph(&m[add], 2 * D, D, "TTS text plus codec")?;
        let text = mem.file(dir.join("text.bin"), bytes(TEXT * D))?;
        let codec = mem.file(dir.join("codec.bin"), bytes(VOCAB * D))?;
        let scratch = mem.reserve(bytes(2 * D) + u64::from(m[add].output_arena));
        let trailing = ids.len() - 8;
        let prompt = mem.reserve(bytes((PREFIX + trailing + 1) * D));
        let trail = prompt + bytes(PREFIX * D);
        let pad = trail + bytes(trailing * D);
        let mut calls = Vec::new();
        let copy = |src, dst| ArenaCall { graph: movement, input: dst - 256, row: Some(src) };
        let row = |id: u32| text + bytes(id as usize * D);
        for (i, &id) in ids[..3].iter().enumerate() {
            calls.push(copy(row(id), prompt + bytes(i * D)));
        }
        let codec_ids = [2154usize, 2156, language, 2157, speaker, 2148, 2149];
        for (i, (c, t)) in codec_ids.into_iter().zip([PAD, PAD, PAD, PAD, PAD, SEQUENCE_START, ids[3]]).enumerate() {
            calls.push(copy(row(t), scratch));
            calls.push(copy(codec + bytes(c * D), scratch + bytes(D)));
            calls.push(ArenaCall { graph: add, input: scratch, row: None });
            calls.push(copy(scratch + bytes(2 * D), prompt + bytes((i + 3) * D)));
        }
        for (i, id) in ids[4..ids.len() - 5].iter().copied().chain([END, PAD]).enumerate() {
            calls.push(copy(row(id), trail + bytes(i * D)));
        }
        for call in &calls {
            call.validate(&m[call.graph], mem.next)?;
        }
        Ok(Self { calls, prompt, trail, pad, trailing, scratch, movement })
    }

    /// Standalone replay of the same calls used inside Decoder::load_text.
    pub fn load(root: &Path, ids: &[u32], voice: Voice) -> Result<(Self, Session, u64)> {
        let dir = root.join("prompt");
        let plan = SessionPlan::open(&[root.join("tts/move-1024.dxnn"), dir.join("add.dxnn")])?;
        let mut mem = Layout { next: 0, files: vec![] };
        let this = Self::plan(&plan, &mut mem, &dir, 0, 1, ids, voice)?;
        let size = mem.next.next_multiple_of(4096);
        let device = plan.memory_for(Submission::Fast, &[], None)?.device_bytes() + size;
        check(device <= LIMIT, "TTS text exceeds device budget")?;
        let arena = Arena { bytes: size, files: mem.files, tables: vec![] };
        Ok((this, plan.with_arena(arena).load(Submission::Fast, 0)?, device))
    }

    pub fn run(&self, s: &mut Session) -> Result<u64> {
        let mut us = 0;
        for &call in &self.calls {
            us += u64::from(s.arena_call(call, None, None)?);
        }
        Ok(us)
    }

    pub fn diagnostic(&self, s: &mut Session) -> Result<Vec<u8>> {
        let mut out = vec![0; 4 * D * (PREFIX + self.trailing + 1)];
        for (i, buf) in out.chunks_exact_mut(4 * D).enumerate() {
            let call = ArenaCall { graph: self.movement, input: self.scratch, row: Some(self.prompt + bytes(i * D)) };
            s.arena_call(call, None, Some(buf))?;
        }
        Ok(out)
    }
}
