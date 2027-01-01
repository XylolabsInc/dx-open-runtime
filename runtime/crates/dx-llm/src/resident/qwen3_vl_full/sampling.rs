// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.

//! Bounded Gumbel-max sampling for the step_a v1 scratch layout.
//! Pin the norm and head graph files to the sampler kit. The pre-absmax
//! vector and logits are live scratch rows, not extra host-visible outputs.
use super::*;

#[derive(Debug)]
pub(super) struct Sampler {
    pub(super) graphs: BTreeMap<usize, (usize, usize)>,
    pub(super) stage: u64,
    pub(super) table: u64,
    pub(super) next: usize,
    pub(super) draws: usize,
}

impl ModelManifest {
    /// Load the v1 calibrated text kit and immutable temperature-sampling
    /// overlay. Each prediction consumes one row. Reset replays the sequence.
    /// No implicit fallback to greedy decoding or wraparound is allowed.
    pub fn load_sampled_session(
        &self,
        dir: &Path,
        guard_fill: Option<u8>,
        spin_us: u32,
    ) -> Result<(Qwen3VlModel, Session)> {
        let cfg = &self.config;
        cfg.check()?;
        check(
            (cfg.width, cfg.vocab, cfg.head_shard_size) == (2048, 151936, 8192),
            "sampling requires the Qwen3-VL 2B step_a v1 head",
        )?;
        let src = TableSource::File(dir.join("draws.f32"));
        let size = src.byte_len()?;
        let stride = bytes(cfg.vocab);
        check(
            size > 0 && size <= stride * cfg.limit as u64 && size.is_multiple_of(stride),
            "invalid resident Gumbel table length",
        )?;
        let draws = (size / stride) as usize;
        let mut paths = self.paths.clone();
        let mut graphs = BTreeMap::new();
        for rows in [cfg.head_shard_size, cfg.tail_head_rows()] {
            let index = paths.len();
            paths.push(dir.join(format!("move-{rows}.dxnn")));
            paths.push(dir.join(format!("sample-{rows}.dxnn")));
            graphs.insert(rows, (index, index + 1));
        }
        let plan = SessionPlan::open(&paths)?;
        let norm = model_at(&plan, self.graphs.final_norm_head)?;
        check(u64::from(norm.output_arena) >= bytes(2 * cfg.width), "missing pre-absmax row")?;
        let mut stage = 0;
        for (&rows, &(mv, sample)) in &graphs {
            let head = if rows == cfg.head_shard_size {
                self.graphs.head_shard
            } else {
                self.graphs.head_tail.ok_or_else(|| Error::invalid("missing tail head"))?
            };
            check(
                u64::from(model_at(&plan, head)?.output_arena) >= GUARD_BYTES + cfg.width as u64 + bytes(rows),
                "missing shard logits",
            )?;
            check_move_graph(model_at(&plan, mv)?, rows, "move_logits")?;
            let kernel = model_at(&plan, sample)?;
            check_flat_graph(kernel, cfg.width + 2 * rows, ARGMAX_CHANNELS, "sample_shard")?;
            stage = stage.max(stage_bytes(kernel)?);
        }
        let diagnostic = GUARD_BYTES + bytes(cfg.width);
        let extent = diagnostic + stage + size;
        let layout = ModelLayout::plan_with_tail(&plan, cfg, self.graphs, extent)?;
        let mut arena = layout.arena(&self.tables(), guard_fill)?;
        let start = layout.tail + diagnostic;
        let table = start + stage;
        src.push_to(table, &mut arena.tables, &mut arena.files);
        let mut model = Qwen3VlModel::new(&plan, cfg.clone(), self.graphs, layout)?;
        for next in [draws - 1, 0] {
            model.sampler = Some(Sampler { graphs: graphs.clone(), stage: start, table, next, draws });
            let (calls, _) = model.head_calls(&|graph| model_at(&plan, graph))?;
            for call in calls {
                call.validate(&plan.models()[call.graph], model.layout.arena_bytes)?;
            }
        }
        let session = plan.with_arena(arena).load(Submission::Fast, spin_us)?;
        Ok((model, session))
    }
}
