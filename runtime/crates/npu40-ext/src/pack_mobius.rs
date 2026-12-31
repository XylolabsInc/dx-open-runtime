// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Pure decision-model parsing, temperature lookup, softmax, and answer formatting for
//! `mobius-1` (`ArchFamily::MobiusDecision`).

use std::collections::HashSet;

use serde::ser::SerializeMap;
use serde::{Deserialize, Serialize, Serializer};
use serde_json::Value;

use crate::error::{ExtRuntimeError, Result};
use crate::portable_math::portable_exp_f64;

/// Expected `format_id` in `decision_config.json`.
pub const MOBIUS_FORMAT_ID: &str = "d4-code-readout-v1";
/// Expected `mode` in `decision_config.json`.
pub const MOBIUS_MODE: &str = "prefix_bidir";
/// Expected `base_family` in `decision_config.json`.
pub const MOBIUS_BASE_FAMILY: &str = "muse_glimmer";
/// Number of readout codes in `readout` (`[255, H]`).
pub const MOBIUS_MAX_OPTIONS: usize = 255;
/// Maximum number of questions (branches) accepted in one request.
pub const MOBIUS_MAX_QUESTIONS: usize = 128;
/// Minimum and maximum number of ordered levels for a `score` question (`mobius_answers.py`).
pub const MOBIUS_SCORE_MIN_LEVELS: usize = 2;
pub const MOBIUS_SCORE_MAX_LEVELS: usize = 10;
/// Fill value for unused code slots (`count..255`) in raw readout logits.
pub const MOBIUS_NEG_INF: f32 = -1e9;

/// Core question kind supported by `mobius-1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QuestionType {
    Choice,
    Noul,
    Score,
}

impl QuestionType {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Choice => "choice",
            Self::Noul => "noul",
            Self::Score => "score",
        }
    }
}

/// One branch question in a runtime decision request JSON file.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct MobiusQuestion {
    #[serde(rename = "type")]
    pub kind: QuestionType,
    pub ids: Vec<u32>,
    pub options: Vec<String>,
}

/// Runtime decision request JSON:
/// `{"state": [token ids], "questions": [{"type", "ids", "options"}, ...]}`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct MobiusRequest {
    pub state: Vec<u32>,
    pub questions: Vec<MobiusQuestion>,
}

impl MobiusRequest {
    /// Parse and validate a decision request from UTF-8 JSON bytes.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let req: Self = serde_json::from_slice(bytes)
            .map_err(|e| ExtRuntimeError::Validation(format!("request JSON: {e}")))?;
        req.validate()?;
        Ok(req)
    }

    /// Validate structural limits (non-empty state and branches, question and option counts).
    pub fn validate(&self) -> Result<()> {
        if self.state.is_empty() {
            return Err(ExtRuntimeError::Validation(
                "decision request state must not be empty".into(),
            ));
        }
        if self.questions.is_empty() {
            return Err(ExtRuntimeError::Validation(
                "decision request must contain at least one question".into(),
            ));
        }
        if self.questions.len() > MOBIUS_MAX_QUESTIONS {
            return Err(ExtRuntimeError::Validation(format!(
                "decision request has {} questions, maximum is {MOBIUS_MAX_QUESTIONS}",
                self.questions.len()
            )));
        }
        for (idx, q) in self.questions.iter().enumerate() {
            if q.ids.is_empty() {
                return Err(ExtRuntimeError::Validation(format!(
                    "question {idx}: branch token ids must not be empty"
                )));
            }
            validate_question_options(q.kind, &q.options, idx)?;
        }
        Ok(())
    }

    /// Check every token ID of the state and the questions against the pack's vocabulary.
    pub fn check_vocab(&self, vocab_size: usize) -> Result<()> {
        let check =
            |ids: &[u32], place: &str| match ids.iter().find(|id| **id as usize >= vocab_size) {
                Some(id) => Err(ExtRuntimeError::Validation(format!(
                    "{place}: token ID {id} is outside the vocabulary of {vocab_size}"
                ))),
                None => Ok(()),
            };
        check(&self.state, "state")?;
        for (idx, q) in self.questions.iter().enumerate() {
            check(&q.ids, &format!("question {idx}"))?;
        }
        Ok(())
    }

    /// Total number of input tokens (`S + sum(b_i)`).
    pub fn total_rows(&self) -> usize {
        self.state.len() + self.questions.iter().map(|q| q.ids.len()).sum::<usize>()
    }

    /// Maximum sequence position span (`S + max(b_i)`).
    pub fn max_positions(&self) -> usize {
        self.state.len()
            + self
                .questions
                .iter()
                .map(|q| q.ids.len())
                .max()
                .unwrap_or(0)
    }
}

fn validate_question_options(kind: QuestionType, options: &[String], idx: usize) -> Result<()> {
    let count = options.len();
    match kind {
        QuestionType::Choice => {
            if count == 0 || count > MOBIUS_MAX_OPTIONS {
                return Err(ExtRuntimeError::Validation(format!(
                    "question {idx} (choice): option count {count} outside 1..={MOBIUS_MAX_OPTIONS}"
                )));
            }
        }
        QuestionType::Noul => {
            if count != 2 {
                return Err(ExtRuntimeError::Validation(format!(
                    "question {idx} (noul): expected exactly 2 options (false first, true second), got {count}"
                )));
            }
        }
        QuestionType::Score => {
            if !(MOBIUS_SCORE_MIN_LEVELS..=MOBIUS_SCORE_MAX_LEVELS).contains(&count) {
                return Err(ExtRuntimeError::Validation(format!(
                    "question {idx} (score): expected {MOBIUS_SCORE_MIN_LEVELS} to {MOBIUS_SCORE_MAX_LEVELS} options, got {count}"
                )));
            }
        }
    }
    let mut names = HashSet::with_capacity(options.len());
    for (slot, name) in options.iter().enumerate() {
        if name.trim().is_empty() {
            return Err(ExtRuntimeError::Validation(format!(
                "question {idx}: option {slot} has a blank name"
            )));
        }
        if !names.insert(name.as_str()) {
            return Err(ExtRuntimeError::Validation(format!(
                "question {idx}: option name {name:?} occurs more than once"
            )));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq)]
struct BucketTemperatures {
    b2: Option<f64>,
    b3_4: Option<f64>,
    b5_9: Option<f64>,
    b10_plus: Option<f64>,
    default: Option<f64>,
}

impl BucketTemperatures {
    fn for_options(&self, options: usize) -> f64 {
        // Matches `modeling_mobius.py::_temperature`:
        // `BUCKETS = (("2", 2, 2), ("3-4", 3, 4), ("5-9", 5, 9), ("10+", 10, None))`
        // with fallback to the first bucket (`"2"`) when `options < 2`.
        let bucket = match options {
            0..=2 => self.b2,
            3..=4 => self.b3_4,
            5..=9 => self.b5_9,
            _ => self.b10_plus,
        };
        bucket.or(self.default).unwrap_or(1.0)
    }
}

#[derive(Debug, Clone, PartialEq)]
enum TypeTemperature {
    Scalar(f64),
    Buckets(BucketTemperatures),
}

impl TypeTemperature {
    fn for_options(&self, options: usize) -> f64 {
        match self {
            Self::Scalar(v) => *v,
            Self::Buckets(b) => b.for_options(options),
        }
    }
}

// One value per pack, so its size does not matter.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq)]
enum TemperatureSpec {
    Scalar(f64),
    ByType {
        default: f64,
        choice: Option<TypeTemperature>,
        noul: Option<TypeTemperature>,
        score: Option<TypeTemperature>,
    },
}

/// Validated `decision_config.json` from a `MobiusDecision` pack.
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionConfig {
    temperature: TemperatureSpec,
    /// Logit multiplier, if the file names one.
    multiplier: Option<f64>,
    /// Every soft cap the file names, with its key; `None` inside means "no cap".
    softcaps: Vec<(&'static str, Option<f64>)>,
}

fn require_positive_f64(value: &Value, label: &str) -> Result<f64> {
    let n = value
        .as_f64()
        .ok_or_else(|| ExtRuntimeError::Validation(format!("{label} must be a number")))?;
    if !n.is_finite() || n <= 0.0 {
        return Err(ExtRuntimeError::Validation(format!(
            "{label} must be finite and positive, got {n}"
        )));
    }
    Ok(n)
}

fn parse_type_temperature(value: &Value, label: &str) -> Result<TypeTemperature> {
    match value {
        Value::Number(_) => Ok(TypeTemperature::Scalar(require_positive_f64(value, label)?)),
        Value::Object(map) => {
            let opt = |key: &str| -> Result<Option<f64>> {
                map.get(key)
                    .map(|v| require_positive_f64(v, &format!("{label}.{key}")))
                    .transpose()
            };
            Ok(TypeTemperature::Buckets(BucketTemperatures {
                b2: opt("2")?,
                b3_4: opt("3-4")?,
                b5_9: opt("5-9")?,
                b10_plus: opt("10+")?,
                default: opt("default")?,
            }))
        }
        _ => Err(ExtRuntimeError::Validation(format!(
            "{label} must be a number or bucket object"
        ))),
    }
}

impl DecisionConfig {
    /// Parse and validate `decision_config.json`.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let value: Value = serde_json::from_slice(bytes)
            .map_err(|e| ExtRuntimeError::Validation(format!("decision_config.json: {e}")))?;
        let obj = value.as_object().ok_or_else(|| {
            ExtRuntimeError::Validation("decision_config.json must be a JSON object".into())
        })?;

        let require_str = |key: &str, expected: &str| -> Result<()> {
            let got = obj.get(key).and_then(Value::as_str).ok_or_else(|| {
                ExtRuntimeError::Validation(format!(
                    "decision_config.json missing string field '{key}'"
                ))
            })?;
            if got != expected {
                return Err(ExtRuntimeError::Validation(format!(
                    "decision_config.json '{key}' is {got:?}, expected {expected:?}"
                )));
            }
            Ok(())
        };
        require_str("format_id", MOBIUS_FORMAT_ID)?;
        require_str("mode", MOBIUS_MODE)?;
        require_str("base_family", MOBIUS_BASE_FAMILY)?;

        if let Some(v) = obj.get("max_options").filter(|v| !v.is_null())
            && v.as_u64() != Some(MOBIUS_MAX_OPTIONS as u64)
        {
            return Err(ExtRuntimeError::Validation(format!(
                "decision_config.json 'max_options' must be {MOBIUS_MAX_OPTIONS}, got {v}"
            )));
        }
        if let Some(v) = obj.get("readout_dtype").filter(|v| !v.is_null())
            && v.as_str() != Some("float32")
        {
            return Err(ExtRuntimeError::Validation(format!(
                "decision_config.json 'readout_dtype' must be \"float32\", got {v}"
            )));
        }

        let temperature = match obj.get("temperature") {
            None | Some(Value::Null) => TemperatureSpec::Scalar(1.0),
            Some(v @ Value::Number(_)) => {
                TemperatureSpec::Scalar(require_positive_f64(v, "decision_config.temperature")?)
            }
            Some(Value::Object(map)) => {
                let default = match map.get("default") {
                    None => 1.0,
                    Some(v) => require_positive_f64(v, "decision_config.temperature.default")?,
                };
                let parse_kind = |k: &str| -> Result<Option<TypeTemperature>> {
                    map.get(k)
                        .map(|v| {
                            parse_type_temperature(v, &format!("decision_config.temperature.{k}"))
                        })
                        .transpose()
                };
                TemperatureSpec::ByType {
                    default,
                    choice: parse_kind("choice")?,
                    noul: parse_kind("noul")?,
                    score: parse_kind("score")?,
                }
            }
            Some(_) => {
                return Err(ExtRuntimeError::Validation(
                    "decision_config.json 'temperature' must be null, a number, or an object"
                        .into(),
                ));
            }
        };

        let cap = |v: &Value, label: &str| -> Result<Option<f64>> {
            if v.is_null() {
                Ok(None)
            } else {
                require_positive_f64(v, &format!("decision_config.{label}")).map(Some)
            }
        };
        let mut multiplier = None;
        let mut softcaps = Vec::new();
        if let Some(v) = obj.get("final_logit_softcap") {
            softcaps.push(("final_logit_softcap", cap(v, "final_logit_softcap")?));
        }
        match obj.get("logit_transform") {
            None | Some(Value::Null) => {}
            Some(Value::Object(map)) => {
                if let Some(key) = map.keys().find(|k| *k != "multiplier" && *k != "softcap") {
                    return Err(ExtRuntimeError::Validation(format!(
                        "decision_config.json 'logit_transform' has the unknown key {key:?}"
                    )));
                }
                if let Some(v) = map.get("multiplier").filter(|v| !v.is_null()) {
                    multiplier = Some(require_positive_f64(
                        v,
                        "decision_config.logit_transform.multiplier",
                    )?);
                }
                if let Some(v) = map.get("softcap") {
                    softcaps.push((
                        "logit_transform.softcap",
                        cap(v, "logit_transform.softcap")?,
                    ));
                }
            }
            Some(_) => {
                return Err(ExtRuntimeError::Validation(
                    "decision_config.json 'logit_transform' must be null or an object".into(),
                ));
            }
        }

        Ok(Self {
            temperature,
            multiplier,
            softcaps,
        })
    }

    /// Refuse a pack whose logit transform here differs from the one in `config.json`, which is
    /// the one the runner applies.
    pub fn check_logit_transform(
        &self,
        output_multiplier: Option<f32>,
        final_logit_softcapping: Option<f32>,
    ) -> Result<()> {
        let applied = output_multiplier.unwrap_or(1.0);
        if let Some(m) = self.multiplier
            && m as f32 != applied
        {
            return Err(ExtRuntimeError::Validation(format!(
                "decision_config.json 'logit_transform.multiplier' is {m}, config.json has {applied}"
            )));
        }
        for (key, cap) in &self.softcaps {
            if cap.map(|v| v as f32) != final_logit_softcapping {
                return Err(ExtRuntimeError::Validation(format!(
                    "decision_config.json '{key}' is {cap:?}, config.json has {final_logit_softcapping:?}"
                )));
            }
        }
        Ok(())
    }

    /// Temperature for a question of `kind` with `options` valid codes, matching
    /// `modeling_mobius.py::_temperature`.
    pub fn temperature(&self, kind: QuestionType, options: usize) -> f64 {
        match &self.temperature {
            TemperatureSpec::Scalar(v) => *v,
            TemperatureSpec::ByType {
                default,
                choice,
                noul,
                score,
            } => {
                let entry = match kind {
                    QuestionType::Choice => choice.as_ref(),
                    QuestionType::Noul => noul.as_ref(),
                    QuestionType::Score => score.as_ref(),
                };
                match entry {
                    Some(t) => t.for_options(options),
                    None => *default,
                }
            }
        }
    }
}

/// Map serialized as a JSON object preserving insertion order.
#[derive(Debug, Clone, PartialEq)]
pub struct OrderedMap<V>(pub Vec<(String, V)>);

impl<V: Serialize> Serialize for OrderedMap<V> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (k, v) in &self.0 {
            map.serialize_entry(k, v)?;
        }
        map.end()
    }
}

/// Publisher answer object matching `modeling_mobius.py::answer`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum MobiusAnswer {
    Choice {
        choice: String,
        confidence: f64,
        probabilities: OrderedMap<f64>,
    },
    Noul {
        noul: f64,
    },
    Score {
        score: f64,
        confidence: f64,
        legend: OrderedMap<String>,
        probabilities: OrderedMap<f64>,
    },
}

/// Compute softmax over `logits[..count] / temperature` in deterministic binary64 arithmetic.
pub fn softmax_f64(logits: &[f32], count: usize, temperature: f64) -> Result<Vec<f64>> {
    if count == 0 || count > logits.len() {
        return Err(ExtRuntimeError::Validation(format!(
            "softmax option count {count} outside 1..={}",
            logits.len()
        )));
    }
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(ExtRuntimeError::Validation(format!(
            "softmax temperature must be finite and positive, got {temperature}"
        )));
    }
    let mut scaled = Vec::with_capacity(count);
    let mut max_v = f64::NEG_INFINITY;
    for (i, &lv) in logits[..count].iter().enumerate() {
        if !lv.is_finite() {
            return Err(ExtRuntimeError::Validation(format!(
                "non-finite readout logit at code {i}: {lv}"
            )));
        }
        let s = f64::from(lv) / temperature;
        if !s.is_finite() {
            return Err(ExtRuntimeError::Validation(format!(
                "non-finite scaled logit at code {i}: {s}"
            )));
        }
        if s > max_v {
            max_v = s;
        }
        scaled.push(s);
    }
    let mut exps = Vec::with_capacity(count);
    let mut sum = 0.0f64;
    for s in scaled {
        let e = portable_exp_f64(s - max_v);
        sum += e;
        exps.push(e);
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Err(ExtRuntimeError::Validation(format!(
            "invalid softmax normalizer: {sum}"
        )));
    }
    for e in &mut exps {
        *e /= sum;
    }
    Ok(exps)
}

/// `modeling_mobius.py::choice_confidence`: `(p_max - 1/n) / (1 - 1/n)` clamped to `[0, +inf)`
/// (returns `1.0` for `n == 1`).
pub fn choice_confidence(probs: &[f64]) -> f64 {
    let n = probs.len();
    if n <= 1 {
        return 1.0;
    }
    let p_max = probs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let inv_n = 1.0 / (n as f64);
    ((p_max - inv_n) / (1.0 - inv_n)).max(0.0)
}

/// `modeling_mobius.py::score_confidence`: `max(0, 1 - sum_i p_i |i - m| / MAD_unif)` where `m`
/// is the first most-likely level and `MAD_unif = sum_i |i - (n - 1) / 2| / n`.
pub fn score_confidence(probs: &[f64]) -> f64 {
    let n = probs.len();
    if n <= 1 {
        return 1.0;
    }
    let mut m = 0usize;
    for i in 1..n {
        if probs[i] > probs[m] {
            m = i;
        }
    }
    let center = ((n - 1) as f64) / 2.0;
    let mad = (0..n).map(|i| ((i as f64) - center).abs()).sum::<f64>() / (n as f64);
    let dist: f64 = probs
        .iter()
        .enumerate()
        .map(|(i, &p)| p * ((i as f64) - (m as f64)).abs())
        .sum();
    (1.0 - dist / mad).max(0.0)
}

/// Probability-weighted expected zero-based level (`mobius_answers.py::expected_level`).
pub fn expected_score(probs: &[f64]) -> f64 {
    probs.iter().enumerate().map(|(i, &p)| (i as f64) * p).sum()
}

/// Turn one question's raw readout logits (`[>= count]`) into the publisher's answer object.
pub fn answer_from_logits(
    logits_row: &[f32],
    question: &MobiusQuestion,
    decision: &DecisionConfig,
) -> Result<MobiusAnswer> {
    let count = question.options.len();
    validate_question_options(question.kind, &question.options, 0)?;
    if logits_row.len() < count {
        return Err(ExtRuntimeError::Validation(format!(
            "logits row length {} is smaller than option count {count}",
            logits_row.len()
        )));
    }
    let temp = decision.temperature(question.kind, count);
    let probs = softmax_f64(logits_row, count, temp)?;
    Ok(match question.kind {
        QuestionType::Noul => MobiusAnswer::Noul { noul: probs[1] },
        QuestionType::Choice => {
            let mut best = 0usize;
            for i in 1..count {
                if probs[i] > probs[best] {
                    best = i;
                }
            }
            let confidence = choice_confidence(&probs);
            let probabilities = OrderedMap(
                question
                    .options
                    .iter()
                    .cloned()
                    .zip(probs)
                    .collect::<Vec<_>>(),
            );
            MobiusAnswer::Choice {
                choice: question.options[best].clone(),
                confidence,
                probabilities,
            }
        }
        QuestionType::Score => {
            let score = expected_score(&probs);
            let confidence = score_confidence(&probs);
            let legend = OrderedMap(
                question
                    .options
                    .iter()
                    .enumerate()
                    .map(|(i, label)| (i.to_string(), label.clone()))
                    .collect(),
            );
            let probabilities = OrderedMap(
                probs
                    .into_iter()
                    .enumerate()
                    .map(|(i, p)| (i.to_string(), p))
                    .collect(),
            );
            MobiusAnswer::Score {
                score,
                confidence,
                legend,
                probabilities,
            }
        }
    })
}

/// Turn a flat `[N, 255]` logit matrix into ordered publisher answer objects.
pub fn answers_from_logits(
    logits: &[f32],
    request: &MobiusRequest,
    decision: &DecisionConfig,
) -> Result<Vec<MobiusAnswer>> {
    request.validate()?;
    let (rows, rem) = logits.as_chunks::<MOBIUS_MAX_OPTIONS>();
    if !rem.is_empty() || rows.len() != request.questions.len() {
        return Err(ExtRuntimeError::Validation(format!(
            "expected {} logits ({} x {MOBIUS_MAX_OPTIONS}), got {}",
            request.questions.len() * MOBIUS_MAX_OPTIONS,
            request.questions.len(),
            logits.len()
        )));
    }
    rows.iter()
        .zip(&request.questions)
        .map(|(row, q)| answer_from_logits(row, q, decision))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn published_decision_config() -> DecisionConfig {
        let raw = json!({
            "format_id": "d4-code-readout-v1",
            "mode": "prefix_bidir",
            "base_family": "muse_glimmer",
            "max_options": 255,
            "readout_dtype": "float32",
            "temperature": {
                "default": 1.0,
                "choice": {
                    "2": 0.849276978701034,
                    "3-4": 0.9590221894622855,
                    "5-9": 1.0732489466098711,
                    "10+": 1.6380208144819985
                },
                "noul": 0.873787451868702,
                "score": 1.0,
                "fitted_on": null
            }
        });
        DecisionConfig::from_json_bytes(raw.to_string().as_bytes()).unwrap()
    }

    #[test]
    fn decision_config_temperature_matches_publisher_buckets() {
        // serde_json may round the last bit of a parsed number differently.
        let near = |got: f64, want: f64| assert!((got - want).abs() < 1e-14, "{got} != {want}");
        let cfg = published_decision_config();
        near(cfg.temperature(QuestionType::Choice, 1), 0.849276978701034);
        near(cfg.temperature(QuestionType::Choice, 2), 0.849276978701034);
        near(cfg.temperature(QuestionType::Choice, 3), 0.9590221894622855);
        near(cfg.temperature(QuestionType::Choice, 4), 0.9590221894622855);
        near(cfg.temperature(QuestionType::Choice, 5), 1.0732489466098711);
        near(cfg.temperature(QuestionType::Choice, 9), 1.0732489466098711);
        near(
            cfg.temperature(QuestionType::Choice, 10),
            1.6380208144819985,
        );
        near(
            cfg.temperature(QuestionType::Choice, 255),
            1.6380208144819985,
        );
        near(cfg.temperature(QuestionType::Noul, 2), 0.873787451868702);
        near(cfg.temperature(QuestionType::Score, 5), 1.0);

        let scalar = DecisionConfig::from_json_bytes(
            json!({
                "format_id": "d4-code-readout-v1",
                "mode": "prefix_bidir",
                "base_family": "muse_glimmer",
                "temperature": 1.25
            })
            .to_string()
            .as_bytes(),
        )
        .unwrap();
        near(scalar.temperature(QuestionType::Choice, 4), 1.25);
        near(scalar.temperature(QuestionType::Noul, 2), 1.25);

        let absent = DecisionConfig::from_json_bytes(
            json!({
                "format_id": "d4-code-readout-v1",
                "mode": "prefix_bidir",
                "base_family": "muse_glimmer"
            })
            .to_string()
            .as_bytes(),
        )
        .unwrap();
        near(absent.temperature(QuestionType::Score, 3), 1.0);
    }

    #[test]
    fn decision_config_refuses_wrong_header_or_temperature() {
        for bad in [
            json!({"format_id": "other", "mode": "prefix_bidir", "base_family": "muse_glimmer"}),
            json!({"format_id": "d4-code-readout-v1", "mode": "causal", "base_family": "muse_glimmer"}),
            json!({"format_id": "d4-code-readout-v1", "mode": "prefix_bidir", "base_family": "gemma4"}),
            json!({"format_id": "d4-code-readout-v1", "mode": "prefix_bidir", "base_family": "muse_glimmer", "max_options": 128}),
            json!({"format_id": "d4-code-readout-v1", "mode": "prefix_bidir", "base_family": "muse_glimmer", "readout_dtype": "bfloat16"}),
            json!({"format_id": "d4-code-readout-v1", "mode": "prefix_bidir", "base_family": "muse_glimmer", "temperature": 0.0}),
            json!({"format_id": "d4-code-readout-v1", "mode": "prefix_bidir", "base_family": "muse_glimmer", "temperature": {"noul": -1.0}}),
        ] {
            assert!(
                DecisionConfig::from_json_bytes(bad.to_string().as_bytes()).is_err(),
                "should refuse {bad}"
            );
        }
    }

    #[test]
    fn logit_transform_must_match_the_model_config() {
        let cfg = |extra: Value| {
            let mut raw = json!({"format_id": "d4-code-readout-v1", "mode": "prefix_bidir", "base_family": "muse_glimmer"});
            raw.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            DecisionConfig::from_json_bytes(raw.to_string().as_bytes())
        };
        let mult = 0.196_116_135_138_184_04_f64;
        let applied = (Some(mult as f32), Some(20.0f32));
        let same = json!({"final_logit_softcap": 20.0, "logit_transform": {"multiplier": mult, "softcap": 20.0}});
        assert!(
            cfg(same)
                .unwrap()
                .check_logit_transform(applied.0, applied.1)
                .is_ok()
        );
        assert!(
            cfg(json!({}))
                .unwrap()
                .check_logit_transform(applied.0, applied.1)
                .is_ok()
        );
        for (other, key) in [
            (json!({"final_logit_softcap": 30.0}), "final_logit_softcap"),
            (json!({"final_logit_softcap": null}), "final_logit_softcap"),
            (
                json!({"logit_transform": {"multiplier": 0.5}}),
                "multiplier",
            ),
            (
                json!({"logit_transform": {"softcap": 30.0}}),
                "logit_transform.softcap",
            ),
        ] {
            let err = cfg(other)
                .unwrap()
                .check_logit_transform(applied.0, applied.1)
                .unwrap_err()
                .to_string();
            assert!(err.contains(key), "{err}");
        }
        assert!(cfg(json!({"logit_transform": {"offset": 1.0}})).is_err());
    }

    #[test]
    fn request_refuses_blank_and_repeated_option_names_and_unknown_tokens() {
        let request = |kind: &str, options: Value| {
            let raw = json!({"state": [1], "questions": [
                {"type": "choice", "ids": [2], "options": ["a", "b"]},
                {"type": kind, "ids": [3], "options": options}
            ]});
            MobiusRequest::from_json_bytes(raw.to_string().as_bytes())
        };
        for kind in ["choice", "score"] {
            let err = request(kind, json!(["a", "b", "a"]))
                .unwrap_err()
                .to_string();
            assert!(err.contains("question 1") && err.contains("\"a\""), "{err}");
            let err = request(kind, json!(["a", "  "])).unwrap_err().to_string();
            assert!(
                err.contains("question 1") && err.contains("option 1"),
                "{err}"
            );
        }
        let good = request("choice", json!(["a", "b"])).unwrap();
        assert!(good.check_vocab(4).is_ok());
        let err = good.check_vocab(3).unwrap_err().to_string();
        assert!(
            err.contains("question 1") && err.contains("token ID 3"),
            "{err}"
        );
        assert!(
            good.check_vocab(1)
                .unwrap_err()
                .to_string()
                .contains("state")
        );
    }

    #[test]
    fn answers_match_publisher_formulas_and_json_shape() {
        let cfg = published_decision_config();

        // Choice: tie picks first option; single option has confidence 1.0.
        let q_tie = MobiusQuestion {
            kind: QuestionType::Choice,
            ids: vec![1u32],
            options: vec!["first".into(), "second".into(), "third".into()],
        };
        let mut row = [MOBIUS_NEG_INF; MOBIUS_MAX_OPTIONS];
        row[0] = 2.0;
        row[1] = 2.0;
        row[2] = -1.0;
        let ans = answer_from_logits(&row, &q_tie, &cfg).unwrap();
        let val = serde_json::to_value(&ans).unwrap();
        assert_eq!(val["type"], "choice");
        assert_eq!(val["choice"], "first");
        let p0 = val["probabilities"]["first"].as_f64().unwrap();
        let p1 = val["probabilities"]["second"].as_f64().unwrap();
        let p2 = val["probabilities"]["third"].as_f64().unwrap();
        assert!((p0 - p1).abs() < 1e-12);
        assert!((p0 + p1 + p2 - 1.0).abs() < 1e-12);
        let expected_conf = ((p0 - 1.0 / 3.0) / (1.0 - 1.0 / 3.0)).max(0.0);
        assert!((val["confidence"].as_f64().unwrap() - expected_conf).abs() < 1e-12);

        let q_one = MobiusQuestion {
            kind: QuestionType::Choice,
            ids: vec![1u32],
            options: vec!["only".into()],
        };
        let ans_one = answer_from_logits(&[3.5f32], &q_one, &cfg).unwrap();
        let v_one = serde_json::to_value(&ans_one).unwrap();
        assert_eq!(v_one["confidence"].as_f64().unwrap(), 1.0);
        assert_eq!(v_one["probabilities"]["only"].as_f64().unwrap(), 1.0);

        // Noul: false at index 0, true at index 1 -> returns P(index 1).
        let q_noul = MobiusQuestion {
            kind: QuestionType::Noul,
            ids: vec![2u32],
            options: vec!["no".into(), "yes".into()],
        };
        let ans_noul = answer_from_logits(&[-0.5f32, 1.5f32], &q_noul, &cfg).unwrap();
        let v_noul = serde_json::to_value(&ans_noul).unwrap();
        assert_eq!(v_noul["type"], "noul");
        let t_noul = 0.873787451868702_f64;
        let want_p_yes = 1.0 / (1.0 + ((-0.5_f64 - 1.5_f64) / t_noul).exp());
        assert!((v_noul["noul"].as_f64().unwrap() - want_p_yes).abs() < 1e-12);

        // Score: expected level and MAD-based confidence from modeling_mobius.py.
        let q_score = MobiusQuestion {
            kind: QuestionType::Score,
            ids: vec![3u32],
            options: vec!["low".into(), "mid".into(), "high".into()],
        };
        let ans_score = answer_from_logits(&[0.0f32, 1.0f32, 2.0f32], &q_score, &cfg).unwrap();
        let v_score = serde_json::to_value(&ans_score).unwrap();
        assert_eq!(v_score["type"], "score");
        assert_eq!(
            v_score["legend"],
            json!({"0": "low", "1": "mid", "2": "high"})
        );
        let ps = softmax_f64(&[0.0f32, 1.0f32, 2.0f32], 3, 1.0).unwrap();
        let want_score = ps[1] + 2.0 * ps[2];
        // n=3: m=2, center=1, MAD_unif = (1 + 0 + 1) / 3 = 2/3, dist = p0*2 + p1*1.
        let want_conf = (1.0 - (2.0 * ps[0] + ps[1]) / (2.0 / 3.0)).max(0.0);
        assert!((v_score["score"].as_f64().unwrap() - want_score).abs() < 1e-12);
        assert!((v_score["confidence"].as_f64().unwrap() - want_conf).abs() < 1e-12);
    }

    #[test]
    fn request_validation_refuses_bad_shapes() {
        assert!(
            MobiusRequest::from_json_bytes(
                br#"{"state": [], "questions": [{"type": "noul", "ids": [1], "options": ["no", "yes"]}]}"#
            )
            .is_err()
        );
        assert!(MobiusRequest::from_json_bytes(br#"{"state": [1], "questions": []}"#).is_err());
        assert!(
            MobiusRequest::from_json_bytes(
                br#"{"state": [1], "questions": [{"type": "noul", "ids": [], "options": ["no", "yes"]}]}"#
            )
            .is_err()
        );
        assert!(
            MobiusRequest::from_json_bytes(
                br#"{"state": [1], "questions": [{"type": "noul", "ids": [2], "options": ["only"]}]}"#
            )
            .is_err()
        );
        assert!(
            MobiusRequest::from_json_bytes(
                br#"{"state": [1], "questions": [{"type": "score", "ids": [2], "options": ["one"]}]}"#
            )
            .is_err()
        );
        let too_many_questions = MobiusRequest {
            state: vec![1u32],
            questions: (0..129)
                .map(|_| MobiusQuestion {
                    kind: QuestionType::Noul,
                    ids: vec![2u32],
                    options: vec!["no".into(), "yes".into()],
                })
                .collect(),
        };
        assert!(too_many_questions.validate().is_err());
        let too_many_options = MobiusRequest {
            state: vec![1u32],
            questions: vec![MobiusQuestion {
                kind: QuestionType::Choice,
                ids: vec![2u32],
                options: (0..256).map(|i| format!("o{i}")).collect(),
            }],
        };
        assert!(too_many_options.validate().is_err());
    }
}
