// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

// pack-llm accepts one user message and always opens an assistant turn. Each renderer
// implements that part of the model template. The template digest lets packs declare
// their source explicitly without requiring a template interpreter at run time.

use npu40_rt::SimpleTokenizer;
use serde_json::Value;

use crate::archive::{N40PackArchive, hex_encode, sha256_bytes};
use crate::error::{ExtRuntimeError, Result};
use crate::pack_llm::{Gemma4Thinking, format_gemma4_chat};
use crate::pack_qwen::{
    current_iso_date, current_llama3_chat_date, format_llama3_chat_prompt_with_date,
    format_muse_glimmer_chat_prompt, format_qwen_chat_prompt, format_qwen25_chat_prompt,
};
use crate::schema::{ArchFamily, XyloArch};

/// Reasoning effort level for chat templates that support it (Muse Glimmer).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReasoningEffort {
    Low,
    Medium,
    High,
    #[default]
    Xhigh,
}

impl ReasoningEffort {
    /// Numeric strength value written by the Muse Glimmer chat template.
    pub(crate) const fn muse_glimmer_strength(self) -> u16 {
        match self {
            Self::Low => 8,
            Self::Medium => 32,
            Self::High => 256,
            Self::Xhigh => 512,
        }
    }
}

/// SHA-256 of `chat_template.jinja` in `zai-org/GLM-4.7-Flash`.
const GLM4_MOE_LITE_CHAT_TEMPLATE_SHA256: &str =
    "d63ad536c3c81880043e22ec7fd08db42b4d8fb7c89c7138bc562bfa25281375";

/// SHA-256 of `chat_template.jinja` for Qwen3-30B-A3B-Instruct-2507 (never thinks).
const QWEN3_MOE_2507_CHAT_TEMPLATE_SHA256: &str =
    "64f85b198065d0fba2a81f37e10ed68161ce2c19a754c7100e67e0ca2ee9c326";

/// SHA-256 of `chat_template.jinja` for Qwen3-Coder-30B-A3B-Instruct (never thinks).
const QWEN3_MOE_CODER_CHAT_TEMPLATE_SHA256: &str =
    "5a38bfa05833266240066aedc497decc9b00cc0d3e3b8cceea98cf530196ab06";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChatTemplate {
    Qwen25,
    Qwen3,
    Qwen35,
    Qwen38,
    Qwen4,
    Llama3 {
        local_date: bool,
    },
    Granite42,
    Nanbeige43,
    Lfm25 {
        open_thought: bool,
    },
    Lfm3,
    MiMo,
    MiniCpm5 {
        default_open: bool,
    },
    Ax31,
    Gemma4 {
        default_stub: bool,
    },
    Raon,
    NemotronH,
    MuseGlimmer,
    /// Mistral-7B-Instruct-v0.3: `[INST]` without a system prompt.
    MistralV3,
    /// OpenAI Harmony with the default system message of gpt-oss and today's date.
    Harmony,
    /// GLM-4.7-Flash (`glm4_moe_lite`) template with `[gMASK]<sop>` and thinking enabled by default.
    Glm4MoELite,
    /// Inkling-2: a system message with the thinking effort, then the user message. The model writes
    /// its own message header, so nothing follows the user message.
    Inkling2,
    /// Plain ChatML without a thought block (Qwen3-MoE Instruct-2507/Coder, and unknown Llama packs).
    ChatMl,
}

/// The template that `--chat` uses for a pack.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ChatPrompt {
    pub(crate) template: ChatTemplate,
    /// Set when the model is unknown, so that the general prompt of its family is used.
    pub(crate) note: Option<String>,
}

impl ChatPrompt {
    /// Refuse turning thinking on when the model's own template is unknown.
    pub(crate) fn check_thinking(&self, thought_stub: Option<bool>) -> Result<()> {
        if self.note.is_some() && thought_stub == Some(false) {
            return Err(ExtRuntimeError::Validation(format!(
                "the model's chat template is unknown, so thinking cannot be turned on. {PROMPT_ADVICE}"
            )));
        }
        Ok(())
    }

    /// Refuse setting reasoning effort when the model's template has no such setting
    /// or its own template is unknown.
    pub(crate) fn check_reasoning_effort(
        &self,
        reasoning_effort: Option<ReasoningEffort>,
    ) -> Result<()> {
        if reasoning_effort.is_none() {
            return Ok(());
        }
        if self.template != ChatTemplate::MuseGlimmer {
            return Err(ExtRuntimeError::Validation(format!(
                "this model's chat template has no reasoning effort setting. {PROMPT_ADVICE}"
            )));
        }
        if self.note.is_some() {
            return Err(ExtRuntimeError::Validation(format!(
                "the model's chat template is unknown, so reasoning effort cannot be set. {PROMPT_ADVICE}"
            )));
        }
        Ok(())
    }

    /// A known template writes its own start token. The general prompt of a family leaves it to
    /// the tokenizer.
    pub(crate) fn encode(&self, tok: &SimpleTokenizer, text: &str) -> Result<Vec<u32>> {
        let own_start = self.note.is_none()
            || matches!(
                self.template,
                ChatTemplate::NemotronH
                    | ChatTemplate::MuseGlimmer
                    | ChatTemplate::Glm4MoELite
                    | ChatTemplate::Inkling2
            );
        let ids = if own_start {
            tok.encode_no_bos(text)
        } else {
            tok.encode(text)
        };
        ids.map_err(|err| ExtRuntimeError::Validation(err.to_string()))
    }
}

/// The error says why `--chat` cannot be used and what to do instead.
pub(crate) type PackChatTemplate = std::result::Result<ChatPrompt, String>;

const PROMPT_ADVICE: &str =
    "Drop --chat and pass a fully formatted prompt with --prompt, or use --prompt-ids";

const BASE_MODEL: &str = "the pack has no chat template and no end-of-turn stop, like a base model. Drop --chat to run the prompt as plain text";

fn read_json(reader: &N40PackArchive, name: &str) -> Result<Option<Value>> {
    if reader.manifest().find_entry(name).is_none() {
        return Ok(None);
    }
    let bytes = reader.read_entry(name)?;
    let value: Value = serde_json::from_slice(&bytes)
        .map_err(|err| ExtRuntimeError::Validation(format!("{name}: {err}")))?;
    if !value.is_object() {
        return Err(ExtRuntimeError::Validation(format!(
            "{name} must be an object"
        )));
    }
    Ok(Some(value))
}

fn tokenizer_config_template(config: &Value) -> Result<Option<&str>> {
    let template = &config["chat_template"];
    if template.is_null() {
        return Ok(None);
    }
    let default = template.as_str().or_else(|| {
        template
            .as_array()?
            .iter()
            .find(|entry| entry["name"] == "default")?["template"]
            .as_str()
    });
    default.map(Some).ok_or_else(|| {
        ExtRuntimeError::Validation("tokenizer_config.json has no default chat template".into())
    })
}

fn text_config(config: &Value) -> &Value {
    config
        .get("text_config")
        .filter(|value| value.is_object())
        .unwrap_or(config)
}

/// Llama 3.2 scales RoPE by 32 and puts the current date in its prompt; Llama 3.1 scales by 8.
fn llama3_uses_local_date(text: &Value) -> bool {
    ["rope_scaling", "rope_parameters"].iter().any(|key| {
        text[*key]["factor"]
            .as_f64()
            .is_some_and(|factor| factor >= 16.0)
    })
}

fn model_name(arch: &XyloArch, config: &Value) -> String {
    // The same order as the name the runner reports (`QwenLlamaPackConfig::from_pack`).
    arch.model_name
        .as_deref()
        .or_else(|| config["_name_or_path"].as_str())
        .or_else(|| config["model_name"].as_str())
        .unwrap_or_default()
        .rsplit('/')
        .next()
        .unwrap_or_default()
        // A download folder is often called ORG__MODEL.
        .rsplit("__")
        .next()
        .unwrap_or_default()
        .to_ascii_lowercase()
}

/// Only the tokenizer tells Llama 3 from other Llama models of unknown name. A pack without one
/// keeps the Llama 3 text, which its caller has to encode.
fn has_llama3_header(reader: &N40PackArchive) -> Result<bool> {
    if reader.manifest().find_entry("tokenizer.json").is_none() {
        return Ok(true);
    }
    let bytes = reader.read_entry("tokenizer.json")?;
    let tok = SimpleTokenizer::from_hf_bytes(&bytes)
        .map_err(|err| ExtRuntimeError::Validation(format!("tokenizer.json: {err}")))?;
    Ok(tok.token_id("<|start_header_id|>").is_some())
}

impl ChatTemplate {
    pub(crate) fn for_pack(reader: &N40PackArchive) -> PackChatTemplate {
        let advise = |err: ExtRuntimeError| format!("{err}. {PROMPT_ADVICE}");
        let Some(arch) = reader.xylo_ext().xylo_arch.as_ref() else {
            return Err(format!("the pack names no model family. {PROMPT_ADVICE}"));
        };
        if arch.family == ArchFamily::MobiusDecision {
            return Err(
                "MobiusDecision packs are decision models and do not support chat generation; use `npu40-rt decide` instead"
                    .to_owned(),
            );
        }
        let reason = match Self::known(reader, arch) {
            Ok(Some(template)) => {
                return Ok(ChatPrompt {
                    template,
                    note: None,
                });
            }
            Ok(None) => "no known template for the model in the pack manifest".to_owned(),
            Err(ExtRuntimeError::Validation(reason)) => reason,
            Err(err) => return Err(advise(err)),
        };
        if arch.family == ArchFamily::Qwen35MoE {
            return Err(format!("{reason}. {PROMPT_ADVICE}"));
        }
        let template = Self::for_family(reader, arch)
            .map_err(advise)?
            .ok_or(BASE_MODEL)?;
        Ok(ChatPrompt {
            template,
            note: Some(format!(
                "{reason}; --chat uses the general prompt of the model family, which can differ from the model's own. {PROMPT_ADVICE}, to use the model's own"
            )),
        })
    }

    pub(crate) fn require(prompt: &PackChatTemplate) -> Result<&ChatPrompt> {
        prompt.as_ref().map_err(|reason| {
            ExtRuntimeError::Validation(format!("unsupported chat template: {reason}"))
        })
    }

    /// The pack's template, or the general one where `--chat` is refused.
    pub(crate) fn or_general(prompt: &PackChatTemplate, family: ArchFamily) -> Self {
        match prompt {
            Ok(prompt) => prompt.template,
            Err(_) => Self::general(family),
        }
    }

    /// The template text that the pack declares, and where.
    fn declared(
        reader: &N40PackArchive,
        arch: &XyloArch,
    ) -> Result<Option<(String, &'static str)>> {
        let file = "chat_template.jinja";
        if reader.manifest().find_entry(file).is_some() {
            let text = String::from_utf8(reader.read_entry(file)?)
                .map_err(|err| ExtRuntimeError::Validation(format!("{file}: {err}")))?;
            return Ok(Some((text, file)));
        }
        let file = "tokenizer_config.json";
        if let Some(config) = read_json(reader, file)?
            && let Some(text) = tokenizer_config_template(&config)?
        {
            return Ok(Some((text.to_owned(), file)));
        }
        let text = arch.chat_template.clone();
        Ok(text.map(|text| (text, "xylo_arch.chat_template")))
    }

    /// The model's own template, from the digest of the template in the pack or from the name.
    fn known(reader: &N40PackArchive, arch: &XyloArch) -> Result<Option<Self>> {
        if let Some((text, source)) = Self::declared(reader, arch)? {
            let digest = hex_encode(&sha256_bytes(text.as_bytes()));
            return Self::from_digest(&digest).map(Some).ok_or_else(|| {
                ExtRuntimeError::Validation(format!(
                    "{source} declares a template this runtime does not recognize"
                ))
            });
        }
        if matches!(arch.family, ArchFamily::Gemma4 | ArchFamily::Gemma4MoE) {
            return Self::gemma4(reader, arch);
        }
        let config = read_json(reader, "config.json")?.unwrap_or_default();
        Self::from_model(arch, &config, || has_llama3_header(reader))
    }

    /// Gemma 4 instruction-tuned packs stop at the end of a turn (token 106), also the older ones
    /// that omit the template file. Base packs do not, and have no chat template.
    fn gemma4(reader: &N40PackArchive, arch: &XyloArch) -> Result<Option<Self>> {
        let g4_cfg = read_json(reader, "gemma4_config.json")?.unwrap_or_default();
        // Only the MoE model is packed with the original's own configs; a dense pack is judged by
        // `gemma4_config.json` alone.
        let moe = arch.family == ArchFamily::Gemma4MoE;
        let (hf_cfg, gen_cfg) = if moe {
            (
                read_json(reader, "config.json")?.unwrap_or_default(),
                read_json(reader, "generation_config.json")
                    .ok()
                    .flatten()
                    .unwrap_or_default(),
            )
        } else {
            Default::default()
        };
        let hf_text = text_config(&hf_cfg);
        let has_eos_106 = |val: &Value| {
            val.as_u64() == Some(106)
                || val
                    .as_array()
                    .is_some_and(|ids| ids.contains(&Value::from(106)))
        };
        let stops_at_turn_end = arch.eos_token_ids.contains(&106)
            || g4_cfg["eos_token_ids"]
                .as_array()
                .is_some_and(|ids| ids.contains(&Value::from(106)))
            || moe
                && [
                    &g4_cfg["eos_token_id"],
                    &hf_cfg["eos_token_id"],
                    &hf_text["eos_token_id"],
                    &gen_cfg["eos_token_id"],
                ]
                .into_iter()
                .any(has_eos_106);
        // `known` handled the templates it recognizes, so a declared one is an unknown revision.
        let declares_template = !matches!(Self::declared(reader, arch), Ok(None));
        let ple_dim = g4_cfg["hidden_size_per_layer_input"]
            .as_u64()
            .or_else(|| hf_text["hidden_size_per_layer_input"].as_u64())
            .unwrap_or_default();
        Ok(
            (stops_at_turn_end || declares_template).then_some(Self::Gemma4 {
                default_stub: ple_dim == 0,
            }),
        )
    }

    /// The general prompt of the model family. `None` for a base model without a chat template.
    fn for_family(reader: &N40PackArchive, arch: &XyloArch) -> Result<Option<Self>> {
        Ok(Some(match arch.family {
            ArchFamily::Gemma4 | ArchFamily::Gemma4MoE => return Self::gemma4(reader, arch),
            ArchFamily::Llama3 if has_llama3_header(reader)? => {
                let config = read_json(reader, "config.json")?.unwrap_or_default();
                let template = Self::declared(reader, arch).ok().flatten();
                let template = template.map_or(String::new(), |(text, _)| text);
                let name = model_name(arch, &config);
                let named = |minor: char| {
                    ["3.", "llama3", "llama-3", "llama_3", "llama3_", "llama3-"]
                        .iter()
                        .any(|start| name.contains(&format!("{start}{minor}")))
                };
                // From the template's own date, then the version in the name, then the RoPE factor.
                let local_date = template.contains("strftime_now")
                    || !template.contains("26 Jul 2024")
                        && (named('2')
                            || !named('1') && llama3_uses_local_date(text_config(&config)));
                Self::Llama3 { local_date }
            }
            family => Self::general(family),
        }))
    }

    /// The general prompt of a family, for library callers that ask for text without a check.
    pub(crate) fn general(family: ArchFamily) -> Self {
        match family {
            ArchFamily::Gemma4 | ArchFamily::Gemma4MoE => Self::Gemma4 { default_stub: true },
            ArchFamily::Raon1Nano => Self::Raon,
            ArchFamily::NemotronH => Self::NemotronH,
            ArchFamily::MuseGlimmer => Self::MuseGlimmer,
            ArchFamily::GptOss => Self::Harmony,
            ArchFamily::Glm4MoELite => Self::Glm4MoELite,
            ArchFamily::MiniCpm5MoE => Self::MiniCpm5 { default_open: true },
            ArchFamily::Qwen35MoE => Self::Qwen35,
            ArchFamily::Qwen4MoE => Self::Qwen4,
            ArchFamily::Qwen2_5 => Self::Qwen25,
            ArchFamily::Inkling2Loop => Self::Inkling2,
            ArchFamily::Llama3 => Self::ChatMl,
            _ => Self::Qwen3,
        }
    }

    fn from_model(
        arch: &XyloArch,
        config: &Value,
        has_header_token: impl FnOnce() -> Result<bool>,
    ) -> Result<Option<Self>> {
        let text = text_config(config);
        let model_type = text["model_type"].as_str().unwrap_or_default();
        let name = model_name(arch, config);
        Ok(match arch.family {
            ArchFamily::Raon1Nano => Some(Self::Raon),
            ArchFamily::NemotronH => Some(Self::NemotronH),
            ArchFamily::MuseGlimmer => Some(Self::MuseGlimmer),
            ArchFamily::GptOss => Some(Self::Harmony),
            ArchFamily::Glm4MoELite => Some(Self::Glm4MoELite),
            ArchFamily::Inkling2Loop => Some(Self::Inkling2),
            ArchFamily::MiniCpm5MoE => Some(Self::MiniCpm5 { default_open: true }),
            ArchFamily::Llama3 if matches!(name.as_str(), "minicpm5-1b" | "minicpm5-2b") => {
                Some(Self::MiniCpm5 {
                    default_open: false,
                })
            }
            ArchFamily::Llama3
                if matches!(
                    name.as_str(),
                    "a.x-3.1-light" | "ax-3.1-light" | "ax31_light"
                ) =>
            {
                Some(Self::Ax31)
            }
            ArchFamily::Llama3
                if model_type == "granite"
                    && matches!(name.as_str(), "granite-4.2-3b" | "granite-4.2-8b") =>
            {
                Some(Self::Granite42)
            }
            ArchFamily::Llama3 if model_type == "nanbeige" && name == "nanbeige4.3-3b" => {
                Some(Self::Nanbeige43)
            }
            ArchFamily::Llama3 if name == "mistral-7b-instruct-v0.3" => Some(Self::MistralV3),
            ArchFamily::Llama3 if model_type == "llama" || model_type.is_empty() => {
                let local_date = if name.starts_with("llama-3.2")
                    || name.starts_with("meta-llama-3.2")
                    || name.starts_with("llama32")
                {
                    true
                } else if name.starts_with("llama-3.1")
                    || name.starts_with("meta-llama-3.1")
                    || name.starts_with("llama31")
                {
                    false
                } else if name.is_empty() && has_header_token()? {
                    llama3_uses_local_date(text)
                } else {
                    return Ok(None);
                };
                Some(Self::Llama3 { local_date })
            }
            ArchFamily::Qwen2_5 if matches!(model_type, "" | "qwen2") => Some(Self::Qwen25),
            ArchFamily::Qwen3 => match name.as_str() {
                "kanana-2-1.3b-instruct" | "kanana-2-3b-instruct" => Some(Self::Qwen35),
                "lfm3-1.7b" if model_type == "lfm3" => Some(Self::Lfm3),
                "lfm2.5-1.2b-instruct" | "lfm2.5-1.2b-thinking" if model_type == "lfm2" => {
                    Some(Self::Lfm25 {
                        open_thought: false,
                    })
                }
                "lfm2.5-2.6b" if model_type == "lfm2" => Some(Self::Lfm25 { open_thought: true }),
                "qwen3-1.7b" | "qwen3-4b" | "qwen3-8b" => Some(Self::Qwen3),
                // The compiler's preset names for the same models.
                "qwen3_1p7b" | "qwen3_4b" | "qwen3_8b" => Some(Self::Qwen3),
                _ => None,
            },
            ArchFamily::Qwen3MoE if matches!(model_type, "" | "qwen3_moe") => match name.as_str() {
                "qwen3-30b-a3b" | "qwen3_30b_a3b" => Some(Self::Qwen3),
                "qwen3-30b-a3b-instruct-2507"
                | "qwen3_30b_a3b_instruct_2507"
                | "qwen3-coder-30b-a3b-instruct"
                | "qwen3_coder_30b_a3b_instruct" => Some(Self::ChatMl),
                _ => None,
            },
            ArchFamily::Qwen3_5 if name == "mimo-v2.6-distill-qwen-9b" => Some(Self::MiMo),
            ArchFamily::Qwen3_5 => match name.as_str() {
                "qwen3.5-0.8b" | "qwen3.5-2b" | "qwen3.5-4b" | "qwen3.5-9b" | "ornith-1.5-9b" => {
                    Some(Self::Qwen35)
                }
                "qwen3.8-27b" => Some(Self::Qwen38),
                _ => None,
            },
            ArchFamily::Qwen4MoE => match name.as_str() {
                "qwen4-35b-a3b" | "qwen4_35b_a3b" => Some(Self::Qwen4),
                _ => None,
            },
            _ => None,
        })
    }

    fn from_digest(digest: &str) -> Option<Self> {
        // The exact template revisions used by the published models.
        let template = match digest {
            "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f" => Self::Qwen25,
            "15f2d4a602c42c90a1f03e13fe353510d745422a5c61b9abdefe47d5b77b5113" => Self::Ax31,
            // Dense Qwen3 and Qwen3-30B-A3B.
            "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8" => Self::Qwen3,
            QWEN3_MOE_2507_CHAT_TEMPLATE_SHA256 | QWEN3_MOE_CODER_CHAT_TEMPLATE_SHA256 => {
                Self::ChatMl
            }
            // Qwen3.5 0.8B and 2B, Qwen3.5 4B and 9B, Kanana 2, Ornith 1.5 9B, Qwen3.6 35B-A3B,
            // Ornith 1.5 35B-A3B. For one user message with or without a system prompt they build the same prompts and
            // differ only in the default thinking mode.
            "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80"
            | "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715"
            | "b8ee6b31575eada17ebbe73d3f1ac65d3efde64f0a25ff922031dec7e1cae3e3"
            | "9dd2fbd270feaa1fbef2d4f634d7887c9c506e3bde140f8e7351c8944e8fd235"
            | "1b8361565cc35d47551d342214cff341c0f1a9685ce529c7ce31de0ed3616248"
            | "182e77dd83bd8e9ca818b240b82e28f243762cd5dda32e6eef327df7b1cd107e" => Self::Qwen35,
            "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375" => Self::Qwen38,
            "e10ca381b1ccc5cf9db52e371f3b6651576caee0a630b452e2816b2d404d4b65" => {
                Self::Llama3 { local_date: false }
            }
            "5816fce10444e03c2e9ee1ef8a4a1ea61ae7e69e438613f3b17b69d0426223a4" => {
                Self::Llama3 { local_date: true }
            }
            "f0ba43f79b3cabca5e5a7584c77aec92f49feae45cdf7779c87d9fc54cd90258" => Self::Granite42,
            "f2b1e2a1be25d277e8c903a2aa4d69ca5fd8a0fcb37d4792088e72426df5b91c" => Self::Nanbeige43,
            "ba551d58630afa3190b1be3602e28301f3d2e9bbac978dfc49d6d825171648b6" => Self::Lfm25 {
                open_thought: false,
            },
            "ab4196722fa6c171b500949d56b7285fd5d6086645ad5900a5e261abfb34d9cc" => {
                Self::Lfm25 { open_thought: true }
            }
            "9587f19b9e5a7bff8fb919556267f33fa886c7dce6818a68fe074175b616a094" => Self::Lfm3,
            "59a64ebb4df6d1489d09a91267cf3ceb106162d4a893c4f84833cfb8c897ff63" => Self::MiMo,
            "7451a05cf1e28a79d97d7c0bc951028c0b1915119bf9046acd06a0e3d931f47c"
            | "bc1f78ef8a86b6bdf64a056cf89dd0ac506db4f198ab363d85168e2500ab44dd" => {
                Self::MiniCpm5 {
                    default_open: false,
                }
            }
            // Gemma 4 E2B and E4B, Nemotron 3.5 Bolt E2B
            "0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5"
            | "eb6e372b1e1dbdb3782d3c264a292afb446df162d3afaed6a8d7052c570fb571" => Self::Gemma4 {
                default_stub: false,
            },
            "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4" => {
                Self::Gemma4 { default_stub: true }
            }
            "fea045381c5719db567f34771a4e7d1daefc33571b18898e6ff22be14522ddc8" => Self::Raon,
            "4b82ee810198cef6707e07968e8c892b6083a65928246d6e8bf7d487134809ba" => Self::NemotronH,
            "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3" => Self::MuseGlimmer,
            "a4c9919cbbd4acdd51ccffe22da049264b1b73e59055fa58811a99efbd7c8146" => Self::Harmony,
            "e16746b40344d6c5b5265988e0328a0bf7277be86f1c335156eae07e29c82826" => Self::MistralV3,
            GLM4_MOE_LITE_CHAT_TEMPLATE_SHA256 => Self::Glm4MoELite,
            "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc" => Self::Inkling2,
            _ => return None,
        };
        Some(template)
    }

    /// The date that `render` writes when the caller gives none.
    pub(crate) fn default_date(self) -> Option<String> {
        match self {
            Self::MuseGlimmer | Self::Harmony => current_iso_date(),
            _ => self.llama_date(),
        }
    }

    pub(crate) fn llama_date(self) -> Option<String> {
        match self {
            Self::Llama3 { local_date: true } => Some(current_llama3_chat_date()),
            Self::Llama3 { local_date: false } => Some("26 Jul 2024".into()),
            _ => None,
        }
    }

    pub(crate) fn render(
        self,
        user: &str,
        thought_stub: Option<bool>,
        date: Option<&str>,
    ) -> String {
        self.render_with_reasoning_effort(user, thought_stub, date, None)
    }

    pub(crate) fn render_with_reasoning_effort(
        self,
        user: &str,
        thought_stub: Option<bool>,
        date: Option<&str>,
        reasoning_effort: Option<ReasoningEffort>,
    ) -> String {
        const OPEN: &str = "<think>\n";
        const CLOSED: &str = "<think></think>";
        // These templates trim the user text, as do the Llama 3 and Gemma 4 formatters. The
        // others keep it as typed.
        let user = if matches!(self, Self::Qwen35 | Self::Qwen38 | Self::Raon) {
            user.trim()
        } else {
            user
        };
        let chatml = |prefix: &str, separator: &str, suffix: &str| {
            format!(
                "{prefix}<|im_start|>user\n{user}<|im_end|>{separator}<|im_start|>assistant\n{suffix}"
            )
        };
        let stub = thought_stub.unwrap_or(false);
        match self {
            Self::Qwen25 => format_qwen25_chat_prompt(user),
            Self::Qwen3 => format_qwen_chat_prompt(user, thought_stub.unwrap_or(true)),
            Self::Qwen35 => {
                if thought_stub.unwrap_or(true) {
                    format_qwen_chat_prompt(user, true)
                } else {
                    chatml("", "\n", OPEN)
                }
            }
            Self::Qwen38 => {
                if thought_stub.unwrap_or(true) {
                    format_qwen_chat_prompt(user, true)
                } else {
                    chatml(
                        "<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>\n",
                        "\n",
                        OPEN,
                    )
                }
            }
            Self::Qwen4 => chatml(
                if stub {
                    "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                } else {
                    "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
                },
                "\n",
                if stub { CLOSED } else { "<think>" },
            ),
            Self::Llama3 { local_date } => {
                let resolved;
                let date = match date {
                    Some(date) => date,
                    None if local_date => {
                        resolved = current_llama3_chat_date();
                        &resolved
                    }
                    None => "26 Jul 2024",
                };
                format_llama3_chat_prompt_with_date(user, date)
            }
            Self::Granite42 => chatml(
                "<|im_start|>system\n<|im_end|>\n",
                "\n",
                if stub { CLOSED } else { OPEN },
            ),
            Self::Nanbeige43 => chatml(
                "<|im_start|>system\n你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。<|im_end|>\n",
                "\n",
                if stub {
                    "<think>\n\n</think>\n\n"
                } else {
                    OPEN
                },
            ),
            Self::Lfm25 { open_thought } => chatml(
                "<|startoftext|>",
                "\n",
                if open_thought { "<think>" } else { "" },
            ),
            Self::Lfm3 => chatml(
                "<|startoftext|>",
                "\n",
                if stub { CLOSED } else { "<think>" },
            ),
            Self::NemotronH => chatml(
                "<|im_start|>system\n<|im_end|>\n",
                "\n",
                if stub { CLOSED } else { "<think>" },
            ),
            Self::MuseGlimmer => {
                let today = date.map(str::to_owned).or_else(current_iso_date);
                format_muse_glimmer_chat_prompt(user, today.as_deref(), reasoning_effort)
            }
            Self::ChatMl => format_qwen_chat_prompt(user, false),
            Self::MistralV3 => format!("<s>[INST] {user}[/INST]"),
            Self::Harmony => {
                let today = date.map(str::to_owned).or_else(current_iso_date);
                let today = today
                    .as_deref()
                    .map(str::trim)
                    .filter(|d| !d.is_empty())
                    .map_or_else(String::new, |d| format!("\nCurrent date: {d}"));
                format!(
                    "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06{today}\n\nReasoning: medium\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|><|start|>user<|message|>{user}<|end|><|start|>assistant"
                )
            }
            Self::Glm4MoELite => format!(
                "[gMASK]<sop><|user|>{user}<|assistant|>{}",
                if stub { "</think>" } else { "<think>" }
            ),
            Self::Inkling2 => format!(
                "<|message_system|><|content_text|>Thinking effort level: {}<|end_message|><|message_user|><|content_text|>{user}<|end_message|>",
                if stub { "0" } else { "0.9" }
            ),
            Self::MiMo => {
                let stub = thought_stub.unwrap_or(true);
                chatml("", "", if stub { CLOSED } else { "" })
            }
            Self::Ax31 => format!("<|im_start|><|user|>{user}<|im_end|><|im_start|><|assistant|>"),
            Self::MiniCpm5 { default_open } => chatml(
                "<s>",
                "\n",
                match thought_stub {
                    Some(true) => "<think>\n\n</think>\n\n",
                    Some(false) => OPEN,
                    None if default_open => OPEN,
                    None => "",
                },
            ),
            Self::Gemma4 { default_stub } => {
                format_gemma4_chat(user, Gemma4Thinking::resolve(default_stub, thought_stub))
            }
            Self::Raon => chatml(
                "",
                "\n",
                if thought_stub.unwrap_or(true) {
                    "<think></think>\n\n"
                } else {
                    OPEN
                },
            ),
        }
    }
}

/// Packs can carry stop IDs in both the runtime manifest and the HF generation config.
pub(crate) fn extend_generation_eos(reader: &N40PackArchive, ids: &mut Vec<u32>) -> Result<()> {
    // A broken config must not stop runs that never use it, such as plain prompts.
    let config = match read_json(reader, "generation_config.json") {
        Ok(Some(config)) => config,
        Ok(None) => return Ok(()),
        Err(ExtRuntimeError::Validation(reason)) => {
            eprintln!("warning: {reason}; ignoring its stop IDs");
            return Ok(());
        }
        Err(err) => return Err(err),
    };
    let value = &config["eos_token_id"];
    let values = value
        .as_array()
        .map_or(std::slice::from_ref(value), Vec::as_slice);
    for id in values
        .iter()
        .filter_map(Value::as_u64)
        .filter_map(|id| u32::try_from(id).ok())
    {
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    Ok(())
}

// Covers Qwen and the Llama-based runner, including legacy packs that carried
// only the base model EOS in config.json.
pub(crate) fn extend_text_eos(tokenizer: &SimpleTokenizer, ids: &mut Vec<u32>) {
    for marker in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>"] {
        if let Some(id) = tokenizer.token_id(marker)
            && !ids.contains(&id)
        {
            ids.push(id);
        }
    }
}

#[cfg(test)]
mod tests;
