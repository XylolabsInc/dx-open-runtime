// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use serde::Deserialize;
use serde_json::json;

use super::*;
use crate::pack_llm::{Gemma4Thinking, PackLlmRunner, encode_gemma4_chat};
use crate::pack_qwen::tests::{SynthEntry, TempPack, write_synthetic_pack};

#[derive(Deserialize)]
struct Fixture {
    arch: ArchFamily,
    model_name: Option<String>,
    model_type: Option<String>,
    ple: Option<u32>,
    pack_eos: Vec<u32>,
    embedded_eos: Option<Vec<u32>>,
    source_eos: Option<Vec<u32>>,
    #[serde(default)]
    embedded_tokenizer_config: bool,
    template_sha256: Option<String>,
    embedded_sha256: Option<String>,
    runtime_default_off: bool,
    date: Option<String>,
    prompts: Vec<Prompt>,
    tokenizer: Option<Value>,
}

#[derive(Deserialize)]
struct Prompt {
    question: String,
    default: Option<Case>,
    thinking_off: Option<Case>,
    thinking_on: Option<Case>,
}

#[derive(Deserialize)]
struct Case {
    text: String,
    ids: Vec<u32>,
}

fn synthetic_pack_from_fixture(f: &Fixture) -> TempPack {
    let config = json!({
        "model_name": f.model_name,
        "model_type": f.model_type,
        "hidden_size_per_layer_input": f.ple,
        "eos_token_ids": f.pack_eos,
    });
    let mut entries = Vec::new();
    if f.embedded_tokenizer_config {
        entries.push(SynthEntry::config_json("tokenizer_config.json", &json!({})));
    }
    if let Some(ids) = &f.embedded_eos {
        entries.push(SynthEntry::config_json(
            "generation_config.json",
            &json!({"eos_token_id": ids}),
        ));
    }
    write_synthetic_pack(f.arch, config, 0, &entries)
}

fn check_fixture(fixture: &str) {
    check_fixture_with_name(fixture, None);
}

fn check_fixture_with_name(fixture: &str, model_name: Option<&str>) {
    let mut f: Fixture = serde_json::from_str(fixture).unwrap();
    if let Some(name) = model_name {
        f.model_name = Some(name.to_owned());
    }
    let pack = synthetic_pack_from_fixture(&f);
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let mut eos = f.pack_eos;
    extend_generation_eos(&reader, &mut eos).unwrap();

    let Some(hash) = f.template_sha256.as_deref() else {
        assert!(PackLlmRunner::validate_chat_template(&pack.0).is_err());
        assert_eq!(Some(eos), f.source_eos);
        return;
    };
    let built_in = ChatTemplate::for_pack(&reader).unwrap().template;
    let reference = ChatTemplate::from_digest(hash).expect("unrecognized reference template");
    assert_eq!(built_in, reference);
    if let Some(embedded) = f.embedded_sha256 {
        assert_eq!(ChatTemplate::from_digest(&embedded), Some(reference));
    }

    let tok = SimpleTokenizer::from_hf_bytes(&serde_json::to_vec(&f.tokenizer.unwrap()).unwrap())
        .unwrap();
    if matches!(
        f.arch,
        ArchFamily::Qwen2_5 | ArchFamily::Qwen3 | ArchFamily::Qwen3_5 | ArchFamily::Llama3
    ) {
        extend_text_eos(&tok, &mut eos);
    }
    for id in f.source_eos.into_iter().flatten() {
        assert!(eos.contains(&id), "missing stop token {id}");
    }

    assert_eq!(f.prompts.len(), 2);
    for prompt in f.prompts {
        let default = prompt.default.unwrap();
        let off = prompt.thinking_off.unwrap();
        let on = prompt.thinking_on.unwrap();
        let check = |case: &Case, stub| {
            let text = built_in.render(&prompt.question, stub, f.date.as_deref());
            assert_eq!(text, case.text);
            let ids = match built_in {
                ChatTemplate::Gemma4 { default_stub } => encode_gemma4_chat(
                    &tok,
                    &prompt.question,
                    0,
                    0,
                    Gemma4Thinking::resolve(default_stub, stub),
                    None,
                )
                .unwrap(),
                _ => tok.encode_no_bos(&text).unwrap(),
            };
            assert_eq!(ids, case.ids);
        };
        if f.runtime_default_off {
            check(&off, None);
            check(&default, Some(false));
        } else {
            check(&default, None);
        }
        check(&off, Some(true));
        check(&on, Some(false));
    }
}

macro_rules! chat_fixtures {
    ($($test:ident : $name:literal),+ $(,)?) => {
        $(
            #[test]
            fn $test() {
                check_fixture(include_str!(concat!("fixtures/", $name, ".json")));
            }
        )+
    };
}

chat_fixtures! {
    hf_a_x_3_1_light: "A.X-3.1-Light",
    hf_lfm2_5_1_2b_instruct: "LFM2.5-1.2B-Instruct",
    hf_lfm2_5_1_2b_thinking: "LFM2.5-1.2B-Thinking",
    hf_lfm2_5_2_6b: "LFM2.5-2.6B",
    hf_lfm3_1_7b: "LFM3-1.7B",
    hf_llama_3_1_8b_instruct: "Llama-3.1-8B-Instruct",
    hf_llama_3_2_1b_instruct: "Llama-3.2-1B-Instruct",
    hf_llama_3_2_3b_instruct: "Llama-3.2-3B-Instruct",
    hf_mimo_v2_6_distill_qwen_9b: "MiMo-V2.6-Distill-Qwen-9B",
    hf_minicpm5_1b: "MiniCPM5-1B",
    hf_minicpm5_2b: "MiniCPM5-2B",
    hf_qwen2_5_7b_instruct: "Qwen2.5-7B-Instruct",
    hf_qwen3_1_7b: "Qwen3-1.7B",
    hf_qwen3_4b: "Qwen3-4B",
    hf_qwen3_8b: "Qwen3-8B",
    hf_qwen3_5_0_8b: "Qwen3.5-0.8B",
    hf_qwen3_5_2b: "Qwen3.5-2B",
    hf_qwen3_5_4b: "Qwen3.5-4B",
    hf_qwen3_5_9b: "Qwen3.5-9B",
    hf_raon_1_nano: "Raon-1-nano",
    hf_cellgemma_e4b: "cellgemma-e4b",
    hf_gemma_4_12b_it: "gemma-4-12B-it",
    hf_gemma_4_12b: "gemma-4-12B",
    hf_gemma_4_e2b_it: "gemma-4-E2B-it",
    hf_gemma_4_e2b: "gemma-4-E2B",
    hf_gemma_4_e4b_it: "gemma-4-E4B-it",
    hf_gemma_4_e4b: "gemma-4-E4B",
    hf_granite_4_2_3b: "granite-4.2-3b",
    hf_granite_4_2_8b: "granite-4.2-8b",
    hf_mistral_7b_instruct_v0_3: "Mistral-7B-Instruct-v0.3",
    hf_nanbeige_4_3_3b: "Nanbeige4.3-3B",
    hf_nemotron_3_5_bolt_e2b: "NVIDIA-Nemotron-3.5-Bolt-E2B",
    hf_ornith_1_5_9b: "Ornith-1.5-9B",
    hf_kanana_2_1_3b_instruct: "kanana-2-1.3b-instruct",
    hf_kanana_2_3b_instruct: "kanana-2-3b-instruct",
    hf_medgemma_2_e4b_it: "medgemma-2-E4B-it",
}

#[test]
fn unknown_declared_template_uses_the_family_prompt_with_a_note() {
    let config = json!({"model_type": "qwen3", "model_name": "Qwen/Qwen3-4B"});
    for (name, data) in [
        (
            "chat_template.jinja",
            b"{{ messages[0].content }}".as_slice(),
        ),
        (
            "tokenizer_config.json",
            br#"{"chat_template":"{{ messages[0].content }}"}"#,
        ),
    ] {
        let pack = write_synthetic_pack(
            ArchFamily::Qwen3,
            config.clone(),
            0,
            &[SynthEntry::raw_bytes(name, data.to_vec())],
        );
        let note = PackLlmRunner::validate_chat_template(&pack.0)
            .unwrap()
            .expect(name);
        assert!(note.contains(name), "{note}");
        assert!(note.contains("--prompt-ids"), "{note}");
        let reader = N40PackArchive::open(&pack.0).unwrap();
        let prompt = ChatTemplate::for_pack(&reader).unwrap();
        assert_eq!(prompt.template, ChatTemplate::Qwen3);
    }
}

/// A pack that `--chat` accepted before models were told apart keeps its prompt, with a note.
#[test]
fn unknown_model_names_use_the_family_prompt_with_a_note() {
    let qwen = "<|im_start|>user\n hi <|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    let chatml = "<|im_start|>user\n hi <|im_end|>\n<|im_start|>assistant\n";
    let minicpm5 = include_str!("fixtures/MiniCPM5-1B.json");
    for (arch, model_type, name, tokenizer, prompt) in [
        (ArchFamily::Qwen3, "qwen3", "Qwen/Qwen3-4B-Base", None, qwen),
        (
            ArchFamily::Qwen3,
            "lfm3",
            "LiquidAI/LFM3-1.7B-Base",
            None,
            qwen,
        ),
        (ArchFamily::Qwen3_5, "", "my-finetune", None, qwen),
        (
            ArchFamily::Llama3,
            "llama",
            "my-finetune",
            Some(minicpm5),
            chatml,
        ),
        (
            ArchFamily::Llama3,
            "granite",
            "granite-4.2-8b-base",
            Some(minicpm5),
            chatml,
        ),
    ] {
        let config = json!({"model_type": model_type, "model_name": name});
        let entries: Vec<_> = tokenizer
            .map(|fixture| {
                let fixture: Value = serde_json::from_str(fixture).unwrap();
                SynthEntry::tokenizer(serde_json::to_vec(&fixture["tokenizer"]).unwrap())
            })
            .into_iter()
            .collect();
        let pack = write_synthetic_pack(arch, config, 0, &entries);
        let note = PackLlmRunner::validate_chat_template(&pack.0)
            .unwrap()
            .expect(name);
        assert!(note.contains("no known template"), "{name}: {note}");
        let found = ChatTemplate::for_pack(&N40PackArchive::open(&pack.0).unwrap()).unwrap();
        assert_eq!(found.template.render(" hi ", None, None), prompt, "{name}");
    }
}

/// The tokenizer of MiniCPM5-1B adds `<s>` by itself, which the family prompt does not write.
#[test]
fn unknown_model_keeps_the_automatic_start_token() {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/MiniCPM5-1B.json")).unwrap();
    let tokenizer = serde_json::to_vec(&fixture["tokenizer"]).unwrap();
    let tok = SimpleTokenizer::from_hf_bytes(&tokenizer).unwrap();
    let question = fixture["prompts"][0]["question"].as_str().unwrap();
    let ids = |name: &str| {
        let config = json!({"model_type": "llama", "model_name": name});
        let entries = [SynthEntry::tokenizer(tokenizer.clone())];
        let pack = write_synthetic_pack(ArchFamily::Llama3, config, 0, &entries);
        let prompt = ChatTemplate::for_pack(&N40PackArchive::open(&pack.0).unwrap()).unwrap();
        let text = prompt.template.render(question, None, None);
        (
            prompt.note.is_some(),
            text.clone(),
            prompt.encode(&tok, &text).unwrap(),
        )
    };
    let (known_note, known_text, known_ids) = ids("openbmb/MiniCPM5-1B");
    let (note, text, unknown_ids) = ids("my-finetune");
    assert_eq!((known_note, note), (false, true));
    assert_eq!(known_text, format!("<s>{text}"));
    assert_eq!(known_ids, unknown_ids);
}

#[test]
fn unknown_llama3_models_keep_their_date() {
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/Llama-3.2-1B-Instruct.json")).unwrap();
    let tokenizer = serde_json::to_vec(&fixture["tokenizer"]).unwrap();
    for (name, rope, template, local_date) in [
        ("my-llama-3.2-ft", json!({}), None, true),
        (
            "my-llama31-ft",
            json!({"rope_scaling": {"factor": 32.0}}),
            None,
            false,
        ),
        (
            "my-ft",
            json!({"rope_parameters": {"factor": 32.0}}),
            None,
            true,
        ),
        (
            "my-ft",
            json!({"rope_scaling": {"factor": 8.0}}),
            None,
            false,
        ),
        (
            "my-llama-3.1-ft",
            json!({}),
            Some("{{ strftime_now('%d %b %Y') }}"),
            true,
        ),
        ("my-llama-3.2-ft", json!({}), Some("26 Jul 2024"), false),
    ] {
        let mut config = json!({"model_type": "llama", "model_name": name});
        config
            .as_object_mut()
            .unwrap()
            .extend(rope.as_object().unwrap().clone());
        let mut entries = vec![SynthEntry::tokenizer(tokenizer.clone())];
        if let Some(template) = template {
            entries.push(SynthEntry::config_json(
                "tokenizer_config.json",
                &json!({"chat_template": template}),
            ));
        }
        let pack = write_synthetic_pack(ArchFamily::Llama3, config, 0, &entries);
        let prompt = ChatTemplate::for_pack(&N40PackArchive::open(&pack.0).unwrap()).unwrap();
        assert!(prompt.note.is_some(), "{name}");
        assert_eq!(
            prompt.template,
            ChatTemplate::Llama3 { local_date },
            "{name} {rope}"
        );
    }
}

#[test]
fn gemma4_with_an_unknown_template_is_not_a_base_model() {
    let entries = [SynthEntry::config_json(
        "tokenizer_config.json",
        &json!({"chat_template": "{{ messages[0].content }}"}),
    )];
    let config = json!({"eos_token_ids": [1], "hidden_size_per_layer_input": 256});
    let pack = write_synthetic_pack(ArchFamily::Gemma4, config, 0, &entries);
    let prompt = ChatTemplate::for_pack(&N40PackArchive::open(&pack.0).unwrap()).unwrap();
    assert_eq!(
        prompt.template,
        ChatTemplate::Gemma4 {
            default_stub: false
        }
    );
    assert!(
        prompt
            .note
            .as_deref()
            .unwrap()
            .contains("tokenizer_config.json")
    );
    prompt.check_thinking(None).unwrap();
    prompt.check_thinking(Some(true)).unwrap();
    assert!(matches!(
        prompt.check_thinking(Some(false)),
        Err(ExtRuntimeError::Validation(_))
    ));
    assert!(PackLlmRunner::validate_chat_template_with_thought_stub(&pack.0, Some(false)).is_err());
    assert!(PackLlmRunner::validate_multimodal_thought_stub(&pack.0, Some(false)).is_err());
}

#[test]
fn llama3_without_model_name_needs_the_header_token() {
    let config = json!({"model_type": "llama", "rope_scaling": {"factor": 32.0}});
    let llama = ChatTemplate::Llama3 { local_date: true };
    for (fixture, template, noted) in [
        (
            include_str!("fixtures/Llama-3.2-1B-Instruct.json"),
            llama,
            false,
        ),
        (
            include_str!("fixtures/MiniCPM5-1B.json"),
            ChatTemplate::ChatMl,
            true,
        ),
    ] {
        let fixture: Value = serde_json::from_str(fixture).unwrap();
        let tokenizer = serde_json::to_vec(&fixture["tokenizer"]).unwrap();
        let pack = write_synthetic_pack(
            ArchFamily::Llama3,
            config.clone(),
            0,
            &[SynthEntry::tokenizer(tokenizer)],
        );
        let reader = N40PackArchive::open(&pack.0).unwrap();
        let found = ChatTemplate::for_pack(&reader).unwrap();
        assert_eq!((found.template, found.note.is_some()), (template, noted));
    }
}

#[test]
fn gemma4_without_template_needs_the_end_of_turn_stop() {
    // Neither pack has a tokenizer config, like the 4-core W4A8 IT packs.
    for (eos, chat) in [(json!([1]), false), (json!([1, 106]), true)] {
        let config = json!({"eos_token_ids": eos, "hidden_size_per_layer_input": 256});
        // The original's config.json does not decide for a dense pack.
        let original = SynthEntry::config_json("config.json", &json!({"eos_token_id": [1, 106]}));
        let pack = write_synthetic_pack(ArchFamily::Gemma4, config, 0, &[original]);
        let reader = N40PackArchive::open(&pack.0).unwrap();
        match ChatTemplate::for_pack(&reader) {
            Ok(_) => assert!(chat, "{eos}"),
            // A base model is told to drop `--chat`, not to pass token IDs.
            Err(reason) => assert!(!chat && reason.contains("Drop --chat"), "{eos}: {reason}"),
        }
    }
}

#[test]
fn template_follows_the_name_the_runner_reports() {
    // `QwenLlamaPackConfig::from_pack` reports `_name_or_path` before `model_name`.
    let config = json!({"_name_or_path": "Qwen/Qwen3-4B", "model_name": "my-finetune"});
    let arch = XyloArch::new(ArchFamily::Qwen3);
    let template = ChatTemplate::from_model(&arch, &config, || Ok(false)).unwrap();
    assert_eq!(template, Some(ChatTemplate::Qwen3));

    // A build from a download folder reports ORG__MODEL.
    let config = json!({"_name_or_path": "ornith-ai__Ornith-1.5-9B"});
    let arch = XyloArch::new(ArchFamily::Qwen3_5);
    let template = ChatTemplate::from_model(&arch, &config, || Ok(false)).unwrap();
    assert_eq!(template, Some(ChatTemplate::Qwen35));
}

/// These models answer directly unless `--thought-stub false` asks them to think, although their
/// templates think by default. Every other default is the template's.
const OFF_BY_DEFAULT: [&str; 7] = [
    "KRAFTON/Raon-1-nano",
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3-4B",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3.5-4B",
    "Qwen/Qwen3.5-9B",
    "XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B",
];

/// Every published pack name, both prompts and every mode, against the text and token IDs that
/// Hugging Face `transformers` builds (`fixtures/chat_prompts.json`).
#[test]
fn published_packs_build_their_models_prompts() {
    let reference: Value =
        serde_json::from_str(include_str!("fixtures/chat_prompts.json")).unwrap();
    let fixtures = concat!(env!("CARGO_MANIFEST_DIR"), "/src/pack_chat/fixtures");
    let (mut checked, mut refused, mut wrong) = (0, 0, Vec::new());
    for model in reference["models"].as_array().unwrap() {
        let repo = model["repo"].as_str().unwrap();
        // Our fixture of the same model has the pack facts that chat_prompts.json lacks.
        let base = repo.rsplit('/').next().unwrap();
        let fixture = std::fs::read_to_string(format!("{fixtures}/{base}.json")).unwrap();
        let f: Fixture = serde_json::from_str(&fixture).unwrap();
        let family: ArchFamily = serde_json::from_value(model["family"].clone()).unwrap();
        assert_eq!(family, f.arch, "{repo}");
        let expected = f
            .template_sha256
            .as_deref()
            .and_then(ChatTemplate::from_digest);
        let default = if OFF_BY_DEFAULT.contains(&repo) {
            "off"
        } else {
            "default"
        };
        for pack in model["packs"].as_array().unwrap() {
            let name = pack[0].as_str().unwrap();
            let template = match pack[2].as_str() {
                // A pack with a template is identified by its digest alone.
                Some(digest) => Ok(ChatTemplate::from_digest(digest).expect(digest)),
                // The 4-core Gemma IT packs `e2b` and `e4b` carry no template, but the same
                // stop IDs as the packs in our fixtures.
                None => {
                    let config = json!({
                        "model_name": name,
                        "model_type": f.model_type,
                        "hidden_size_per_layer_input": f.ple,
                        "eos_token_ids": f.pack_eos,
                    });
                    let file = write_synthetic_pack(f.arch, config, 0, &[]);
                    let reader = N40PackArchive::open(&file.0).unwrap();
                    ChatTemplate::for_pack(&reader).map(|prompt| {
                        assert_eq!(prompt.note, None, "{name}");
                        prompt.template
                    })
                }
            };
            let template = match (template, expected) {
                (Ok(template), Some(expected)) if template == expected => template,
                (Err(reason), None) if reason.contains("Drop --chat") => {
                    refused += 1;
                    continue;
                }
                (template, _) => {
                    wrong.push(format!("{repo} ({name}): {template:?}, want {expected:?}"));
                    continue;
                }
            };
            let tokenizer = &reference["tokenizers"][model["tokenizer"].as_str().unwrap()];
            let tokenizer = serde_json::to_vec(tokenizer).unwrap();
            let tok = SimpleTokenizer::from_hf_bytes(&tokenizer).unwrap();
            for case in model["cases"].as_array().unwrap() {
                let prompt = case["prompt"].as_str().unwrap();
                let mut modes = vec![(None, default)];
                if case.get("on").is_some() {
                    modes.extend([(Some(true), "off"), (Some(false), "on")]);
                }
                for (stub, mode) in modes {
                    let text = template.render(prompt, stub, Some("26 Jul 2024"));
                    let ids = match template {
                        ChatTemplate::Gemma4 { default_stub } => {
                            let thinking = Gemma4Thinking::resolve(default_stub, stub);
                            let bos = tok.token_id("<bos>");
                            encode_gemma4_chat(&tok, prompt, 0, 0, thinking, bos).unwrap()
                        }
                        _ => tok.encode_no_bos(&text).unwrap(),
                    };
                    checked += 1;
                    if json!({"text": text, "ids": ids}) != case[mode] {
                        wrong.push(format!(
                            "{repo} ({name}) thought_stub={stub:?}\n  got  {text:?} {ids:?}\n  want {} {}",
                            case[mode]["text"], case[mode]["ids"]
                        ));
                    }
                }
            }
        }
    }
    assert_eq!((checked, refused), (168, 4));
    assert!(
        wrong.is_empty(),
        "{} of {checked} prompts or packs differ:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

#[test]
fn invalid_generation_config_is_ignored() {
    for data in [b"{".as_slice(), b"[1]"] {
        let pack = write_synthetic_pack(
            ArchFamily::Qwen3,
            json!({}),
            0,
            &[SynthEntry::raw_bytes(
                "generation_config.json",
                data.to_vec(),
            )],
        );
        let reader = N40PackArchive::open(&pack.0).unwrap();
        let mut eos = vec![7];
        extend_generation_eos(&reader, &mut eos).unwrap();
        assert_eq!(eos, [7]);
    }
}

/// The text that Hugging Face `transformers` builds from the template of Nemotron-Labs-Cascade-3.
#[test]
fn nemotron_h_uses_the_cascade_3_template() {
    let digest = "4b82ee810198cef6707e07968e8c892b6083a65928246d6e8bf7d487134809ba";
    let pack = write_synthetic_pack(ArchFamily::NemotronH, json!({}), 0, &[]);
    let prompt = ChatTemplate::for_pack(&N40PackArchive::open(&pack.0).unwrap()).unwrap();
    assert_eq!(prompt.note, None);
    let template = prompt.template;
    assert_eq!(Some(template), ChatTemplate::from_digest(digest));
    let open = "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>";
    assert_eq!(template.render("Hi", None, None), open);
    assert_eq!(template.render("Hi", Some(false), None), open);
    assert_eq!(
        template.render("Hi", Some(true), None),
        format!("{open}</think>")
    );
}

/// Its prompt is complete, also when the pack's template is an unknown revision.
#[test]
fn nemotron_h_never_gets_a_second_start_token() {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/MiniCPM5-1B.json")).unwrap();
    let tokenizer = serde_json::to_vec(&fixture["tokenizer"]).unwrap();
    let tok = SimpleTokenizer::from_hf_bytes(&tokenizer).unwrap();
    let text = fixture["prompts"][0]["question"].as_str().unwrap();
    let plain = tok.encode_no_bos(text).unwrap();
    assert_ne!(tok.encode(text).unwrap(), plain);
    let prompt = ChatPrompt {
        template: ChatTemplate::NemotronH,
        note: Some(String::new()),
    };
    assert_eq!(prompt.encode(&tok, text).unwrap(), plain);
}

#[test]
fn muse_glimmer_uses_its_own_template() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../pack_qwen/fixtures/Muse-Glimmer-1.5-30B.json"
    ))
    .unwrap();
    let tok = SimpleTokenizer::from_hf_bytes(&serde_json::to_vec(&fixture["tokenizer"]).unwrap())
        .unwrap();
    // The first pack has no template, the second one declares a text the runtime does not know.
    for config in [None, Some(json!({"chat_template": "unknown"}))] {
        let known = config.is_none();
        let entries: Vec<_> = config
            .iter()
            .map(|config| SynthEntry::config_json("tokenizer_config.json", config))
            .collect();
        let pack = write_synthetic_pack(ArchFamily::MuseGlimmer, json!({}), 0, &entries);
        let prompt = ChatTemplate::for_pack(&N40PackArchive::open(&pack.0).unwrap()).unwrap();
        assert_eq!(prompt.template, ChatTemplate::MuseGlimmer);
        assert_eq!(prompt.note.is_none(), known);
        for case in fixture["prompts"].as_array().unwrap() {
            let question = case["question"].as_str().unwrap();
            let text = prompt
                .template
                .render(question, None, fixture["date"].as_str());
            assert_eq!(text, case["default"]["text"].as_str().unwrap());
            let ids: Vec<u32> = serde_json::from_value(case["default"]["ids"].clone()).unwrap();
            assert_eq!(prompt.encode(&tok, &text).unwrap(), ids);
        }
        let undated = prompt.template.render("Hi", None, Some(" "));
        assert!(!undated.contains("Current date"));
    }
    assert_eq!(
        ChatTemplate::from_digest(
            "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3"
        ),
        Some(ChatTemplate::MuseGlimmer)
    );
}

#[test]
fn muse_glimmer_reasoning_effort_renders_and_other_models_refuse_it() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../pack_qwen/fixtures/Muse-Glimmer-1.5-30B.json"
    ))
    .unwrap();
    let date = fixture["date"].as_str().unwrap();
    let tok = SimpleTokenizer::from_hf_bytes(&serde_json::to_vec(&fixture["tokenizer"]).unwrap())
        .unwrap();
    let question = fixture["prompts"][0]["question"].as_str().unwrap();
    let default_text = fixture["prompts"][0]["default"]["text"].as_str().unwrap();
    let default_ids: Vec<u32> =
        serde_json::from_value(fixture["prompts"][0]["default"]["ids"].clone()).unwrap();

    let glimmer_pack = write_synthetic_pack(ArchFamily::MuseGlimmer, json!({}), 0, &[]);
    let glimmer_prompt =
        ChatTemplate::for_pack(&N40PackArchive::open(&glimmer_pack.0).unwrap()).unwrap();
    for stub in [None, Some(true), Some(false)] {
        for effort in [
            None,
            Some(ReasoningEffort::Low),
            Some(ReasoningEffort::Medium),
            Some(ReasoningEffort::High),
            Some(ReasoningEffort::Xhigh),
        ] {
            assert_eq!(
                PackLlmRunner::validate_chat_template_with_options(&glimmer_pack.0, stub, effort)
                    .unwrap(),
                None
            );
            glimmer_prompt.check_reasoning_effort(effort).unwrap();
        }
    }

    let expected_for = |strength: &str| {
        format!(
            "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\n\
             Knowledge cutoff: 2026-02-28.\n\n\
             Current date: {date}.\n\n\
             Reasoning strength: {strength}.\n\n\
             Use the appropriate recipient for each message:\n\n\
             - \"self\": private reasoning and tool planning.\n\
             - \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n\
             - \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n\
             # Valid recipients: \"self\", \"commentary\", \"user\".<|eot|><|start|>user<|message|>{question}<|eot|><|start|>assistant"
        )
    };
    for (effort, strength) in [
        (ReasoningEffort::Low, "8"),
        (ReasoningEffort::Medium, "32"),
        (ReasoningEffort::High, "256"),
        (ReasoningEffort::Xhigh, "512"),
    ] {
        let want = expected_for(strength);
        for stub in [None, Some(true), Some(false)] {
            assert_eq!(
                glimmer_prompt.template.render_with_reasoning_effort(
                    question,
                    stub,
                    Some(date),
                    Some(effort),
                ),
                want,
                "effort={effort:?} stub={stub:?}"
            );
        }
    }
    let default_rendered =
        glimmer_prompt
            .template
            .render_with_reasoning_effort(question, None, Some(date), None);
    assert_eq!(default_rendered, default_text);
    assert_eq!(
        glimmer_prompt.encode(&tok, &default_rendered).unwrap(),
        default_ids
    );

    let unknown_glimmer = write_synthetic_pack(
        ArchFamily::MuseGlimmer,
        json!({}),
        0,
        &[SynthEntry::config_json(
            "tokenizer_config.json",
            &json!({"chat_template": "unknown"}),
        )],
    );
    let unknown_prompt =
        ChatTemplate::for_pack(&N40PackArchive::open(&unknown_glimmer.0).unwrap()).unwrap();
    assert!(unknown_prompt.note.is_some());
    assert!(
        PackLlmRunner::validate_chat_template_with_options(&unknown_glimmer.0, None, None)
            .unwrap()
            .is_some()
    );
    unknown_prompt.check_reasoning_effort(None).unwrap();
    for effort in [
        ReasoningEffort::Low,
        ReasoningEffort::Medium,
        ReasoningEffort::High,
        ReasoningEffort::Xhigh,
    ] {
        let err = PackLlmRunner::validate_chat_template_with_options(
            &unknown_glimmer.0,
            None,
            Some(effort),
        )
        .unwrap_err();
        assert!(
            matches!(err, ExtRuntimeError::Validation(_)),
            "{effort:?}: {err}"
        );
        let msg = err.to_string();
        assert!(msg.contains("unknown"), "{effort:?}: {msg}");
        assert!(msg.contains("reasoning effort"), "{effort:?}: {msg}");
        assert!(msg.contains(PROMPT_ADVICE), "{effort:?}: {msg}");
        assert!(matches!(
            unknown_prompt.check_reasoning_effort(Some(effort)),
            Err(ExtRuntimeError::Validation(_))
        ));
    }

    for (arch, config) in [
        (
            ArchFamily::Qwen3,
            json!({"model_type": "qwen3", "model_name": "Qwen/Qwen3-4B"}),
        ),
        (
            ArchFamily::Llama3,
            json!({"model_type": "llama", "model_name": "meta-llama/Llama-3.1-8B-Instruct"}),
        ),
        (
            ArchFamily::Gemma4,
            json!({"eos_token_ids": [1, 106], "hidden_size_per_layer_input": 256}),
        ),
        (ArchFamily::NemotronH, json!({})),
        (
            ArchFamily::Qwen3_5,
            json!({"model_type": "qwen3_5_text", "model_name": "Qwen/Qwen3.8-27B"}),
        ),
    ] {
        let pack = write_synthetic_pack(arch, config, 0, &[]);
        let prompt = ChatTemplate::for_pack(&N40PackArchive::open(&pack.0).unwrap()).unwrap();
        assert!(
            PackLlmRunner::validate_chat_template_with_options(&pack.0, None, None).is_ok(),
            "{arch:?} without reasoning effort"
        );
        prompt.check_reasoning_effort(None).unwrap();
        for effort in [
            ReasoningEffort::Low,
            ReasoningEffort::Medium,
            ReasoningEffort::High,
            ReasoningEffort::Xhigh,
        ] {
            let err =
                PackLlmRunner::validate_chat_template_with_options(&pack.0, None, Some(effort))
                    .unwrap_err();
            assert!(
                matches!(err, ExtRuntimeError::Validation(_)),
                "{arch:?}: {err}"
            );
            let msg = err.to_string();
            assert!(msg.contains("reasoning effort"), "{arch:?}: {msg}");
            assert!(msg.contains(PROMPT_ADVICE), "{arch:?}: {msg}");
            assert!(matches!(
                prompt.check_reasoning_effort(Some(effort)),
                Err(ExtRuntimeError::Validation(_))
            ));
        }
    }
}

#[test]
fn hf_qwen3_8_27b() {
    check_fixture_with_name(
        include_str!("fixtures/Qwen3.8-27B.json"),
        Some("Qwen/Qwen3.8-27B"),
    );
    assert_eq!(
        ChatTemplate::Qwen38.render("  Hi  ", Some(false), None),
        ChatTemplate::Qwen38.render("Hi", Some(false), None)
    );
    assert_eq!(
        ChatTemplate::Qwen38.render("  Hi  ", Some(true), None),
        ChatTemplate::Qwen38.render("Hi", Some(true), None)
    );
}

#[test]
fn published_qwen3_8_27b_pack_keeps_note_and_refuses_thinking() {
    let f: Fixture = serde_json::from_str(include_str!("fixtures/Qwen3.8-27B.json")).unwrap();
    assert_eq!(f.model_name.as_deref(), Some("hf_model"));
    let pack = synthetic_pack_from_fixture(&f);
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let prompt = ChatTemplate::for_pack(&reader).unwrap();
    let note = prompt
        .note
        .as_deref()
        .expect("published pack is unrecognized");
    assert!(note.contains("no known template"), "{note}");

    assert_eq!(
        PackLlmRunner::validate_chat_template_with_thought_stub(&pack.0, None)
            .unwrap()
            .as_deref(),
        Some(note)
    );
    assert_eq!(
        PackLlmRunner::validate_chat_template_with_thought_stub(&pack.0, Some(true))
            .unwrap()
            .as_deref(),
        Some(note)
    );
    let err =
        PackLlmRunner::validate_chat_template_with_thought_stub(&pack.0, Some(false)).unwrap_err();
    assert!(matches!(err, ExtRuntimeError::Validation(_)), "{err}");
    let msg = err.to_string();
    assert!(msg.contains("unknown"), "{msg}");
    assert!(msg.contains(PROMPT_ADVICE), "{msg}");

    prompt.check_thinking(None).unwrap();
    prompt.check_thinking(Some(true)).unwrap();
    assert!(matches!(
        prompt.check_thinking(Some(false)),
        Err(ExtRuntimeError::Validation(_))
    ));

    let tok = SimpleTokenizer::from_hf_bytes(&serde_json::to_vec(&f.tokenizer.unwrap()).unwrap())
        .unwrap();
    for case in &f.prompts {
        let off = case.thinking_off.as_ref().unwrap();
        for stub in [None, Some(true)] {
            let text = prompt
                .template
                .render(&case.question, stub, f.date.as_deref());
            assert_eq!(text, off.text);
            assert_eq!(prompt.encode(&tok, &text).unwrap(), off.ids);
        }
    }
}

#[test]
fn gemma4_multimodal_thinking_on_puts_system_turn_before_user_and_image() {
    let f: Fixture = serde_json::from_str(include_str!("fixtures/gemma-4-E2B-it.json")).unwrap();
    let tok = SimpleTokenizer::from_hf_bytes(&serde_json::to_vec(&f.tokenizer.unwrap()).unwrap())
        .unwrap();
    let bos = tok.token_id("<bos>").unwrap();
    let system_and_user = tok
        .encode_no_bos("<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\n")
        .unwrap();
    let image = [255_999, 258_880, 258_880, 258_880, 258_882];
    let question = &f.prompts[0].question;
    let text_on = f.prompts[0].thinking_on.as_ref().unwrap();
    for default_stub in [false, true] {
        let ids = encode_gemma4_chat(
            &tok,
            question,
            3,
            0,
            Gemma4Thinking::resolve(default_stub, Some(false)),
            Some(bos),
        )
        .unwrap();
        assert_eq!(ids[0], bos);
        assert_eq!(ids.iter().filter(|&&id| id == bos).count(), 1);
        assert_eq!(&ids[..system_and_user.len()], system_and_user.as_slice());
        assert_eq!(
            &ids[system_and_user.len()..system_and_user.len() + image.len()],
            image.as_slice()
        );
        let mut without_image = ids[..system_and_user.len()].to_vec();
        without_image.extend_from_slice(&ids[system_and_user.len() + image.len()..]);
        assert_eq!(without_image, text_on.ids);
    }
}

/// Beside an image or audio, thinking off is the text prompt with the media inserted.
#[test]
fn gemma4_multimodal_default_and_thinking_off_match_the_text_prompt() {
    for (fixture, default_stub) in [
        (include_str!("fixtures/gemma-4-E2B-it.json"), false),
        (include_str!("fixtures/gemma-4-12B-it.json"), true),
    ] {
        let f: Fixture = serde_json::from_str(fixture).unwrap();
        let tok =
            SimpleTokenizer::from_hf_bytes(&serde_json::to_vec(&f.tokenizer.unwrap()).unwrap())
                .unwrap();
        let user = tok.encode_no_bos("<bos><|turn>user\n").unwrap().len();
        for (stub, media, n_image, n_audio) in [
            (None, [255_999, 258_880, 258_882], 1, 0),
            (Some(true), [256_000, 258_881, 258_883], 0, 1),
        ] {
            let thinking = Gemma4Thinking::resolve(default_stub, stub);
            // The template trims the text here, too.
            let question = format!("  {} \n", f.prompts[0].question);
            let mut ids =
                encode_gemma4_chat(&tok, &question, n_image, n_audio, thinking, None).unwrap();
            let inserted: Vec<u32> = ids.drain(user..user + media.len()).collect();
            assert_eq!(inserted, media);
            assert_eq!(ids, f.prompts[0].thinking_off.as_ref().unwrap().ids);
        }
    }
}

#[test]
fn qwen35_moe_refuses_chat_without_known_template() {
    for (config, entries, want) in [
        (
            json!({"model_type": "qwen3_5_moe_text"}),
            Vec::new(),
            "no known template",
        ),
        (
            json!({"model_type": "qwen3_5_moe_text", "model_name": "Qwen/Qwen3.6-35B-A3B"}),
            Vec::new(),
            "no known template",
        ),
        (
            json!({"model_type": "qwen3_5_moe_text", "model_name": "Qwen/Qwen3.6-35B-A3B"}),
            vec![SynthEntry::raw_bytes(
                "chat_template.jinja",
                b"{{ messages }}".to_vec(),
            )],
            "does not recognize",
        ),
    ] {
        let pack = write_synthetic_pack(ArchFamily::Qwen35MoE, config, 0, &entries);
        let err = PackLlmRunner::validate_chat_template(&pack.0).unwrap_err();
        assert!(matches!(err, ExtRuntimeError::Validation(_)), "{err}");
        let msg = err.to_string();
        assert!(msg.contains(want), "want {want:?}, got {msg:?}");
        assert!(msg.contains(PROMPT_ADVICE), "got {msg:?}");
    }
}

/// Checks the three Qwen3-30B-A3B chat templates by SHA-256 and model name, plus end tokens.
#[test]
fn qwen3_moe_three_chat_templates() {
    let plain = "<|im_start|>user\n Hi <|im_end|>\n<|im_start|>assistant\n";
    let stub = "<|im_start|>user\n Hi <|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

    // Qwen3-30B-A3B: same digest and thought_stub behavior as dense Qwen3.
    let t_base = ChatTemplate::from_digest(
        "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8",
    )
    .unwrap();
    assert_eq!(t_base, ChatTemplate::Qwen3);
    assert_eq!(t_base.render(" Hi ", None, None), stub);
    assert_eq!(t_base.render(" Hi ", Some(true), None), stub);
    assert_eq!(t_base.render(" Hi ", Some(false), None), plain);

    // Qwen3-30B-A3B-Instruct-2507 and Qwen3-Coder-30B-A3B-Instruct: never think.
    for digest in [
        "64f85b198065d0fba2a81f37e10ed68161ce2c19a754c7100e67e0ca2ee9c326",
        "5a38bfa05833266240066aedc497decc9b00cc0d3e3b8cceea98cf530196ab06",
    ] {
        let t = ChatTemplate::from_digest(digest).unwrap();
        assert_eq!(t, ChatTemplate::ChatMl);
        for opt in [None, Some(true), Some(false)] {
            assert_eq!(t.render(" Hi ", opt, None), plain);
        }
    }

    for (model_name, want_template) in [
        ("Qwen/Qwen3-30B-A3B", ChatTemplate::Qwen3),
        ("Qwen/Qwen3-30B-A3B-Instruct-2507", ChatTemplate::ChatMl),
        ("Qwen/Qwen3-Coder-30B-A3B-Instruct", ChatTemplate::ChatMl),
    ] {
        let pack = write_synthetic_pack(
            ArchFamily::Qwen3MoE,
            json!({
                "model_type": "qwen3_moe",
                "model_name": model_name,
                "eos_token_id": 151_645u32,
            }),
            0usize,
            &[SynthEntry::config_json(
                "generation_config.json",
                &json!({"eos_token_id": [151_645u32, 151_643u32]}),
            )],
        );
        let reader = N40PackArchive::open(&pack.0).unwrap();
        let prompt = ChatTemplate::for_pack(&reader).unwrap();
        assert_eq!(prompt.note, None);
        assert_eq!(prompt.template, want_template);
        let mut eos = vec![151_645u32];
        extend_generation_eos(&reader, &mut eos).unwrap();
        assert_eq!(eos, vec![151_645u32, 151_643u32]);
    }
}
