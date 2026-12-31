use super::*;
use serde_json::json;

#[test]
fn canonical_output_is_independent_of_map_insertion_order() {
    let value: Value = serde_json::from_str(r#"{"z":{"b":0,"a":1},"a":[{"y":1,"x":0}]}"#).unwrap();
    assert_eq!(
        canonical_bytes(&value).unwrap(),
        br#"{"a":[{"x":0,"y":1}],"z":{"a":1,"b":0}}"#
    );
}

#[test]
fn manifest_is_canonical_even_in_inert_metadata() {
    let data = |fragment: &str| {
        let s = format!(
            r#"{{"assets":{{}},"extra":{{{fragment}}},"graph":{{}},"index":[],"optional":{{}},"programs":{{}},"requires":{{}}}}"#
        );
        manifest(s.as_bytes())
    };
    data(r#""n":-9007199254740991,"text":"π""#).unwrap();
    for bad in [
        r#""x":1,"x":2"#,
        r#""z":0,"a":0"#,
        r#""x":-0"#,
        r#""x":1.0"#,
        r#""x":9007199254740992"#,
        r#""x":"\n""#,
        r#""x":"\u0041""#,
        r#""π":1"#,
    ] {
        assert!(data(bad).is_err(), "{bad}");
    }
    let nested = |n| format!(r#""x":{}0{}"#, "[".repeat(n), "]".repeat(n));
    data(&nested(46)).unwrap();
    assert!(data(&nested(47)).is_err());
}

#[test]
fn feature_support_is_separate_from_json_validity() {
    let mut doc = json!({"assets":{},"extra":{},"graph":{},"index":[],
        "optional":{"example/b":[1,"unknown"]},"programs":{},"requires":{"xyloq/core":[1,"1.0"]}});
    let parse = |doc: &Value| manifest(&canonical_bytes(doc).unwrap());
    parse(&doc).unwrap();
    doc["requires"]["xyloq/core"][0] = json!(2);
    assert!(matches!(parse(&doc), Err(Unsupported(_))));
    doc["requires"]["xyloq/core"][0] = json!(true);
    assert!(matches!(parse(&doc), Err(Invalid(_))));
}

#[test]
fn finite_values_and_checked_sizes() {
    values("bf16", &0x7f7fu16.to_le_bytes()).unwrap();
    assert!(values("bf16", &0x7f80u16.to_le_bytes()).is_err());
    assert!(values("f16", &0xfc00u16.to_le_bytes()).is_err());
    assert!(values("f32", &f32::NAN.to_le_bytes()).is_err());
    assert!(values("f64", &f64::INFINITY.to_le_bytes()).is_err());
    assert!(values("bool", &[0, 1, 2]).is_err());
    assert!(size("i64", &[2147483647; 8]).is_err());
    assert_eq!(size("i64", &[2147483647, 2147483647, 0]).unwrap(), 0);
}

#[test]
fn subject_ignores_storage_location() {
    let mut data = [0u8; ROW + 65];
    data[ROW] = b'X';
    data[8] = 2;
    data[9] = 1;
    data[12..16].copy_from_slice(&((BLOCK + 1) as u32).to_le_bytes());
    data[52..60].copy_from_slice(&(BLOCK + 1).to_le_bytes());
    let inline = index(&data, 1, 1, 0, &json!({})).unwrap().subject;
    data[10] = 1;
    let external = index(&data, 1, 1, 1, &json!({})).unwrap();
    assert_eq!(inline, external.subject);
    assert_eq!(external.parts[1].length, BLOCK + 4096);
    assert!(index(&data[..ROW + 33], 1, 1, 1, &json!({})).is_err());
    data[ROW + 32] = 1;
    assert_ne!(inline, index(&data, 1, 1, 1, &json!({})).unwrap().subject);
}

fn passthrough() -> Value {
    json!({"sets":{},"resources":{},"states":{},
      "entries":{"main":{"fn":"f00","in":[["x","u8",[],"1"]],"out":[["y","u8",[],"1"]],"bounds":{},"read":[],"write":[]}},
      "functions":{"f00":{"in":[["x","u8"]],"body":[],"out":["x"]}}})
}

#[test]
fn cached_paths_cycles_and_unused_functions() {
    let mut g = passthrough();
    let rows = Rows {
        data: &[],
        n: 0,
        names: 0,
    };
    for i in 1..=32 {
        g["functions"][format!("f{i:02}")] = json!({"in":[["x","u8"]],
            "body":[[["y"],"call",["x"],[format!("f{:02}",i-1)]]],"out":["y"]});
        assert_eq!(graph::validate(&g, &rows, false).is_ok(), i < 32);
    }
    let mut g = passthrough();
    g["functions"]["f00"]["body"] = json!([[["y"], "call", ["x"], ["f00"]]]);
    assert!(graph::validate(&g, &rows, false).is_err());
    g["functions"]["f00"]["body"] = json!([[["y"], "div", ["x", "x"], []]]);
    assert!(graph::validate(&g, &rows, false).is_err());
}

#[test]
fn qualified_composition_allows_calls_but_no_direct_row_access() {
    let mut data = [0u8; ROW + 33];
    data[8] = 2;
    data[52] = 1;
    data[ROW] = b'W';
    let rows = Rows {
        data: &data,
        n: 1,
        names: 1,
    };
    let mut g = passthrough();
    g["sets"] = json!({"example/step":1,"example/leaf":1,"example/composite":2});
    let f = &mut g["functions"];
    f["example/leaf"] = f["f00"].clone();
    f["f00"]["out"] = json!(["$W"]);
    f["example/step"] = json!({
        "in":[["i","i64"],["x","u8"]],
        "body":[[["go"],"lit",[],["bool",1]]],"out":["x","go"]
    });
    f["example/composite"] = json!({
        "in":[["x","u8"],["n","i64"],["p","bool"]],
        "body":[
            [["a"],"call",["x"],["f00"]],
            [["b"],"example/leaf",["a"],[]],
            [["c"],"if",["p","b"],["example/leaf","f00"]],
            [["d","k"],"loop",["n","c"],["example/step",3]]
        ],"out":["d"]
    });
    graph::validate(&g, &rows, false).unwrap();
    for field in ["/body/0/2/0", "/out/0"] {
        let mut bad = g.clone();
        *bad["functions"]["example/composite"]
            .pointer_mut(field)
            .unwrap() = json!("$W");
        assert!(matches!(
            graph::validate(&bad, &rows, false),
            Err(Invalid("row in qualified function"))
        ));
    }
    g["functions"]["example/leaf"]["body"] = json!([[["a"], "example/leaf", ["x"], []]]);
    assert!(matches!(
        graph::validate(&g, &rows, false),
        Err(Invalid("recursive call"))
    ));
}

#[test]
fn inline_program_is_rejected() {
    let doc = json!({"assets":{},"requires":{"xyloq/dispatch":[1,"1.0"]},"programs":{"x":{"slots":{},"steps":[]}}});
    assert!(
        programs::validate(
            &doc,
            &Rows {
                data: &[],
                n: 0,
                names: 0
            },
            &graph::Functions::new()
        )
        .is_err()
    );
}

#[test]
fn bounded_writes() {
    let g = json!({"states":{"h":["u64",[[16,4096]],null]}});
    for n in [0, 8, 16, 4096, 4097] {
        let req = json!({"state":"h","dtype":"u64","shape":[n]});
        assert_eq!(
            graph::replacement(&g, &req).is_ok(),
            (16..=4096).contains(&n)
        );
    }
}
