#![allow(dead_code)]
#[path = "../json.rs"]
mod json;
#[path = "../tokenizer.rs"]
mod tokenizer;
#[path = "../chat.rs"]
mod chat;

use chat::*;
use json::parse;
use std::time::Instant;
use tokenizer::Tokenizer;

const S0: &[u32] = &[1, 22177, 1044, 4304, 1033];
const S1: &[u32] = &[1, 1784, 7586, 22980, 94137, 72993, 2136, 1032, 1049, 1051, 42757, 25007, 1046];
const S2: &[u32] = &[1, 28117, 2830, 1690, 1512, 1293, 41727, 51714, 29706, 1044, 4304, 31473, 2002];
const S3: &[u32] = &[1, 3149, 9111, 4990, 3640, 1293, 1850, 1308, 1693, 1308, 1534, 1032, 1050, 2849, 9111, 4990, 1045, 1049, 1041, 1867, 9111, 4990, 1045, 1050, 1456];
const S4: &[u32] = &[1, 1067, 4032, 1337, 98355, 7677, 35088, 2251, 7307, 9755, 30367, 15199, 38243, 2897];
const S5: &[u32] = &[1, 1240, 1159, 1154, 1128, 1226, 1156, 1168, 45383, 119685, 1145, 1139, 1240, 1159, 1143, 1189, 4304, 119685, 1140, 1141, 1033];
const S6: &[u32] = &[1, 10, 25708, 1010, 4568, 1584, 1261, 20351, 27089, 1046, 11, 1010, 10, 3263, 1010, 7493, 1395, 1032, 1050, 1043, 1050, 1063, 11, 1010, 10, 1503, 19464, 1010, 12];
const S7: &[u32] = &[1, 10, 25708, 1010, 11, 1010, 10, 3263, 1010, 37133, 11, 1010, 10, 1503, 19464, 1010, 12, 13];
const S8: &[u32] = &[1, 10, 3263, 1010, 7493, 1395, 1278, 17253, 1294, 6993, 1063, 11, 1010, 10, 1503, 19464, 1010, 12, 1073, 2534, 1317, 3690, 2012, 1095, 45629, 13, 1010, 14, 1010, 1060, 5165, 94314, 1095, 45629, 1561, 1060, 31960, 1061, 29363, 1561, 42572, 1010, 1885, 31960, 1561, 1885, 5165, 1561, 15, 1010, 11, 1010];
const S9: &[u32] = &[1, 1032, 8924, 14133, 8217, 1267, 88181, 1010, 21067, 1256, 49875, 1032, 6421, 26433, 5385, 1032, 1013, 1010];

fn main() {
    let t0 = Instant::now();
    let tok_path = std::env::var("NEMOTRON_TOKENIZER")
        .unwrap_or_else(|_| "weights/tokenizer.json".to_string());
    let tk = Tokenizer::load(std::path::Path::new(&tok_path))
        .expect("load tokenizer");
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "tokenizer loaded in {:.1} ms (vocab={}, merges={}, added={})",
        load_ms,
        tk.vocab_len(),
        tk.merge_count(),
        tk.added_count()
    );

    let strings = [
        "Hello, world!",
        "The quick brown fox jumps over 13 lazy dogs.",
        "fn main() {\n    println!(\"hello, world!\");\n}\n",
        "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n",
        "Café naïve résumé — straße 日本語 한국어",
        "🚀✨ Hello 👋🏽 world 🌍!",
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>",
        "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>",
        "<|im_start|>user\nWhat is the weather in Paris?<|im_end|>\n<|im_start|>assistant\n<think>I need to call get_weather</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\n<|im_end|>\n",
        "  leading\ttabs\n\nmultiple\nlines   trailing  ... --- /// \r\n",
    ];
    let goldens: [&[u32]; 10] = [S0, S1, S2, S3, S4, S5, S6, S7, S8, S9];
    let mut ok_count = 0usize;
    for (i, (s, gold)) in strings.iter().zip(goldens.iter()).enumerate() {
        let got = tk.encode(s, true);
        if got == *gold {
            ok_count += 1;
            println!("  tokenizer string {i}: OK ({} ids)", got.len());
        } else {
            println!("  tokenizer string {i}: MISMATCH");
            println!("    expected: {:?}", gold);
            println!("    got:      {:?}", got);
            for (j, (a, b)) in gold.iter().zip(got.iter()).enumerate() {
                if a != b {
                    println!(
                        "    first diff at {j}: expected {} ({:?}) got {} ({:?})",
                        a,
                        tk.id_to_token(*a),
                        b,
                        tk.id_to_token(*b)
                    );
                    break;
                }
            }
        }
        let dec = tk.decode(&got);
        let expect_dec = format!("<s>{s}");
        assert_eq!(dec, expect_dec, "decode roundtrip failed for string {i}");
    }
    assert_eq!(ok_count, 10, "tokenizer must match all 10 golden strings");
    println!("TOKENIZER EXACT MATCH: {ok_count}/10");

    // No-BOS encoding and special token ids.
    assert_eq!(tk.encode("", true), vec![1]);
    assert_eq!(tk.encode("", false), Vec::<u32>::new());
    assert_eq!(tk.encode("</s>", false), vec![2]);
    assert_eq!(tk.encode("<|im_start|>", false), vec![10]);
    assert_eq!(tk.encode("<|im_end|>", false), vec![11]);
    assert_eq!(tk.encode("<think>", false), vec![12]);
    assert_eq!(tk.encode("</think>", false), vec![13]);
    assert_eq!(tk.encode("<tool_call>", false), vec![14]);
    assert_eq!(tk.encode("</tool_call>", false), vec![15]);
    assert_eq!(tk.encode("<tool_response>", false), vec![16]);
    assert_eq!(tk.encode("</tool_response>", false), vec![17]);
    assert_eq!(tk.decode(&tk.encode("Hello, world!", false)), "Hello, world!");
    println!("  special tokens + no-BOS encode/decode: OK");

    // Streaming UTF-8 decoder across multibyte token boundaries.
    let mut sd = tk.stream_decoder();
    let emoji = "🚀✨ café";
    let mut all = String::new();
    for &b in emoji.as_bytes() {
        all.push_str(&sd.push_bytes(&[b]));
    }
    all.push_str(&sd.finish());
    assert_eq!(all, emoji, "stream decoder must reassemble split UTF-8");
    let mut sd2 = tk.stream_decoder();
    let ids = tk.encode(emoji, false);
    let mut all2 = String::new();
    for id in ids {
        all2.push_str(&sd2.push_token(&tk, id));
    }
    all2.push_str(&sd2.finish());
    assert_eq!(all2, emoji);
    println!("  StreamDecoder incremental UTF-8: OK");

    // JSON parser/serializer checks.
    let j = parse(br#"{"z":1,"a":[true,null,"x\ny"],"u":"\u00e9\ud83d\ude80"}"#).unwrap();
    assert_eq!(j.as_obj().unwrap()[0].0, "z");
    assert_eq!(j.get("u").unwrap().as_str().unwrap(), "é🚀");
    assert_eq!(
        j.to_json_string(),
        r#"{"z":1,"a":[true,null,"x\ny"],"u":"é🚀"}"#
    );
    let round = parse(j.to_json_string().as_bytes()).unwrap();
    assert_eq!(round, j);
    println!("  JSON parser/serializer (order, escapes, surrogate pairs): OK");

    // Chat template rendering tests.
    let msgs_a = vec![Message::new("user", "Hi")];
    let prompt_a = render_chat_prompt(&msgs_a, &[], true);
    assert_eq!(
        prompt_a,
        "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>"
    );

    let msgs_b = vec![
        Message::new("system", "You are helpful."),
        Message::new("user", "Hello"),
    ];
    let prompt_b = render_chat_prompt(&msgs_b, &[], false);
    assert_eq!(
        prompt_b,
        "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think></think>"
    );
    println!("  chat template basic (with/without system, thinking on/off): OK");

    let tools_json = parse(r#"[
      {"type":"function","function":{
        "name":"get_weather",
        "description":"Get weather",
        "parameters":{
          "type":"object",
          "properties":{
            "city":{"type":"string","description":"City name"},
            "units":{"type":"string","description":"Units","enum":["celsius","fahrenheit"]}
          },
          "required":["city"],
          "additionalProperties":false
        }
      }}
    ]"#.as_bytes()).unwrap();
    let tools = parse_tools(tools_json.as_arr().unwrap());
    let msgs_tools = vec![
        Message::new("system", "You are helpful."),
        Message::new("user", "Weather in Paris?"),
    ];
    let prompt_tools = render_chat_prompt(&msgs_tools, &tools, true);
    let expected_tools_prefix = "<|im_start|>system\nYou are helpful.\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n<function>\n<name>get_weather</name>\n<description>Get weather</description>\n<parameters>\n<parameter>\n<name>city</name>\n<type>string</type>\n<description>City name</description>\n</parameter>\n<parameter>\n<name>units</name>\n<type>string</type>\n<description>Units</description>\n<enum>[\"celsius\", \"fahrenheit\"]</enum>\n</parameter>\n<additionalProperties>False</additionalProperties>\n<required>[\"city\"]</required>\n</parameters>\n</function>\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:";
    assert!(
        prompt_tools.starts_with(expected_tools_prefix),
        "tools block mismatch:\n{}",
        prompt_tools
    );
    assert!(prompt_tools.ends_with("</IMPORTANT><|im_end|>\n<|im_start|>user\nWeather in Paris?<|im_end|>\n<|im_start|>assistant\n<think>"));
    println!("  chat template tools block (OpenAI function schema): OK");

    // Multi-turn with reasoning + tool_calls + consecutive tool responses.
    let mt_json = parse(r#"[
      {"role":"system","content":"You are helpful."},
      {"role":"user","content":"Weather in Paris?"},
      {"role":"assistant","content":"","reasoning_content":"I should call the tool.",
       "tool_calls":[{"id":"call_1","type":"function","function":{
         "name":"get_weather","arguments":"{\"city\":\"Paris\",\"units\":\"celsius\"}"}}]},
      {"role":"tool","tool_call_id":"call_1","content":"{\"temp\":20}"},
      {"role":"tool","tool_call_id":"call_2","content":"{\"condition\":\"sunny\"}"},
      {"role":"user","content":"Thanks"}
    ]"#.as_bytes()).unwrap();
    let mt_msgs = parse_messages(mt_json.as_arr().unwrap());
    let prompt_mt = render_chat_prompt(&mt_msgs, &tools, true);
    let expected_mt = "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nWeather in Paris?<|im_end|>\n<|im_start|>assistant\n<think>I should call the tool.</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=units>\ncelsius\n</parameter>\n</function>\n</tool_call>\n<|im_end|>\n<|im_start|>tool\n<tool_response>\n{\"temp\":20}\n</tool_response>\n<tool_response>\n{\"condition\":\"sunny\"}\n</tool_response>\n<|im_end|>\n<|im_start|>user\nThanks<|im_end|>\n<|im_start|>assistant\n<think>";
    // Note: tools are passed too, so compare the part after the system block.
    let expected_mt_suffix = expected_mt.splitn(2, "<|im_end|>\n").nth(1).unwrap();
    assert!(
        prompt_mt.ends_with(expected_mt_suffix),
        "multi-turn mismatch:\n{}",
        prompt_mt
    );
    // Verify assistant with tool_calls and no reasoning/content emits <think></think><tool_call>.
    let empty_tc = parse_messages(parse(r#"[{"role":"assistant","content":null,"tool_calls":[{"type":"function","function":{"name":"ping","arguments":{"x":1}}}]}]"#.as_bytes()).unwrap().as_arr().unwrap());
    let p_empty_tc = render_chat_prompt(&empty_tc, &[], false);
    assert!(p_empty_tc.contains("<|im_start|>assistant\n<think></think>\n<tool_call>\n<function=ping>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>\n<|im_end|>\n"));
    println!("  chat template multi-turn + tool_response + tool_calls: OK");

    // Output parser: thinking + content + multiple tool calls.
    let raw = "Let me check the weather.\n</think>\n\nI'll call two tools.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=units>\n{\"metric\": true, \"days\": 3}\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=search>\n<parameter=query>\nrust \"json\" parser\n</parameter>\n<parameter=limit>\n5\n</parameter>\n<parameter=exact>\ntrue\n</parameter>\n</function>\n</tool_call>";
    let parsed = parse_assistant_output(raw, true);
    assert_eq!(parsed.reasoning_content, "Let me check the weather.");
    assert_eq!(parsed.content, "I'll call two tools.");
    assert_eq!(parsed.tool_calls.len(), 2);
    assert_eq!(parsed.tool_calls[0].name, "get_weather");
    assert_eq!(
        parsed.tool_calls[0].arguments,
        r#"{"city":"Paris","units":{"metric":true,"days":3}}"#
    );
    assert_eq!(parsed.tool_calls[1].name, "search");
    assert_eq!(
        parsed.tool_calls[1].arguments,
        r#"{"query":"rust \"json\" parser","limit":5,"exact":true}"#
    );
    assert!(parsed.tool_calls[0].id.starts_with("call_"));
    let tc_json = parsed.tool_calls[0].to_json();
    assert_eq!(tc_json.get("type").unwrap().as_str(), Some("function"));
    assert_eq!(
        tc_json.get("function").unwrap().get("name").unwrap().as_str(),
        Some("get_weather")
    );
    println!("  parse_assistant_output (thinking + content + 2 XML tool calls): OK");

    // Non-thinking output (started_in_thinking=false).
    let p2 = parse_assistant_output("Just a normal answer.", false);
    assert_eq!(p2.reasoning_content, "");
    assert_eq!(p2.content, "Just a normal answer.");
    assert!(p2.tool_calls.is_empty());
    let p3 = parse_assistant_output("<think>Some thought</think>Final answer", false);
    assert_eq!(p3.reasoning_content, "Some thought");
    assert_eq!(p3.content, "Final answer");
    println!("  parse_assistant_output non-thinking: OK");

    // Streaming parser fed in small chunks (including across tag boundaries).
    let mut sp = StreamParser::new(true);
    let mut streamed_reasoning = String::new();
    let mut streamed_content = String::new();
    let mut tc_events = 0usize;
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let step = ((i % 3) + 1).min(bytes.len() - i);
        // ensure char boundary
        let mut end = i + step;
        while end < bytes.len() && !raw.is_char_boundary(end) {
            end += 1;
        }
        let chunk = &raw[i..end];
        for ev in sp.feed(chunk) {
            match ev {
                ParseEvent::Reasoning(s) => streamed_reasoning.push_str(&s),
                ParseEvent::Content(s) => streamed_content.push_str(&s),
                ParseEvent::ToolCall(_) => tc_events += 1,
            }
        }
        i = end;
    }
    for ev in sp.finish() {
        match ev {
            ParseEvent::Reasoning(s) => streamed_reasoning.push_str(&s),
            ParseEvent::Content(s) => streamed_content.push_str(&s),
            ParseEvent::ToolCall(_) => tc_events += 1,
        }
    }
    let sres = sp.result();
    assert_eq!(sres.reasoning_content, parsed.reasoning_content);
    assert_eq!(sres.content, parsed.content);
    assert_eq!(sres.tool_calls.len(), 2);
    assert_eq!(sres.tool_calls[0].arguments, parsed.tool_calls[0].arguments);
    assert_eq!(sres.tool_calls[1].arguments, parsed.tool_calls[1].arguments);
    assert_eq!(streamed_reasoning.trim(), parsed.reasoning_content);
    assert_eq!(streamed_content.trim(), parsed.content);
    assert_eq!(tc_events, 2);
    println!("  StreamParser chunked streaming (thinking + content + tool calls): OK");

    println!("ALL TESTS PASSED");
}
