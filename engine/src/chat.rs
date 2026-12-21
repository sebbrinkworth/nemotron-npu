//! Nemotron Cascade-3 chat template renderer + assistant output / XML
//! tool-call parser with incremental streaming support.
//! Mirrors `weights/chat_template.jinja` and the documented tool_call format.

use crate::json::{parse, write_json_string_opt, JsonValue};

// ------------------------- Python/Jinja compatible JSON -------------------------

fn jinja_json_string(s: &str, out: &mut String) {
    let mut tmp = String::new();
    write_json_string_opt(s, &mut tmp, true);
    // Jinja's htmlsafe_json_dumps escapes HTML-sensitive characters.
    for ch in tmp.chars() {
        match ch {
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            '\'' => out.push_str("\\u0027"),
            c => out.push(c),
        }
    }
}

/// Matches Python `json.dumps(v, sort_keys=True, ensure_ascii=True)` as used
/// by Jinja's `| tojson` filter (default separators `, ` and `: `).
pub fn tojson_jinja(v: &JsonValue) -> String {
    let mut out = String::new();
    tojson_jinja_into(v, &mut out);
    out
}

fn tojson_jinja_into(v: &JsonValue, out: &mut String) {
    match v {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JsonValue::Number(n) => {
            if n.is_finite() && n.fract() == 0.0 && n.abs() < 9.0e15 {
                out.push_str(&( *n as i64 ).to_string());
            } else if n.is_finite() {
                out.push_str(&n.to_string());
            } else {
                out.push_str("null");
            }
        }
        JsonValue::String(s) => jinja_json_string(s, out),
        JsonValue::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                tojson_jinja_into(x, out);
            }
            out.push(']');
        }
        JsonValue::Object(o) => {
            let mut idx: Vec<usize> = (0..o.len()).collect();
            idx.sort_by(|&a, &b| o[a].0.cmp(&o[b].0));
            out.push('{');
            for (j, &i) in idx.iter().enumerate() {
                if j > 0 {
                    out.push_str(", ");
                }
                jinja_json_string(&o[i].0, out);
                out.push_str(": ");
                tojson_jinja_into(&o[i].1, out);
            }
            out.push('}');
        }
    }
}

/// Python `str(value)` semantics for scalar JSON values.
fn py_str(v: &JsonValue) -> String {
    match v {
        JsonValue::Null => "None".to_string(),
        JsonValue::Bool(b) => (if *b { "True" } else { "False" }).to_string(),
        JsonValue::Number(n) => {
            if n.is_finite() && n.fract() == 0.0 && n.abs() < 9.0e15 {
                (*n as i64).to_string()
            } else {
                n.to_string()
            }
        }
        JsonValue::String(s) => s.clone(),
        other => other.to_json_string(),
    }
}

// ------------------------- Public data types -------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// OpenAI-style JSON-encoded arguments object string.
    pub arguments: String,
    /// Parsed arguments object (preserves parameter insertion order).
    pub arguments_json: JsonValue,
}

impl ToolCall {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::Object(vec![
            ("id".to_string(), JsonValue::String(self.id.clone())),
            ("type".to_string(), JsonValue::String("function".to_string())),
            (
                "function".to_string(),
                JsonValue::Object(vec![
                    ("name".to_string(), JsonValue::String(self.name.clone())),
                    (
                        "arguments".to_string(),
                        JsonValue::String(self.arguments.clone()),
                    ),
                ]),
            ),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct Message {
    pub role: String,
    pub content: Option<String>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub name: Option<String>,
    pub tool_call_id: Option<String>,
}

impl Message {
    pub fn new(role: &str, content: &str) -> Self {
        Message {
            role: role.to_string(),
            content: Some(content.to_string()),
            reasoning_content: None,
            tool_calls: Vec::new(),
            name: None,
            tool_call_id: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ToolDef {
    pub name: String,
    pub description: Option<String>,
    pub parameters: Option<JsonValue>,
    /// The function object itself (after unwrapping OpenAI `tool.function`).
    pub raw: JsonValue,
}

// ------------------------- Parsing OpenAI JSON inputs -------------------------

pub fn parse_tools(tools: &[JsonValue]) -> Vec<ToolDef> {
    let mut out = Vec::with_capacity(tools.len());
    for t in tools {
        let fnobj = t.get("function").unwrap_or(t);
        let name = fnobj
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let description = fnobj.get("description").map(|v| match v {
            JsonValue::String(s) => s.clone(),
            other => py_str(other),
        });
        let parameters = fnobj.get("parameters").cloned();
        out.push(ToolDef {
            name,
            description,
            parameters,
            raw: fnobj.clone(),
        });
    }
    out
}

pub fn parse_messages(messages: &[JsonValue]) -> Vec<Message> {
    let mut out = Vec::with_capacity(messages.len());
    for m in messages {
        let role = m
            .get("role")
            .and_then(|v| v.as_str())
            .unwrap_or("user")
            .to_string();
        let content = match m.get("content") {
            None | Some(JsonValue::Null) => None,
            Some(JsonValue::String(s)) => Some(s.clone()),
            Some(other) => Some(py_str(other)),
        };
        let reasoning_content = m
            .get("reasoning_content")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let name = m
            .get("name")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string());
        let tool_call_id = m
            .get("tool_call_id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let mut tool_calls = Vec::new();
        if let Some(arr) = m.get("tool_calls").and_then(|v| v.as_arr()) {
            for (idx, tc) in arr.iter().enumerate() {
                let fnobj = tc.get("function").unwrap_or(tc);
                let fname = fnobj
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let args_json = match fnobj.get("arguments") {
                    Some(JsonValue::String(s)) => {
                        parse(s.as_bytes()).unwrap_or_else(|_| JsonValue::Object(Vec::new()))
                    }
                    Some(v) => v.clone(),
                    None => JsonValue::Object(Vec::new()),
                };
                if !args_json.is_object() {
                    // Template iterates arguments as a mapping.
                }
                let id = tc
                    .get("id")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| format!("call_{idx}"));
                tool_calls.push(ToolCall {
                    id,
                    name: fname,
                    arguments: args_json.to_json_string(),
                    arguments_json: args_json,
                });
            }
        }
        out.push(Message {
            role,
            content,
            reasoning_content,
            tool_calls,
            name,
            tool_call_id,
        });
    }
    out
}

// ------------------------- Chat template rendering -------------------------

fn render_extra_keys(json_dict: &JsonValue, handled: &[&str], out: &mut String) {
    if let JsonValue::Object(entries) = json_dict {
        for (k, v) in entries {
            if handled.iter().any(|h| h == k) {
                continue;
            }
            match v {
                JsonValue::Object(_) | JsonValue::Array(_) => {
                    out.push_str("\n<");
                    out.push_str(k);
                    out.push('>');
                    out.push_str(&tojson_jinja(v));
                    out.push_str("</");
                    out.push_str(k);
                    out.push('>');
                }
                other => {
                    out.push_str("\n<");
                    out.push_str(k);
                    out.push('>');
                    out.push_str(&py_str(other));
                    out.push_str("</");
                    out.push_str(k);
                    out.push('>');
                }
            }
        }
    }
}

fn render_tool_block(tools: &[ToolDef], out: &mut String) {
    out.push_str("# Tools\n\nYou have access to the following functions:\n\n<tools>");
    for tool in tools {
        out.push_str("\n<function>\n<name>");
        out.push_str(&tool.name);
        out.push_str("</name>");
        if let Some(desc) = &tool.description {
            out.push_str("\n<description>");
            out.push_str(desc.trim());
            out.push_str("</description>");
        }
        out.push_str("\n<parameters>");
        if let Some(params) = &tool.parameters {
            if params.is_object() {
                if let Some(props) = params.get("properties").and_then(|v| v.as_obj()) {
                    for (param_name, param_fields) in props {
                        out.push_str("\n<parameter>\n<name>");
                        out.push_str(param_name);
                        out.push_str("</name>");
                        if let Some(t) = param_fields.get("type") {
                            out.push_str("\n<type>");
                            out.push_str(&py_str(t));
                            out.push_str("</type>");
                        }
                        if let Some(d) = param_fields.get("description") {
                            out.push_str("\n<description>");
                            out.push_str(py_str(d).trim());
                            out.push_str("</description>");
                        }
                        if let Some(e) = param_fields.get("enum") {
                            out.push_str("\n<enum>");
                            out.push_str(&tojson_jinja(e));
                            out.push_str("</enum>");
                        }
                        render_extra_keys(
                            param_fields,
                            &["name", "type", "description", "enum"],
                            out,
                        );
                        out.push_str("\n</parameter>");
                    }
                }
                render_extra_keys(params, &["type", "properties", "required"], out);
                if let Some(req) = params.get("required") {
                    out.push_str("\n<required>");
                    out.push_str(&tojson_jinja(req));
                    out.push_str("</required>");
                }
            }
        }
        out.push_str("\n</parameters>");
        render_extra_keys(&tool.raw, &["type", "name", "description", "parameters"], out);
        out.push_str("\n</function>");
    }
    out.push_str("\n</tools>");
    out.push_str("\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
}

fn render_assistant_tool_call(tc: &ToolCall, out: &mut String) {
    out.push_str("<tool_call>\n<function=");
    out.push_str(&tc.name);
    out.push_str(">\n");
    if let JsonValue::Object(entries) = &tc.arguments_json {
        for (k, v) in entries {
            out.push_str("<parameter=");
            out.push_str(k);
            out.push_str(">\n");
            match v {
                JsonValue::Object(_) | JsonValue::Array(_) => {
                    out.push_str(&tojson_jinja(v));
                }
                other => out.push_str(&py_str(other)),
            }
            out.push_str("\n</parameter>\n");
        }
    }
    out.push_str("</function>\n</tool_call>\n");
}

/// Render the exact Nemotron Cascade-3 `chat_template.jinja` prompt.
pub fn render_chat_prompt(messages: &[Message], tools: &[ToolDef], enable_thinking: bool) -> String {
    let mut out = String::new();

    let (system_message, loop_messages): (Option<&str>, &[Message]) =
        if !messages.is_empty() && messages[0].role == "system" {
            (
                Some(messages[0].content.as_deref().unwrap_or("")),
                &messages[1..],
            )
        } else {
            (Some(""), messages)
        };
    let system_message = system_message.unwrap_or("");

    // System header is always emitted (even when system message is absent).
    out.push_str("<|im_start|>system\n");
    out.push_str(system_message);
    if !tools.is_empty() {
        if !system_message.is_empty() {
            out.push_str("\n\n");
        }
        render_tool_block(tools, &mut out);
    }
    out.push_str("<|im_end|>\n");

    for (idx, message) in loop_messages.iter().enumerate() {
        match message.role.as_str() {
            "assistant" => {
                let content_val = message.content.clone().unwrap_or_default();
                let content: String = if let Some(rc) = &message.reasoning_content {
                    if !rc.trim().is_empty() {
                        format!(
                            "<think>{}</think>{}",
                            rc.trim(),
                            content_val.trim()
                        )
                    } else if !content_val.contains("<think>") && !content_val.contains("</think>") {
                        format!("<think></think>{}", content_val)
                    } else {
                        content_val.clone()
                    }
                } else if !content_val.contains("<think>") && !content_val.contains("</think>") {
                    format!("<think></think>{}", content_val)
                } else {
                    content_val.clone()
                };

                if !message.tool_calls.is_empty() {
                    out.push_str("<|im_start|>assistant\n");
                    if !content.trim().is_empty() {
                        out.push_str(content.trim());
                        out.push('\n');
                    } else {
                        out.push_str("<think></think>");
                    }
                    for tc in &message.tool_calls {
                        render_assistant_tool_call(tc, &mut out);
                    }
                    out.push_str("<|im_end|>\n");
                } else {
                    out.push_str("<|im_start|>assistant\n");
                    out.push_str(content.trim());
                    out.push_str("<|im_end|>\n");
                }
            }
            "user" | "system" => {
                out.push_str("<|im_start|>");
                out.push_str(&message.role);
                out.push('\n');
                out.push_str(message.content.as_deref().unwrap_or(""));
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                if idx > 0 && loop_messages[idx - 1].role != "tool" {
                    out.push_str("<|im_start|>tool\n");
                }
                out.push_str("<tool_response>\n");
                out.push_str(message.content.as_deref().unwrap_or(""));
                out.push_str("\n</tool_response>\n");
                let is_last = idx + 1 == loop_messages.len();
                let next_is_tool = !is_last && loop_messages[idx + 1].role == "tool";
                if is_last || !next_is_tool {
                    out.push_str("<|im_end|>\n");
                }
            }
            other => {
                out.push_str("<|im_start|>");
                out.push_str(other);
                out.push('\n');
                out.push_str(message.content.as_deref().unwrap_or(""));
                out.push_str("<|im_end|>\n");
            }
        }
    }

    if enable_thinking {
        out.push_str("<|im_start|>assistant\n<think>");
    } else {
        out.push_str("<|im_start|>assistant\n<think></think>");
    }
    out
}

pub fn render_chat_prompt_json(
    messages: &[JsonValue],
    tools: &[JsonValue],
    enable_thinking: bool,
) -> String {
    let msgs = parse_messages(messages);
    let tds = parse_tools(tools);
    render_chat_prompt(&msgs, &tds, enable_thinking)
}

// ------------------------- Output / tool-call parsing -------------------------

#[derive(Debug, Clone, PartialEq)]
pub enum ParseEvent {
    Reasoning(String),
    Content(String),
    ToolCall(ToolCall),
}

#[derive(Debug, Clone)]
pub struct ParsedAssistant {
    pub reasoning_content: String,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn make_tool_call_id(seed: u64, name: &str, arguments: &str) -> String {
    let mut s = Vec::with_capacity(16 + name.len() + arguments.len());
    s.extend_from_slice(&seed.to_le_bytes());
    s.extend_from_slice(name.as_bytes());
    s.extend_from_slice(arguments.as_bytes());
    format!("call_{:016x}", fnv1a(&s))
}

fn strip_one_newline(s: &str) -> &str {
    let mut v = s;
    if let Some(rest) = v.strip_prefix("\r\n") {
        v = rest;
    } else if let Some(rest) = v.strip_prefix('\n') {
        v = rest;
    }
    if let Some(rest) = v.strip_suffix("\r\n") {
        v = rest;
    } else if let Some(rest) = v.strip_suffix('\n') {
        v = rest;
    }
    v
}

fn parse_parameter_value(raw: &str) -> JsonValue {
    let trimmed = strip_one_newline(raw);
    match parse(trimmed.as_bytes()) {
        Ok(v) => v,
        Err(_) => JsonValue::String(trimmed.to_string()),
    }
}

/// Parse the contents of a `<tool_call> ... </tool_call>` block.
pub fn parse_tool_call_body(body: &str, seed: u64) -> ToolCall {
    let mut name = String::new();
    let mut args: Vec<(String, JsonValue)> = Vec::new();

    let mut pos = 0usize;
    if let Some(fi) = body.find("<function=") {
        let start = fi + "<function=".len();
        if let Some(rel_end) = body[start..].find('>') {
            name = body[start..start + rel_end].trim().to_string();
            pos = start + rel_end + 1;
        }
    } else {
        // Fallback: maybe bare name followed by parameters.
        pos = 0;
    }

    while let Some(pi_rel) = body[pos..].find("<parameter=") {
        let pi = pos + pi_rel;
        let kstart = pi + "<parameter=".len();
        let Some(gt_rel) = body[kstart..].find('>') else {
            break;
        };
        let key = body[kstart..kstart + gt_rel].trim().to_string();
        let vstart = kstart + gt_rel + 1;
        let (vraw, next) = if let Some(end_rel) = body[vstart..].find("</parameter>") {
            (
                &body[vstart..vstart + end_rel],
                vstart + end_rel + "</parameter>".len(),
            )
        } else {
            (&body[vstart..], body.len())
        };
        args.push((key, parse_parameter_value(vraw)));
        pos = next;
        if pos >= body.len() {
            break;
        }
    }

    let arguments_json = JsonValue::Object(args);
    let arguments = arguments_json.to_json_string();
    let id = make_tool_call_id(seed, &name, &arguments);
    ToolCall {
        id,
        name,
        arguments,
        arguments_json,
    }
}

const TAGS: &[&str] = &["<think>", "</think>", "<tool_call>", "</tool_call>"];

fn longest_tag_prefix_suffix(s: &str) -> usize {
    let bytes = s.as_bytes();
    let max_k = s.len().min(12);
    for k in (1..=max_k).rev() {
        if !s.is_char_boundary(s.len() - k) {
            continue;
        }
        let suffix = &s[s.len() - k..];
        for tag in TAGS {
            if tag.starts_with(suffix) {
                return k;
            }
        }
        let _ = bytes;
    }
    0
}

/// Incremental streaming parser over generated assistant text.
pub struct StreamParser {
    started_in_thinking: bool,
    in_think: bool,
    in_tool: bool,
    pending: String,
    pub reasoning_content: String,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
    counter: u64,
}

impl StreamParser {
    pub fn new(started_in_thinking: bool) -> Self {
        StreamParser {
            started_in_thinking,
            in_think: started_in_thinking,
            in_tool: false,
            pending: String::new(),
            reasoning_content: String::new(),
            content: String::new(),
            tool_calls: Vec::new(),
            counter: 0,
        }
    }

    pub fn started_in_thinking(&self) -> bool {
        self.started_in_thinking
    }

    fn emit_text(&mut self, s: &str, events: &mut Vec<ParseEvent>) {
        if s.is_empty() {
            return;
        }
        if self.in_think {
            self.reasoning_content.push_str(s);
            events.push(ParseEvent::Reasoning(s.to_string()));
        } else {
            self.content.push_str(s);
            events.push(ParseEvent::Content(s.to_string()));
        }
    }

    pub fn feed(&mut self, text: &str) -> Vec<ParseEvent> {
        let mut events = Vec::new();
        if text.is_empty() {
            return events;
        }
        self.pending.push_str(text);
        loop {
            if self.in_tool {
                if let Some(idx) = self.pending.find("</tool_call>") {
                    let body = self.pending[..idx].to_string();
                    let drain_to = idx + "</tool_call>".len();
                    self.pending.drain(..drain_to);
                    let seed = self.counter;
                    self.counter += 1;
                    let tc = parse_tool_call_body(&body, seed);
                    self.tool_calls.push(tc.clone());
                    events.push(ParseEvent::ToolCall(tc));
                    self.in_tool = false;
                    continue;
                }
                break;
            }

            // Find the earliest complete tag.
            let mut best: Option<(usize, &str)> = None;
            for tag in TAGS {
                if let Some(idx) = self.pending.find(tag) {
                    if best.map(|(bi, _)| idx < bi).unwrap_or(true) {
                        best = Some((idx, tag));
                    }
                }
            }
            if let Some((idx, tag)) = best {
                let before = self.pending[..idx].to_string();
                self.emit_text(&before, &mut events);
                let drain_to = idx + tag.len();
                self.pending.drain(..drain_to);
                match tag {
                    "<think>" => self.in_think = true,
                    "</think>" => self.in_think = false,
                    "<tool_call>" => self.in_tool = true,
                    "</tool_call>" => {}
                    _ => {}
                }
                continue;
            }

            // No complete tag: emit safe prefix, retain possible tag prefix suffix.
            let hold = longest_tag_prefix_suffix(&self.pending);
            let emit_len = self.pending.len() - hold;
            if emit_len > 0 {
                let safe = self.pending[..emit_len].to_string();
                self.pending.drain(..emit_len);
                self.emit_text(&safe, &mut events);
            }
            break;
        }
        events
    }

    pub fn finish(&mut self) -> Vec<ParseEvent> {
        let mut events = Vec::new();
        if !self.pending.is_empty() {
            let rest = std::mem::take(&mut self.pending);
            if self.in_tool {
                let seed = self.counter;
                self.counter += 1;
                let tc = parse_tool_call_body(&rest, seed);
                self.tool_calls.push(tc.clone());
                events.push(ParseEvent::ToolCall(tc));
                self.in_tool = false;
            } else {
                self.emit_text(&rest, &mut events);
            }
        }
        events
    }

    pub fn result(&self) -> ParsedAssistant {
        ParsedAssistant {
            reasoning_content: self.reasoning_content.trim().to_string(),
            content: self.content.trim().to_string(),
            tool_calls: self.tool_calls.clone(),
        }
    }
}

/// Parse a complete generated assistant response.
pub fn parse_assistant_output(raw: &str, started_in_thinking: bool) -> ParsedAssistant {
    let mut sp = StreamParser::new(started_in_thinking);
    sp.feed(raw);
    sp.finish();
    sp.result()
}
