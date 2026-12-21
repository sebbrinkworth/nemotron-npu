#!/usr/bin/env python3
"""Live end-to-end verification suite for nemotron_server on /dev/accel/accel0:
1. Non-blocking GET /health latency DURING active 2K+ token prefill (<50 ms)
2. Multi-slot KV + Mamba-2 prefix cache: OpenCode ~488-tok title-gen non-eviction
3. Streaming SSE + XML <tool_call> round-trip (reasoning_content + tool_calls + tool reply)
4. Live npu_top --url http://127.0.0.1:8080/metrics --snapshot
5. Live `opencode run --standalone` E2E against http://127.0.0.1:8080/v1 with tool calling
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

BASE = os.environ.get("NEMOTRON_URL", "http://127.0.0.1:8080")


def http_get(path, timeout=10.0):
    t0 = time.perf_counter()
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        body = r.read().decode("utf-8")
    return json.loads(body), (time.perf_counter() - t0) * 1000.0


def chat(payload, stream=False, timeout=180.0):
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps({**payload, "stream": stream}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    if not stream:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
        return data, time.perf_counter() - t0

    ttft = None
    reasoning = []
    content = []
    tool_calls = {}
    finish_reason = None
    usage = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            chunk_str = line[6:].strip()
            if chunk_str == "[DONE]":
                break
            chunk = json.loads(chunk_str)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason"):
                finish_reason = c0["finish_reason"]
            delta = c0.get("delta") or {}
            if delta.get("reasoning_content"):
                if ttft is None:
                    ttft = time.perf_counter() - t0
                reasoning.append(delta["reasoning_content"])
            if delta.get("content"):
                if ttft is None:
                    ttft = time.perf_counter() - t0
                content.append(delta["content"])
            for tc in delta.get("tool_calls") or []:
                idx = tc.get("index", 0)
                slot = tool_calls.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]
    return {
        "reasoning": "".join(reasoning),
        "content": "".join(content),
        "tool_calls": [tool_calls[k] for k in sorted(tool_calls)],
        "finish_reason": finish_reason,
        "usage": usage,
        "ttft_s": ttft,
        "total_s": time.perf_counter() - t0,
    }, time.perf_counter() - t0


def wait_ready(timeout=60.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            h, ms = http_get("/health", timeout=2.0)
            if h.get("status") == "ok" and h.get("ready"):
                print(f"[OK] /health ready in {ms:.2f} ms: {h}")
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("Server did not become ready in time")


def main():
    wait_ready()

    models, ms = http_get("/v1/models")
    print(f"[OK] /v1/models ({ms:.2f} ms): {[m['id'] for m in models.get('data', [])]}")

    # 1. Long prompt (~2100 tokens) + concurrent /health latency check DURING prefill!
    long_sys = (
        "You are an expert bare-metal systems coding assistant running on Intel Lunar Lake NPU 4.\n"
        + "\n".join(
            f"Rule {i:03d}: Always preserve zero swap, deterministic testing, and concise Rust modules without external dependencies."
            for i in range(120)
        )
    )
    health_samples = []
    stop_probe = threading.Event()

    def probe_health():
        while not stop_probe.is_set():
            try:
                h, hms = http_get("/health", timeout=2.0)
                health_samples.append((hms, h.get("state")))
            except Exception as e:
                health_samples.append((9999.0, f"err:{e}"))
            time.sleep(0.25)

    t_probe = threading.Thread(target=probe_health, daemon=True)
    t_probe.start()
    turn1_msgs = [
        {"role": "system", "content": long_sys},
        {"role": "user", "content": "Remember the project codename is ORION-99. Reply with ONLY: ACK ORION-99"},
    ]
    r1, dt1 = chat({
        "model": "nemotron-cascade-3-30b-a3b",
        "messages": turn1_msgs,
        "max_tokens": 24,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }, stream=False)
    stop_probe.set()
    t_probe.join(timeout=2.0)
    u1 = r1.get("usage", {})
    c1 = r1["choices"][0]["message"].get("content", "")
    max_health_ms = max(x[0] for x in health_samples) if health_samples else 0.0
    saw_busy = any(x[1] in ("prefill", "decode") for x in health_samples)
    print(f"[1] Turn 1 ({dt1:.2f}s): prompt_tok={u1.get('prompt_tokens')} cached={u1.get('prompt_tokens_details',{}).get('cached_tokens')} reply={c1!r}")
    print(f"[1] /health probes during Turn 1: n={len(health_samples)}, max={max_health_ms:.2f} ms, saw_busy={saw_busy}")
    assert max_health_ms < 50.0, f"/health blocked during prefill: max={max_health_ms:.2f} ms"

    # 2. Simulated ~488-token OpenCode background title-generator request
    title_sys = "Generate a concise 3-5 word title for a conversation.\n" + ("Context guideline line for title generation.\n" * 55)
    r_title, dt_title = chat({
        "model": "nemotron-cascade-3-30b-a3b",
        "messages": [
            {"role": "system", "content": title_sys},
            {"role": "user", "content": "User asked to remember ORION-99. Give a 3 word title."},
        ],
        "max_tokens": 16,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }, stream=False)
    ut = r_title.get("usage", {})
    ct = r_title["choices"][0]["message"].get("content", "")
    print(f"[2] Title-gen ({dt_title:.2f}s): prompt_tok={ut.get('prompt_tokens')} reply={ct!r}")

    # 3. Turn 2 extending Turn 1 — MUST hit pinned Slot 0 (zero eviction!)
    turn2_msgs = turn1_msgs + [
        {"role": "assistant", "content": c1},
        {"role": "user", "content": "What was the exact project codename? Reply with ONLY the codename."},
    ]
    r2, dt2 = chat({
        "model": "nemotron-cascade-3-30b-a3b",
        "messages": turn2_msgs,
        "max_tokens": 24,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }, stream=False)
    u2 = r2.get("usage", {})
    cached2 = u2.get("prompt_tokens_details", {}).get("cached_tokens", 0)
    c2 = r2["choices"][0]["message"].get("content", "")
    print(f"[3] Turn 2 ({dt2:.2f}s): prompt_tok={u2.get('prompt_tokens')} cached={cached2} reply={c2!r}")
    assert cached2 >= u1.get("prompt_tokens", 1000) - 10, f"Slot 0 was evicted! cached2={cached2} vs turn1={u1.get('prompt_tokens')}"
    assert "ORION-99" in c2, f"Expected ORION-99 in Turn 2 reply, got {c2!r}"
    print("[OK] Multi-slot prefix cache non-eviction VERIFIED!")

    # 4. Streaming SSE + OpenAI XML <tool_call> round-trip
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    }]
    tool_msgs = [
        {"role": "system", "content": "Use tools when asked for live data."},
        {"role": "user", "content": "What is the current weather in Tokyo in celsius?"},
    ]
    rt, dtt = chat({
        "model": "nemotron-cascade-3-30b-a3b",
        "messages": tool_msgs,
        "tools": tools,
        "max_tokens": 256,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": True},
    }, stream=True)
    print(f"[4a] Streaming tool call ({dtt:.2f}s, ttft={rt['ttft_s']:.2f}s): finish={rt['finish_reason']} tool_calls={rt['tool_calls']} reasoning_len={len(rt['reasoning'])}")
    assert rt["finish_reason"] == "tool_calls" and len(rt["tool_calls"]) >= 1, f"Expected tool_calls, got {rt}"
    tc0 = rt["tool_calls"][0]
    assert tc0["function"]["name"] == "get_weather", f"Wrong tool name: {tc0}"
    parsed_args = json.loads(tc0["function"]["arguments"])
    assert "Tokyo" in str(parsed_args.get("city", "")), f"Wrong args: {parsed_args}"

    # Tool follow-up
    tool_msgs2 = tool_msgs + [
        {"role": "assistant", "content": rt["content"] or None, "tool_calls": rt["tool_calls"]},
        {"role": "tool", "tool_call_id": tc0["id"], "name": "get_weather", "content": '{"city":"Tokyo","temp_c":19,"condition":"Sunny"}'},
    ]
    rt2, dtt2 = chat({
        "model": "nemotron-cascade-3-30b-a3b",
        "messages": tool_msgs2,
        "tools": tools,
        "max_tokens": 128,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }, stream=True)
    print(f"[4b] Tool follow-up ({dtt2:.2f}s): finish={rt2['finish_reason']} content={rt2['content']!r}")
    assert "19" in rt2["content"] and ("Sunny" in rt2["content"] or "sunny" in rt2["content"]), f"Unexpected tool reply: {rt2['content']!r}"
    print("[OK] SSE streaming + XML <tool_call> round-trip VERIFIED!")

    # 5. Live npu_top --snapshot + /metrics swap==0 check
    metrics, _ = http_get("/metrics")
    print(f"[5] /metrics: swap_bytes={metrics.get('swap_bytes')}, rss_mb={metrics.get('rss_mb')}, decode_tok_s={metrics.get('decode_tok_s')}, prefill_tok_s={metrics.get('prefill_tok_s')}, cache_hits={metrics.get('cache_hits')}")
    assert metrics.get("swap_bytes", 1) == 0, f"Swap non-zero: {metrics.get('swap_bytes')}"
    hud_out = subprocess.check_output(
        [os.environ.get("NEMOTRON_TOP", "engine/target/release/npu_top"), "--url", BASE + "/metrics", "--snapshot"],
        text=True,
    )
    print("[5] npu_top --snapshot output:\n" + hud_out)
    assert "NEMOTRON" in hud_out.upper() and "PINNED" in hud_out.upper(), "HUD snapshot missing expected badges"

    # 6. Live `opencode run --standalone` E2E with real tool use in isolated tmpdir
    with tempfile.TemporaryDirectory(prefix="nemotron-opencode-e2e-") as tmpd:
        with open(os.path.join(tmpd, "secret.txt"), "w") as f:
            f.write("NEMOTRON_NPU_OPENCODE_E2E_TOKEN=42819\n")
        oc_cfg = {
            "$schema": "https://opencode.ai/config.json",
            "update": "disable",
            "provider": {
                "npu-local": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "Nemotron NPU Local",
                    "options": {"baseURL": BASE + "/v1", "apiKey": "local"},
                    "models": {
                        "nemotron-cascade-3-30b-a3b": {
                            "id": "nemotron-cascade-3-30b-a3b",
                            "name": "Nemotron Cascade 3 30B A3B (Bare-Metal NPU 4)",
                            "tool_call": True,
                            "reasoning": True,
                            "temperature": True,
                            "interleaved": "reasoning_content",
                            "limit": {"context": 32768, "output": 4096},
                            "cost": {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0},
                        }
                    },
                }
            },
        }
        with open(os.path.join(tmpd, "opencode.json"), "w") as f:
            json.dump(oc_cfg, f, indent=2)
        env = dict(os.environ)
        env["OPENCODE_CONFIG"] = os.path.join(tmpd, "opencode.json")
        t_oc = time.perf_counter()
        oc_res = subprocess.run(
            [
                "opencode", "run", "--standalone", "--auto", "--archived",
                "-m", "npu-local/nemotron-cascade-3-30b-a3b",
                "Read secret.txt in the current directory using your file reading tool and reply with ONLY the exact number after the equals sign.",
            ],
            cwd=tmpd,
            env=env,
            capture_output=True,
            text=True,
            timeout=240,
        )
        dt_oc = time.perf_counter() - t_oc
        print(f"[6] opencode run ({dt_oc:.2f}s, rc={oc_res.returncode}):")
        print("STDOUT:", oc_res.stdout[-800:])
        if oc_res.returncode != 0:
            print("STDERR:", oc_res.stderr[-800:])
        assert oc_res.returncode == 0, f"opencode run failed with rc={oc_res.returncode}"
        assert "42819" in oc_res.stdout, f"opencode did not read secret.txt (42819): {oc_res.stdout!r}"
        print("[OK] Live opencode run --standalone E2E with real tool calling VERIFIED!")

    metrics_end, _ = http_get("/metrics")
    assert metrics_end.get("swap_bytes", 1) == 0, f"Swap non-zero at end: {metrics_end.get('swap_bytes')}"
    print(f"\nALL 6 LIVE E2E SERVER TESTS PASSED! Final swap_bytes=0, rss_mb={metrics_end.get('rss_mb')}, cache_hits={metrics_end.get('cache_hits')}")


if __name__ == "__main__":
    main()
