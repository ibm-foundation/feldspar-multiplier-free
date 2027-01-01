// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Stage 4 ("Serve several requests at once") permanent verification suite.
//!
//! Verifies:
//! 1. `stage4_batch32_greedy_equivalence`: 32 diverse concurrent prompts return exact same
//!    token IDs and text as running each prompt alone (Dense + MoE).
//! 2. `stage4_short_request_preempts_long_request`: a short request arriving mid-flight during
//!    a 128-token generation is admitted between decode steps and completes far ahead of the
//!    long request, with exact greedy equivalence for both.
//! 3. `stage4_slot_pool_backpressure_and_recycling`: hard KV memory budget (`kv_budget_mb`) and
//!    `max_batch_slots=4` cleanly queue 16 concurrent mixed SSE/non-streaming requests and recycle
//!    slots with 100% exact greedy equivalence and zero KV cross-contamination.
//! 4. `stage4_batched_prefill_and_decode_throughput`: single-stream vs batch-16/32 concurrent
//!    HTTP throughput benchmark verifying real multi-request scaling without lock serialization.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Instant;

use twindragon_runtime::engine::{KvPrecision, ModelConfig, QuantProfile, RopeScaling, RuntimeModel};
use twindragon_runtime::json::parse_json;
use twindragon_runtime::server::{
    InferenceEngine, RunningServer, ServerConfig, TokenizerKind,
};

fn send_http(addr: &str, raw_req: &str) -> String {
    let mut s = TcpStream::connect(addr).expect("connect failed");
    let req = if raw_req.to_ascii_lowercase().contains("connection:") {
        raw_req.to_string()
    } else if let Some((head, body)) = raw_req.split_once("\r\n\r\n") {
        format!("{head}\r\nConnection: close\r\n\r\n{body}")
    } else {
        raw_req.to_string()
    };
    s.write_all(req.as_bytes()).expect("write failed");
    s.flush().expect("flush failed");
    let mut resp = String::new();
    s.read_to_string(&mut resp).expect("read failed");
    resp
}

fn post_completion(addr: &str, prompt: &[u32], max_tokens: usize, stream: bool) -> String {
    let ids: Vec<String> = prompt.iter().map(|id| id.to_string()).collect();
    let body = format!(
        r#"{{"model":"stage4-test","prompt":[{}],"max_tokens":{},"temperature":0.0,"stream":{}}}"#,
        ids.join(","),
        max_tokens,
        stream
    );
    let req = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    send_http(addr, &req)
}

fn post_chat_completion(addr: &str, user_msg: &str, max_tokens: usize, stream: bool) -> String {
    let body = format!(
        r#"{{"model":"stage4-test","messages":[{{"role":"user","content":"{user_msg}"}}],"max_tokens":{max_tokens},"temperature":0.0,"stream":{stream}}}"#
    );
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    send_http(addr, &req)
}

fn extract_completion_text_and_count(resp: &str) -> (String, usize) {
    assert!(
        resp.starts_with("HTTP/1.1 200 OK"),
        "expected HTTP 200 OK, got: {resp}"
    );
    let body = resp.split("\r\n\r\n").nth(1).expect("missing HTTP body");
    let j = parse_json(body).expect("invalid JSON response");
    let text = j
        .get("choices")
        .and_then(|c| c.as_arr())
        .and_then(|a| a.first())
        .and_then(|c| c.get("text"))
        .and_then(|v| v.as_str())
        .expect("missing choices[0].text")
        .to_string();
    let c_toks = j
        .get("usage")
        .and_then(|u| u.get("completion_tokens"))
        .and_then(|v| v.as_usize())
        .expect("missing usage.completion_tokens");
    (text, c_toks)
}

fn extract_chat_text_and_count(resp: &str) -> (String, usize) {
    assert!(
        resp.starts_with("HTTP/1.1 200 OK"),
        "expected HTTP 200 OK, got: {resp}"
    );
    let body = resp.split("\r\n\r\n").nth(1).expect("missing HTTP body");
    let j = parse_json(body).expect("invalid JSON response");
    let text = j
        .get("choices")
        .and_then(|c| c.as_arr())
        .and_then(|a| a.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|v| v.as_str())
        .expect("missing choices[0].message.content")
        .to_string();
    let c_toks = j
        .get("usage")
        .and_then(|u| u.get("completion_tokens"))
        .and_then(|v| v.as_usize())
        .expect("missing usage.completion_tokens");
    (text, c_toks)
}

fn extract_sse_completion_text(resp: &str) -> String {
    assert!(
        resp.starts_with("HTTP/1.1 200 OK") && resp.contains("text/event-stream"),
        "expected SSE 200, got: {resp}"
    );
    assert!(resp.contains("data: [DONE]"), "missing SSE [DONE]: {resp}");
    let body = resp.split("\r\n\r\n").nth(1).unwrap_or("");
    let mut text = String::new();
    for line in body.lines() {
        if let Some(payload) = line.strip_prefix("data: ") {
            if payload == "[DONE]" {
                break;
            }
            let j = parse_json(payload).expect("bad SSE chunk JSON");
            if let Some(chunk) = j
                .get("choices")
                .and_then(|c| c.as_arr())
                .and_then(|a| a.first())
                .and_then(|c| c.get("text"))
                .and_then(|v| v.as_str())
            {
                text.push_str(chunk);
            }
        }
    }
    text
}

fn extract_sse_chat_text(resp: &str) -> String {
    assert!(
        resp.starts_with("HTTP/1.1 200 OK") && resp.contains("text/event-stream"),
        "expected SSE 200, got: {resp}"
    );
    assert!(resp.contains("data: [DONE]"), "missing SSE [DONE]: {resp}");
    let body = resp.split("\r\n\r\n").nth(1).unwrap_or("");
    let mut text = String::new();
    for line in body.lines() {
        if let Some(payload) = line.strip_prefix("data: ") {
            if payload == "[DONE]" {
                break;
            }
            let j = parse_json(payload).expect("bad SSE chunk JSON");
            if let Some(chunk) = j
                .get("choices")
                .and_then(|c| c.as_arr())
                .and_then(|a| a.first())
                .and_then(|c| c.get("delta"))
                .and_then(|d| d.get("content"))
                .and_then(|v| v.as_str())
            {
                text.push_str(chunk);
            }
        }
    }
    text
}

/// Bijective decode for `TokenizerKind::Synthetic { vocab_size: 26 }`:
/// token IDs `1..26` map 1-to-1 to ASCII `'b'..='z'` (with `0` = EOS).
fn synthetic26_text_to_ids(text: &str) -> Vec<u32> {
    text.bytes()
        .map(|b| {
            assert!(
                (b'a'..=b'z').contains(&b),
                "unexpected synthetic26 byte: {b}"
            );
            (b - b'a') as u32
        })
        .collect()
}

fn dense_test_cfg(vocab_size: usize) -> ModelConfig {
    ModelConfig {
        hidden_size: 256,
        intermediate_size: 512,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 64,
        vocab_size,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        rope_scaling: RopeScaling::None,
        tie_word_embeddings: true,
        ..Default::default()
    }
}

fn moe_test_cfg(vocab_size: usize) -> ModelConfig {
    ModelConfig {
        hidden_size: 256,
        intermediate_size: 256,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 64,
        vocab_size,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        rope_scaling: RopeScaling::None,
        tie_word_embeddings: true,
        num_experts: 4,
        num_experts_per_tok: 2,
        moe_intermediate_size: 256,
        norm_topk_prob: true,
        ..Default::default()
    }
}

#[test]
fn stage4_batch32_greedy_equivalence() {
    // Test BOTH Dense (H4DotA8) and MoE (MoeH4) at B=32 concurrent requests!
    for (label, cfg_m, profile, seed) in [
        ("dense-H4DotA8", dense_test_cfg(26), QuantProfile::H4DotA8, 0x5746_1001u64),
        ("moe-MoeH4", moe_test_cfg(26), QuantProfile::MoeH4, 0x5746_1002u64),
    ] {
        let model = RuntimeModel::new_synthetic(cfg_m, 256, profile, seed);
        let scfg = ServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            model_id: "stage4-test".to_string(),
            max_seq: 256,
            kv_prec: KvPrecision::F16,
            threads: 2,
            use_gpu: false,
            default_max_tokens: 16,
            max_batch_slots: 32,
            kv_budget_mb: 0,
            ..ServerConfig::default()
        };
        let engine = InferenceEngine::new(
            model,
            TokenizerKind::Synthetic { vocab_size: 26 },
            &scfg,
        )
        .expect("engine init");
        let server = RunningServer::spawn(engine, &scfg).expect("spawn server");
        let addr = server.addr().to_string();

        // Build 32 diverse prompts with varying lengths (4..23 tokens) and distinct IDs in 1..26.
        let prompts: Vec<Vec<u32>> = (0..32usize)
            .map(|i| {
                let len = 4 + (i * 5) % 20;
                (0..len)
                    .map(|j| (((i * 7 + j * 3 + 1) % 25) + 1) as u32)
                    .collect()
            })
            .collect();
        let max_toks_per_req: Vec<usize> = (0..32usize).map(|i| 8 + (i % 9)).collect();

        // 1. Solo ground truth: run each of the 32 prompts ALONE sequentially.
        let mut solo_results: Vec<(String, Vec<u32>, usize)> = Vec::with_capacity(32);
        for i in 0..32 {
            let resp = post_completion(&addr, &prompts[i], max_toks_per_req[i], false);
            let (text, c_toks) = extract_completion_text_and_count(&resp);
            let ids = synthetic26_text_to_ids(&text);
            assert_eq!(ids.len(), c_toks);
            solo_results.push((text, ids, c_toks));
        }

        // 2. Concurrent B=32: launch all 32 requests simultaneously behind a barrier!
        let barrier = Arc::new(Barrier::new(32));
        let mut handles = Vec::with_capacity(32);
        for i in 0..32 {
            let addr_i = addr.clone();
            let prompt_i = prompts[i].clone();
            let max_t = max_toks_per_req[i];
            let bar = Arc::clone(&barrier);
            let use_stream = i % 2 == 1;
            handles.push(thread::spawn(move || {
                bar.wait();
                let resp = post_completion(&addr_i, &prompt_i, max_t, use_stream);
                if use_stream {
                    let text = extract_sse_completion_text(&resp);
                    let ids = synthetic26_text_to_ids(&text);
                    (text, ids)
                } else {
                    let (text, c_toks) = extract_completion_text_and_count(&resp);
                    let ids = synthetic26_text_to_ids(&text);
                    assert_eq!(ids.len(), c_toks);
                    (text, ids)
                }
            }));
        }

        let mut matched = 0usize;
        for (i, h) in handles.into_iter().enumerate() {
            let (bat_text, bat_ids) = h.join().expect("client thread panicked");
            let (ref solo_text, ref solo_ids, _) = solo_results[i];
            assert_eq!(
                &bat_ids, solo_ids,
                "[{label}] prompt {i} (len={}) token ID mismatch in B=32!\n  batch={bat_ids:?}\n  solo ={solo_ids:?}",
                prompts[i].len()
            );
            assert_eq!(
                &bat_text, solo_text,
                "[{label}] prompt {i} text mismatch in B=32!"
            );
            matched += 1;
        }
        assert_eq!(matched, 32);
        eprintln!("[stage4_batch32_greedy_equivalence] {label}: 32/32 concurrent requests EXACT token-ID & text match!");
    }
}

#[test]
fn stage4_short_request_preempts_long_request() {
    let cfg_m = ModelConfig {
        hidden_size: 256,
        intermediate_size: 512,
        num_hidden_layers: 4,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 64,
        vocab_size: 26,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        rope_scaling: RopeScaling::None,
        tie_word_embeddings: true,
        ..Default::default()
    };
    let model = RuntimeModel::new_synthetic(cfg_m, 256, QuantProfile::H4DotA8, 0x5746_0002);
    let scfg = ServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        model_id: "stage4-test".to_string(),
        max_seq: 256,
        kv_prec: KvPrecision::F16,
        threads: 2,
        use_gpu: false,
        default_max_tokens: 16,
        max_batch_slots: 8,
        kv_budget_mb: 0,
        ..ServerConfig::default()
    };
    let engine = InferenceEngine::new(
        model,
        TokenizerKind::Synthetic { vocab_size: 26 },
        &scfg,
    )
    .expect("engine init");
    let server = RunningServer::spawn(engine, &scfg).expect("spawn server");
    let addr = server.addr().to_string();

    let long_prompt = [3u32, 7, 11, 15, 19];
    let short_prompt = [5u32, 9, 13, 17];

    // Measure solo baselines first (and verify greedy outputs).
    let solo_long = extract_completion_text_and_count(&post_completion(&addr, &long_prompt, 128, false));
    let t_solo_short = Instant::now();
    let solo_short = extract_completion_text_and_count(&post_completion(&addr, &short_prompt, 4, false));
    let solo_short_ms = t_solo_short.elapsed().as_secs_f64() * 1000.0;

    // Start the long streaming request and synchronize on its VERY FIRST SSE data event
    // so we know for certain it is actively mid-generation when the short request arrives.
    let t0 = Instant::now();
    let (started_tx, started_rx) = std::sync::mpsc::channel::<()>();
    let addr_long = addr.clone();
    let long_handle = thread::spawn(move || {
        let mut s = TcpStream::connect(&addr_long).expect("connect long");
        let ids: Vec<String> = long_prompt.iter().map(|id| id.to_string()).collect();
        let body = format!(
            r#"{{"model":"stage4-test","prompt":[{}],"max_tokens":128,"temperature":0.0,"stream":true}}"#,
            ids.join(",")
        );
        let req = format!(
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        s.write_all(req.as_bytes()).unwrap();
        s.flush().unwrap();

        let mut reader = BufReader::new(s);
        let mut full_text = String::new();
        let mut signaled = false;
        let mut line = String::new();
        while reader.read_line(&mut line).unwrap() > 0 {
            if let Some(payload) = line.trim().strip_prefix("data: ") {
                if payload == "[DONE]" {
                    break;
                }
                let j = parse_json(payload).expect("bad long SSE json");
                if let Some(chunk) = j
                    .get("choices")
                    .and_then(|c| c.as_arr())
                    .and_then(|a| a.first())
                    .and_then(|c| c.get("text"))
                    .and_then(|v| v.as_str())
                {
                    full_text.push_str(chunk);
                    if !signaled && !chunk.is_empty() {
                        signaled = true;
                        let _ = started_tx.send(());
                    }
                }
            }
            line.clear();
        }
        let done_ms = t0.elapsed().as_secs_f64() * 1000.0;
        (full_text, done_ms)
    });

    // Wait until the long request has actually started decoding.
    started_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("long request did not emit first SSE token");

    let t_short_submit = Instant::now();
    let short_resp = post_completion(&addr, &short_prompt, 4, false);
    let short_done_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let short_elapsed_ms = t_short_submit.elapsed().as_secs_f64() * 1000.0;

    let (long_text, long_done_ms) = long_handle.join().expect("long thread panicked");
    let (short_text, short_toks) = extract_completion_text_and_count(&short_resp);

    assert_eq!(short_text, solo_short.0, "short request greedy mismatch under preemption");
    assert_eq!(short_toks, solo_short.1);
    assert_eq!(long_text, solo_long.0, "long request greedy mismatch under preemption");

    eprintln!(
        "[stage4_preempt] solo_short={solo_short_ms:.1}ms | short_lat={short_elapsed_ms:.1}ms (done={short_done_ms:.1}ms) vs long_done={long_done_ms:.1}ms"
    );
    // Short request MUST finish well before the 128-token long request finishes!
    assert!(
        short_done_ms < long_done_ms * 0.5,
        "short request (done={short_done_ms:.1}ms) was serialized behind long request (done={long_done_ms:.1}ms)!"
    );
    // Short request latency must be bounded by ~1 decode step + prefill + 4 shared decode steps
    // (much smaller than remaining ~120 decode steps of the long request).
    assert!(
        short_elapsed_ms < long_done_ms * 0.4,
        "short request latency ({short_elapsed_ms:.1}ms) too large relative to long ({long_done_ms:.1}ms)!"
    );
}

#[test]
fn stage4_slot_pool_backpressure_and_recycling() {
    // 2 layers * 2 kv_heads * 64 head_dim * 256 max_seq * 4 bytes (K+V F16) = 262,144 bytes = 256 KiB/slot.
    // With `kv_budget_mb = 1` (1 MiB) and `max_batch_slots = 32`, the budget MUST cap slots to 4!
    let cfg_m = dense_test_cfg(26);
    let model = RuntimeModel::new_synthetic(cfg_m, 256, QuantProfile::H4DotA8, 0x5746_0003);
    let scfg = ServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        model_id: "stage4-test".to_string(),
        max_seq: 256,
        kv_prec: KvPrecision::F16,
        threads: 2,
        use_gpu: false,
        default_max_tokens: 16,
        max_batch_slots: 32,
        kv_budget_mb: 1,
        ..ServerConfig::default()
    };
    let engine = InferenceEngine::new(
        model,
        TokenizerKind::Synthetic { vocab_size: 26 },
        &scfg,
    )
    .expect("engine init");
    assert_eq!(
        engine.max_batch_slots, 4,
        "1 MiB KV budget at 256 KiB/slot should cap effective slots to 4"
    );

    let server = RunningServer::spawn(engine, &scfg).expect("spawn server");
    let addr = server.addr().to_string();

    // Verify /health reports the budgeted slot cap.
    let health_resp = send_http(&addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(health_resp.starts_with("HTTP/1.1 200 OK"));
    let health_json = parse_json(health_resp.split("\r\n\r\n").nth(1).unwrap()).expect("health json");
    assert_eq!(
        health_json.get("max_batch_slots").and_then(|v| v.as_usize()),
        Some(4)
    );
    assert_eq!(
        health_json.get("kv_budget_mb").and_then(|v| v.as_usize()),
        Some(1)
    );

    // Prepare 16 distinct requests: mix of /v1/completions and /v1/chat/completions,
    // mix of streaming SSE and non-streaming, varying lengths & max_tokens.
    #[derive(Clone)]
    enum ReqSpec {
        Completion { prompt: Vec<u32>, max_tokens: usize, stream: bool },
        Chat { msg: String, max_tokens: usize, stream: bool },
    }
    let specs: Vec<ReqSpec> = (0..16usize)
        .map(|i| {
            let max_tokens = 6 + (i % 7) * 2;
            let stream = i % 2 == 0;
            if i % 4 == 0 {
                ReqSpec::Chat {
                    msg: format!("prompt-slot-recycle-{i}-{}", "ab".repeat((i % 5) + 1)),
                    max_tokens,
                    stream,
                }
            } else {
                let len = 5 + (i * 3) % 15;
                let prompt: Vec<u32> = (0..len)
                    .map(|j| (((i * 11 + j * 5 + 2) % 25) + 1) as u32)
                    .collect();
                ReqSpec::Completion {
                    prompt,
                    max_tokens,
                    stream,
                }
            }
        })
        .collect();

    // 1. Solo ground truth for all 16 requests.
    let mut solo_texts: Vec<String> = Vec::with_capacity(16);
    for spec in &specs {
        let text = match spec {
            ReqSpec::Completion { prompt, max_tokens, .. } => {
                extract_completion_text_and_count(&post_completion(&addr, prompt, *max_tokens, false)).0
            }
            ReqSpec::Chat { msg, max_tokens, .. } => {
                extract_chat_text_and_count(&post_chat_completion(&addr, msg, *max_tokens, false)).0
            }
        };
        solo_texts.push(text);
    }

    // 2. Fire all 16 concurrently into the 4-slot pool (forcing 4 full rounds of slot recycling!).
    let barrier = Arc::new(Barrier::new(16));
    let mut handles = Vec::with_capacity(16);
    for spec in specs {
        let addr_i = addr.clone();
        let bar = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            bar.wait();
            match spec {
                ReqSpec::Completion { prompt, max_tokens, stream } => {
                    let resp = post_completion(&addr_i, &prompt, max_tokens, stream);
                    if stream {
                        extract_sse_completion_text(&resp)
                    } else {
                        extract_completion_text_and_count(&resp).0
                    }
                }
                ReqSpec::Chat { msg, max_tokens, stream } => {
                    let resp = post_chat_completion(&addr_i, &msg, max_tokens, stream);
                    if stream {
                        extract_sse_chat_text(&resp)
                    } else {
                        extract_chat_text_and_count(&resp).0
                    }
                }
            }
        }));
    }

    for (i, h) in handles.into_iter().enumerate() {
        let got = h.join().expect("backpressure client panicked");
        assert_eq!(
            got, solo_texts[i],
            "request {i} mismatch after slot recycling under 4-slot backpressure!\n  got ={got:?}\n  solo={:?}",
            solo_texts[i]
        );
    }

    // After all 16 finish, active_slots and queued_requests must settle cleanly back to 0.
    let meta = server.meta();
    for _ in 0..500 {
        if meta.active_slots.load(std::sync::atomic::Ordering::Relaxed) == 0 { break; }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(meta.active_slots.load(std::sync::atomic::Ordering::Relaxed), 0);
    assert_eq!(meta.queued_requests.load(std::sync::atomic::Ordering::Relaxed), 0);
    eprintln!("[stage4_slot_pool_backpressure_and_recycling] 16/16 mixed SSE+JSON requests across 4-slot (1 MiB budget) pool EXACT match & zero KV bleed!");
}

#[test]
fn stage4_batched_prefill_and_decode_throughput() {
    // Larger synthetic model so matmat weight-reuse dominates over loopback TCP framing.
    let cfg_m = ModelConfig {
        hidden_size: 512,
        intermediate_size: 1024,
        num_hidden_layers: 4,
        num_attention_heads: 8,
        num_key_value_heads: 4,
        head_dim: 64,
        vocab_size: 26,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        rope_scaling: RopeScaling::None,
        tie_word_embeddings: true,
        ..Default::default()
    };
    let model = RuntimeModel::new_synthetic(cfg_m, 256, QuantProfile::H4DotA8, 0x5746_0004);
    let scfg = ServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        model_id: "stage4-bench".to_string(),
        max_seq: 256,
        kv_prec: KvPrecision::F16,
        threads: 4,
        use_gpu: false,
        default_max_tokens: 32,
        max_batch_slots: 32,
        kv_budget_mb: 0,
        ..ServerConfig::default()
    };
    let engine = InferenceEngine::new(
        model,
        TokenizerKind::Synthetic { vocab_size: 26 },
        &scfg,
    )
    .expect("engine init");
    let server = RunningServer::spawn(engine, &scfg).expect("spawn server");
    let addr = server.addr().to_string();

    let gen_tokens = 32usize;
    let make_prompt = |i: usize| -> Vec<u32> {
        (0..16usize)
            .map(|j| (((i * 7 + j * 3 + 1) % 25) + 1) as u32)
            .collect()
    };

    // Warmup 1 request
    let _ = extract_completion_text_and_count(&post_completion(&addr, &make_prompt(0), 8, false));

    // 1. Single-stream throughput (average of 3 sequential requests)
    let t_b1 = Instant::now();
    let mut b1_toks = 0usize;
    for i in 0..3 {
        let (_, c) = extract_completion_text_and_count(&post_completion(
            &addr,
            &make_prompt(i),
            gen_tokens,
            false,
        ));
        b1_toks += c;
    }
    let b1_s = t_b1.elapsed().as_secs_f64();
    let b1_tps = b1_toks as f64 / b1_s;

    // 2. Concurrent Batch-16 throughput
    let run_concurrent = |batch: usize| -> (usize, f64, f64) {
        let bar = Arc::new(Barrier::new(batch));
        let mut handles = Vec::with_capacity(batch);
        let t_start = Instant::now();
        for i in 0..batch {
            let addr_i = addr.clone();
            let p = make_prompt(i);
            let b = Arc::clone(&bar);
            handles.push(thread::spawn(move || {
                b.wait();
                extract_completion_text_and_count(&post_completion(&addr_i, &p, gen_tokens, false)).1
            }));
        }
        let mut total_c = 0usize;
        for h in handles {
            total_c += h.join().expect("bench worker panicked");
        }
        let dt = t_start.elapsed().as_secs_f64();
        (total_c, dt, total_c as f64 / dt)
    };

    let (b16_toks, b16_s, b16_tps) = run_concurrent(16);
    let (b32_toks, b32_s, b32_tps) = run_concurrent(32);

    eprintln!(
        "[stage4_throughput] B=1: {b1_toks} tok in {:.1}ms ({b1_tps:.1} tok/s) | B=16: {b16_toks} tok in {:.1}ms ({b16_tps:.1} tok/s, {:.2}x) | B=32: {b32_toks} tok in {:.1}ms ({b32_tps:.1} tok/s, {:.2}x)",
        b1_s * 1000.0,
        b16_s * 1000.0,
        b16_tps / b1_tps,
        b32_s * 1000.0,
        b32_tps / b1_tps,
    );

    // Batching gains need spare cores, so small machines only report the numbers above.
    if std::thread::available_parallelism().map_or(1, |n| n.get()) < 8 {
        return;
    }
    assert!(
        b16_tps > b1_tps * 1.5,
        "expected B=16 throughput ({b16_tps:.1} tok/s) to scale >1.5x over B=1 ({b1_tps:.1} tok/s)"
    );
    assert!(
        b32_tps > b1_tps * 1.8,
        "expected B=32 throughput ({b32_tps:.1} tok/s) to scale >1.8x over B=1 ({b1_tps:.1} tok/s)"
    );
}
