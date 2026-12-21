//! Bare-metal NPU 4 verification + benchmark for Nemotron Cascade-3 shapes.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use nemotron_npu::dpu::{f16_to_f32, f32_to_f16};
use nemotron_npu::drm::{bo_wait_stats, Device, Res};
use nemotron_npu::kg::{self, Quant};
use nemotron_npu::op::{Batch, NpuOp};
use nemotron_npu::stream::{build_stream_blob, plan_stream, StreamPlan, StreamSpec};
use nemotron_npu::uapi::BO_CACHED_DMA;

const TIMEOUT_MS: u64 = 60_000;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn proc_status_kb(field: &str) -> Option<u64> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(field) {
            let tok = rest.split_whitespace().next()?;
            return tok.parse().ok();
        }
    }
    None
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn code_at(q: Quant, row: usize, k: usize, seed: u64) -> i8 {
    let h = mix64(
        seed ^ (row as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (k as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F),
    );
    match q {
        Quant::I4 => ((h % 16) as i8) - 8,
        Quant::I8 => ((h % 255) as i32 - 127) as i8,
    }
}

fn make_scales(n: usize, seed: u64, base: f32) -> Vec<f32> {
    let mut st = seed | 1;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        let u = ((st >> 40) as f64) / ((1u64 << 24) as f64);
        out.push((base as f64 * 10f64.powf(u)) as f32);
    }
    out
}

fn gen_input_f16(count: usize, seed: u64) -> (Vec<u16>, Vec<f32>) {
    let mut st = seed | 1;
    let mut bits = Vec::with_capacity(count);
    let mut xs = Vec::with_capacity(count);
    for _ in 0..count {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        let u = ((st >> 40) as f64) / ((1u64 << 24) as f64);
        let v = ((u * 2.0 - 1.0) * 0.9) as f32;
        let h = f32_to_f16(v);
        bits.push(h);
        xs.push(f16_to_f32(h));
    }
    (bits, xs)
}

fn cos_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x as f64 * y as f64;
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    if na == 0.0 || nb == 0.0 {
        return if na == nb { 1.0 } else { 0.0 };
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn weight_bytes(q: Quant, k: usize, n: usize) -> f64 {
    (n * q.stride(k) + n * 16) as f64
}

#[allow(clippy::too_many_arguments)]
fn pack_and_ref(
    q: Quant,
    plan: &StreamPlan,
    scales: &[f32],
    m: usize,
    x: &[f32],
    data: &mut [u8],
    table: &mut [u8],
    seed: u64,
) -> Vec<f32> {
    let k = plan.k;
    let n = plan.n;
    let stride = q.stride(k);
    let local = plan.local_rows();
    let mut out = vec![0f32; m * n];
    let mut acc = vec![0f32; m];
    for row in 0..n {
        acc.fill(0.0);
        let scale = scales[row];
        let set_off = row * stride;
        for kk in 0..k {
            let code = code_at(q, row, kk, seed);
            kg::write_set_code(data, q, set_off, kk, code);
            let cf = code as f32;
            for r in 0..m {
                acc[r] += cf * x[r * k + kk];
            }
        }
        for r in 0..m {
            out[r * n + row] = acc[r] * scale;
        }
        kg::write_kg_entry_local(table, row, local[row], stride, scale);
    }
    out
}

struct CaseRes {
    ms: f64,
    cos: f64,
}

#[allow(clippy::too_many_arguments)]
fn run_dynamic_case(
    dev: &Arc<Device>,
    name: &str,
    q: Quant,
    m: usize,
    k: usize,
    n: usize,
    tiles: usize,
    seed: u64,
    base_scale: f32,
    warmup: usize,
    iters: usize,
) -> Res<CaseRes> {
    let mut spec = StreamSpec::new(m, k, n, q);
    spec.max_tiles = tiles;
    spec.external_weights = true;
    if m > 1 {
        spec.depth = 3;
    }
    let plan = plan_stream(&spec)?;
    let (blob, dyn_plan) = build_stream_blob(&spec, &plan, None, &[])?;
    let dyn_plan = dyn_plan.ok_or("missing dynamic plan")?;

    let scales = make_scales(n, seed ^ 0xABCD_1234, base_scale);
    let (in_bits, in_x) = gen_input_f16(m * k, seed ^ 0x55AA_0001);
    let stride = q.stride(k);
    let data_len = n * stride;
    let table_off = kg::align_up(data_len, 64);
    let table_len = n * 16;
    let pool_size = table_off + table_len;

    let pool = dev.create_bo(pool_size, BO_CACHED_DMA)?;
    {
        let all = unsafe { std::slice::from_raw_parts_mut(pool.cpu(), pool_size) };
        let (data, rest) = all.split_at_mut(table_off);
        let table = &mut rest[..table_len];
        let expected = pack_and_ref(q, &plan, &scales, m, &in_x, data, table, seed);

        let input = dev.create_bo(m * k * 2, BO_CACHED_DMA)?;
        input.zero();
        let output = dev.create_bo(m * n * 2, BO_CACHED_DMA)?;
        output.zero();
        let in_bytes =
            unsafe { std::slice::from_raw_parts(in_bits.as_ptr() as *const u8, m * k * 2) };
        input.write(0, in_bytes);

        let op = NpuOp::new_shared(
            dev,
            &blob,
            input.clone(),
            output.clone(),
            0,
            0,
            vec![pool.clone()],
        )?;
        op.patch_dynamic(&dyn_plan, pool.vpu_addr(), pool.vpu_addr() + table_off as u64);
        op.exec(TIMEOUT_MS)?;
        let got = op.read_output_f32(m * n);
        let cos = cos_sim(&got, &expected);
        if cos < 0.999 {
            return Err(format!("{name}: cos_sim {cos:.9} < 0.999"));
        }
        let tw = Instant::now();
        while tw.elapsed().as_millis() < 100 {
            op.exec(TIMEOUT_MS)?;
        }
        let _ = warmup;
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            samples.push(op.exec(TIMEOUT_MS)?);
        }
        let ms = median(samples);
        let bytes = weight_bytes(q, k, n);
        let gb_s = bytes / (ms * 1e6);
        let tok_s = (m as f64) * 1000.0 / ms;
        println!(
            "CASE {name} m={m} k={k} n={n} q={q:?} tiles={} chunks={} plan_ms={ms:.4} gb_s={gb_s:.3} tok_s={tok_s:.2} cos={cos:.9}",
            plan.active_tiles,
            plan.total_chunks()
        );
        println!("METRIC {name}_ms={ms:.6}");
        println!("METRIC {name}_gb_s={gb_s:.6}");
        println!("METRIC {name}_est_tok_s={tok_s:.6}");
        println!("METRIC {name}_cos_sim={cos:.9}");
        Ok(CaseRes { ms, cos })
    }
}

#[allow(clippy::too_many_arguments)]
fn run_resident_case(
    dev: &Arc<Device>,
    name: &str,
    q: Quant,
    m: usize,
    k: usize,
    n: usize,
    tiles: usize,
    seed: u64,
    base_scale: f32,
    warmup: usize,
    iters: usize,
) -> Res<CaseRes> {
    let mut spec = StreamSpec::new(m, k, n, q);
    spec.max_tiles = tiles;
    spec.external_weights = false;
    let plan = plan_stream(&spec)?;
    let scales = make_scales(n, seed ^ 0xABCD_1234, base_scale);
    let scale_copy = scales.clone();
    let mut wf = |row: usize, kk: usize| -> f32 {
        code_at(q, row, kk, seed) as f32 * scale_copy[row]
    };
    let (blob, _) = build_stream_blob(&spec, &plan, Some(&mut wf), &scales)?;

    let (in_bits, in_x) = gen_input_f16(m * k, seed ^ 0x55AA_0001);
    // CPU reference over the same quantized codes.
    let mut expected = vec![0f32; m * n];
    let mut acc = vec![0f32; m];
    for row in 0..n {
        acc.fill(0.0);
        for kk in 0..k {
            let cf = code_at(q, row, kk, seed) as f32;
            for r in 0..m {
                acc[r] += cf * in_x[r * k + kk];
            }
        }
        for r in 0..m {
            expected[r * n + row] = acc[r] * scales[row];
        }
    }
    let op = NpuOp::new_owned(dev, &blob, m * k * 2, m * n * 2, vec![])?;
    op.write_input_f16(&in_bits);
    op.exec(TIMEOUT_MS)?;
    let got = op.read_output_f32(m * n);
    let cos = cos_sim(&got, &expected);
    if cos < 0.999 {
        return Err(format!("{name}: cos_sim {cos:.9} < 0.999"));
    }
    let tw = Instant::now();
    while tw.elapsed().as_millis() < 100 {
        op.exec(TIMEOUT_MS)?;
    }
    let _ = warmup;
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        samples.push(op.exec(TIMEOUT_MS)?);
    }
    let ms = median(samples);
    let bytes = weight_bytes(q, k, n);
    let gb_s = bytes / (ms * 1e6);
    let tok_s = (m as f64) * 1000.0 / ms;
    println!(
        "CASE {name} resident m={m} k={k} n={n} q={q:?} tiles={} chunks={} plan_ms={ms:.4} gb_s={gb_s:.3} tok_s={tok_s:.2} cos={cos:.9}",
        plan.active_tiles,
        plan.total_chunks()
    );
    println!("METRIC {name}_ms={ms:.6}");
    println!("METRIC {name}_gb_s={gb_s:.6}");
    println!("METRIC {name}_est_tok_s={tok_s:.6}");
    println!("METRIC {name}_cos_sim={cos:.9}");
    Ok(CaseRes { ms, cos })
}

fn run_expert_patch_case(dev: &Arc<Device>, warmup: usize, iters: usize) -> Res<f64> {
    let q = Quant::I4;
    let m = 1usize;
    let k = 2688usize;
    let n = 1856usize;
    let mut spec = StreamSpec::new(m, k, n, q);
    spec.max_tiles = 6;
    spec.external_weights = true;
    let plan = plan_stream(&spec)?;
    let (blob, dyn_plan) = build_stream_blob(&spec, &plan, None, &[])?;
    let dyn_plan = dyn_plan.ok_or("missing dynamic plan")?;
    let stride = q.stride(k);
    let data_len = n * stride;
    let data_block = kg::align_up(data_len, 64);
    let table_len = n * 16;
    let block = data_block + kg::align_up(table_len, 64);
    let pool_size = 6 * block;
    let pool = dev.create_bo(pool_size, BO_CACHED_DMA)?;
    {
        let all = unsafe { std::slice::from_raw_parts_mut(pool.cpu(), pool_size) };
        let (in_bits, in_x) = gen_input_f16(m * k, 0xE007_0001);
        let mut refs: Vec<Vec<f32>> = Vec::with_capacity(6);
        let mut exp_bases = Vec::with_capacity(6);
        for e in 0..6 {
            let seed = 0xE000_0000 + e as u64 * 0x1234_5679;
            let scales = make_scales(n, seed ^ 0xABCD_1234, 0.002);
            let eb = &mut all[e * block..(e + 1) * block];
            let (data, rest) = eb.split_at_mut(data_block);
            let table = &mut rest[..table_len];
            let expected = pack_and_ref(q, &plan, &scales, m, &in_x, data, table, seed);
            refs.push(expected);
            exp_bases.push((
                pool.vpu_addr() + (e * block) as u64,
                pool.vpu_addr() + (e * block + data_block) as u64,
            ));
        }

        let input = dev.create_bo(m * k * 2, BO_CACHED_DMA)?;
        input.zero();
        let output = dev.create_bo(m * n * 2, BO_CACHED_DMA)?;
        output.zero();
        let in_bytes =
            unsafe { std::slice::from_raw_parts(in_bits.as_ptr() as *const u8, m * k * 2) };
        input.write(0, in_bytes);

        // 1) Sequential re-patching of one NpuOp across all 6 experts.
        let op = NpuOp::new_shared(
            dev,
            &blob,
            input.clone(),
            output.clone(),
            0,
            0,
            vec![pool.clone()],
        )?;
        let mut min_cos = 1.0f64;
        let mut patch_ns = Vec::new();
        for e in 0..6 {
            let t0 = Instant::now();
            op.patch_dynamic(&dyn_plan, exp_bases[e].0, exp_bases[e].1);
            patch_ns.push(t0.elapsed().as_nanos() as f64);
            op.exec(TIMEOUT_MS)?;
            let got = op.read_output_f32(m * n);
            let cos = cos_sim(&got, &refs[e]);
            if cos < 0.999 {
                return Err(format!("expert patch e={e}: cos_sim {cos:.9} < 0.999"));
            }
            min_cos = min_cos.min(cos);
        }
        let median_patch_ns = median(patch_ns);
        println!(
            "CASE dynamic_patch_6_experts k={k} n={n} q={q:?} descs={} median_patch_ns={median_patch_ns:.1} cos={min_cos:.9}",
            dyn_plan.descs.len()
        );
        println!("METRIC dynamic_patch_ns={median_patch_ns:.3}");
        println!("METRIC dynamic_patch_cos_sim={min_cos:.9}");

        // 2) Batched multi-expert dispatch: 6 NpuOps in one job.
        let mut ops = Vec::with_capacity(6);
        let mut ins = Vec::with_capacity(6);
        let mut outs = Vec::with_capacity(6);
        for e in 0..6 {
            let ib = dev.create_bo(m * k * 2, BO_CACHED_DMA)?;
            ib.zero();
            ib.write(0, in_bytes);
            let ob = dev.create_bo(m * n * 2, BO_CACHED_DMA)?;
            ob.zero();
            let o = NpuOp::new_shared(
                dev,
                &blob,
                ib.clone(),
                ob.clone(),
                0,
                0,
                vec![pool.clone()],
            )?;
            o.patch_dynamic(&dyn_plan, exp_bases[e].0, exp_bases[e].1);
            ins.push(ib);
            outs.push(ob);
            ops.push(o);
        }
        let refs_op: Vec<&NpuOp> = ops.iter().collect();
        let batch = Batch::new(dev, &refs_op)?;
        batch.exec(dev, TIMEOUT_MS)?;
        let mut batch_min_cos = 1.0f64;
        for e in 0..6 {
            let got = ops[e].read_output_f32(m * n);
            let cos = cos_sim(&got, &refs[e]);
            if cos < 0.999 {
                return Err(format!("batched expert e={e}: cos_sim {cos:.9} < 0.999"));
            }
            batch_min_cos = batch_min_cos.min(cos);
        }
        let tw = Instant::now();
        while tw.elapsed().as_millis() < 100 {
            batch.exec(dev, TIMEOUT_MS)?;
        }
        let _ = warmup;
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            samples.push(batch.exec(dev, TIMEOUT_MS)?);
        }
        let batch_ms = median(samples);
        println!(
            "CASE moe_6_expert_batch k={k} n={n} q={q:?} ms={batch_ms:.4} cos={batch_min_cos:.9}"
        );
        println!("METRIC moe_6_expert_batch_ms={batch_ms:.6}");
        println!("METRIC moe_6_expert_batch_cos_sim={batch_min_cos:.9}");
        Ok(min_cos.min(batch_min_cos))
    }
}

struct FusedRes {
    cos: f64,
}

fn run_fused_experts_case(dev: &Arc<Device>, warmup: usize, iters: usize) -> Res<FusedRes> {
    // ---- Fused 6-expert up: one blob, 6 tiles, shared input ----
    let q = Quant::I4;
    let m = 1usize;
    let up_k = 2688usize;
    let up_n = 1856usize;
    let fuse = 6usize;
    let up_ms;
    let up_cos;
    {
        let mut spec = StreamSpec::new(m, up_k, up_n, q);
        spec.max_tiles = 6;
        spec.external_weights = true;
        spec.fuse_segments = fuse;
        spec.seg_input = false;
        let plan = plan_stream(&spec)?;
        let (blob, dyn_plan) = build_stream_blob(&spec, &plan, None, &[])?;
        let dyn_plan = dyn_plan.ok_or("missing fused up plan")?;
        let stride = q.stride(up_k);
        let data_len = up_n * stride;
        let data_block = kg::align_up(data_len, 64);
        let table_len = up_n * 16;
        let block = data_block + kg::align_up(table_len, 64);
        let pool_size = fuse * block;
        let pool = dev.create_bo(pool_size, BO_CACHED_DMA)?;
        let (in_bits, in_x) = gen_input_f16(m * up_k, 0xE100_0001);
        let mut refs: Vec<Vec<f32>> = Vec::with_capacity(fuse);
        let mut bases: Vec<(u64, u64)> = Vec::with_capacity(fuse);
        {
            let all = unsafe { std::slice::from_raw_parts_mut(pool.cpu(), pool_size) };
            for e in 0..fuse {
                let seed = 0xE100_0000 + e as u64 * 0x1234_5679;
                let scales = make_scales(up_n, seed ^ 0xABCD_1234, 0.002);
                let eb = &mut all[e * block..(e + 1) * block];
                let (data, rest) = eb.split_at_mut(data_block);
                let table = &mut rest[..table_len];
                let expected = pack_and_ref(q, &plan, &scales, m, &in_x, data, table, seed);
                refs.push(expected);
                bases.push((
                    pool.vpu_addr() + (e * block) as u64,
                    pool.vpu_addr() + (e * block + data_block) as u64,
                ));
            }
        }
        let input = dev.create_bo(m * up_k * 2, BO_CACHED_DMA)?;
        input.zero();
        let output = dev.create_bo(fuse * m * up_n * 2, BO_CACHED_DMA)?;
        output.zero();
        let in_bytes =
            unsafe { std::slice::from_raw_parts(in_bits.as_ptr() as *const u8, m * up_k * 2) };
        input.write(0, in_bytes);
        let op = NpuOp::new_shared(
            dev,
            &blob,
            input.clone(),
            output.clone(),
            0,
            0,
            vec![pool.clone()],
        )?;
        op.patch_dynamic_segments(&dyn_plan, &bases, None);
        op.exec(TIMEOUT_MS)?;
        let got = op.read_output_f32(fuse * up_n);
        let mut min_cos = 1.0f64;
        for e in 0..fuse {
            let cos = cos_sim(&got[e * up_n..(e + 1) * up_n], &refs[e]);
            if cos < 0.999 {
                return Err(format!("fused_up6 e={e}: cos_sim {cos:.9} < 0.999"));
            }
            min_cos = min_cos.min(cos);
        }
        let tw = Instant::now();
        while tw.elapsed().as_millis() < 100 {
            op.exec(TIMEOUT_MS)?;
        }
        let _ = warmup;
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            samples.push(op.exec(TIMEOUT_MS)?);
        }
        up_ms = median(samples);
        up_cos = min_cos;
        let bytes = fuse as f64 * weight_bytes(q, up_k, up_n);
        let gb_s = bytes / (up_ms * 1e6);
        println!(
            "CASE fused_up6 m={m} k={up_k} n={up_n} experts={fuse} tiles={} chunks={} ms={up_ms:.4} gb_s={gb_s:.3} cos={min_cos:.9}",
            plan.active_tiles,
            plan.total_chunks()
        );
        println!("METRIC fused_up6_ms={up_ms:.6}");
        println!("METRIC fused_up6_gb_s={gb_s:.6}");
        println!("METRIC fused_up6_cos_sim={min_cos:.9}");
    }

    // ---- Fused 6-expert down: one blob, 6 tiles, per-expert input slice ----
    let dn_k = 1856usize;
    let dn_n = 2688usize;
    let down_ms;
    let down_cos;
    {
        let mut spec = StreamSpec::new(m, dn_k, dn_n, q);
        spec.max_tiles = 6;
        spec.external_weights = true;
        spec.fuse_segments = fuse;
        spec.seg_input = true;
        let plan = plan_stream(&spec)?;
        let (blob, dyn_plan) = build_stream_blob(&spec, &plan, None, &[])?;
        let dyn_plan = dyn_plan.ok_or("missing fused down plan")?;
        let stride = q.stride(dn_k);
        let data_len = dn_n * stride;
        let data_block = kg::align_up(data_len, 64);
        let table_len = dn_n * 16;
        let block = data_block + kg::align_up(table_len, 64);
        let pool_size = fuse * block;
        let pool = dev.create_bo(pool_size, BO_CACHED_DMA)?;
        let (in_bits, in_x) = gen_input_f16(fuse * m * dn_k, 0xE200_0001);
        let mut refs: Vec<Vec<f32>> = Vec::with_capacity(fuse);
        let mut bases: Vec<(u64, u64)> = Vec::with_capacity(fuse);
        {
            let all = unsafe { std::slice::from_raw_parts_mut(pool.cpu(), pool_size) };
            for e in 0..fuse {
                let seed = 0xE200_0000 + e as u64 * 0x1234_5679;
                let scales = make_scales(dn_n, seed ^ 0xABCD_1234, 0.002);
                let eb = &mut all[e * block..(e + 1) * block];
                let (data, rest) = eb.split_at_mut(data_block);
                let table = &mut rest[..table_len];
                let expected =
                    pack_and_ref(q, &plan, &scales, m, &in_x[e * dn_k..(e + 1) * dn_k], data, table, seed);
                refs.push(expected);
                bases.push((
                    pool.vpu_addr() + (e * block) as u64,
                    pool.vpu_addr() + (e * block + data_block) as u64,
                ));
            }
        }
        let input = dev.create_bo(fuse * m * dn_k * 2, BO_CACHED_DMA)?;
        input.zero();
        let output = dev.create_bo(fuse * m * dn_n * 2, BO_CACHED_DMA)?;
        output.zero();
        let in_bytes = unsafe {
            std::slice::from_raw_parts(in_bits.as_ptr() as *const u8, fuse * m * dn_k * 2)
        };
        input.write(0, in_bytes);
        let op = NpuOp::new_shared(
            dev,
            &blob,
            input.clone(),
            output.clone(),
            0,
            0,
            vec![pool.clone()],
        )?;
        op.patch_dynamic_segments(&dyn_plan, &bases, Some(input.vpu_addr()));
        op.exec(TIMEOUT_MS)?;
        let got = op.read_output_f32(fuse * dn_n);
        let mut min_cos = 1.0f64;
        for e in 0..fuse {
            let cos = cos_sim(&got[e * dn_n..(e + 1) * dn_n], &refs[e]);
            if cos < 0.999 {
                return Err(format!("fused_down6 e={e}: cos_sim {cos:.9} < 0.999"));
            }
            min_cos = min_cos.min(cos);
        }
        let tw = Instant::now();
        while tw.elapsed().as_millis() < 100 {
            op.exec(TIMEOUT_MS)?;
        }
        let _ = warmup;
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            samples.push(op.exec(TIMEOUT_MS)?);
        }
        down_ms = median(samples);
        down_cos = min_cos;
        let bytes = fuse as f64 * weight_bytes(q, dn_k, dn_n);
        let gb_s = bytes / (down_ms * 1e6);
        println!(
            "CASE fused_down6 m={m} k={dn_k} n={dn_n} experts={fuse} tiles={} chunks={} ms={down_ms:.4} gb_s={gb_s:.3} cos={min_cos:.9}",
            plan.active_tiles,
            plan.total_chunks()
        );
        println!("METRIC fused_down6_ms={down_ms:.6}");
        println!("METRIC fused_down6_gb_s={gb_s:.6}");
        println!("METRIC fused_down6_cos_sim={min_cos:.9}");
    }
    let _ = (up_ms, down_ms);
    Ok(FusedRes {
        cos: up_cos.min(down_cos),
    })
}

#[allow(clippy::too_many_arguments)]
fn pack_seg_expert(
    q: Quant,
    k: usize,
    scales: &[f32],
    locals: &[usize],
    x: &[f32],
    data: &mut [u8],
    table: &mut [u8],
    seed: u64,
) -> Vec<f32> {
    let n = scales.len();
    let stride = q.stride(k);
    let mut out = vec![0f32; n];
    for row in 0..n {
        let mut acc = 0f32;
        let set_off = row * stride;
        for kk in 0..k {
            let code = code_at(q, row, kk, seed);
            kg::write_set_code(data, q, set_off, kk, code);
            acc += code as f32 * x[kk];
        }
        out[row] = acc * scales[row];
        kg::write_kg_entry_local(table, row, locals[row], stride, scales[row]);
    }
    out
}

fn chunk_locals(widths: &[usize]) -> Vec<usize> {
    let mut out = Vec::new();
    for &w in widths {
        for e in 0..w {
            out.push(e);
        }
    }
    out
}

#[derive(Clone, Debug)]
struct MoeRes {
    up_ms: f64,
    down_ms: f64,
    cos: f64,
}

fn run_fused_moe_hetero(dev: &Arc<Device>, warmup: usize, iters: usize) -> Res<MoeRes> {
    use nemotron_npu::stream::{plan_hetero, HeteroChunkSpec, HeteroTileSpec};
    let _ = warmup;
    let m = 1usize;
    let moe_depth: usize = 4;
    let up_routed_chunks: Vec<usize> = if moe_depth >= 4 {
        vec![240, 240, 240, 240, 240, 240, 240, 176]
    } else if moe_depth == 3 {
        vec![320, 320, 320, 320, 320, 256]
    } else {
        vec![464, 464, 464, 464]
    };
    let dn_routed_chunks: Vec<usize> = if moe_depth >= 4 {
        vec![320, 320, 320, 320, 320, 320, 320, 320, 128]
    } else if moe_depth == 3 {
        vec![448, 448, 448, 448, 448, 448]
    } else {
        vec![672, 672, 672, 672]
    };
    let up_shared_chunks = |rows: usize| -> Vec<usize> {
        if moe_depth >= 4 {
            if rows == 624 { vec![240, 240, 144] } else { vec![240, 240, 128] }
        } else if moe_depth == 3 {
            if rows == 624 { vec![320, 304] } else { vec![320, 288] }
        } else {
            if rows == 624 { vec![320, 304] } else { vec![320, 288] }
        }
    };
    let dn_shared_chunks: Vec<usize> = if moe_depth >= 4 {
        vec![160, 160, 128]
    } else {
        vec![224, 224]
    };
    let up_seed = 0xE300_0000u64;
    let dn_seed = 0xE400_0000u64;
    // ---------------- Fused routed(6 x I4) + shared(I8) UP ----------------
    // Shared up N=3712 split across 6 tiles (624 x4, 608 x2).
    let shared_up_rows = [624usize, 624, 624, 624, 608, 608];
    let shared_up_starts: Vec<usize> = {
        let mut v = Vec::new();
        let mut a = 0;
        for &r in &shared_up_rows {
            v.push(a);
            a += r;
        }
        v
    };
    let up_k = 2688usize;
    let up_tiles: Vec<HeteroTileSpec> = (0..6)
        .map(|t| {
            let mut ch = Vec::new();
            let mut rrow = 0usize;
            for &cw in &up_routed_chunks {
                ch.push(HeteroChunkSpec {
                    k: up_k,
                    n: cw,
                    quant: Quant::I4,
                    seg: t,
                    row_start: rrow,
                    act_slot: 0,
                });
                rrow += cw;
            }
            let widths: Vec<usize> = up_shared_chunks(shared_up_rows[t]);
            let mut acc = 0;
            for w in widths {
                ch.push(HeteroChunkSpec {
                    k: up_k,
                    n: w,
                    quant: Quant::I4,
                    seg: 6,
                    row_start: shared_up_starts[t] + acc,
                    act_slot: 0,
                });
                acc += w;
            }
            HeteroTileSpec { chunks: ch }
        })
        .collect();
    let up_plan = plan_hetero(m, &[up_k], &up_tiles, moe_depth)?;
    let (up_blob, up_dyn) = build_stream_blob(
        &{
            let mut s = StreamSpec::new(m, up_k, 1856, Quant::I4);
            s.external_weights = true;
            s
        },
        &up_plan,
        None,
        &[],
    )?;
    let up_dyn = up_dyn.ok_or("no up hetero dyn")?;
    // Pools: segs 0..5 routed I4 (1856x2688), seg 6 shared I8 (3712x2688).
    let up_stride4 = Quant::I4.stride(up_k);
    let up_stride8 = up_stride4;
    let up_data4 = 1856 * up_stride4;
    let up_tab4 = 1856 * 16;
    let up_data8 = 3712 * up_stride8;
    let up_tab8 = 3712 * 16;
    let mut up_off = 0usize;
    let mut up_base_off = vec![0usize; 7];
    let mut up_tab_off = vec![0usize; 7];
    for e in 0..6 {
        up_base_off[e] = up_off;
        up_off += kg::align_up(up_data4, 64);
        up_tab_off[e] = up_off;
        up_off += kg::align_up(up_tab4, 64);
    }
    up_base_off[6] = up_off;
    up_off += kg::align_up(up_data8, 64);
    up_tab_off[6] = up_off;
    up_off += kg::align_up(up_tab8, 64);
    let up_pool = dev.create_bo(up_off, BO_CACHED_DMA)?;
    let (up_in_bits, up_in_x) = gen_input_f16(m * up_k, 0xE301_0001);
    let mut up_refs: Vec<Vec<f32>> = Vec::new();
    let mut up_bases: Vec<(u64, u64)> = Vec::new();
    {
        let all = unsafe { std::slice::from_raw_parts_mut(up_pool.cpu(), up_off) };
        for e in 0..6 {
            let seed = up_seed + e as u64 * 0x1234_5679;
            let scales = make_scales(1856, seed ^ 0xABCD_1234, 0.002);
            let locals = chunk_locals(&up_routed_chunks);
            let (d, t) = all.split_at_mut(up_tab_off[e]);
            let data = &mut d[up_base_off[e]..up_base_off[e] + up_data4];
            let table = &mut t[..up_tab4];
            let r = pack_seg_expert(Quant::I4, up_k, &scales, &locals, &up_in_x, data, table, seed);
            up_refs.push(r);
            up_bases.push((
                up_pool.vpu_addr() + up_base_off[e] as u64,
                up_pool.vpu_addr() + up_tab_off[e] as u64,
            ));
        }
        let seed = up_seed + 6 * 0x1234_5679;
        let scales = make_scales(3712, seed ^ 0xABCD_1234, 0.001);
        let mut widths_all = Vec::new();
        for &rows in &shared_up_rows {
            widths_all.extend_from_slice(&up_shared_chunks(rows));
        }
        let locals = chunk_locals(&widths_all);
        assert_eq!(locals.len(), 3712);
        let (d, t) = all.split_at_mut(up_tab_off[6]);
        let data = &mut d[up_base_off[6]..up_base_off[6] + up_data8];
        let table = &mut t[..up_tab8];
        let r = pack_seg_expert(Quant::I4, up_k, &scales, &locals, &up_in_x, data, table, seed);
        up_refs.push(r);
        up_bases.push((
            up_pool.vpu_addr() + up_base_off[6] as u64,
            up_pool.vpu_addr() + up_tab_off[6] as u64,
        ));
    }
    let up_in = dev.create_bo(m * up_k * 2, BO_CACHED_DMA)?;
    up_in.zero();
    up_in.write(
        0,
        unsafe { std::slice::from_raw_parts(up_in_bits.as_ptr() as *const u8, m * up_k * 2) },
    );
    let up_out_rows = up_plan.out_n();
    let up_out = dev.create_bo(m * up_out_rows * 2, BO_CACHED_DMA)?;
    up_out.zero();
    let up_op = NpuOp::new_shared(
        dev,
        &up_blob,
        up_in.clone(),
        up_out.clone(),
        0,
        0,
        vec![up_pool.clone()],
    )?;
    let up_srcs: Vec<Vec<u64>> = (0..6).map(|_| vec![up_in.vpu_addr()]).collect();
    up_op.patch_custom(&up_dyn, &up_bases, Some(&up_srcs));
    up_op.exec(TIMEOUT_MS)?;
    let up_got = up_op.read_output_f32(up_out_rows);
    let mut up_cos = 1.0f64;
    for t in 0..6 {
        let to = up_plan.tile_out_start[t];
        let rows_s = shared_up_rows[t];
        let cos_r = cos_sim(&up_got[to..to + 1856], &up_refs[t]);
        let cos_s = cos_sim(
            &up_got[to + 1856..to + 1856 + rows_s],
            &up_refs[6][shared_up_starts[t]..shared_up_starts[t] + rows_s],
        );
        if cos_r < 0.999 || cos_s < 0.999 {
            return Err(format!("fused_moe_up t={t}: cos r={cos_r:.9} s={cos_s:.9}"));
        }
        up_cos = up_cos.min(cos_r).min(cos_s);
    }
    let tw = Instant::now();
    while tw.elapsed().as_millis() < 100 {
        up_op.exec(TIMEOUT_MS)?;
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        samples.push(up_op.exec(TIMEOUT_MS)?);
    }
    let up_ms = median(samples);
    let up_bytes = 6.0 * weight_bytes(Quant::I4, up_k, 1856)
        + weight_bytes(Quant::I4, up_k, 3712);
    println!(
        "CASE fused_moe_up m=1 k={up_k} routed=6x1856_i4 shared=3712_i4 tiles=6 chunks={} ms={up_ms:.4} gb_s={:.3} cos={up_cos:.9}",
        up_plan.total_chunks(),
        up_bytes / (up_ms * 1e6)
    );
    println!("METRIC fused_moe_up_ms={up_ms:.6}");
    println!("METRIC fused_moe_up_gb_s={:.6}", up_bytes / (up_ms * 1e6));
    println!("METRIC fused_moe_up_cos_sim={up_cos:.9}");

    // ---------------- Fused routed(6 x I4) + shared(I8) DOWN ----------------
    let dn_k_r = 1856usize;
    let dn_k_s = 3712usize;
    let dn_rows_s = 448usize;
    let dn_tiles: Vec<HeteroTileSpec> = (0..6)
        .map(|t| {
            let mut ch = Vec::new();
            let mut rrow = 0usize;
            for &cw in &dn_routed_chunks {
                ch.push(HeteroChunkSpec {
                    k: dn_k_r,
                    n: cw,
                    quant: Quant::I4,
                    seg: t,
                    row_start: rrow,
                    act_slot: 0,
                });
                rrow += cw;
            }
            let mut srow = 0usize;
            for &cw in &dn_shared_chunks {
                ch.push(HeteroChunkSpec {
                    k: dn_k_s,
                    n: cw,
                    quant: Quant::I4,
                    seg: 6,
                    row_start: t * dn_rows_s + srow,
                    act_slot: 1,
                });
                srow += cw;
            }
            HeteroTileSpec { chunks: ch }
        })
        .collect();
    let dn_plan = plan_hetero(m, &[dn_k_r, dn_k_s], &dn_tiles, moe_depth)?;
    let dn_blob_spec = {
        let mut s = StreamSpec::new(m, dn_k_r, 2688, Quant::I4);
        s.external_weights = true;
        s
    };
    let (dn_blob, dn_dyn) = build_stream_blob(&dn_blob_spec, &dn_plan, None, &[])?;
    let dn_dyn = dn_dyn.ok_or("no dn hetero dyn")?;
    let dn_stride_r = Quant::I4.stride(dn_k_r);
    let dn_stride_s = Quant::I4.stride(dn_k_s);
    let dn_data_r = 2688 * dn_stride_r;
    let dn_tab_r = 2688 * 16;
    let dn_data_s = 2688 * dn_stride_s;
    let dn_tab_s = 2688 * 16;
    let mut dn_off = 0usize;
    let mut dn_base_off = vec![0usize; 7];
    let mut dn_tab_off = vec![0usize; 7];
    for e in 0..6 {
        dn_base_off[e] = dn_off;
        dn_off += kg::align_up(dn_data_r, 64);
        dn_tab_off[e] = dn_off;
        dn_off += kg::align_up(dn_tab_r, 64);
    }
    dn_base_off[6] = dn_off;
    dn_off += kg::align_up(dn_data_s, 64);
    dn_tab_off[6] = dn_off;
    dn_off += kg::align_up(dn_tab_s, 64);
    let dn_pool = dev.create_bo(dn_off, BO_CACHED_DMA)?;
    let (dn_in_bits_r, dn_in_xs) = gen_input_f16(6 * m * dn_k_r, 0xE401_0001);
    let (dn_in_bits_s, dn_in_xs_s) = gen_input_f16(m * dn_k_s, 0xE402_0001);
    let mut dn_refs: Vec<Vec<f32>> = Vec::new();
    let dn_ref_s;
    let mut dn_bases: Vec<(u64, u64)> = Vec::new();
    {
        let all = unsafe { std::slice::from_raw_parts_mut(dn_pool.cpu(), dn_off) };
        for e in 0..6 {
            let seed = dn_seed + e as u64 * 0x1234_5679;
            let scales = make_scales(2688, seed ^ 0xABCD_1234, 0.002);
            let locals = chunk_locals(&dn_routed_chunks);
            let (d, t) = all.split_at_mut(dn_tab_off[e]);
            let data = &mut d[dn_base_off[e]..dn_base_off[e] + dn_data_r];
            let table = &mut t[..dn_tab_r];
            let r = pack_seg_expert(
                Quant::I4,
                dn_k_r,
                &scales,
                &locals,
                &dn_in_xs[e * dn_k_r..(e + 1) * dn_k_r],
                data,
                table,
                seed,
            );
            dn_refs.push(r);
            dn_bases.push((
                dn_pool.vpu_addr() + dn_base_off[e] as u64,
                dn_pool.vpu_addr() + dn_tab_off[e] as u64,
            ));
        }
        let seed = dn_seed + 6 * 0x1234_5679;
        let scales = make_scales(2688, seed ^ 0xABCD_1234, 0.001);
        let mut widths_all = Vec::new();
        for _ in 0..6 {
            widths_all.extend_from_slice(&dn_shared_chunks);
        }
        let locals = chunk_locals(&widths_all);
        assert_eq!(locals.len(), 2688);
        let (d, t) = all.split_at_mut(dn_tab_off[6]);
        let data = &mut d[dn_base_off[6]..dn_base_off[6] + dn_data_s];
        let table = &mut t[..dn_tab_s];
        let r = pack_seg_expert(
            Quant::I4,
            dn_k_s,
            &scales,
            &locals,
            &dn_in_xs_s,
            data,
            table,
            seed,
        );
        dn_ref_s = r;
        dn_bases.push((
            dn_pool.vpu_addr() + dn_base_off[6] as u64,
            dn_pool.vpu_addr() + dn_tab_off[6] as u64,
        ));
    }
    let dn_in_bytes = (6 * dn_k_r + dn_k_s) * 2;
    let dn_in = dev.create_bo(dn_in_bytes, BO_CACHED_DMA)?;
    dn_in.zero();
    dn_in.write(
        0,
        unsafe {
            std::slice::from_raw_parts(dn_in_bits_r.as_ptr() as *const u8, 6 * dn_k_r * 2)
        },
    );
    dn_in.write(
        6 * dn_k_r * 2,
        unsafe {
            std::slice::from_raw_parts(dn_in_bits_s.as_ptr() as *const u8, dn_k_s * 2)
        },
    );
    let dn_out_rows = dn_plan.out_n();
    let dn_out = dev.create_bo(m * dn_out_rows * 2, BO_CACHED_DMA)?;
    dn_out.zero();
    let dn_op = NpuOp::new_shared(
        dev,
        &dn_blob,
        dn_in.clone(),
        dn_out.clone(),
        0,
        0,
        vec![dn_pool.clone()],
    )?;
    let dn_shared_in = dn_in.vpu_addr() + (6 * dn_k_r * 2) as u64;
    let dn_srcs: Vec<Vec<u64>> = (0..6)
        .map(|t| {
            vec![
                dn_in.vpu_addr() + (t * dn_k_r * 2) as u64,
                dn_shared_in,
            ]
        })
        .collect();
    dn_op.patch_custom(&dn_dyn, &dn_bases, Some(&dn_srcs));
    dn_op.exec(TIMEOUT_MS)?;
    let dn_got = dn_op.read_output_f32(dn_out_rows);
    let mut dn_cos = 1.0f64;
    for t in 0..6 {
        let to = dn_plan.tile_out_start[t];
        let cos_r = cos_sim(&dn_got[to..to + 2688], &dn_refs[t]);
        let cos_s = cos_sim(
            &dn_got[to + 2688..to + 2688 + dn_rows_s],
            &dn_ref_s[t * dn_rows_s..(t + 1) * dn_rows_s],
        );
        if cos_r < 0.999 || cos_s < 0.999 {
            return Err(format!(
                "fused_moe_down t={t}: cos r={cos_r:.9} s={cos_s:.9}"
            ));
        }
        dn_cos = dn_cos.min(cos_r).min(cos_s);
    }
    let tw = Instant::now();
    while tw.elapsed().as_millis() < 100 {
        dn_op.exec(TIMEOUT_MS)?;
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        samples.push(dn_op.exec(TIMEOUT_MS)?);
    }
    let down_ms = median(samples);
    let dn_bytes = 6.0 * weight_bytes(Quant::I4, dn_k_r, 2688)
        + weight_bytes(Quant::I4, dn_k_s, 2688);
    println!(
        "CASE fused_moe_down m=1 k=1856+3712 routed=6x2688_i4 shared=2688_i4 tiles=6 chunks={} ms={down_ms:.4} gb_s={:.3} cos={dn_cos:.9}",
        dn_plan.total_chunks(),
        dn_bytes / (down_ms * 1e6)
    );
    println!("METRIC fused_moe_down_ms={down_ms:.6}");
    println!("METRIC fused_moe_down_gb_s={:.6}", dn_bytes / (down_ms * 1e6));
    println!("METRIC fused_moe_down_cos_sim={dn_cos:.9}");
    Ok(MoeRes {
        up_ms,
        down_ms,
        cos: up_cos.min(dn_cos),
    })
}

fn make_segments(total: usize, count: usize) -> Vec<(usize, usize)> {
    let unit = total / 16;
    let base = unit / count;
    let rem = unit % count;
    let mut out = Vec::with_capacity(count);
    let mut pos = 0usize;
    for i in 0..count {
        let sz = 16 * (base + usize::from(i < rem));
        out.push((pos, sz));
        pos += sz;
    }
    assert_eq!(pos, total);
    out
}

fn run_lm_head_seg(
    dev: &Arc<Device>,
    seg_count: usize,
    data_pool: &Arc<nemotron_npu::drm::Bo>,
    table_off: usize,
    table_len: usize,
    scales: &[f32],
    expected: &[f32],
    input: &Arc<nemotron_npu::drm::Bo>,
    output: &Arc<nemotron_npu::drm::Bo>,
    k: usize,
    n: usize,
    q: Quant,
    warmup: usize,
    iters: usize,
) -> Res<CaseRes> {
    let stride = q.stride(k);
    let segments = make_segments(n, seg_count);
    let table_base_vpu = data_pool.vpu_addr() + table_off as u64;

    // Build per-segment plans and fill global table rows with chunk-local offsets.
    let mut segment_plans: Vec<(usize, usize, StreamPlan)> = Vec::with_capacity(seg_count);
    for &(start, sz) in &segments {
        let mut spec = StreamSpec::new(1, k, sz, q);
        spec.max_tiles = 6;
        spec.depth = 4;
        spec.external_weights = true;
        let plan = plan_stream(&spec)?;
        segment_plans.push((start, sz, plan));
    }
    {
        let table = unsafe {
            std::slice::from_raw_parts_mut(data_pool.cpu().add(table_off), table_len)
        };
        for (start, sz, plan) in &segment_plans {
            let local = plan.local_rows();
            for r in 0..*sz {
                let row = start + r;
                kg::write_kg_entry_local(table, row, local[r], stride, scales[row]);
            }
        }
    }

    let mut ops = Vec::with_capacity(seg_count);
    for (start, sz, plan) in &segment_plans {
        let mut spec = StreamSpec::new(1, k, *sz, q);
        spec.max_tiles = 6;
        spec.depth = 4;
        spec.external_weights = true;
        let (blob, dyn_plan) = build_stream_blob(&spec, plan, None, &[])?;
        let dyn_plan = dyn_plan.ok_or("missing lm_head dynamic plan")?;
        let op = NpuOp::new_shared(
            dev,
            &blob,
            input.clone(),
            output.clone(),
            0,
            start * 2,
            vec![data_pool.clone()],
        )?;
        op.patch_dynamic(
            &dyn_plan,
            data_pool.vpu_addr() + (start * stride) as u64,
            table_base_vpu + (start * 16) as u64,
        );
        ops.push(op);
    }
    let refs: Vec<&NpuOp> = ops.iter().collect();
    let batch = Batch::new(dev, &refs)?;
    batch.exec(dev, TIMEOUT_MS)?;
    let got = ops[0].read_output_f32(n);
    let cos = cos_sim(&got, expected);
    let label = format!("lm_head_{}seg", seg_count);
    if cos < 0.999 {
        return Err(format!("{label}: cos_sim {cos:.9} < 0.999"));
    }
    let tw = Instant::now();
    while tw.elapsed().as_millis() < 100 {
        batch.exec(dev, TIMEOUT_MS)?;
    }
    let _ = warmup;
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        samples.push(batch.exec(dev, TIMEOUT_MS)?);
    }
    let ms = median(samples);
    let bytes = weight_bytes(q, k, n);
    // effective_gb_s uses the same weight bytes; total pipeline bandwidth across segments.
    let gb_s = bytes / (ms * 1e6);
    let tok_s = 1000.0 / ms;
    println!(
        "CASE {label} m=1 k={k} n={n} q={q:?} segments={seg_count} ms={ms:.4} gb_s={gb_s:.3} tok_s={tok_s:.2} cos={cos:.9}"
    );
    println!("METRIC {label}_ms={ms:.6}");
    println!("METRIC {label}_gb_s={gb_s:.6}");
    println!("METRIC {label}_est_tok_s={tok_s:.6}");
    println!("METRIC {label}_cos_sim={cos:.9}");
    Ok(CaseRes { ms, cos })
}

fn main() {
    if let Err(e) = run() {
        eprintln!("npu_bench: ERROR: {e}");
        std::process::exit(1);
    }
}

fn run() -> Res<()> {
    if std::env::var("NEMOTRON_SPIN_US").is_err() {
        std::env::set_var("NEMOTRON_SPIN_US", "1500");
    }
    let warmup = env_usize("NPU_BENCH_WARMUP", 3);
    let iters = env_usize("NPU_BENCH_ITERS", 7);
    let lm_iters = env_usize("NPU_BENCH_LM_ITERS", 5);
    let dev = Device::open("/dev/accel/accel0")?;
    println!(
        "NPU device opened turbo={} (cmdq={})",
        dev.is_turbo(),
        dev.is_turbo()
    );

    let mut cases: HashMap<String, CaseRes> = HashMap::new();
    let mut min_cos = 1.0f64;

    // Per-OC INT4 correctness gates (10x dynamic scale range).
    let c = run_dynamic_case(
        &dev, "i4_2688x1856", Quant::I4, 1, 2688, 1856, 6, 0x1001, 0.002, warmup, iters,
    )?;
    min_cos = min_cos.min(c.cos);
    cases.insert("i4_2688x1856".into(), c);

    // Second INT4 gate exercises resident per-tile KG tables.
    let c = run_resident_case(
        &dev, "i4_1856x2688_resident", Quant::I4, 1, 1856, 2688, 6, 0x1002, 0.002, warmup, iters,
    )?;
    min_cos = min_cos.min(c.cos);
    cases.insert("i4_1856x2688".into(), c);

    // Per-OC INT8 gates on Nemotron Cascade-3 shapes.
    for (name, k, n, tiles, seed, base) in [
        ("i4_2688x10304", 2688usize, 10304usize, 6usize, 0x2001u64, 0.002f32),
        ("i4_4096x2688", 4096, 2688, 6, 0x2002, 0.002),
        ("i4_2688x4608", 2688, 4608, 6, 0x2003, 0.002),
        ("i4_2688x3712", 2688, 3712, 6, 0x2004, 0.002),
        ("i4_3712x2688", 3712, 2688, 6, 0x2005, 0.002),
    ] {
        let c = run_dynamic_case(
            &dev, name, Quant::I4, 1, k, n, tiles, seed, base, warmup, iters,
        )?;
        min_cos = min_cos.min(c.cos);
        cases.insert(name.into(), c);
    }
    // Resident per-tile KG tables with per-OC INT8 too.
    let c = run_resident_case(
        &dev, "i4_2688x3712_resident", Quant::I4, 1, 2688, 3712, 6, 0x2006, 0.002, warmup, iters,
    )?;
    min_cos = min_cos.min(c.cos);
    // Explicit 4-tile N-split verification.
    let c = run_dynamic_case(
        &dev, "i4_2688x4608_4tile", Quant::I4, 1, 2688, 4608, 4, 0x3001, 0.002, warmup, iters,
    )?;
    min_cos = min_cos.min(c.cos);
    // Per-OC INT8 kernel correctness gate.
    let c = run_dynamic_case(
        &dev, "i8_2688x4608_gate", Quant::I8, 1, 2688, 4608, 6, 0x3002, 0.001, warmup, iters,
    )?;
    min_cos = min_cos.min(c.cos);

    // Dynamic src_word patching between 6 experts + batched 6-expert job.
    let patch_cos = run_expert_patch_case(&dev, warmup, iters)?;
    min_cos = min_cos.min(patch_cos);
    // Fused 6-expert up/down blobs (one execute per 6 routed experts).
    let fused = run_fused_experts_case(&dev, warmup, iters)?;
    min_cos = min_cos.min(fused.cos);
    // Heterogeneous fused up/down: 6 routed experts + shared expert in one execute.
    let moe = run_fused_moe_hetero(&dev, warmup, iters)?;
    min_cos = min_cos.min(moe.cos);

    // M=8/16/32 chunked-prefill gates on the exact Nemotron projection shapes.
    for (name, q, m, k, n, seed, base) in [
        ("prefill_m8_2688x10304", Quant::I4, 8usize, 2688usize, 10304usize, 0x8001u64, 0.002f32),
        ("prefill_m16_2688x10304", Quant::I4, 16, 2688, 10304, 0x8002, 0.002),
        ("prefill_m32_2688x10304", Quant::I4, 32, 2688, 10304, 0x8011, 0.002),
        ("prefill_m8_2688x1856", Quant::I4, 8, 2688, 1856, 0x8003, 0.002),
        ("prefill_m16_2688x1856", Quant::I4, 16, 2688, 1856, 0x8004, 0.002),
        ("prefill_m8_4096x2688", Quant::I4, 8, 4096, 2688, 0x8005, 0.002),
        ("prefill_m16_4096x2688", Quant::I4, 16, 4096, 2688, 0x8006, 0.002),
        ("prefill_m32_4096x2688", Quant::I4, 32, 4096, 2688, 0x8012, 0.002),
        ("prefill_m8_2688x4608", Quant::I4, 8, 2688, 4608, 0x8007, 0.002),
        ("prefill_m16_2688x4608", Quant::I4, 16, 2688, 4608, 0x8008, 0.002),
        ("prefill_m32_2688x4608", Quant::I4, 32, 2688, 4608, 0x8013, 0.002),
        ("prefill_m8_2688x3712", Quant::I4, 8, 2688, 3712, 0x8009, 0.002),
        ("prefill_m16_2688x3712", Quant::I4, 16, 2688, 3712, 0x800a, 0.002),
        ("prefill_m32_2688x3712", Quant::I4, 32, 2688, 3712, 0x8014, 0.002),
        ("prefill_m8_3712x2688", Quant::I4, 8, 3712, 2688, 0x800b, 0.002),
        ("prefill_m16_3712x2688", Quant::I4, 16, 3712, 2688, 0x800c, 0.002),
        ("prefill_m32_3712x2688", Quant::I4, 32, 3712, 2688, 0x8015, 0.002),
    ] {
        let c = run_dynamic_case(
            &dev, name, q, m, k, n, 6, seed, base, warmup, iters,
        )?;
        min_cos = min_cos.min(c.cos);
        cases.insert(name.into(), c);
    }

    // Segmented lm_head (M=1,K=2688,N=131072, per-OC INT8) 6 and 3 segments
    // sharing one weight-pool BO, batched in a single job each.
    let lm_n = 131072usize;
    let lm_k = 2688usize;
    let lm_q = Quant::I4;
    let lm_stride = lm_q.stride(lm_k);
    let lm_data_len = lm_n * lm_stride;
    let lm_table_len = lm_n * 16;
    let lm_table_off = kg::align_up(lm_data_len, 64);
    let lm_pool_size = lm_table_off + lm_table_len;
    let lm_pool = dev.create_bo(lm_pool_size, BO_CACHED_DMA)?;
    let lm_scales = make_scales(lm_n, 0xDEAD_BEEF, 0.002);
    let (lm_in_bits, lm_in_x) = gen_input_f16(lm_k, 0xFACE_0001);
    let mut lm_expected = vec![0f32; lm_n];
    {
        let all = unsafe { std::slice::from_raw_parts_mut(lm_pool.cpu(), lm_pool_size) };
        let (data, _) = all.split_at_mut(lm_table_off);
        for row in 0..lm_n {
            let mut st = mix64(0x1234_5678 ^ (row as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) | 1;
            let scale = lm_scales[row];
            let mut acc = 0f32;
            let base = row * lm_stride;
            for kk in 0..lm_k {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                let code = match lm_q {
                    Quant::I4 => (((st >> 24) % 16) as i32 - 8) as i8,
                    Quant::I8 => (((st >> 24) % 255) as i32 - 127) as i8,
                };
                kg::write_set_code(data, lm_q, base, kk, code);
                acc += code as f32 * lm_in_x[kk];
            }
            lm_expected[row] = acc * scale;
        }
    }
    let lm_input = dev.create_bo(lm_k * 2, BO_CACHED_DMA)?;
    lm_input.zero();
    lm_input.write(
        0,
        unsafe { std::slice::from_raw_parts(lm_in_bits.as_ptr() as *const u8, lm_k * 2) },
    );
    let lm_output = dev.create_bo(lm_n * 2, BO_CACHED_DMA)?;
    lm_output.zero();

    let lm6 = run_lm_head_seg(
        &dev, 6, &lm_pool, lm_table_off, lm_table_len, &lm_scales, &lm_expected,
        &lm_input, &lm_output, lm_k, lm_n, lm_q, warmup.min(2), lm_iters,
    )?;
    min_cos = min_cos.min(lm6.cos);
    let lm3 = run_lm_head_seg(
        &dev, 3, &lm_pool, lm_table_off, lm_table_len, &lm_scales, &lm_expected,
        &lm_input, &lm_output, lm_k, lm_n, lm_q, warmup.min(2), lm_iters,
    )?;
    min_cos = min_cos.min(lm3.cos);

    // Estimated full decode token rate from measured per-shape latencies.
    let t_in = cases["i4_2688x10304"].ms;
    let t_out = cases["i4_4096x2688"].ms;
    let t_attn = cases["i4_2688x4608"].ms;
    let t_lm = lm6.ms.min(lm3.ms);
    let decode_ms = 23.0 * (t_in + t_out)
        + 23.0 * (moe.up_ms + moe.down_ms)
        + 6.0 * (t_attn + t_out)
        + t_lm;
    let est_tok_s = 1000.0 / decode_ms;
    let decode_bytes = 23.0 * (weight_bytes(Quant::I4, 2688, 10304) + weight_bytes(Quant::I4, 4096, 2688))
        + 23.0
            * (6.0 * (weight_bytes(Quant::I4, 2688, 1856) + weight_bytes(Quant::I4, 1856, 2688))
                + weight_bytes(Quant::I4, 2688, 3712)
                + weight_bytes(Quant::I4, 3712, 2688))
        + 6.0 * (weight_bytes(Quant::I4, 2688, 4608) + weight_bytes(Quant::I4, 4096, 2688))
        + weight_bytes(Quant::I4, 2688, 131072);
    let effective_gb_s = decode_bytes / (decode_ms * 1e6);

    // M-chunked prefill throughput over the exact Mamba/Attn/shared projection set
    // (23x in_proj+out_proj, 6x QKV+O, 23x shared up+down).
    let prefill_ms = |mm: &str| -> f64 {
        let g = |nm: &str| cases[&format!("prefill_{nm}")].ms;
        let ti = g(&format!("m{mm}_2688x10304"));
        let to = g(&format!("m{mm}_4096x2688"));
        let tq = g(&format!("m{mm}_2688x4608"));
        let tsu = g(&format!("m{mm}_2688x3712"));
        let tsd = g(&format!("m{mm}_3712x2688"));
        23.0 * (ti + to) + 6.0 * (tq + to) + 23.0 * (tsu + tsd)
    };
    let prefill_est_ms8 = prefill_ms("8");
    let prefill_tok_s = 8.0 * 1000.0 / prefill_est_ms8;
    let prefill_est_ms16 = prefill_ms("16");
    let prefill_m16_tok_s = 16.0 * 1000.0 / prefill_est_ms16;
    let prefill_est_ms32 = prefill_ms("32");
    let prefill_m32_tok_s = 32.0 * 1000.0 / prefill_est_ms32;
    println!("METRIC prefill_tok_s={prefill_tok_s:.6}");
    println!("METRIC prefill_m16_tok_s={prefill_m16_tok_s:.6}");
    println!("METRIC prefill_m32_tok_s={prefill_m32_tok_s:.6}");
    let _ = prefill_est_ms8;
    let (skips, ioctls) = bo_wait_stats();
    let peak_rss_mb = proc_status_kb("VmHWM:").unwrap_or(0) as f64 / 1024.0;
    let swap_bytes = proc_status_kb("VmSwap:").unwrap_or(0) * 1024;
    println!("METRIC decode_est_ms={decode_ms:.6}");
    println!("METRIC effective_gb_s={effective_gb_s:.6}");
    println!("METRIC est_tok_s={est_tok_s:.6}");
    println!("METRIC tok_s={est_tok_s:.6}");
    println!("METRIC cos_sim={min_cos:.9}");
    println!("METRIC peak_rss_mb={peak_rss_mb:.3}");
    println!("METRIC swap_bytes={swap_bytes}");
    println!("METRIC bo_wait_skips={skips}");
    println!("METRIC bo_wait_ioctls={ioctls}");
    println!("METRIC turbo={}", u8::from(dev.is_turbo()));
    if min_cos < 0.999 {
        return Err(format!("minimum cos_sim {min_cos:.9} < 0.999"));
    }
    if swap_bytes != 0 {
        return Err(format!("swap_bytes {swap_bytes} != 0"));
    }
    Ok(())
}
