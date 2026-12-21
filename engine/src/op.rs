//! Reusable inference op: loaded ELF sections, input/output BOs, command
//! buffer reuse, dynamic src_word patching and batched multi-op jobs.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::drm::{Bo, CommandBuf, Device, InferenceCmd, Res};
use crate::dpu::{self, build_host_parsed_inference, f16_to_f32, struct_bytes,
                 HOST_PARSED_INFERENCE_BYTES};
use crate::loader::{load_blob, LoadedBlob};
use crate::stream::DynamicPlan;
use crate::uapi::{BO_CACHED_DMA, BO_WC_FW};

static INFERENCE_ID: AtomicU64 = AtomicU64::new(1);

fn next_inference_id() -> u64 {
    INFERENCE_ID.fetch_add(1, Ordering::Relaxed)
}

pub struct NpuOp {
    dev: Arc<Device>,
    blob: LoadedBlob,
    pub input: Arc<Bo>,
    pub output: Arc<Bo>,
    pub input_off: usize,
    pub output_off: usize,
    pub extra_bos: Vec<Arc<Bo>>,
    hpi: Arc<Bo>,
    cmd: CommandBuf,
    inference_id: u64,
}

impl NpuOp {
    pub fn new_shared(
        dev: &Arc<Device>,
        blob: &[u8],
        input: Arc<Bo>,
        output: Arc<Bo>,
        input_off: usize,
        output_off: usize,
        extra_bos: Vec<Arc<Bo>>,
    ) -> Res<NpuOp> {
        let loaded = load_blob(
            dev,
            blob,
            input.vpu_addr(),
            output.vpu_addr(),
            input_off,
            output_off,
        )?;
        let inference_id = next_inference_id();
        let hpi = dev.create_bo(HOST_PARSED_INFERENCE_BYTES, BO_WC_FW)?;
        let hpi_val = build_host_parsed_inference(loaded.entry_vpu);
        hpi.write(0, struct_bytes(&hpi_val));
        let mut bos = loaded.all_bos();
        bos.push(hpi.clone());
        bos.push(input.clone());
        bos.push(output.clone());
        let cmd = CommandBuf::new(
            dev,
            &[InferenceCmd {
                mapped_vpu: hpi.vpu_addr(),
                mapped_width: HOST_PARSED_INFERENCE_BYTES as u32,
                inference_id,
            }],
            &bos,
        )?;
        Ok(NpuOp {
            dev: dev.clone(),
            blob: loaded,
            input,
            output,
            input_off,
            output_off,
            extra_bos,
            hpi,
            cmd,
            inference_id,
        })
    }

    pub fn new_owned(
        dev: &Arc<Device>,
        blob: &[u8],
        in_bytes: usize,
        out_bytes: usize,
        extra_bos: Vec<Arc<Bo>>,
    ) -> Res<NpuOp> {
        let input = dev.create_bo(in_bytes.max(1), BO_CACHED_DMA)?;
        input.zero();
        let output = dev.create_bo(out_bytes.max(1), BO_CACHED_DMA)?;
        output.zero();
        Self::new_shared(dev, blob, input, output, 0, 0, extra_bos)
    }

    pub fn device(&self) -> &Arc<Device> {
        &self.dev
    }

    pub fn loaded(&self) -> &LoadedBlob {
        &self.blob
    }

    pub fn inference_id(&self) -> u64 {
        self.inference_id
    }

    pub fn dma_section(&self, name: &str) -> *mut u8 {
        self.blob
            .section(name)
            .map(|s| s.cpu)
            .unwrap_or(std::ptr::null_mut())
    }

    /// Patch one DMA descriptor's source word (offset +40 in its 224-B slot).
    unsafe fn write_src_word(&self, engine: u8, desc_idx: usize, addr: u64) {
        let base = if engine == 0 {
            self.dma_section("task.dma.0.0")
        } else {
            self.dma_section("task.dma.1.0")
        };
        assert!(!base.is_null(), "missing DMA section for engine {engine}");
        let p = base.add(desc_idx * 224 + 40) as *mut u64;
        p.write_volatile(addr);
    }

    /// Point every streamed weight descriptor and bulk table at its segment pool.
    pub fn patch_dynamic(&self, plan: &DynamicPlan, data_base: u64, table_base: u64) {
        let nseg = plan.desc_segments().max(1);
        let bases = vec![(data_base, table_base); nseg];
        self.patch_custom(plan, &bases, None);
    }

    /// Patch all descriptors using per-segment (data, table) bases and
    /// optionally explicit per-tile, per-slot input source addresses.
    pub fn patch_custom(
        &self,
        plan: &DynamicPlan,
        bases: &[(u64, u64)],
        input_srcs: Option<&[Vec<u64>]>,
    ) {
        for d in &plan.descs {
            let db = bases[d.seg].0;
            let da = db + (d.row_start as u64) * (d.stride as u64);
            unsafe {
                self.write_src_word(d.data_engine, d.data_desc_idx, da);
            }
        }
        for &(_t, engine, idx, seg, row_off) in &plan.table_bulk {
            let tb = bases[seg].1;
            unsafe {
                self.write_src_word(engine, idx, tb + (row_off as u64) * 16);
            }
        }
        if let Some(srcs) = input_srcs {
            for &(t, slot, idx) in &plan.input_descs {
                unsafe {
                    self.write_src_word(0, idx, srcs[t][slot]);
                }
            }
        }
    }

    /// Point each fused segment's descriptors at its own (data, table) pool
    /// base, and optionally patch each tile's input copy to its own slice.
    pub fn patch_dynamic_segments(
        &self,
        plan: &DynamicPlan,
        bases: &[(u64, u64)],
        input_base: Option<u64>,
    ) {
        let srcs: Option<Vec<Vec<u64>>> = if plan.seg_input {
            input_base.map(|ib| {
                let in_bytes = (plan.m * plan.k * 2) as u64;
                (0..plan.active_tiles)
                    .map(|t| vec![ib + t as u64 * in_bytes])
                    .collect()
            })
        } else {
            None
        };
        self.patch_custom(plan, bases, srcs.as_deref());
    }

    /// Patch one segment's weight/table base without touching others.
    pub fn patch_segment(&self, plan: &DynamicPlan, seg: usize, data_base: u64, table_base: u64) {
        for d in &plan.descs {
            if d.seg != seg {
                continue;
            }
            let da = data_base + (d.row_start as u64) * (d.stride as u64);
            unsafe {
                self.write_src_word(d.data_engine, d.data_desc_idx, da);
            }
        }
        for &(_t, engine, idx, tseg, row_off) in &plan.table_bulk {
            if tseg != seg {
                continue;
            }
            unsafe {
                self.write_src_word(engine, idx, table_base + (row_off as u64) * 16);
            }
        }
    }

    pub fn write_input_bytes(&self, bytes: &[u8]) {
        self.input.write(self.input_off, bytes);
    }

    pub fn write_input_f16(&self, bits: &[u16]) {
        let bytes =
            unsafe { std::slice::from_raw_parts(bits.as_ptr() as *const u8, bits.len() * 2) };
        self.write_input_bytes(bytes);
    }

    pub fn read_output_bytes(&self, len: usize) -> Vec<u8> {
        self.output.read(self.output_off, len)
    }

    pub fn read_output_f16(&self, count: usize) -> Vec<u16> {
        let bytes = self.read_output_bytes(count * 2);
        (0..count)
            .map(|i| u16::from_le_bytes(bytes[2 * i..2 * i + 2].try_into().unwrap()))
            .collect()
    }

    pub fn read_output_f32(&self, count: usize) -> Vec<f32> {
        self.read_output_f16(count)
            .into_iter()
            .map(dpu::f16_to_f32)
            .collect()
    }

    /// Run this single op and return elapsed milliseconds.
    pub fn exec(&self, timeout_ms: u64) -> Res<f64> {
        let extra: Vec<u32> = self.extra_bos.iter().map(|b| b.handle()).collect();
        self.exec_with(timeout_ms, &extra)
    }

    /// Run this single op passing only the supplied weight BO handles.
    pub fn exec_with(&self, timeout_ms: u64, extra: &[u32]) -> Res<f64> {
        let t0 = Instant::now();
        self.cmd.submit_with(&self.dev, extra)?;
        let ok = self.cmd.wait(&self.dev, timeout_ms)?;
        if !ok {
            return Err("NPU job failed".to_string());
        }
        Ok(t0.elapsed().as_secs_f64() * 1e3)
    }

    pub fn exec_bo(&self, bo: &Arc<Bo>, timeout_ms: u64) -> Res<f64> {
        self.exec_with(timeout_ms, &[bo.handle()])
    }
}

/// One batched command buffer containing multiple independent NpuOp commands.
pub struct Batch {
    cmd: CommandBuf,
    default_extra: Vec<u32>,
}

impl Batch {
    pub fn new(dev: &Arc<Device>, ops: &[&NpuOp]) -> Res<Batch> {
        if ops.is_empty() {
            return Err("empty batch".to_string());
        }
        let cmds: Vec<InferenceCmd> = ops
            .iter()
            .map(|o| InferenceCmd {
                mapped_vpu: o.hpi.vpu_addr(),
                mapped_width: HOST_PARSED_INFERENCE_BYTES as u32,
                inference_id: o.inference_id,
            })
            .collect();
        let mut bos = Vec::new();
        let mut default_extra: Vec<u32> = Vec::new();
        for o in ops {
            bos.extend(o.blob.all_bos());
            bos.push(o.hpi.clone());
            bos.push(o.input.clone());
            bos.push(o.output.clone());
            for b in &o.extra_bos {
                let h = b.handle();
                if !default_extra.contains(&h) {
                    default_extra.push(h);
                }
            }
        }
        let cmd = CommandBuf::new(dev, &cmds, &bos)?;
        Ok(Batch { cmd, default_extra })
    }

    pub fn exec(&self, dev: &Arc<Device>, timeout_ms: u64) -> Res<f64> {
        self.exec_with(dev, &self.default_extra, timeout_ms)
    }

    pub fn exec_bo(&self, dev: &Arc<Device>, bo: &Arc<Bo>, timeout_ms: u64) -> Res<f64> {
        self.exec_with(dev, &[bo.handle()], timeout_ms)
    }

    pub fn exec_with(&self, dev: &Arc<Device>, extra: &[u32], timeout_ms: u64) -> Res<f64> {
        let t0 = Instant::now();
        self.cmd.submit_with(dev, extra)?;
        let ok = self.cmd.wait(dev, timeout_ms)?;
        if !ok {
            return Err("NPU batch job failed".to_string());
        }
        Ok(t0.elapsed().as_secs_f64() * 1e3)
    }
}

#[allow(dead_code)]
pub fn f16_vec_to_f32(bits: &[u16]) -> Vec<f32> {
    bits.iter().map(|&h| f16_to_f32(h)).collect()
}
