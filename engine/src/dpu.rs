//! NPU 40xx DPU task records, CMX constants and the streamed MatMul field gen.

#![allow(dead_code)]

use crate::kg::Quant;

pub const VPU_WORKSPACE_BASE: u64 = 0x4020_0000;
pub const NPU4000_CMX_PER_TILE: u32 = 1_473_536;
pub const NPU4000_RESERVED_CMX: u32 = 2 * 7 * 1024 + 1024 + 81 * 1024;
pub const NPU4000_NN_SLICE_LENGTH: u32 = NPU4000_CMX_PER_TILE - NPU4000_RESERVED_CMX;
pub const NPU4000_NN_SLICE_COUNT: u8 = 6;
pub const WORKSPACE_CAP: u64 = NPU4000_CMX_PER_TILE as u64;
pub const PROFILING_FLOOR: u64 = 0x18600;
pub const PROFILING_PER_WORKLOAD: usize = 32;
pub const SHAVE_PROFILING_BYTES: usize = 704;

pub const BLOB_MI_VERSION: (u32, u32, u32) = (11, 4, 10);
pub const ELF_LIB_ABI_VERSION: (u32, u32, u32) = (1, 4, 0);
pub const NNRT_40XX_API_VER: (u32, u32) = (11, 15);

// DMA config words (vpu_dma_hw_40xx.h DmaConfigFields).
pub const DMA_CFG_1D_COPY: u64 = 0x0001_0000_AFFF_F000;
pub const DMA_CFG_B0_TICK: u64 = 0x0001_0000_EFFF_F000;
pub const DMA_CFG_1D_WT: u64 = 0x0007_0000_BFFF_F000;
pub const DMA_CFG_1D_WT_OO: u64 = 0x0007_0000_AFFF_F000;
pub const DMA_CFG_1D_KGTAB: u64 = 0x000B_0000_BFFF_F000;
pub const DMA_CFG_1D_RESULT: u64 = 0x0001_0000_BFFF_F000;

/// DmaDescriptor40xx: 192 B (vpu_dma_hw_40xx.h:307-415), packed.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct DmaDescriptor40xx {
    pub link_word: u64,
    pub lba_addr: u32,
    pub src_aub: u8,
    pub rsvd2: u8,
    pub dst_aub: u8,
    pub rsvd3: u8,
    pub cfg: u64,
    pub width_src: u32,
    pub width_dst: u32,
    pub acc_info: u64,
    pub src_word: u64,
    pub dst_word: u64,
    pub sba_addr: u32,
    pub dba_addr: u32,
    pub barrier: [u64; 4],
    pub dim_size_1_src: u32,
    pub dim_size_1_dst: u32,
    pub stride_src_1: u32,
    pub stride_dst_1: u32,
    pub dim_size_2_src: u32,
    pub dim_size_2_dst: u32,
    pub stride_src_2: u32,
    pub stride_dst_2: u32,
    pub dims_3_5: [u8; 16],
    pub strides_3_5: [u32; 6],
    pub task_dyn_id: u16,
    pub rsvd8: u16,
    pub task_dyn_addr: u32,
    pub ptr_wr_addr: u32,
    pub rsvd9: u32,
    pub pad: u64,
}

impl Default for DmaDescriptor40xx {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
pub struct VpuTaskReference {
    pub reserved1: u64,
    pub reserved2: u64,
    pub reserved3: u64,
    pub address: u64,
    pub count: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
pub struct VpuTaskCounts {
    pub reserved1: u32,
    pub reserved2: u32,
    pub dma_ddr_count: u32,
    pub dma_cmx_count: u32,
    pub dpu_invariant_count: u32,
    pub dpu_variant_count: u32,
    pub act_range_count: u32,
    pub act_invo_count: u32,
    pub media_count: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
pub struct VpuBarrierCountConfig {
    pub next_same_id: u32,
    pub producer_count: u16,
    pub consumer_count: u16,
    pub real_id: u8,
    pub pad: [u8; 3],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct VpuWorkItem {
    pub wi_desc_ptr: u64,
    pub type_: u8,
    pub unit: u8,
    pub sub_unit: u8,
    pub pad0: u8,
    pub next_workitem_idx: u32,
    pub pad1: [u8; 48],
}

impl Default for VpuWorkItem {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
pub struct VpuTaskBarrierMap {
    pub next_same_id: u32,
    pub producer_count: u16,
    pub consumer_count: u16,
    pub real_id: u8,
    pub pad0: [u8; 3],
    pub work_item_idx: u32,
    pub enqueue_count: u32,
    pub reserved: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct VpuNNRTConfig {
    pub shv_rt_configs: [u8; 96],
    pub logaddr_dma_hwp: u64,
    pub hwp_workpoint_cfg_addr: u64,
}

impl Default for VpuNNRTConfig {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C, packed)]
pub struct VpuManagedMappedInference {
    pub vpu_nnrt_api_ver: u32,
    pub final_barrier: u32,
    pub work_items: VpuTaskReference,
    pub task_configs: VpuTaskReference,
    pub reserved0: [VpuTaskReference; 2],
    pub control_flow_ops: VpuTaskReference,
    pub dpu_pvp: VpuTaskReference,
    pub barriers_configuration: VpuTaskReference,
    pub num_of_barrier_reprogrammings: VpuTaskReference,
    pub initial_barriers: VpuTaskReference,
    pub nnrt_config: VpuTaskReference,
    pub actshv_used: u8,
    pub dpu_used: u8,
    pub media_used: u8,
    pub dma_from_ddr_used: u8,
    pub dma_from_cmx_used: u8,
    pub dma_from_shave_used: u8,
    pub pad0: u8,
    pub barrier_programming_mode: u8,
    pub deprecated: [u8; 40],
    pub barrier_configuration_stride: u32,
    pub inference_feature_cfg: u8,
    pub pad1: [u8; 3],
    pub model_identifier: u32,
    pub pad2: [u8; 228],
    pub bootstrap_workitems_count: u32,
    pub pad3: [u8; 4],
}

impl Default for VpuManagedMappedInference {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
pub struct VpuDmaTask {
    pub transaction: DmaDescriptor40xx,
    pub barrier_start_after: u32,
    pub barrier_clean_after: u32,
    pub pad: [u8; 24],
}

#[repr(C, packed)]
pub struct VpuMappedInference {
    pub vpu_nnrt_api_ver: u32,
    pub pad0: [u8; 4],
    pub reserved0: u64,
    pub logaddr_dma_hwp: u64,
    pub task_storage_counts: VpuTaskCounts,
    pub task_storage_size: u32,
    pub dma_tasks_ddr: [VpuTaskReference; 6],
    pub dma_tasks_cmx: [VpuTaskReference; 6],
    pub invariants: [VpuTaskReference; 6],
    pub variants: [VpuTaskReference; 6],
    pub act_kernel_ranges: [VpuTaskReference; 6],
    pub act_kernel_invocations: [VpuTaskReference; 6],
    pub media_tasks: VpuTaskReference,
    pub barrier_configs: VpuTaskReference,
    pub shv_rt_configs: [u8; 96],
    pub hwp_workpoint_cfg_addr: u64,
    pub managed_inference: VpuTaskReference,
}

impl Default for VpuMappedInference {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
pub struct VpuTaskBarrierDependency {
    pub wait_mask_hi: u64,
    pub wait_mask_lo: u64,
    pub post_mask_hi: u64,
    pub post_mask_lo: u64,
    pub deprecated_pad: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
pub struct VpuTaskSchedulingBarrierConfig {
    pub start_after: u32,
    pub clean_after: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct VpuDPUInvariantRegisters {
    pub cmx_slice0_low_addr: u32,
    pub cmx_slice1_low_addr: u32,
    pub cmx_slice2_low_addr: u32,
    pub cmx_slice3_low_addr: u32,
    pub cmx_slice_size: u32,
    pub se_addr: u32,
    pub sparsity_addr: u32,
    pub se_size: u32,
    pub z_config: u32,
    pub kernel_pad_cfg: u32,
    pub tensor_size0: u32,
    pub tensor_size1: u32,
    pub tensor_start: u32,
    pub tensor_mode: u32,
    pub elops_sparsity_addr: u32,
    pub elops_se_addr: u32,
    pub elops_wload: u32,
    pub act_offset: [u32; 4],
    pub base_offset_a: u32,
    pub base_offset_b: u32,
    pub wt_offset: u32,
    pub odu_cfg: u32,
    pub odu_be_size: u32,
    pub odu_be_cnt: u32,
    pub odu_se_size: u32,
    pub te_dim0: u32,
    pub te_dim1: u32,
    pub pt_base: u32,
    pub sp_base: u32,
    pub mpe_cfg: u32,
    pub mpe_bus_data_sel: u32,
    pub elop_scale: u32,
    pub ppe_cfg: u32,
    pub ppe_bias: u32,
    pub ppe_scale: u32,
    pub ppe_scale_ctrl: u32,
    pub ppe_prelu: u32,
    pub ppe_scale_hclamp: u32,
    pub ppe_scale_lclamp: u32,
    pub ppe_misc: u32,
    pub ppe_fp_bias: u32,
    pub ppe_fp_scale: u32,
    pub ppe_fp_prelu: u32,
    pub ppe_fp_cfg: u32,
    pub odu_ac_base: u32,
    pub hwp_ctrl: u32,
    pub hwp_cmx_mem_addr: u32,
    pub odu_cast: [u32; 3],
    pub tensor2_start: u32,
    pub ppe_lut_ptr: u32,
    pub nvar_tag: u32,
    pub pallet: [u32; 8],
    pub se_addr1: u32,
    pub sparsity_addr1: u32,
    pub se_addr2: u32,
    pub sparsity_addr2: u32,
    pub se_addr3: u32,
    pub sparsity_addr3: u32,
    pub se_sp_size1: u32,
    pub se_sp_size2: u32,
}

impl Default for VpuDPUInvariantRegisters {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

/// vpu_pwrmgr_api.h:32-46 — 320 bytes.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct VpuPerformanceMetrics {
    pub freq_base: u32,
    pub freq_step: u32,
    pub bw_base: u32,
    pub bw_step: u32,
    pub ticks: [[u64; 5]; 5],
    pub scalability: [[f32; 5]; 5],
    pub activity_factor: f32,
}

impl Default for VpuPerformanceMetrics {
    fn default() -> Self {
        // setDefaultPerformanceMetrics (hpi_4000.cpp:64-77).
        let mut m: VpuPerformanceMetrics = unsafe { std::mem::zeroed() };
        m.freq_base = 700;
        m.freq_step = 100;
        m.bw_base = 2000;
        m.bw_step = 100;
        for i in 0..5 {
            for j in 0..5 {
                m.ticks[i][j] = [10, 12, 14, 16, 18][j];
                m.scalability[i][j] = [0.0, 0.2, 0.4, 0.6, 0.8][j];
            }
        }
        m
    }
}

#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
pub struct VpuResourceRequirements {
    pub nn_slice_length: u32,
    pub deprecated: [u8; 6],
    pub nn_slice_count: u8,
    pub nn_barriers: u8,
}

/// vpu_nnrt_api.h:46-72 — 384 bytes.
#[repr(C, packed)]
pub struct VpuHostParsedInference {
    pub reserved: u64,
    pub resource_requirements: VpuResourceRequirements,
    pub mmi_access: u8,
    pub pad: [u8; 3],
    pub performance_metrics: VpuPerformanceMetrics,
    pub mapped: VpuTaskReference,
}

impl Default for VpuHostParsedInference {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

pub const HOST_PARSED_INFERENCE_BYTES: usize = 384;

pub fn build_host_parsed_inference(entry_vpu: u64) -> VpuHostParsedInference {
    let mut hpi = VpuHostParsedInference::default();
    hpi.resource_requirements.nn_slice_length = NPU4000_NN_SLICE_LENGTH;
    hpi.resource_requirements.nn_slice_count = NPU4000_NN_SLICE_COUNT;
    hpi.resource_requirements.nn_barriers = 0;
    hpi.mmi_access = 0; // version note mi_format
    hpi.performance_metrics = VpuPerformanceMetrics::default();
    hpi.mapped.address = entry_vpu;
    hpi.mapped.count = 1;
    hpi
}

#[repr(C, packed)]
pub struct VpuDPUInvariant {
    pub registers: VpuDPUInvariantRegisters,
    pub barriers: VpuTaskBarrierDependency,
    pub barriers_sched: VpuTaskSchedulingBarrierConfig,
    pub deprecated0: [u8; 8],
    pub variant_count: u16,
    pub cluster: u8,
    pub deprecated1: [u8; 2],
    pub pad: [u8; 3],
}

impl Default for VpuDPUInvariant {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct VpuDPUVariantRegisters {
    pub invar_ptr: u32,
    pub workload_size0: u32,
    pub workload_size1: u32,
    pub workload_start0: u32,
    pub workload_start1: u32,
    pub offset_addr: u32,
    pub hwp_wload_id: u32,
    pub var_cfg: u32,
    pub cbarrier_lo: u64,
    pub cbarrier_hi: u64,
    pub pbarrier_lo: u64,
    pub pbarrier_hi: u64,
    pub halo_region: [u8; 96],
    pub dpu_cfg: u32,
    pub te_beg0: u32,
    pub te_beg1: u32,
    pub te_end0: u32,
    pub te_end1: u32,
    pub weight_size: u32,
    pub weight_num: u32,
    pub weight_start: u32,
}

impl Default for VpuDPUVariantRegisters {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C, packed)]
pub struct VpuDPUVariant {
    pub registers: VpuDPUVariantRegisters,
    pub invariant_: u64,
    pub invariant_index: u32,
    pub deprecated: [u8; 13],
    pub pad: [u8; 7],
}

impl Default for VpuDPUVariant {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

pub fn struct_bytes<T>(v: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v as *const T as *const u8, std::mem::size_of::<T>()) }
}

/// The 96-B VpuNNShaveRuntimeConfigs required by the LNL firmware path.
pub fn golden_shv_rt_configs() -> [u8; 96] {
    let mut c = [0u8; 96];
    c[8..16].copy_from_slice(&0x1c00_0000u64.to_le_bytes());
    c[0x4c..0x50].copy_from_slice(&0x2440u32.to_le_bytes());
    c[0x50..0x54].copy_from_slice(&0x1800_e006u32.to_le_bytes());
    c[0x54..0x58].copy_from_slice(&0x0001_0009u32.to_le_bytes());
    c[0x58] = 1;
    c[0x59] = 3;
    c
}

pub fn reduce_wait_mask(m: u128) -> u64 {
    for (g, &byte) in m.to_le_bytes().iter().enumerate() {
        if byte != 0 {
            return ((byte as u64) << 8) | (g as u64 + 1);
        }
    }
    0
}

/// Multi-line z=K MatMul DPU invariant (streamed chunk of a tile's N slice).
#[allow(clippy::too_many_arguments)]
pub fn gen_matmul_invariant(
    q: Quant,
    m_rows: usize,
    k: usize,
    slice_n: usize,
    act_addr: u64,
    out_addr: u64,
    wt_base: u64,
    post_mask: u128,
    wait_mask: u128,
    inv_addr: u64,
    slot: u32,
) -> VpuDPUInvariant {
    let mut r = VpuDPUInvariantRegisters::default();
    r.cmx_slice0_low_addr = 0x0400_0000;
    r.cmx_slice1_low_addr = 0x0400_0000;
    r.cmx_slice2_low_addr = 0x0400_0000;
    r.cmx_slice3_low_addr = 0x0400_0000;
    r.cmx_slice_size = 0x0001_8000;
    r.z_config = 0x8000_0000;
    r.kernel_pad_cfg = 0x4021_8220;
    r.tensor_size0 = 1 | ((m_rows as u32) << 14);
    r.tensor_size1 = k as u32;
    r.tensor_start = 0;
    r.tensor_mode =
        ((((inv_addr >> 5) as u32) & 0xFFFF) << 16) | (1 << 11) | q.wmode();
    r.elops_wload = 0;
    let act = (act_addr & 0x1F_FFFF) as u32;
    r.act_offset = [act, act, act, act];
    r.base_offset_a = 0x200;
    r.base_offset_b = 0;
    r.wt_offset = (wt_base & 0x1F_FFFF) as u32;
    r.odu_cfg = 0x0602_0004;
    r.te_dim0 = (m_rows as u32 - 1) | ((slice_n as u32 - 1) << 13);
    r.te_dim1 = 0;
    r.ppe_scale = 1 << 16;
    r.ppe_scale_ctrl = 1;
    r.ppe_prelu = 1 << 16;
    r.ppe_scale_hclamp = 0x7fff_ffff;
    r.ppe_scale_lclamp = 0x8000_0000;
    r.ppe_misc = 1 << 7;
    r.ppe_fp_cfg = 1;
    r.odu_ac_base = (out_addr & 0x1F_FFFF) as u32;
    r.hwp_ctrl = 0x7;
    r.hwp_cmx_mem_addr = 0x0200_0c00;
    r.nvar_tag = slot + 1;

    let mut inv = VpuDPUInvariant::default();
    inv.registers = r;
    inv.barriers.wait_mask_lo = wait_mask as u64;
    inv.barriers.wait_mask_hi = (wait_mask >> 64) as u64;
    inv.barriers.post_mask_lo = post_mask as u64;
    inv.barriers.post_mask_hi = (post_mask >> 64) as u64;
    inv.barriers.deprecated_pad = reduce_wait_mask(wait_mask);
    inv.variant_count = 1;
    inv.cluster = 0;
    inv
}

#[allow(clippy::too_many_arguments)]
pub fn gen_matmul_variant(
    m_rows: usize,
    k: usize,
    z0: usize,
    cw: usize,
    inv_addr: u64,
    own_addr: u64,
    next_addr: Option<u64>,
    kg_table_addr: u64,
    post_mask: u128,
    wait_mask: u128,
    slot: u32,
) -> VpuDPUVariant {
    let mut r = VpuDPUVariantRegisters::default();
    r.invar_ptr = (((inv_addr >> 5) as u32) & 0xFFFF) | ((slot + 1) << 16);
    r.workload_size0 = 1 | ((m_rows as u32) << 14);
    r.workload_size1 = k as u32;
    r.workload_start0 = 0;
    r.workload_start1 = 0;
    r.offset_addr = 0x4000_6013;
    r.hwp_wload_id = slot;
    let mut vc: u32 = 1 << 14;
    if let Some(next) = next_addr {
        vc |= 1 << 15 | ((((next >> 5) as u32) & 0xFFFF) << 16);
    }
    r.var_cfg = vc;
    r.cbarrier_lo = wait_mask as u64;
    r.cbarrier_hi = (wait_mask >> 64) as u64;
    r.pbarrier_lo = post_mask as u64;
    r.pbarrier_hi = (post_mask >> 64) as u64;
    let own_v = ((own_addr & 0x1F_FFFF) >> 5) as u32;
    r.dpu_cfg = 0x43 | ((own_v & 0xFFFE) << 16) | ((own_v & 1) << 14);
    r.te_beg0 = (z0 as u32) << 13;
    r.te_beg1 = 0;
    r.te_end0 = (m_rows as u32 - 1) | (((z0 + cw) as u32 - 1) << 13);
    r.te_end1 = 0;
    r.weight_size = k as u32;
    r.weight_num = cw as u32;
    r.weight_start = (kg_table_addr & 0x1F_FFFF) as u32;

    let mut var = VpuDPUVariant::default();
    var.registers = r;
    var.invariant_ = inv_addr;
    var.invariant_index = slot;
    var
}

/// Exact IEEE f16 -> f32.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return if sign == 1 { -0.0 } else { 0.0 };
        }
        let v = (mant as f32) * f32::from_bits(0x3380_0000); // 2^-24
        return f32::from_bits(v.to_bits() | (sign << 31));
    }
    if exp == 31 {
        if mant == 0 {
            return if sign == 1 { f32::NEG_INFINITY } else { f32::INFINITY };
        }
        return f32::NAN;
    }
    f32::from_bits((sign << 31) | (((exp - 15 + 127) as u32) << 23) | (mant << 13))
}

/// IEEE f32 -> f16 bits (round to nearest even).
pub fn f32_to_f16(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let mant = x & 0x007f_ffff;
    if exp == 0xff {
        if mant == 0 {
            return sign | 0x7c00;
        }
        let nan = ((mant >> 13) as u16).max(1);
        return sign | 0x7c00 | nan;
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let mid = 1u32 << (shift - 1);
        let mut h = half;
        if rem > mid || (rem == mid && (h & 1) == 1) {
            h += 1;
        }
        return sign | h as u16;
    }
    let mut h = (((e as u32) << 10) | (mant >> 13)) as u16;
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h = h.wrapping_add(1);
    }
    sign | h
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kg::{WMODE_I4, WMODE_I8};
    use std::mem::size_of;

    #[test]
    fn struct_sizes_and_offsets() {
        assert_eq!(size_of::<DmaDescriptor40xx>(), 192);
        assert_eq!(std::mem::offset_of!(DmaDescriptor40xx, src_word), 40);
        assert_eq!(std::mem::offset_of!(DmaDescriptor40xx, dst_word), 48);
        assert_eq!(size_of::<VpuMappedInference>(), 1728);
        assert_eq!(size_of::<VpuManagedMappedInference>(), 704);
        assert_eq!(size_of::<VpuNNRTConfig>(), 112);
        assert_eq!(size_of::<VpuWorkItem>(), 64);
        assert_eq!(size_of::<VpuTaskBarrierMap>(), 24);
        assert_eq!(size_of::<VpuDPUInvariantRegisters>(), 288);
        assert_eq!(size_of::<VpuDPUInvariant>(), 352);
        assert_eq!(size_of::<VpuDPUVariantRegisters>(), 192);
        assert_eq!(size_of::<VpuDPUVariant>(), 224);
        assert_eq!(size_of::<VpuPerformanceMetrics>(), 320);
        assert_eq!(size_of::<VpuHostParsedInference>(), 384);
        assert_eq!(std::mem::offset_of!(VpuMappedInference, managed_inference), 1688);
        assert_eq!(std::mem::offset_of!(VpuMappedInference, barrier_configs), 1544);
        assert_eq!(std::mem::offset_of!(VpuMappedInference, shv_rt_configs), 1584);
        assert_eq!(std::mem::offset_of!(VpuManagedMappedInference, work_items), 8);
        assert_eq!(std::mem::offset_of!(VpuNNRTConfig, hwp_workpoint_cfg_addr), 104);
    }

    #[test]
    fn fp16_roundtrip() {
        for v in [0.0f32, -0.0, 1.0, -2.0, 0.5, 65504.0, 1e-5, 0.333333] {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert!((back - v).abs() <= v.abs() * 1e-3 + 1e-8, "{v} -> {h:#x} -> {back}");
        }
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7c00);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
    }

    #[test]
    fn matmul_fields() {
        let q = Quant::I4;
        let inv = gen_matmul_invariant(
            q, 1, 2688, 480, 0x40218640, 0x40218800, 0x40218800 - 0x240,
            1 << 2, 1 << 1, 0x4020_8000, 0,
        );
        let kpc = inv.registers.kernel_pad_cfg;
        let ts0 = inv.registers.tensor_size0;
        let ts1 = inv.registers.tensor_size1;
        let tm = inv.registers.tensor_mode;
        let td0 = inv.registers.te_dim0;
        assert_eq!(kpc, 0x4021_8220);
        assert_eq!(ts0, 0x4001);
        assert_eq!(ts1, 2688);
        assert_eq!(tm & 0xf, WMODE_I4);
        assert_eq!(td0, (479 << 13));
        let var = gen_matmul_variant(
            1, 2688, 480, 480, 0x4020_8000, 0x4020_8600, None, 0x40218a00,
            1 << 2, 1 << 1, 1,
        );
        let ws = var.registers.weight_size;
        let wn = var.registers.weight_num;
        let wid = var.registers.hwp_wload_id;
        let ip = var.registers.invar_ptr;
        let tb = var.registers.te_beg0;
        let te = var.registers.te_end0;
        assert_eq!(ws, 2688);
        assert_eq!(wn, 480);
        assert_eq!(wid, 1);
        assert_eq!(ip >> 16, 2);
        assert_eq!(tb, 480 << 13);
        assert_eq!(te, (480 + 480 - 1) << 13);
        let mut inv2 = inv;
        {
            let r = &mut inv2.registers as *mut VpuDPUInvariantRegisters;
            unsafe {
                (*r).tensor_mode = ((*r).tensor_mode & !0xf) | Quant::I8.wmode();
            }
        }
        let tm2 = inv2.registers.tensor_mode;
        assert_eq!(tm2 & 0xf, WMODE_I8);
    }
}
