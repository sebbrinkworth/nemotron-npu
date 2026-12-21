//! Firmware job-command API structs (vpu_jsm_job_cmd_api.h, API 4.x).

#![allow(dead_code)]

pub const VPU_JSM_JOB_CMD_API_VER_MAJOR: u32 = 4;
pub const VPU_JSM_JOB_CMD_API_VER_MINOR: u32 = 17;
pub const VPU_JSM_JOB_CMD_API_FW_MINOR: u32 = 15;

pub const VPU_CMD_NOP: u16 = 0x0001;
pub const VPU_CMD_FENCE_WAIT: u16 = 0x0101;
pub const VPU_CMD_FENCE_SIGNAL: u16 = 0x0102;
pub const VPU_CMD_INFERENCE_EXECUTE: u16 = 0x0306;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VpuCmdBufferHeader {
    pub cmd_buffer_size: u32,
    pub cmd_offset: u32,
    pub api_version: u32,
    pub reserved_0: u32,
    pub descriptor_heap_base_address: u64,
    pub submission_timestamp: u64,
    pub fence_heap_base_address: u64,
    pub context_save_area_address: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VpuCmdHeader {
    pub type_: u16,
    pub size: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VpuCmdResourceDescriptor {
    pub address: u64,
    pub width: u32,
    pub reserved_0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VpuCmdInferenceExecute {
    pub header: VpuCmdHeader,
    pub reserved_0: u32,
    pub inference_id: u64,
    pub host_mapped_inference: VpuCmdResourceDescriptor,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VpuCmdFence {
    pub header: VpuCmdHeader,
    pub flags: u32,
    pub offset: u64,
    pub value: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VpuCmdNop {
    pub header: VpuCmdHeader,
    pub reserved_0: u32,
}

pub const VPU_CMD_FENCE_SIGNAL_INCREMENT_BY_N_MASK: u32 = 1;
pub const VPU_CONTEXT_SAVE_AREA_SIZE: usize = 64;
pub const VPU_CMD_DATA_ALIGNMENT: usize = 64;

// Command-buffer header layout offsets (command_buffer.hpp:177-194).
pub const OFF_COMMAND_HEADER_FENCE: usize = 64;
pub const OFF_COMMAND_HEADER: usize = 128;
pub const OFF_COMMAND_LIST: usize = 224;

// KMD event states (event_command.hpp:26-33).
pub const STATE_HOST_RESET: u64 = 2;
pub const STATE_DEVICE_SIGNAL: u64 = 4;

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn fw_struct_sizes() {
        assert_eq!(size_of::<VpuCmdBufferHeader>(), 48);
        assert_eq!(size_of::<VpuCmdHeader>(), 4);
        assert_eq!(size_of::<VpuCmdInferenceExecute>(), 32);
        assert_eq!(size_of::<VpuCmdFence>(), 24);
        assert_eq!(size_of::<VpuCmdNop>(), 8);
        assert_eq!(VPU_CONTEXT_SAVE_AREA_SIZE, 64);
    }
}
