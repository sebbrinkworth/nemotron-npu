//! Minimal intel_vpu DRM uapi: ioctl encoding and ABI-pinned structs.

#![allow(dead_code)]

use std::os::raw::c_int;

const IOC_NR_SHIFT: u32 = 0;
const IOC_TYPE_SHIFT: u32 = 8;
const IOC_SIZE_SHIFT: u32 = 16;
const IOC_DIR_SHIFT: u32 = 30;

pub const IOC_WRITE: u32 = 1;
pub const IOC_READ: u32 = 2;
pub const DRM_IOCTL_BASE: u8 = b'd';
pub const DRM_COMMAND_BASE: u8 = 0x40;

const fn ioc(dir: u32, ty: u8, nr: u8, size: usize) -> u64 {
    ((dir as u64) << IOC_DIR_SHIFT)
        | ((size as u64) << IOC_SIZE_SHIFT)
        | ((ty as u64) << IOC_TYPE_SHIFT)
        | ((nr as u64) << IOC_NR_SHIFT)
}

pub const fn iow(ty: u8, nr: u8, size: usize) -> u64 {
    ioc(IOC_WRITE, ty, nr, size)
}
pub const fn iowr(ty: u8, nr: u8, size: usize) -> u64 {
    ioc(IOC_WRITE | IOC_READ, ty, nr, size)
}

// ivpu ioctl numbers
pub const DRM_IVPU_GET_PARAM: u8 = 0x00;
pub const DRM_IVPU_BO_CREATE: u8 = 0x02;
pub const DRM_IVPU_BO_INFO: u8 = 0x03;
pub const DRM_IVPU_SUBMIT: u8 = 0x05;
pub const DRM_IVPU_BO_WAIT: u8 = 0x06;
pub const DRM_IVPU_CMDQ_CREATE: u8 = 0x0b;
pub const DRM_IVPU_CMDQ_DESTROY: u8 = 0x0c;
pub const DRM_IVPU_CMDQ_SUBMIT: u8 = 0x0d;

// device params
pub const DRM_IVPU_PARAM_DEVICE_ID: u32 = 0;
pub const DRM_IVPU_PARAM_TILE_CONFIG: u32 = 11;
pub const DRM_IVPU_PARAM_CAPABILITIES: u32 = 13;

pub const DRM_IVPU_CAP_MANAGE_CMDQ: u32 = 3;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DrmIvpuParam {
    pub param: u32,
    pub index: u32,
    pub value: u64,
}

// BO flags / create/info
pub const DRM_IVPU_BO_HIGH_MEM: u32 = 0x0000_0001;
pub const DRM_IVPU_BO_MAPPABLE: u32 = 0x0000_0002;
pub const DRM_IVPU_BO_DMA_MEM: u32 = 0x0000_0004;
pub const DRM_IVPU_BO_READ_ONLY: u32 = 0x0000_0008;
pub const DRM_IVPU_BO_CACHED: u32 = 0x0000_0000;
pub const DRM_IVPU_BO_UNCACHED: u32 = 0x0001_0000;
pub const DRM_IVPU_BO_WC: u32 = 0x0002_0000;

// BufferObject type combinations (vpu_buffer_object.hpp:21-38)
pub const BO_CACHED_FW: u32 = DRM_IVPU_BO_CACHED | DRM_IVPU_BO_MAPPABLE;
pub const BO_CACHED_DMA: u32 =
    DRM_IVPU_BO_CACHED | DRM_IVPU_BO_MAPPABLE | DRM_IVPU_BO_DMA_MEM;
pub const BO_WC_FW: u32 = DRM_IVPU_BO_WC | DRM_IVPU_BO_MAPPABLE;
pub const BO_WC_DMA: u32 = DRM_IVPU_BO_WC | DRM_IVPU_BO_MAPPABLE | DRM_IVPU_BO_DMA_MEM;
pub const BO_WC_SHAVE: u32 =
    DRM_IVPU_BO_WC | DRM_IVPU_BO_MAPPABLE | DRM_IVPU_BO_HIGH_MEM;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DrmIvpuBoCreate {
    pub size: u64,
    pub flags: u32,
    pub handle: u32,
    pub vpu_addr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DrmIvpuBoInfo {
    pub handle: u32,
    pub flags: u32,
    pub vpu_addr: u64,
    pub mmap_offset: u64,
    pub size: u64,
}

pub const DRM_IVPU_ENGINE_COMPUTE: u32 = 0;
pub const DRM_IVPU_JOB_PRIORITY_NORMAL: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DrmIvpuSubmit {
    pub buffers_ptr: u64,
    pub buffer_count: u32,
    pub engine: u32,
    pub flags: u32,
    pub commands_offset: u32,
    pub priority: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DrmIvpuCmdqSubmit {
    pub buffers_ptr: u64,
    pub buffer_count: u32,
    pub cmdq_id: u32,
    pub flags: u32,
    pub commands_offset: u32,
    pub preempt_buffer_index: u32,
    pub reserved: u32,
}

pub const DRM_IVPU_JOB_STATUS_SUCCESS: u32 = 0;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DrmIvpuBoWait {
    pub handle: u32,
    pub flags: u32,
    pub timeout_ns: i64,
    pub job_status: u32,
    pub pad: u32,
}

pub const DRM_IVPU_CMDQ_FLAG_TURBO: u32 = 0x0000_0001;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DrmIvpuCmdqCreate {
    pub cmdq_id: u32,
    pub priority: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DrmIvpuCmdqDestroy {
    pub cmdq_id: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DrmGemClose {
    pub handle: u32,
    pub pad: u32,
}

pub const IOCTL_IVPU_GET_PARAM: u64 = iowr(
    DRM_IOCTL_BASE,
    DRM_COMMAND_BASE + DRM_IVPU_GET_PARAM,
    std::mem::size_of::<DrmIvpuParam>(),
);
pub const IOCTL_IVPU_BO_CREATE: u64 = iowr(
    DRM_IOCTL_BASE,
    DRM_COMMAND_BASE + DRM_IVPU_BO_CREATE,
    std::mem::size_of::<DrmIvpuBoCreate>(),
);
pub const IOCTL_IVPU_BO_INFO: u64 = iowr(
    DRM_IOCTL_BASE,
    DRM_COMMAND_BASE + DRM_IVPU_BO_INFO,
    std::mem::size_of::<DrmIvpuBoInfo>(),
);
pub const IOCTL_IVPU_SUBMIT: u64 = iow(
    DRM_IOCTL_BASE,
    DRM_COMMAND_BASE + DRM_IVPU_SUBMIT,
    std::mem::size_of::<DrmIvpuSubmit>(),
);
pub const IOCTL_IVPU_BO_WAIT: u64 = iowr(
    DRM_IOCTL_BASE,
    DRM_COMMAND_BASE + DRM_IVPU_BO_WAIT,
    std::mem::size_of::<DrmIvpuBoWait>(),
);
pub const IOCTL_IVPU_CMDQ_CREATE: u64 = iowr(
    DRM_IOCTL_BASE,
    DRM_COMMAND_BASE + DRM_IVPU_CMDQ_CREATE,
    std::mem::size_of::<DrmIvpuCmdqCreate>(),
);
pub const IOCTL_IVPU_CMDQ_DESTROY: u64 = iow(
    DRM_IOCTL_BASE,
    DRM_COMMAND_BASE + DRM_IVPU_CMDQ_DESTROY,
    std::mem::size_of::<DrmIvpuCmdqDestroy>(),
);
pub const IOCTL_IVPU_CMDQ_SUBMIT: u64 = iow(
    DRM_IOCTL_BASE,
    DRM_COMMAND_BASE + DRM_IVPU_CMDQ_SUBMIT,
    std::mem::size_of::<DrmIvpuCmdqSubmit>(),
);
pub const IOCTL_DRM_GEM_CLOSE: u64 = iow(
    DRM_IOCTL_BASE,
    0x09,
    std::mem::size_of::<DrmGemClose>(),
);

pub fn errno() -> c_int {
    std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn abi_sizes() {
        assert_eq!(size_of::<DrmIvpuParam>(), 16);
        assert_eq!(size_of::<DrmIvpuBoCreate>(), 24);
        assert_eq!(size_of::<DrmIvpuBoInfo>(), 32);
        assert_eq!(size_of::<DrmIvpuSubmit>(), 32);
        assert_eq!(size_of::<DrmIvpuCmdqSubmit>(), 32);
        assert_eq!(size_of::<DrmIvpuBoWait>(), 24);
        assert_eq!(size_of::<DrmIvpuCmdqCreate>(), 12);
        assert_eq!(size_of::<DrmIvpuCmdqDestroy>(), 4);
        assert_eq!(size_of::<DrmGemClose>(), 8);
    }

    #[test]
    fn ioctl_encoding() {
        let cmd = IOCTL_IVPU_SUBMIT;
        assert_eq!(((cmd >> 30) & 0x3) as u32, IOC_WRITE);
        assert_eq!(((cmd >> 8) & 0xff) as u8, DRM_IOCTL_BASE);
        assert_eq!(((cmd >> 0) & 0xff) as u8, DRM_COMMAND_BASE + DRM_IVPU_SUBMIT);
        assert_eq!(((cmd >> 16) & 0x3fff) as usize, size_of::<DrmIvpuSubmit>());
        assert_eq!(
            ((IOCTL_IVPU_GET_PARAM >> 30) & 0x3) as u32,
            IOC_WRITE | IOC_READ
        );
    }
}
