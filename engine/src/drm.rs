//! Bare-metal /dev/accel/accel0 access: BOs, turbo/legacy queue, BO_WAIT skip.

use std::ffi::CString;
use std::os::raw::{c_int, c_ulong, c_void};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use crate::fw::*;
use crate::uapi::*;

pub type Res<T> = std::result::Result<T, String>;

/// When set (battery / thermal low-power mode), cap turbo busy-wait spinning
/// to 30 microseconds and fall back to IRQ `DRM_IOCTL_IVPU_BO_WAIT`.
pub static LOW_CPU_WAIT: AtomicBool = AtomicBool::new(false);
pub const LOW_CPU_SPIN_CAP_US: u64 = 30;

static BO_WAIT_SKIPS: AtomicU64 = AtomicU64::new(0);
static BO_WAIT_IOCTLS: AtomicU64 = AtomicU64::new(0);

pub fn bo_wait_stats() -> (u64, u64) {
    (
        BO_WAIT_SKIPS.load(Ordering::Relaxed),
        BO_WAIT_IOCTLS.load(Ordering::Relaxed),
    )
}

pub fn monotonic_ns() -> i64 {
    let mut ts: libc::timespec = unsafe { std::mem::zeroed() };
    unsafe {
        libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts);
    }
    ts.tv_sec as i64 * 1_000_000_000 + ts.tv_nsec as i64
}

/// Cap the turbo busy-wait spin (µs) for low-power/IRQ fallback mode.
#[inline]
pub fn effective_spin_us(base: u64, low_cpu: bool) -> u64 {
    if low_cpu {
        base.min(LOW_CPU_SPIN_CAP_US)
    } else {
        base
    }
}

fn spin_us() -> u64 {
    static SPIN: OnceLock<u64> = OnceLock::new();
    *SPIN.get_or_init(|| {
        std::env::var("NEMOTRON_SPIN_US")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(15)
    })
}

pub struct Device {
    fd: c_int,
    cmdq_id: Option<u32>,
    turbo: bool,
}

impl Device {
    pub fn open(path: &str) -> Res<Arc<Device>> {
        let cpath = CString::new(path).map_err(|_| "bad device path".to_string())?;
        let fd = unsafe {
            libc::open(
                cpath.as_ptr(),
                libc::O_RDWR | libc::O_CLOEXEC | libc::O_NOFOLLOW,
                0,
            )
        };
        if fd < 0 {
            return Err(format!(
                "open {path}: {}",
                std::io::Error::last_os_error()
            ));
        }
        let mut dev = Device {
            fd,
            cmdq_id: None,
            turbo: false,
        };
        // Validate the device and query the cmdq capability.
        let _device_id = dev.get_param(DRM_IVPU_PARAM_DEVICE_ID, 0).unwrap_or(0);
        let has_cmdq = dev
            .get_param(DRM_IVPU_PARAM_CAPABILITIES, DRM_IVPU_CAP_MANAGE_CMDQ)
            .map(|v| v != 0)
            .unwrap_or(false);
        if has_cmdq {
            let mut arg = DrmIvpuCmdqCreate {
                cmdq_id: 0,
                priority: DRM_IVPU_JOB_PRIORITY_NORMAL,
                flags: DRM_IVPU_CMDQ_FLAG_TURBO,
            };
            if dev.ioctl(IOCTL_IVPU_CMDQ_CREATE, &mut arg).is_ok() {
                dev.cmdq_id = Some(arg.cmdq_id);
                dev.turbo = true;
            }
        }
        Ok(Arc::new(dev))
    }

    pub fn is_turbo(&self) -> bool {
        self.turbo
    }

    pub fn get_param(&self, param: u32, index: u32) -> Res<u64> {
        let mut arg = DrmIvpuParam {
            param,
            index,
            value: 0,
        };
        self.ioctl(IOCTL_IVPU_GET_PARAM, &mut arg)?;
        Ok(arg.value)
    }

    pub fn ioctl<T>(&self, request: u64, arg: &mut T) -> Res<()> {
        let ret = unsafe {
            libc::ioctl(
                self.fd,
                request as c_ulong,
                arg as *mut T as *mut c_void,
            )
        };
        if ret != 0 {
            Err(format!(
                "ioctl {request:#x}: {}",
                std::io::Error::last_os_error()
            ))
        } else {
            Ok(())
        }
    }

    fn submit<T>(&self, request: u64, arg: &mut T) -> Res<()> {
        let start = Instant::now();
        loop {
            let ret = unsafe {
                libc::ioctl(
                    self.fd,
                    request as c_ulong,
                    arg as *mut T as *mut c_void,
                )
            };
            if ret == 0 {
                return Ok(());
            }
            let e = errno();
            if e != libc::EBUSY {
                return Err(format!(
                    "submit ioctl {request:#x}: {}",
                    std::io::Error::from_raw_os_error(e)
                ));
            }
            if start.elapsed() > Duration::from_secs(2) {
                return Err("submit timed out (EBUSY)".to_string());
            }
            std::hint::spin_loop();
        }
    }

    fn close_buffer(&self, handle: u32) {
        let mut arg = DrmGemClose { handle, pad: 0 };
        let _ = self.ioctl(IOCTL_DRM_GEM_CLOSE, &mut arg);
    }

    pub fn create_bo(self: &Arc<Self>, size: usize, flags: u32) -> Res<Arc<Bo>> {
        let request_size = size.max(1);
        let mut create = DrmIvpuBoCreate {
            size: request_size as u64,
            flags,
            handle: 0,
            vpu_addr: 0,
        };
        self.ioctl(IOCTL_IVPU_BO_CREATE, &mut create)?;
        let mut info = DrmIvpuBoInfo {
            handle: create.handle,
            ..Default::default()
        };
        if let Err(e) = self.ioctl(IOCTL_IVPU_BO_INFO, &mut info) {
            self.close_buffer(create.handle);
            return Err(e);
        }
        let mut cpu: *mut u8 = std::ptr::null_mut();
        let map_len = request_size;
        if flags & DRM_IVPU_BO_MAPPABLE != 0 {
            let p = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    map_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    self.fd,
                    info.mmap_offset as libc::off_t,
                )
            };
            if p as isize == -1 {
                self.close_buffer(create.handle);
                return Err(format!("mmap BO: {}", std::io::Error::last_os_error()));
            }
            cpu = p as *mut u8;
        }
        Ok(Arc::new(Bo {
            dev: self.clone(),
            handle: create.handle,
            vpu_addr: info.vpu_addr,
            cpu,
            map_len,
            size: request_size,
        }))
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        if let Some(id) = self.cmdq_id.take() {
            let mut arg = DrmIvpuCmdqDestroy { cmdq_id: id };
            let _ = self.ioctl(IOCTL_IVPU_CMDQ_DESTROY, &mut arg);
        }
        if self.fd >= 0 {
            unsafe {
                libc::close(self.fd);
            }
        }
    }
}

pub struct Bo {
    dev: Arc<Device>,
    handle: u32,
    vpu_addr: u64,
    cpu: *mut u8,
    map_len: usize,
    size: usize,
}

impl Bo {
    pub fn handle(&self) -> u32 {
        self.handle
    }
    pub fn vpu_addr(&self) -> u64 {
        self.vpu_addr
    }
    pub fn cpu(&self) -> *mut u8 {
        self.cpu
    }
    pub fn size(&self) -> usize {
        self.size
    }
    pub fn dev(&self) -> &Arc<Device> {
        &self.dev
    }

    pub fn zero(&self) {
        if !self.cpu.is_null() {
            unsafe {
                std::ptr::write_bytes(self.cpu, 0, self.size);
            }
        }
    }

    pub fn write(&self, offset: usize, bytes: &[u8]) {
        assert!(offset + bytes.len() <= self.size, "BO write out of range");
        if !self.cpu.is_null() && !bytes.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.cpu.add(offset), bytes.len());
            }
        }
    }

    pub fn read(&self, offset: usize, len: usize) -> Vec<u8> {
        assert!(offset + len <= self.size, "BO read out of range");
        let mut v = vec![0u8; len];
        if !self.cpu.is_null() && len > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(self.cpu.add(offset), v.as_mut_ptr(), len);
            }
        }
        v
    }
}

impl Drop for Bo {
    fn drop(&mut self) {
        if !self.cpu.is_null() {
            unsafe {
                libc::munmap(self.cpu as *mut c_void, self.map_len);
            }
        }
        if self.handle != 0 {
            self.dev.close_buffer(self.handle);
        }
    }
}

pub struct InferenceCmd {
    pub mapped_vpu: u64,
    pub mapped_width: u32,
    pub inference_id: u64,
}

/// One reusable firmware command buffer containing N inference-execute commands.
pub struct CommandBuf {
    cmd_bo: Arc<Bo>,
    handles: Vec<u32>,
    fence_cpu: *mut u64,
    trailing_off: usize,
}

impl CommandBuf {
    pub fn new(dev: &Arc<Device>, cmds: &[InferenceCmd], bos: &[Arc<Bo>]) -> Res<CommandBuf> {
        if cmds.is_empty() {
            return Err("empty command list".to_string());
        }
        let cmds_bytes = cmds.len() * std::mem::size_of::<VpuCmdInferenceExecute>();
        let tail = std::mem::size_of::<VpuCmdFence>(); // 24 B NOP/signal slot
        let total = (OFF_COMMAND_LIST + cmds_bytes + tail + 63) & !63;
        let cmd_bo = dev.create_bo(total, BO_CACHED_FW)?;
        cmd_bo.zero();
        let mut header = VpuCmdBufferHeader::default();
        header.cmd_offset = (OFF_COMMAND_LIST - OFF_COMMAND_HEADER) as u32;
        header.cmd_buffer_size = header.cmd_offset + (cmds_bytes + tail) as u32;
        header.api_version = (VPU_JSM_JOB_CMD_API_VER_MAJOR << 16) | VPU_JSM_JOB_CMD_API_VER_MINOR;
        header.context_save_area_address = cmd_bo.vpu_addr();
        cmd_bo.write(OFF_COMMAND_HEADER, crate::dpu::struct_bytes(&header));

        for (i, c) in cmds.iter().enumerate() {
            let cmd = VpuCmdInferenceExecute {
                header: VpuCmdHeader {
                    type_: VPU_CMD_INFERENCE_EXECUTE,
                    size: std::mem::size_of::<VpuCmdInferenceExecute>() as u16,
                },
                reserved_0: 0,
                inference_id: c.inference_id,
                host_mapped_inference: VpuCmdResourceDescriptor {
                    address: c.mapped_vpu,
                    width: c.mapped_width,
                    reserved_0: 0,
                },
            };
            cmd_bo.write(
                OFF_COMMAND_LIST + i * std::mem::size_of::<VpuCmdInferenceExecute>(),
                crate::dpu::struct_bytes(&cmd),
            );
        }
        let trailing_off = OFF_COMMAND_LIST + cmds_bytes;
        let nop = VpuCmdNop {
            header: VpuCmdHeader {
                type_: VPU_CMD_NOP,
                size: tail as u16,
            },
            reserved_0: 0,
        };
        cmd_bo.write(trailing_off, crate::dpu::struct_bytes(&nop));

        let mut handles = vec![cmd_bo.handle()];
        for bo in bos {
            let h = bo.handle();
            if !handles.contains(&h) {
                handles.push(h);
            }
        }
        let fence_cpu = unsafe { cmd_bo.cpu().add(OFF_COMMAND_HEADER_FENCE) as *mut u64 };
        Ok(CommandBuf {
            cmd_bo,
            handles,
            fence_cpu,
            trailing_off,
        })
    }

    fn submit_handles(&self, dev: &Arc<Device>, handles: &[u32]) -> Res<()> {
        if dev.is_turbo() {
            unsafe {
                self.fence_cpu.write_volatile(STATE_HOST_RESET);
            }
            let sig = VpuCmdFence {
                header: VpuCmdHeader {
                    type_: VPU_CMD_FENCE_SIGNAL,
                    size: std::mem::size_of::<VpuCmdFence>() as u16,
                },
                flags: 0,
                offset: self.cmd_bo.vpu_addr() + OFF_COMMAND_HEADER_FENCE as u64,
                value: STATE_DEVICE_SIGNAL,
            };
            self.cmd_bo
                .write(self.trailing_off, crate::dpu::struct_bytes(&sig));
            let mut args = DrmIvpuCmdqSubmit {
                buffers_ptr: handles.as_ptr() as u64,
                buffer_count: handles.len() as u32,
                cmdq_id: dev.cmdq_id.unwrap_or(0),
                flags: 0,
                commands_offset: OFF_COMMAND_HEADER as u32,
                preempt_buffer_index: 0,
                reserved: 0,
            };
            dev.submit(IOCTL_IVPU_CMDQ_SUBMIT, &mut args)
        } else {
            let nop = VpuCmdNop {
                header: VpuCmdHeader {
                    type_: VPU_CMD_NOP,
                    size: std::mem::size_of::<VpuCmdFence>() as u16,
                },
                reserved_0: 0,
            };
            self.cmd_bo
                .write(self.trailing_off, crate::dpu::struct_bytes(&nop));
            let mut args = DrmIvpuSubmit {
                buffers_ptr: handles.as_ptr() as u64,
                buffer_count: handles.len() as u32,
                engine: DRM_IVPU_ENGINE_COMPUTE,
                flags: 0,
                commands_offset: OFF_COMMAND_HEADER as u32,
                priority: DRM_IVPU_JOB_PRIORITY_NORMAL,
                reserved: 0,
            };
            dev.submit(IOCTL_IVPU_SUBMIT, &mut args)
        }
    }

    pub fn submit(&self, dev: &Arc<Device>) -> Res<()> {
        self.submit_handles(dev, &self.handles)
    }

    /// Submit with additional BO handles (e.g. only the active layer's weight
    /// BO instead of every model weight BO).
    pub fn submit_with(&self, dev: &Arc<Device>, extra: &[u32]) -> Res<()> {
        if extra.is_empty() {
            return self.submit_handles(dev, &self.handles);
        }
        let mut h = self.handles.clone();
        for &e in extra {
            if !h.contains(&e) {
                h.push(e);
            }
        }
        self.submit_handles(dev, &h)
    }

    pub fn wait(&self, dev: &Arc<Device>, timeout_ms: u64) -> Res<bool> {
        let deadline = monotonic_ns() + (timeout_ms as i64) * 1_000_000;
        if dev.is_turbo() {
            let spin = effective_spin_us(spin_us(), LOW_CPU_WAIT.load(Ordering::Relaxed));
            let spin_ns = spin.saturating_mul(1000);
            if spin_ns > 0 {
                let start = Instant::now();
                let lim = Duration::from_nanos(spin_ns);
                loop {
                    let v = unsafe { self.fence_cpu.read_volatile() };
                    if v == STATE_DEVICE_SIGNAL {
                        BO_WAIT_SKIPS.fetch_add(1, Ordering::Relaxed);
                        return Ok(true);
                    }
                    if start.elapsed() >= lim {
                        break;
                    }
                    std::hint::spin_loop();
                }
            }
        }
        BO_WAIT_IOCTLS.fetch_add(1, Ordering::Relaxed);
        let mut args = DrmIvpuBoWait {
            handle: self.cmd_bo.handle(),
            flags: 0,
            timeout_ns: deadline,
            job_status: u32::MAX,
            pad: 0,
        };
        dev.ioctl(IOCTL_IVPU_BO_WAIT, &mut args)?;
        Ok(args.job_status == DRM_IVPU_JOB_STATUS_SUCCESS)
    }

    pub fn cmd_bo(&self) -> &Arc<Bo> {
        &self.cmd_bo
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn low_cpu_wait_caps_busy_spin() {
        assert_eq!(effective_spin_us(1500, false), 1500);
        assert_eq!(effective_spin_us(1500, true), LOW_CPU_SPIN_CAP_US);
        assert_eq!(effective_spin_us(15, true), 15);
        assert_eq!(effective_spin_us(0, true), 0);
    }
}
