//! Minimal Vulkan 1.2+ compute wrapper for the Intel Arc 140V iGPU
//! (`VK_KHR_cooperative_matrix`) used as the Wave 6 `xkv-bridge` prefill
//! accelerator. Loads `libvulkan.so.1` dynamically via `libc::dlopen` with
//! zero extra crate dependencies and stages an active tensor into a compact
//! reusable UMA buffer (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`) before
//! dispatching. Total device memory is fixed at 81 MiB:
//! 32 MiB weights + 1 MiB scales + 16 MiB activations + 32 MiB outputs.

use std::ffi::{c_void, CStr, CString};
use std::os::raw::c_char;
use std::ptr;

use crate::igpu_spv::{GEMM_I4_SPV, GEMM_I8_SPV};

type VkResult = i32;
type Handle = *mut c_void;

const VK_SUCCESS: VkResult = 0;

const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
const VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE: u32 = 6;
const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: u32 = 1000059000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2: u32 = 1000059001;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: u32 = 1000082000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES: u32 = 1000083000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES: u32 = 1000177000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR: u32 = 1000506000;

const VK_QUEUE_COMPUTE_BIT: u32 = 0x2;
const VK_SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: u32 = 0x20;
const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;
const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: u32 = 0x1;
const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 0x2;
const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: u32 = 0x4;
const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: u32 = 0x2;
const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: u32 = 0x1;

/// Fixed UMA staging capacities (total 81 MiB device memory).
pub const W_BUF_BYTES: usize = 32 * 1024 * 1024;
pub const S_BUF_BYTES: usize = 1024 * 1024;
pub const X_BUF_BYTES: usize = 16 * 1024 * 1024;
pub const Y_BUF_BYTES: usize = 32 * 1024 * 1024;
pub const J_BUF_BYTES: usize = 8192;
const MAX_SETS: usize = 32;

#[repr(C)]
struct VkApplicationInfo {
    s_type: u32,
    p_next: *const c_void,
    p_application_name: *const c_char,
    application_version: u32,
    p_engine_name: *const c_char,
    engine_version: u32,
    api_version: u32,
}
#[repr(C)]
struct VkInstanceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    p_application_info: *const VkApplicationInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
}
#[repr(C)]
struct VkPhysicalDeviceProperties2Raw {
    s_type: u32,
    p_next: *mut c_void,
    api_version: u32,
    driver_version: u32,
    vendor_id: u32,
    device_id: u32,
    device_type: u32,
    device_name: [c_char; 256],
    _rest: [u8; 1024],
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkMemoryType {
    property_flags: u32,
    heap_index: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkMemoryHeap {
    size: u64,
    flags: u32,
    _pad: u32,
}
#[repr(C)]
struct VkPhysicalDeviceMemoryProperties {
    memory_type_count: u32,
    memory_types: [VkMemoryType; 32],
    memory_heap_count: u32,
    memory_heaps: [VkMemoryHeap; 16],
}
#[repr(C)]
struct VkPhysicalDeviceFeatures2Raw {
    s_type: u32,
    p_next: *mut c_void,
    features: [u32; 55],
}
#[repr(C)]
struct VkPhysicalDeviceShaderFloat16Int8Features {
    s_type: u32,
    p_next: *mut c_void,
    shader_float16: u32,
    shader_int8: u32,
}
#[repr(C)]
struct VkPhysicalDevice16BitStorageFeatures {
    s_type: u32,
    p_next: *mut c_void,
    storage_buffer_16bit_access: u32,
    uniform_and_storage_buffer_16bit_access: u32,
    storage_push_constant16: u32,
    storage_input_output16: u32,
}
#[repr(C)]
struct VkPhysicalDevice8BitStorageFeatures {
    s_type: u32,
    p_next: *mut c_void,
    storage_buffer_8bit_access: u32,
    uniform_and_storage_buffer_8bit_access: u32,
    storage_push_constant8: u32,
}
#[repr(C)]
struct VkPhysicalDeviceCooperativeMatrixFeaturesKHR {
    s_type: u32,
    p_next: *mut c_void,
    cooperative_matrix: u32,
    cooperative_matrix_robust_buffer_access: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkQueueFamilyProperties {
    queue_flags: u32,
    queue_count: u32,
    timestamp_valid_bits: u32,
    granularity: [u32; 3],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkExtensionProperties {
    extension_name: [c_char; 256],
    spec_version: u32,
}
#[repr(C)]
struct VkDeviceQueueCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_family_index: u32,
    queue_count: u32,
    p_queue_priorities: *const f32,
}
#[repr(C)]
struct VkDeviceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_create_info_count: u32,
    p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
    p_enabled_features: *const c_void,
}
#[repr(C)]
struct VkBufferCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    size: u64,
    usage: u32,
    sharing_mode: u32,
    queue_family_index_count: u32,
    p_queue_family_indices: *const u32,
}
#[repr(C)]
#[derive(Default)]
struct VkMemoryRequirements {
    size: u64,
    alignment: u64,
    memory_type_bits: u32,
}
#[repr(C)]
struct VkMappedMemoryRange {
    s_type: u32,
    p_next: *const c_void,
    memory: Handle,
    offset: u64,
    size: u64,
}
#[repr(C)]
struct VkMemoryAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    allocation_size: u64,
    memory_type_index: u32,
}
#[repr(C)]
struct VkShaderModuleCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    code_size: usize,
    p_code: *const u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkDescriptorSetLayoutBinding {
    binding: u32,
    descriptor_type: u32,
    descriptor_count: u32,
    stage_flags: u32,
    p_immutable_samplers: *const c_void,
}
#[repr(C)]
struct VkDescriptorSetLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    binding_count: u32,
    p_bindings: *const VkDescriptorSetLayoutBinding,
}
#[repr(C)]
struct VkPushConstantRange {
    stage_flags: u32,
    offset: u32,
    size: u32,
}
#[repr(C)]
struct VkPipelineLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    set_layout_count: u32,
    p_set_layouts: *const Handle,
    push_constant_range_count: u32,
    p_push_constant_ranges: *const VkPushConstantRange,
}
#[repr(C)]
struct VkPipelineShaderStageCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    stage: u32,
    module: Handle,
    p_name: *const c_char,
    p_specialization_info: *const c_void,
}
#[repr(C)]
struct VkComputePipelineCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    stage: VkPipelineShaderStageCreateInfo,
    layout: Handle,
    base_pipeline_handle: Handle,
    base_pipeline_index: i32,
}
#[repr(C)]
struct VkDescriptorPoolSize {
    type_: u32,
    descriptor_count: u32,
}
#[repr(C)]
struct VkDescriptorPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    max_sets: u32,
    pool_size_count: u32,
    p_pool_sizes: *const VkDescriptorPoolSize,
}
#[repr(C)]
struct VkDescriptorSetAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    descriptor_pool: Handle,
    descriptor_set_count: u32,
    p_set_layouts: *const Handle,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkDescriptorBufferInfo {
    buffer: Handle,
    offset: u64,
    range: u64,
}
#[repr(C)]
struct VkWriteDescriptorSet {
    s_type: u32,
    p_next: *const c_void,
    dst_set: Handle,
    dst_binding: u32,
    dst_array_element: u32,
    descriptor_count: u32,
    descriptor_type: u32,
    p_image_info: *const c_void,
    p_buffer_info: *const VkDescriptorBufferInfo,
    p_texel_buffer_view: *const c_void,
}
#[repr(C)]
struct VkCommandPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_family_index: u32,
}
#[repr(C)]
struct VkCommandBufferAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    command_pool: Handle,
    level: u32,
    command_buffer_count: u32,
}
#[repr(C)]
struct VkCommandBufferBeginInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    p_inheritance_info: *const c_void,
}
#[repr(C)]
struct VkSubmitInfo {
    s_type: u32,
    p_next: *const c_void,
    wait_semaphore_count: u32,
    p_wait_semaphores: *const Handle,
    p_wait_dst_stage_mask: *const u32,
    command_buffer_count: u32,
    p_command_buffers: *const Handle,
    signal_semaphore_count: u32,
    p_signal_semaphores: *const Handle,
}

type Pfn = unsafe extern "C" fn();
macro_rules! fns {
    ($($name:ident: $ty:ty,)*) => {
        #[allow(non_snake_case)]
        struct Api { $($name: $ty,)* }
        fn load_api(lib: *mut c_void) -> Result<Api, String> {
            unsafe {
                Ok(Api {
                    $($name: {
                        let p = libc::dlsym(lib, concat!(stringify!($name), "\0").as_ptr() as *const c_char);
                        if p.is_null() {
                            return Err(format!("libvulkan missing {}", stringify!($name)));
                        }
                        std::mem::transmute_copy::<*mut c_void, $ty>(&p)
                    },)*
                })
            }
        }
    };
}

fns! {
    vkCreateInstance: unsafe extern "C" fn(*const VkInstanceCreateInfo, *const c_void, *mut Handle) -> VkResult,
    vkDestroyInstance: unsafe extern "C" fn(Handle, *const c_void),
    vkEnumeratePhysicalDevices: unsafe extern "C" fn(Handle, *mut u32, *mut Handle) -> VkResult,
    vkGetPhysicalDeviceProperties2: unsafe extern "C" fn(Handle, *mut VkPhysicalDeviceProperties2Raw),
    vkGetPhysicalDeviceFeatures2: unsafe extern "C" fn(Handle, *mut VkPhysicalDeviceFeatures2Raw),
    vkGetPhysicalDeviceMemoryProperties: unsafe extern "C" fn(Handle, *mut VkPhysicalDeviceMemoryProperties),
    vkGetPhysicalDeviceQueueFamilyProperties: unsafe extern "C" fn(Handle, *mut u32, *mut VkQueueFamilyProperties),
    vkEnumerateDeviceExtensionProperties: unsafe extern "C" fn(Handle, *const c_char, *mut u32, *mut VkExtensionProperties) -> VkResult,
    vkCreateDevice: unsafe extern "C" fn(Handle, *const VkDeviceCreateInfo, *const c_void, *mut Handle) -> VkResult,
    vkDestroyDevice: unsafe extern "C" fn(Handle, *const c_void),
    vkGetDeviceQueue: unsafe extern "C" fn(Handle, u32, u32, *mut Handle),
    vkDeviceWaitIdle: unsafe extern "C" fn(Handle) -> VkResult,
    vkQueueSubmit: unsafe extern "C" fn(Handle, u32, *const VkSubmitInfo, Handle) -> VkResult,
    vkQueueWaitIdle: unsafe extern "C" fn(Handle) -> VkResult,
    vkCreateBuffer: unsafe extern "C" fn(Handle, *const VkBufferCreateInfo, *const c_void, *mut Handle) -> VkResult,
    vkDestroyBuffer: unsafe extern "C" fn(Handle, Handle, *const c_void),
    vkGetBufferMemoryRequirements: unsafe extern "C" fn(Handle, Handle, *mut VkMemoryRequirements),
    vkAllocateMemory: unsafe extern "C" fn(Handle, *const VkMemoryAllocateInfo, *const c_void, *mut Handle) -> VkResult,
    vkFreeMemory: unsafe extern "C" fn(Handle, Handle, *const c_void),
    vkBindBufferMemory: unsafe extern "C" fn(Handle, Handle, Handle, u64) -> VkResult,
    vkMapMemory: unsafe extern "C" fn(Handle, Handle, u64, u64, u32, *mut *mut c_void) -> VkResult,
    vkUnmapMemory: unsafe extern "C" fn(Handle, Handle),
    vkFlushMappedMemoryRanges: unsafe extern "C" fn(Handle, u32, *const VkMappedMemoryRange) -> VkResult,
    vkCreateShaderModule: unsafe extern "C" fn(Handle, *const VkShaderModuleCreateInfo, *const c_void, *mut Handle) -> VkResult,
    vkDestroyShaderModule: unsafe extern "C" fn(Handle, Handle, *const c_void),
    vkCreateDescriptorSetLayout: unsafe extern "C" fn(Handle, *const VkDescriptorSetLayoutCreateInfo, *const c_void, *mut Handle) -> VkResult,
    vkDestroyDescriptorSetLayout: unsafe extern "C" fn(Handle, Handle, *const c_void),
    vkCreatePipelineLayout: unsafe extern "C" fn(Handle, *const VkPipelineLayoutCreateInfo, *const c_void, *mut Handle) -> VkResult,
    vkDestroyPipelineLayout: unsafe extern "C" fn(Handle, Handle, *const c_void),
    vkCreateComputePipelines: unsafe extern "C" fn(Handle, Handle, u32, *const VkComputePipelineCreateInfo, *const c_void, *mut Handle) -> VkResult,
    vkDestroyPipeline: unsafe extern "C" fn(Handle, Handle, *const c_void),
    vkCreateDescriptorPool: unsafe extern "C" fn(Handle, *const VkDescriptorPoolCreateInfo, *const c_void, *mut Handle) -> VkResult,
    vkDestroyDescriptorPool: unsafe extern "C" fn(Handle, Handle, *const c_void),
    vkAllocateDescriptorSets: unsafe extern "C" fn(Handle, *const VkDescriptorSetAllocateInfo, *mut Handle) -> VkResult,
    vkUpdateDescriptorSets: unsafe extern "C" fn(Handle, u32, *const VkWriteDescriptorSet, u32, *const c_void),
    vkCreateCommandPool: unsafe extern "C" fn(Handle, *const VkCommandPoolCreateInfo, *const c_void, *mut Handle) -> VkResult,
    vkDestroyCommandPool: unsafe extern "C" fn(Handle, Handle, *const c_void),
    vkAllocateCommandBuffers: unsafe extern "C" fn(Handle, *const VkCommandBufferAllocateInfo, *mut Handle) -> VkResult,
    vkResetCommandBuffer: unsafe extern "C" fn(Handle, u32) -> VkResult,
    vkBeginCommandBuffer: unsafe extern "C" fn(Handle, *const VkCommandBufferBeginInfo) -> VkResult,
    vkEndCommandBuffer: unsafe extern "C" fn(Handle) -> VkResult,
    vkCmdBindPipeline: unsafe extern "C" fn(Handle, u32, Handle),
    vkCmdBindDescriptorSets: unsafe extern "C" fn(Handle, u32, Handle, u32, u32, *const Handle, u32, *const u32),
    vkCmdPushConstants: unsafe extern "C" fn(Handle, Handle, u32, u32, u32, *const c_void),
    vkCmdDispatch: unsafe extern "C" fn(Handle, u32, u32, u32),
}

/// Selects the prefill execution backend (`auto|igpu|npu`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillBackend {
    Auto,
    Igpu,
    Npu,
}

impl PrefillBackend {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "igpu" | "arc" | "vulkan" | "gpu" => Ok(Self::Igpu),
            "npu" => Ok(Self::Npu),
            other => Err(format!("bad prefill backend {other:?} (expected auto|igpu|npu)")),
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Igpu => "igpu",
            Self::Npu => "npu",
        }
    }
}

/// One cooperative-matrix GEMM job in a batched UMA submission.
///
/// `x` points to `m * k` f16 activations; `w` points to `n * row_bytes`
/// packed KG codes; `scales_kg` either points to `n` f32 scales when
/// `scales_kg == true`, or to `n` 16-byte KG table entries (f32 scale at
/// byte offset 8) otherwise. Output (`m * n` f32) is written at
/// `out_off` inside the caller's output slice.
#[derive(Clone, Copy)]
pub struct IgpuJob {
    pub is_i4: bool,
    pub x: *const u16,
    pub w: *const u8,
    pub scales: *const u8,
    pub scales_f32: bool,
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub out_off: usize,
}

struct LayoutJob {
    k: usize,
    x_off: usize,
    w_off: usize,
    s_off: usize,
    y_off: usize,
    x_len: usize,
    w_len: usize,
    s_len: usize,
    y_len: usize,
    m: usize,
    mpad: usize,
    n: usize,
    is_i4: bool,
    row_bytes: usize,
}

pub struct IgpuPrefill {
    api: Api,
    lib: *mut c_void,
    instance: Handle,
    physical: Handle,
    device: Handle,
    queue: Handle,
    dsl: Handle,
    pl: Handle,
    pipe_i4: Handle,
    pipe_i8: Handle,
    dpool: Handle,
    sets: Vec<Handle>,
    cmd_pool: Handle,
    cmd: Handle,
    w_buf: Handle,
    s_buf: Handle,
    x_buf: Handle,
    y_buf: Handle,
    j_buf: Handle,
    memories: [(Handle, Handle); 5], // (buffer, memory)
    w_ptr: *mut u8,
    s_ptr: *mut u8,
    x_ptr: *mut u8,
    y_ptr: *mut u8,
    j_ptr: *mut u8,
    layouts: Vec<LayoutJob>,
    bins: Vec<VkDescriptorBufferInfo>,
    writes: Vec<VkWriteDescriptorSet>,
    desc_sets: Vec<Handle>,
    copies: Vec<(usize, usize, usize)>,
    prof_stage_ns: u128,
    prof_desc_ns: u128,
    prof_submit_ns: u128,
    prof_out_ns: u128,
    prof_calls: u64,
    prof_bytes: u64,
    desc_ready: bool,
    w_size: u64,
    s_size: u64,
    x_size: u64,
    y_size: u64,
}

unsafe impl Send for IgpuPrefill {}

#[inline]
unsafe fn nt_copy(dst: *mut u8, src: *const u8, len: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        let mut i = 0usize;
        while i + 16 <= len {
            let v = _mm_loadu_si128(src.add(i) as *const __m128i);
            _mm_stream_si128(dst.add(i) as *mut __m128i, v);
            i += 16;
        }
        while i < len {
            *dst.add(i) = *src.add(i);
            i += 1;
        }
        _mm_sfence();
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        ptr::copy_nonoverlapping(src, dst, len);
    }
}

const ALIGN: usize = 256;
fn align_up(v: usize) -> usize {
    (v + ALIGN - 1) & !(ALIGN - 1)
}
fn row_stride(is_i4: bool, k: usize) -> usize {
    if is_i4 {
        let raw = (k + 1) / 2;
        (raw + 15) & !15
    } else {
        (k + 15) & !15
    }
}
fn check(r: VkResult, what: &str) -> Result<(), String> {
    if r == VK_SUCCESS {
        Ok(())
    } else {
        Err(format!("Vulkan {what} failed: {r}"))
    }
}

impl IgpuPrefill {
    pub fn new() -> Result<Self, String> {
        unsafe {
            let name = CString::new("libvulkan.so.1").unwrap();
            let lib = libc::dlopen(name.as_ptr(), libc::RTLD_NOW);
            if lib.is_null() {
                return Err("libvulkan.so.1 not available".to_string());
            }
            let api = match load_api(lib) {
                Ok(a) => a,
                Err(e) => {
                    libc::dlclose(lib);
                    return Err(e);
                }
            };
            let app_name = CString::new("nemotron-npu-igpu").unwrap();
            let engine_name = CString::new("nemotron-npu").unwrap();
            let app = VkApplicationInfo {
                s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
                p_next: ptr::null(),
                p_application_name: app_name.as_ptr(),
                application_version: 1,
                p_engine_name: engine_name.as_ptr(),
                engine_version: 1,
                api_version: (1 << 22) | (4 << 12),
            };
            let ici = VkInstanceCreateInfo {
                s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                p_application_info: &app,
                enabled_layer_count: 0,
                pp_enabled_layer_names: ptr::null(),
                enabled_extension_count: 0,
                pp_enabled_extension_names: ptr::null(),
            };
            let mut instance: Handle = ptr::null_mut();
            if let Err(e) = check((api.vkCreateInstance)(&ici, ptr::null(), &mut instance), "vkCreateInstance") {
                libc::dlclose(lib);
                return Err(e);
            }

            // Enumerate devices, prefer Intel integrated Arc 140V (0x8086/0x64a0).
            let mut ndev = 0u32;
            let r = (api.vkEnumeratePhysicalDevices)(instance, &mut ndev, ptr::null_mut());
            if r != VK_SUCCESS || ndev == 0 {
                (api.vkDestroyInstance)(instance, ptr::null());
                libc::dlclose(lib);
                return Err("no Vulkan physical devices".to_string());
            }
            let mut devs = vec![ptr::null_mut(); ndev as usize];
            check(
                (api.vkEnumeratePhysicalDevices)(instance, &mut ndev, devs.as_mut_ptr()),
                "vkEnumeratePhysicalDevices",
            )?;
            let mut chosen = ptr::null_mut();
            let mut chosen_name = String::new();
            let mut best_score = -1i32;
            for &pd in &devs {
                let mut props = VkPhysicalDeviceProperties2Raw {
                    s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                    p_next: ptr::null_mut(),
                    api_version: 0,
                    driver_version: 0,
                    vendor_id: 0,
                    device_id: 0,
                    device_type: 0,
                    device_name: [0; 256],
                    _rest: [0; 1024],
                };
                (api.vkGetPhysicalDeviceProperties2)(pd, &mut props);
                let cname = CStr::from_ptr(props.device_name.as_ptr());
                let dname = cname.to_string_lossy().to_string();
                let mut score = 0i32;
                if props.vendor_id == 0x8086 {
                    score += 10;
                }
                if props.vendor_id == 0x8086 && props.device_id == 0x64a0 {
                    score += 100;
                }
                if props.device_type == 1 {
                    score += 5;
                }
                if score > best_score {
                    best_score = score;
                    chosen = pd;
                    chosen_name = dname;
                }
            }

            // Cooperative-matrix extension presence.
            let mut nexts = 0u32;
            (api.vkEnumerateDeviceExtensionProperties)(chosen, ptr::null(), &mut nexts, ptr::null_mut());
            let mut exts = vec![
                VkExtensionProperties {
                    extension_name: [0; 256],
                    spec_version: 0
                };
                nexts as usize
            ];
            if (api.vkEnumerateDeviceExtensionProperties)(
                chosen,
                ptr::null(),
                &mut nexts,
                exts.as_mut_ptr(),
            ) == VK_SUCCESS
            {
                let has_coop = exts.iter().any(|e| {
                    CStr::from_ptr(e.extension_name.as_ptr()).to_bytes() == b"VK_KHR_cooperative_matrix"
                });
                if !has_coop {
                    (api.vkDestroyInstance)(instance, ptr::null());
                    libc::dlclose(lib);
                    return Err(format!("{chosen_name}: VK_KHR_cooperative_matrix missing"));
                }
            }

            // Feature query chain.
            let mut f1618 = VkPhysicalDeviceShaderFloat16Int8Features {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
                p_next: ptr::null_mut(),
                shader_float16: 1,
                shader_int8: 1,
            };
            let mut f16 = VkPhysicalDevice16BitStorageFeatures {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
                p_next: &mut f1618 as *mut _ as *mut c_void,
                storage_buffer_16bit_access: 1,
                uniform_and_storage_buffer_16bit_access: 1,
                storage_push_constant16: 0,
                storage_input_output16: 0,
            };
            let mut f8 = VkPhysicalDevice8BitStorageFeatures {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES,
                p_next: &mut f16 as *mut _ as *mut c_void,
                storage_buffer_8bit_access: 1,
                uniform_and_storage_buffer_8bit_access: 1,
                storage_push_constant8: 0,
            };
            let mut fc = VkPhysicalDeviceCooperativeMatrixFeaturesKHR {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
                p_next: &mut f8 as *mut _ as *mut c_void,
                cooperative_matrix: 1,
                cooperative_matrix_robust_buffer_access: 0,
            };
            let mut f2 = VkPhysicalDeviceFeatures2Raw {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                p_next: &mut fc as *mut _ as *mut c_void,
                features: [0; 55],
            };
            (api.vkGetPhysicalDeviceFeatures2)(chosen, &mut f2);
            if f1618.shader_float16 == 0
                || f16.storage_buffer_16bit_access == 0
                || fc.cooperative_matrix == 0
            {
                (api.vkDestroyInstance)(instance, ptr::null());
                libc::dlclose(lib);
                return Err(format!(
                    "{chosen_name}: missing required float16/16bit-storage/cooperative-matrix features"
                ));
            }

            let mut memprops = VkPhysicalDeviceMemoryProperties {
                memory_type_count: 0,
                memory_types: [VkMemoryType::default(); 32],
                memory_heap_count: 0,
                memory_heaps: [VkMemoryHeap::default(); 16],
            };
            (api.vkGetPhysicalDeviceMemoryProperties)(chosen, &mut memprops);
            // Prefer the cacheable UMA type (DEVICE_LOCAL|HOST_VISIBLE|
            // HOST_COHERENT|HOST_CACHED, property flags 0xf) so CPU readback
            // of f32 GEMM outputs is fast; fall back to 0x7 if unavailable.
            let need_mem = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            let uma_type = (0..memprops.memory_type_count as usize)
                .find(|&t| {
                    memprops.memory_types[t].property_flags & need_mem == need_mem
                        && memprops.memory_types[t].property_flags & 0x8 != 0
                })
                .or_else(|| {
                    (0..memprops.memory_type_count as usize).find(|&t| {
                        memprops.memory_types[t].property_flags & need_mem == need_mem
                    })
                });
            let uma_type = match uma_type {
                Some(t) => t as u32,
                None => {
                    (api.vkDestroyInstance)(instance, ptr::null());
                    libc::dlclose(lib);
                    return Err(format!("{chosen_name}: no UMA DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT memory type"));
                }
            };
            let j_type = (0..memprops.memory_type_count as usize)
                .find(|&t| {
                    memprops.memory_types[t].property_flags & need_mem == need_mem
                        && memprops.memory_types[t].property_flags & 0x8 == 0
                })
                .map(|t| t as u32)
                .unwrap_or(uma_type);

            let mut nq = 0u32;
            (api.vkGetPhysicalDeviceQueueFamilyProperties)(chosen, &mut nq, ptr::null_mut());
            let mut qfp = vec![VkQueueFamilyProperties::default(); nq as usize];
            (api.vkGetPhysicalDeviceQueueFamilyProperties)(chosen, &mut nq, qfp.as_mut_ptr());
            let qfam = match qfp
                .iter()
                .position(|q| q.queue_count > 0 && (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0)
            {
                Some(i) => i as u32,
                None => {
                    (api.vkDestroyInstance)(instance, ptr::null());
                    libc::dlclose(lib);
                    return Err(format!("{chosen_name}: no compute queue"));
                }
            };

            // Feature structs were initialized with required bits enabled in the
            // query chain (f2 -> fc -> f8 -> f16 -> f1618); reuse them for creation.
            let ext_name = CString::new("VK_KHR_cooperative_matrix").unwrap();
            let ext_ptrs = [ext_name.as_ptr()];
            let prio = 1.0f32;
            let qci = VkDeviceQueueCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                queue_family_index: qfam,
                queue_count: 1,
                p_queue_priorities: &prio,
            };
            let dci = VkDeviceCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                p_next: &f2 as *const _ as *const c_void,
                flags: 0,
                queue_create_info_count: 1,
                p_queue_create_infos: &qci,
                enabled_layer_count: 0,
                pp_enabled_layer_names: ptr::null(),
                enabled_extension_count: 1,
                pp_enabled_extension_names: ext_ptrs.as_ptr(),
                p_enabled_features: ptr::null(),
            };
            let mut device: Handle = ptr::null_mut();
            if let Err(e) = check((api.vkCreateDevice)(chosen, &dci, ptr::null(), &mut device), "vkCreateDevice") {
                (api.vkDestroyInstance)(instance, ptr::null());
                libc::dlclose(lib);
                return Err(e);
            }
            let mut queue: Handle = ptr::null_mut();
            (api.vkGetDeviceQueue)(device, qfam, 0, &mut queue);

            // Shader modules + descriptor layout + pipeline layout.
            let bindings: [VkDescriptorSetLayoutBinding; 5] = std::array::from_fn(|i| {
                VkDescriptorSetLayoutBinding {
                    binding: i as u32,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    descriptor_count: 1,
                    stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                    p_immutable_samplers: ptr::null(),
                }
            });
            let dslci = VkDescriptorSetLayoutCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                binding_count: 5,
                p_bindings: bindings.as_ptr(),
            };
            let mut dsl: Handle = ptr::null_mut();
            check((api.vkCreateDescriptorSetLayout)(device, &dslci, ptr::null(), &mut dsl), "vkCreateDescriptorSetLayout")?;
            let pcr = VkPushConstantRange {
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                offset: 0,
                size: 16,
            };
            let plci = VkPipelineLayoutCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                set_layout_count: 1,
                p_set_layouts: &dsl,
                push_constant_range_count: 1,
                p_push_constant_ranges: &pcr,
            };
            let mut pl: Handle = ptr::null_mut();
            check((api.vkCreatePipelineLayout)(device, &plci, ptr::null(), &mut pl), "vkCreatePipelineLayout")?;
            let main_name = CString::new("main").unwrap();
            let make_pipe = |spv: &[u32]| -> Result<Handle, String> {
                let smci = VkShaderModuleCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    code_size: spv.len() * 4,
                    p_code: spv.as_ptr(),
                };
                let mut sm: Handle = ptr::null_mut();
                check((api.vkCreateShaderModule)(device, &smci, ptr::null(), &mut sm), "vkCreateShaderModule")?;
                let ssci = VkPipelineShaderStageCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    stage: VK_SHADER_STAGE_COMPUTE_BIT,
                    module: sm,
                    p_name: main_name.as_ptr(),
                    p_specialization_info: ptr::null(),
                };
                let cpci = VkComputePipelineCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    stage: ssci,
                    layout: pl,
                    base_pipeline_handle: ptr::null_mut(),
                    base_pipeline_index: -1,
                };
                let mut pipe: Handle = ptr::null_mut();
                let r = check((api.vkCreateComputePipelines)(device, ptr::null_mut(), 1, &cpci, ptr::null(), &mut pipe), "vkCreateComputePipelines");
                (api.vkDestroyShaderModule)(device, sm, ptr::null());
                r?;
                Ok(pipe)
            };
            let pipe_i4 = make_pipe(GEMM_I4_SPV)?;
            let pipe_i8 = make_pipe(GEMM_I8_SPV)?;

            // Descriptor pool + preallocated sets.
            let psz = VkDescriptorPoolSize {
                type_: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: (MAX_SETS * 5) as u32,
            };
            let dpci = VkDescriptorPoolCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                max_sets: MAX_SETS as u32,
                pool_size_count: 1,
                p_pool_sizes: &psz,
            };
            let mut dpool: Handle = ptr::null_mut();
            check((api.vkCreateDescriptorPool)(device, &dpci, ptr::null(), &mut dpool), "vkCreateDescriptorPool")?;
            let set_layouts = [dsl; MAX_SETS];
            let dsai = VkDescriptorSetAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                p_next: ptr::null(),
                descriptor_pool: dpool,
                descriptor_set_count: MAX_SETS as u32,
                p_set_layouts: set_layouts.as_ptr(),
            };
            let mut sets = vec![ptr::null_mut(); MAX_SETS];
            check((api.vkAllocateDescriptorSets)(device, &dsai, sets.as_mut_ptr()), "vkAllocateDescriptorSets")?;

            // Command pool + buffer.
            let cpoolci = VkCommandPoolCreateInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                p_next: ptr::null(),
                flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                queue_family_index: qfam,
            };
            let mut cmd_pool: Handle = ptr::null_mut();
            check((api.vkCreateCommandPool)(device, &cpoolci, ptr::null(), &mut cmd_pool), "vkCreateCommandPool")?;
            let cbai = VkCommandBufferAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                p_next: ptr::null(),
                command_pool: cmd_pool,
                level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                command_buffer_count: 1,
            };
            let mut cmd: Handle = ptr::null_mut();
            check((api.vkAllocateCommandBuffers)(device, &cbai, &mut cmd), "vkAllocateCommandBuffers")?;

            // Four reusable UMA buffers.
            let create_uma = |bytes: usize, mem_type: u32| -> Result<(Handle, Handle, *mut u8), String> {
                let bci = VkBufferCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    size: bytes as u64,
                    usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
                    queue_family_index_count: 0,
                    p_queue_family_indices: ptr::null(),
                };
                let mut buf: Handle = ptr::null_mut();
                check((api.vkCreateBuffer)(device, &bci, ptr::null(), &mut buf), "vkCreateBuffer")?;
                let mut req = VkMemoryRequirements::default();
                (api.vkGetBufferMemoryRequirements)(device, buf, &mut req);
                let mai = VkMemoryAllocateInfo {
                    s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                    p_next: ptr::null(),
                    allocation_size: req.size,
                    memory_type_index: mem_type,
                };
                let mut mem: Handle = ptr::null_mut();
                check((api.vkAllocateMemory)(device, &mai, ptr::null(), &mut mem), "vkAllocateMemory")?;
                check((api.vkBindBufferMemory)(device, buf, mem, 0), "vkBindBufferMemory")?;
                let mut p: *mut c_void = ptr::null_mut();
                check((api.vkMapMemory)(device, mem, 0, req.size, 0, &mut p), "vkMapMemory")?;
                Ok((buf, mem, p as *mut u8))
            };
            let (w_buf, w_mem, w_ptr) = match create_uma(W_BUF_BYTES, uma_type) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
            let (s_buf, s_mem, s_ptr) = create_uma(S_BUF_BYTES, uma_type)?;
            let (x_buf, x_mem, x_ptr) = create_uma(X_BUF_BYTES, uma_type)?;
            let (y_buf, y_mem, y_ptr) = create_uma(Y_BUF_BYTES, uma_type)?;
            let (j_buf, j_mem, j_ptr) = create_uma(J_BUF_BYTES, j_type)?;
            let mut me = Self {
                api,
                lib,
                instance,
                physical: chosen,
                device,
                queue,
                dsl,
                pl,
                pipe_i4,
                pipe_i8,
                dpool,
                sets,
                cmd_pool,
                cmd,
                w_buf,
                s_buf,
                x_buf,
                y_buf,
                j_buf,
                memories: [
                    (w_buf, w_mem),
                    (s_buf, s_mem),
                    (x_buf, x_mem),
                    (y_buf, y_mem),
                    (j_buf, j_mem),
                ],
                w_ptr,
                s_ptr,
                x_ptr,
                y_ptr,
                j_ptr,
                layouts: Vec::with_capacity(MAX_SETS),
                bins: Vec::with_capacity(MAX_SETS * 4),
                writes: Vec::with_capacity(MAX_SETS * 4),
                desc_sets: Vec::with_capacity(MAX_SETS),
                copies: Vec::with_capacity(128),
                prof_stage_ns: 0,
                prof_desc_ns: 0,
                prof_submit_ns: 0,
                prof_out_ns: 0,
                prof_calls: 0,
                prof_bytes: 0,
                desc_ready: false,
                w_size: W_BUF_BYTES as u64,
                s_size: S_BUF_BYTES as u64,
                x_size: X_BUF_BYTES as u64,
                y_size: Y_BUF_BYTES as u64,
            };
            me.ensure_descriptors();
            me.warmup_clock()?;
            Ok(me)
        }
    }

    fn ensure_descriptors(&mut self) {
        if self.desc_ready {
            return;
        }
        let bins = [
            VkDescriptorBufferInfo { buffer: self.w_buf, offset: 0, range: self.w_size },
            VkDescriptorBufferInfo { buffer: self.s_buf, offset: 0, range: self.s_size },
            VkDescriptorBufferInfo { buffer: self.x_buf, offset: 0, range: self.x_size },
            VkDescriptorBufferInfo { buffer: self.y_buf, offset: 0, range: self.y_size },
            VkDescriptorBufferInfo { buffer: self.j_buf, offset: 0, range: J_BUF_BYTES as u64 },
        ];
        for b in 0..5usize {
            self.bins.push(bins[b]);
        }
        let set = self.sets[0];
        for b in 0..5usize {
            self.writes.push(VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: set,
                dst_binding: b as u32,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &self.bins[b] as *const _,
                p_texel_buffer_view: ptr::null(),
            });
        }
        unsafe {
            (self.api.vkUpdateDescriptorSets)(
                self.device,
                self.writes.len() as u32,
                self.writes.as_ptr(),
                0,
                ptr::null(),
            );
        }
        self.desc_ready = true;
    }

    /// Prime Arc 140V clocks/power state with ~100 ms of cooperative-matrix
    /// dispatches so cold short prefill requests do not run at idle GPU clocks.
    fn warmup_clock(&mut self) -> Result<(), String> {
        const M: usize = 256;
        const K: usize = 2688;
        const N: usize = 10304;
        const RB: usize = 1344;
        unsafe {
            ptr::write_bytes(self.w_ptr, 0, N * RB);
            ptr::write_bytes(self.s_ptr, 0, N * 4);
            ptr::write_bytes(self.x_ptr, 0, M * K * 2);
            let jd = self.j_ptr as *mut u32;
            *jd.add(0) = M as u32;
            *jd.add(1) = N as u32;
            *jd.add(2) = K as u32;
            *jd.add(3) = RB as u32;
            *jd.add(4) = 0;
            *jd.add(5) = 0;
            *jd.add(6) = 0;
            *jd.add(7) = 0;
            check((self.api.vkResetCommandBuffer)(self.cmd, 0), "warmup reset")?;
            let bi = VkCommandBufferBeginInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: ptr::null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                p_inheritance_info: ptr::null(),
            };
            check((self.api.vkBeginCommandBuffer)(self.cmd, &bi), "warmup begin")?;
            (self.api.vkCmdBindPipeline)(self.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, self.pipe_i4);
            let set = self.sets[0];
            (self.api.vkCmdBindDescriptorSets)(
                self.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, self.pl, 0, 1, &set, 0, ptr::null(),
            );
            let pc: [u32; 4] = [1, 0, 0, 0];
            (self.api.vkCmdPushConstants)(
                self.cmd, self.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16,
                pc.as_ptr() as *const c_void,
            );
            let gx = ((N + 255) / 256) as u32;
            let gy = ((M + 63) / 64) as u32;
            for _ in 0..48 {
                (self.api.vkCmdDispatch)(self.cmd, gx * gy, 1, 1);
            }
            check((self.api.vkEndCommandBuffer)(self.cmd), "warmup end")?;
            let si = VkSubmitInfo {
                s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                p_next: ptr::null(),
                wait_semaphore_count: 0,
                p_wait_semaphores: ptr::null(),
                p_wait_dst_stage_mask: ptr::null(),
                command_buffer_count: 1,
                p_command_buffers: &self.cmd,
                signal_semaphore_count: 0,
                p_signal_semaphores: ptr::null(),
            };
            check((self.api.vkQueueSubmit)(self.queue, 1, &si, ptr::null_mut()), "warmup submit")?;
            check((self.api.vkQueueWaitIdle)(self.queue), "warmup wait")?;
        }
        Ok(())
    }

    pub fn device_name(&self) -> String {
        unsafe {
            let cname = CStr::from_ptr(b"Intel Arc 140V UMA\0".as_ptr() as *const c_char);
            cname.to_string_lossy().to_string()
        }
    }

    fn push_copy(
        copies: &mut Vec<(usize, usize, usize)>,
        src: *const u8,
        dst: *mut u8,
        len: usize,
    ) {
        const PIECE: usize = 1 << 20;
        let mut pos = 0usize;
        while pos < len {
            let n = PIECE.min(len - pos);
            unsafe {
                copies.push((src.add(pos) as usize, dst.add(pos) as usize, n));
            }
            pos += n;
        }
    }

    fn apply_copies(&mut self, total_bytes: usize) {
        let nthreads = if total_bytes > 2 * 1024 * 1024 { 4usize } else { 1usize };
        if nthreads <= 1 {
            unsafe {
                for &(src, dst, len) in self.copies.iter() {
                    if src == 0 {
                        ptr::write_bytes(dst as *mut u8, 0, len);
                    } else {
                        ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len);
                    }
                }
            }
            return;
        }
        let copies = &self.copies;
        std::thread::scope(|sc| {
            for tid in 0..nthreads {
                sc.spawn(move || {
                    for (i, &(src, dst, len)) in copies.iter().enumerate() {
                        if i % nthreads != tid {
                            continue;
                        }
                        unsafe {
                            if src == 0 {
                                ptr::write_bytes(dst as *mut u8, 0, len);
                            } else {
                                ptr::copy_nonoverlapping(
                                    src as *const u8,
                                    dst as *mut u8,
                                    len,
                                );
                            }
                        }
                    }
                });
            }
        });
    }

    /// Stage a packed KG weight matrix + scales ONCE into the UMA weight
    /// buffer, then run `M` in chunks of `m_chunk` rows (so large-M dense
    /// projections reuse the staged weights across submits).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_chunked(
        &mut self,
        is_i4: bool,
        x: *const u16,
        w: *const u8,
        scales: *const u8,
        scales_f32: bool,
        m: usize,
        k: usize,
        n: usize,
        m_chunk: usize,
        out: *mut f32,
    ) -> Result<(), String> {
        if m == 0 || k == 0 || n == 0 || k % 32 != 0 {
            return Err("invalid gemm_chunked shape".to_string());
        }
        let rb = row_stride(is_i4, k);
        let w_len = n * rb;
        let s_len = n * 4;
        if w_len > W_BUF_BYTES {
            return Err(format!("gemm_chunked weight {w_len} exceeds W buffer {W_BUF_BYTES}"));
        }
        if s_len > S_BUF_BYTES {
            return Err(format!("gemm_chunked scales {s_len} exceeds S buffer {S_BUF_BYTES}"));
        }
        let t0 = std::time::Instant::now();
        self.copies.clear();
        unsafe {
            Self::push_copy(&mut self.copies, w, self.w_ptr, w_len);
            let s_dst = self.s_ptr as *mut f32;
            if scales_f32 {
                ptr::copy_nonoverlapping(scales as *const f32, s_dst, n);
            } else {
                for r in 0..n {
                    let v = ptr::read_unaligned(scales.add(r * 16 + 8) as *const f32);
                    *s_dst.add(r) = v;
                }
            }
        }
        self.apply_copies(w_len + s_len);
        self.prof_bytes += (w_len + s_len) as u64;
        self.prof_stage_ns += t0.elapsed().as_nanos();
        let m_chunk = m_chunk.max(8);
        let mut done = 0usize;
        while done < m {
            let mc = (m - done).min(m_chunk);
            let mpad = (mc + 63) & !63;
            let x_len = mpad * k * 2;
            let y_len = mpad * n * 4;
            if x_len > X_BUF_BYTES {
                return Err(format!("gemm_chunked X chunk {x_len} exceeds {X_BUF_BYTES}"));
            }
            if y_len > Y_BUF_BYTES {
                return Err(format!("gemm_chunked Y chunk {y_len} exceeds {Y_BUF_BYTES}"));
            }
            let t1 = std::time::Instant::now();
            self.copies.clear();
            unsafe {
                let src = x.add(done * k);
                let real_bytes = mc * k * 2;
                Self::push_copy(&mut self.copies, src as *const u8, self.x_ptr, real_bytes);
                let pad_bytes = (mpad - mc) * k * 2;
                if pad_bytes > 0 {
                    self.copies.push((0, self.x_ptr.add(real_bytes) as usize, pad_bytes));
                }
            }
            self.apply_copies(x_len);
            self.prof_bytes += x_len as u64;
            self.prof_stage_ns += t1.elapsed().as_nanos();
            self.ensure_descriptors();
            let t2 = std::time::Instant::now();
            unsafe {
                check((self.api.vkResetCommandBuffer)(self.cmd, 0), "vkResetCommandBuffer")?;
                let bi = VkCommandBufferBeginInfo {
                    s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                    p_next: ptr::null(),
                    flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    p_inheritance_info: ptr::null(),
                };
                check((self.api.vkBeginCommandBuffer)(self.cmd, &bi), "vkBeginCommandBuffer")?;
                let pipe = if is_i4 { self.pipe_i4 } else { self.pipe_i8 };
                (self.api.vkCmdBindPipeline)(self.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                let set = self.sets[0];
                (self.api.vkCmdBindDescriptorSets)(
                    self.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, self.pl, 0, 1, &set, 0, ptr::null(),
                );
                let jd = self.j_ptr as *mut u32;
                *jd.add(0) = mc as u32;
                *jd.add(1) = n as u32;
                *jd.add(2) = k as u32;
                *jd.add(3) = rb as u32;
                *jd.add(4) = 0;
                *jd.add(5) = 0;
                *jd.add(6) = 0;
                *jd.add(7) = 0;
                let pc: [u32; 4] = [1, 0, 0, 0];
                (self.api.vkCmdPushConstants)(
                    self.cmd, self.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16,
                    pc.as_ptr() as *const c_void,
                );
                let gx = ((n + 255) / 256).max(1);
                let gy = (mpad / 64).max(1);
                (self.api.vkCmdDispatch)(self.cmd, (gx * gy) as u32, 1, 1);
                check((self.api.vkEndCommandBuffer)(self.cmd), "vkEndCommandBuffer")?;
                let si = VkSubmitInfo {
                    s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                    p_next: ptr::null(),
                    wait_semaphore_count: 0,
                    p_wait_semaphores: ptr::null(),
                    p_wait_dst_stage_mask: ptr::null(),
                    command_buffer_count: 1,
                    p_command_buffers: &self.cmd,
                    signal_semaphore_count: 0,
                    p_signal_semaphores: ptr::null(),
                };
                check((self.api.vkQueueSubmit)(self.queue, 1, &si, ptr::null_mut()), "vkQueueSubmit")?;
                check((self.api.vkQueueWaitIdle)(self.queue), "vkQueueWaitIdle")?;
            }
            self.prof_submit_ns += t2.elapsed().as_nanos();
            self.prof_calls += 1;
            let t3 = std::time::Instant::now();
            unsafe {
                let src = self.y_ptr as *const f32;
                let dst = out.add(done * n);
                let scales = self.s_ptr as *const f32;
                for r in 0..mc {
                    let sr = src.add(r * n);
                    let dr = dst.add(r * n);
                    for c in 0..n {
                        *dr.add(c) = *sr.add(c) * *scales.add(c);
                    }
                }
            }
            self.prof_out_ns += t3.elapsed().as_nanos();
            done += mc;
        }
        Ok(())
    }

    fn write_job_table(&mut self, total_blocks: &mut u32) -> u32 {
        let n = self.layouts.len();
        unsafe {
            let jd = self.j_ptr as *mut u32;
            for (i, l) in self.layouts.iter().enumerate() {
                let b = i * 8;
                *jd.add(b) = l.m as u32;
                *jd.add(b + 1) = l.n as u32;
                *jd.add(b + 2) = l.k as u32;
                *jd.add(b + 3) = l.row_bytes as u32;
                *jd.add(b + 4) = l.w_off as u32;
                *jd.add(b + 5) = (l.s_off / 4) as u32;
                *jd.add(b + 6) = (l.x_off / 2) as u32;
                *jd.add(b + 7) = (l.y_off / 4) as u32;
            }
        }
        *total_blocks = self
            .layouts
            .iter()
            .map(|l| ((l.n as u32 + 255) / 256) * ((l.mpad as u32) / 64))
            .sum();
        n as u32
    }

    /// Dispatch a batch of cooperative-matrix GEMMs in ONE Vulkan submission.
    /// Caller must provide `out_flat` long enough for every job's
    /// `out_off + m * n` f32 outputs.
    pub fn run_batch(&mut self, jobs: &[IgpuJob], out_flat: &mut [f32]) -> Result<(), String> {
        if jobs.is_empty() {
            return Ok(());
        }
        if jobs.len() > MAX_SETS {
            return Err(format!("too many jobs in one batch: {} > {}", jobs.len(), MAX_SETS));
        }
        self.layouts.clear();
        let mut w_off = 0usize;
        let mut s_off = 0usize;
        let mut x_off = 0usize;
        let mut y_off = 0usize;
        for j in jobs {
            if j.m == 0 || j.k == 0 || j.n == 0 {
                return Err("zero-dimension GEMM job".to_string());
            }
            if j.k % 32 != 0 {
                return Err(format!("K must be a multiple of 32, got {}", j.k));
            }
            let out_need = j.out_off + j.m * j.n;
            if out_need > out_flat.len() {
                return Err(format!("output slice too short: need {out_need}, have {}", out_flat.len()));
            }
            let mpad = (j.m + 63) & !63;
            let rb = row_stride(j.is_i4, j.k);
            let w_len = j.n * rb;
            let s_len = j.n * 4;
            let x_len = mpad * j.k * 2;
            let y_len = mpad * j.n * 4;
            w_off = align_up(w_off);
            s_off = align_up(s_off);
            x_off = align_up(x_off);
            y_off = align_up(y_off);
            if w_off + w_len > W_BUF_BYTES {
                return Err(format!("W buffer overflow: {} + {} > {}", w_off, w_len, W_BUF_BYTES));
            }
            if s_off + s_len > S_BUF_BYTES {
                return Err(format!("S buffer overflow: {} + {} > {}", s_off, s_len, S_BUF_BYTES));
            }
            if x_off + x_len > X_BUF_BYTES {
                return Err(format!("X buffer overflow: {} + {} > {}", x_off, x_len, X_BUF_BYTES));
            }
            if y_off + y_len > Y_BUF_BYTES {
                return Err(format!("Y buffer overflow: {} + {} > {}", y_off, y_len, Y_BUF_BYTES));
            }
            self.layouts.push(LayoutJob {
                k: j.k,
                x_off,
                w_off,
                s_off,
                y_off,
                x_len,
                w_len,
                s_len,
                y_len,
                m: j.m,
                mpad,
                n: j.n,
                is_i4: j.is_i4,
                row_bytes: rb,
            });
            w_off += w_len;
            s_off += s_len;
            x_off += x_len;
            y_off += y_len;
        }
        // Stage KG weight bytes, scales, and f16 activations into UMA.
        let t_prof0 = std::time::Instant::now();
        self.copies.clear();
        let mut total_bytes = 0usize;
        unsafe {
            for (j, l) in jobs.iter().zip(self.layouts.iter()) {
                Self::push_copy(&mut self.copies, j.w, self.w_ptr.add(l.w_off), l.w_len);
                let s_dst = self.s_ptr.add(l.s_off) as *mut f32;
                if j.scales_f32 {
                    ptr::copy_nonoverlapping(j.scales as *const f32, s_dst, l.n);
                } else {
                    for r in 0..l.n {
                        let v = ptr::read_unaligned(j.scales.add(r * 16 + 8) as *const f32);
                        *s_dst.add(r) = v;
                    }
                }
                let x_src = j.x as *const u8;
                let x_dst = self.x_ptr.add(l.x_off);
                let real_bytes = l.m * j.k * 2;
                Self::push_copy(&mut self.copies, x_src, x_dst, real_bytes);
                let pad_bytes = (l.mpad - l.m) * j.k * 2;
                if pad_bytes > 0 {
                    self.copies.push((0, x_dst.add(real_bytes) as usize, pad_bytes));
                }
                total_bytes += l.w_len + l.x_len;
            }
        }
        self.apply_copies(total_bytes);
        self.prof_stage_ns += t_prof0.elapsed().as_nanos();
        for l in &self.layouts {
            self.prof_bytes += (l.w_len + l.s_len + l.x_len) as u64;
        }
        let t_prof1 = std::time::Instant::now();
        self.ensure_descriptors();
        self.prof_desc_ns += t_prof1.elapsed().as_nanos();
        let t_prof2 = std::time::Instant::now();
        // Record command buffer with all dispatches.
        unsafe {
            check(
                (self.api.vkResetCommandBuffer)(self.cmd, 0),
                "vkResetCommandBuffer",
            )?;
            let bi = VkCommandBufferBeginInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: ptr::null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                p_inheritance_info: ptr::null(),
            };
            check((self.api.vkBeginCommandBuffer)(self.cmd, &bi), "vkBeginCommandBuffer")?;
            // All jobs in a batched submission share one quant pipeline.
            let is_i4 = self.layouts[0].is_i4;
            if self.layouts.iter().any(|l| l.is_i4 != is_i4) {
                return Err("mixed I4/I8 jobs in one batch".to_string());
            }
            let set = self.sets[0];
            (self.api.vkCmdBindDescriptorSets)(
                self.cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.pl,
                0,
                1,
                &set,
                0,
                ptr::null(),
            );
            let pipe = if is_i4 { self.pipe_i4 } else { self.pipe_i8 };
            (self.api.vkCmdBindPipeline)(self.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            let mut total_blocks = 0u32;
            let job_count = self.write_job_table(&mut total_blocks);
            let pc: [u32; 4] = [job_count, 0, 0, 0];
            (self.api.vkCmdPushConstants)(
                self.cmd,
                self.pl,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                16,
                pc.as_ptr() as *const c_void,
            );
            (self.api.vkCmdDispatch)(self.cmd, total_blocks.max(1), 1, 1);
            check((self.api.vkEndCommandBuffer)(self.cmd), "vkEndCommandBuffer")?;
            let si = VkSubmitInfo {
                s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                p_next: ptr::null(),
                wait_semaphore_count: 0,
                p_wait_semaphores: ptr::null(),
                p_wait_dst_stage_mask: ptr::null(),
                command_buffer_count: 1,
                p_command_buffers: &self.cmd,
                signal_semaphore_count: 0,
                p_signal_semaphores: ptr::null(),
            };
            check((self.api.vkQueueSubmit)(self.queue, 1, &si, ptr::null_mut()), "vkQueueSubmit")?;
            check((self.api.vkQueueWaitIdle)(self.queue), "vkQueueWaitIdle")?;
        }
        self.prof_submit_ns += t_prof2.elapsed().as_nanos();
        self.prof_calls += 1;
        let t_prof3 = std::time::Instant::now();
        // Copy Y rows back to caller (host-coherent UMA).
        unsafe {
            for (j, l) in jobs.iter().zip(self.layouts.iter()) {
                let src = self.y_ptr.add(l.y_off) as *const f32;
                let dst = out_flat.as_mut_ptr().add(j.out_off);
                let scales = self.s_ptr.add(l.s_off) as *const f32;
                for r in 0..j.m {
                    let sr = src.add(r * j.n);
                    let dr = dst.add(r * j.n);
                    for c in 0..j.n {
                        *dr.add(c) = *sr.add(c) * *scales.add(c);
                    }
                }
            }
        }
        self.prof_out_ns += t_prof3.elapsed().as_nanos();
        Ok(())
    }

    /// Single-GEMM convenience wrapper: `out_f32 = X_f16 @ dequant(W_i4)^T`.
    pub fn gemm_i4(
        &mut self,
        x_f16: &[u16],
        w_kg_i4: &[u8],
        scales_f32: &[f32],
        out_f32: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), String> {
        self.gemm_one(true, x_f16, w_kg_i4, scales_f32, out_f32, m, k, n)
    }

    /// Single-GEMM convenience wrapper: `out_f32 = X_f16 @ dequant(W_i8)^T`.
    pub fn gemm_i8(
        &mut self,
        x_f16: &[u16],
        w_kg_i8: &[u8],
        scales_f32: &[f32],
        out_f32: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), String> {
        self.gemm_one(false, x_f16, w_kg_i8, scales_f32, out_f32, m, k, n)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_one(
        &mut self,
        is_i4: bool,
        x_f16: &[u16],
        w: &[u8],
        scales: &[f32],
        out_f32: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), String> {
        let rb = row_stride(is_i4, k);
        if x_f16.len() < m * k {
            return Err("X too short".to_string());
        }
        if w.len() < n * rb {
            return Err("W too short".to_string());
        }
        if scales.len() < n {
            return Err("scales too short".to_string());
        }
        if out_f32.len() < m * n {
            return Err("out too short".to_string());
        }
        let job = IgpuJob {
            is_i4,
            x: x_f16.as_ptr(),
            w: w.as_ptr(),
            scales: scales.as_ptr() as *const u8,
            scales_f32: true,
            m,
            k,
            n,
            out_off: 0,
        };
        self.run_batch(&[job], out_f32)
    }
}

impl Drop for IgpuPrefill {
    fn drop(&mut self) {
        if std::env::var_os("NEMOTRON_IGPU_PROF").is_some() {
            eprintln!(
                "[igpu prof] calls={} stage={:.1}ms ({:.2} GB/s) desc={:.1}ms submit={:.1}ms out={:.1}ms",
                self.prof_calls,
                self.prof_stage_ns as f64 / 1e6,
                self.prof_bytes as f64 / (self.prof_stage_ns as f64 * 1e-9).max(1e-9) / 1e9,
                self.prof_desc_ns as f64 / 1e6,
                self.prof_submit_ns as f64 / 1e6,
                self.prof_out_ns as f64 / 1e6,
            );
        }
        unsafe {
            (self.api.vkQueueWaitIdle)(self.queue);
            (self.api.vkDeviceWaitIdle)(self.device);
            for &(buf, mem) in &self.memories {
                (self.api.vkUnmapMemory)(self.device, mem);
                (self.api.vkDestroyBuffer)(self.device, buf, ptr::null());
                (self.api.vkFreeMemory)(self.device, mem, ptr::null());
            }
            (self.api.vkDestroyCommandPool)(self.device, self.cmd_pool, ptr::null());
            (self.api.vkDestroyDescriptorPool)(self.device, self.dpool, ptr::null());
            (self.api.vkDestroyPipeline)(self.device, self.pipe_i4, ptr::null());
            (self.api.vkDestroyPipeline)(self.device, self.pipe_i8, ptr::null());
            (self.api.vkDestroyPipelineLayout)(self.device, self.pl, ptr::null());
            (self.api.vkDestroyDescriptorSetLayout)(self.device, self.dsl, ptr::null());
            (self.api.vkDestroyDevice)(self.device, ptr::null());
            (self.api.vkDestroyInstance)(self.instance, ptr::null());
            libc::dlclose(self.lib);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kg::{decode_i4_set, kg_set_stride};

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for i in 0..a.len().min(b.len()) {
            let x = a[i] as f64;
            let y = b[i] as f64;
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        dot / (na.sqrt() * nb.sqrt())
    }

    #[test]
    fn gemm_chunked_table_scales_parity() {
        let mut igpu = match IgpuPrefill::new() {
            Ok(g) => g,
            Err(e) => { println!("skip {e}"); return; }
        };
        let (m, k, n) = (130usize, 128usize, 256usize);
        let mut x_f32 = vec![0f32; m * k];
        let mut seed = 0xABCDEF12u64;
        for v in x_f32.iter_mut() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = ((seed >> 33) as f32 / (1u32 << 31) as f32 - 0.5) * 2.0;
        }
        let mut x_f16 = vec![0u16; m * k];
        crate::cpu_ops::f32_to_f16_slice(&x_f32, &mut x_f16);
        crate::cpu_ops::f16_to_f32_slice(&x_f16, &mut x_f32);
        for &is_i4 in &[true, false] {
            let rb = if is_i4 { ((k + 1) / 2 + 15) & !15 } else { (k + 15) & !15 };
            let mut w = vec![0u8; n * rb];
            let mut sc = vec![0f32; n];
            let mut sc_table = vec![0u8; n * 16];
            for r in 0..n {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                sc[r] = 0.01 + ((seed >> 40) as f32 / 16777216.0) * 0.03;
                sc_table[r * 16 + 8..r * 16 + 12].copy_from_slice(&sc[r].to_le_bytes());
                for kk in 0..k {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let code: u8 = if is_i4 {
                        (((seed >> 32) & 0xF) as i8 - 8) as u8 & 0xF
                    } else {
                        ((seed >> 32) & 0xFF) as u8
                    };
                    if is_i4 {
                        let byte = &mut w[r * rb + kk / 2];
                        if kk % 2 == 0 { *byte |= code; } else { *byte |= code << 4; }
                    } else {
                        w[r * rb + kk] = code;
                    }
                }
            }
            let mut refv = vec![0f32; m * n];
            for r in 0..n {
                for i in 0..m {
                    let mut acc = 0f32;
                    for kk in 0..k {
                        let q = if is_i4 {
                            let byte = w[r * rb + kk / 2];
                            let nib = if kk % 2 == 0 { byte & 0xF } else { byte >> 4 };
                            if nib >= 8 { nib as i8 - 16 } else { nib as i8 }
                        } else { w[r * rb + kk] as i8 };
                        acc += x_f32[i * k + kk] * (q as f32 * sc[r]);
                    }
                    refv[i * n + r] = acc;
                }
            }
            let mut gpu = vec![0f32; m * n];
            igpu.gemm_chunked(
                is_i4,
                x_f16.as_ptr(),
                w.as_ptr(),
                sc_table.as_ptr(),
                false,
                m,
                k,
                n,
                64,
                gpu.as_mut_ptr(),
            ).unwrap();
            let c = cosine(&gpu, &refv);
            assert!(c >= 0.9999, "chunked {} cos {c}", if is_i4 { "I4" } else { "I8" });
            println!("chunked {} cos={c:.9}", if is_i4 { "I4" } else { "I8" });
        }
    }

    #[test]
    fn gemm_i4_i8_parity_vs_cpu_fp32() {
        let mut igpu = match IgpuPrefill::new() {
            Ok(g) => g,
            Err(e) => {
                println!("igpu unavailable, skipping parity test: {e}");
                return;
            }
        };
        // Small real-dimension test: M=64, K=2688, N=256 exercises tail N + full K loop.
        let (m, k, n) = (64usize, 2688usize, 256usize);
        let mut x_f32 = vec![0f32; m * k];
        let mut seed = 0x1234_5678u64;
        for v in x_f32.iter_mut() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = ((seed >> 33) as f32 / (1u32 << 31) as f32 - 0.5) * 2.0;
        }
        let mut x_f16 = vec![0u16; m * k];
        crate::cpu_ops::f32_to_f16_slice(&x_f32, &mut x_f16);
        crate::cpu_ops::f16_to_f32_slice(&x_f16, &mut x_f32);

        // --- I4 ---
        let rb4 = kg_set_stride(k);
        let mut w4 = vec![0u8; n * rb4];
        let mut sc4 = vec![0f32; n];
        for r in 0..n {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            sc4[r] = 0.01 + ((seed >> 40) as f32 / 16777216.0) * 0.03;
            for kk in 0..k {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let code = ((seed >> 32) & 0xF) as i8 - 8;
                let byte = &mut w4[r * rb4 + kk / 2];
                let nib = (code & 0xF) as u8;
                if kk % 2 == 0 {
                    *byte |= nib;
                } else {
                    *byte |= nib << 4;
                }
            }
        }
        let mut gpu4 = vec![0f32; m * n];
        igpu.gemm_i4(&x_f16, &w4, &sc4, &mut gpu4, m, k, n).unwrap();
        let mut ref4 = vec![0f32; m * n];
        for r in 0..n {
            let codes = decode_i4_set(&w4[r * rb4..(r + 1) * rb4], k);
            for i in 0..m {
                let mut acc = 0f32;
                for kk in 0..k {
                    acc += x_f32[i * k + kk] * (codes[kk] as f32 * sc4[r]);
                }
                ref4[i * n + r] = acc;
            }
        }
        let c4 = cosine(&gpu4, &ref4);
        assert!(c4 >= 0.9999, "iGPU I4 cos_sim {c4} < 0.9999");

        // --- I8 ---
        let rb8 = (k + 15) & !15;
        let mut w8 = vec![0u8; n * rb8];
        let mut sc8 = vec![0f32; n];
        for r in 0..n {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            sc8[r] = 0.005 + ((seed >> 40) as f32 / 16777216.0) * 0.02;
            for kk in 0..k {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let code = (((seed >> 32) & 0xFF) as i32 - 128) as i8;
                w8[r * rb8 + kk] = code as u8;
            }
        }
        let mut gpu8 = vec![0f32; m * n];
        igpu.gemm_i8(&x_f16, &w8, &sc8, &mut gpu8, m, k, n).unwrap();
        let mut ref8 = vec![0f32; m * n];
        for r in 0..n {
            for i in 0..m {
                let mut acc = 0f32;
                for kk in 0..k {
                    let code = w8[r * rb8 + kk] as i8 as f32 * sc8[r];
                    acc += x_f32[i * k + kk] * code;
                }
                ref8[i * n + r] = acc;
            }
        }
        let c8 = cosine(&gpu8, &ref8);
        assert!(c8 >= 0.9999, "iGPU I8 cos_sim {c8} < 0.9999");
        println!("igpu parity I4 cos={c4:.9} I8 cos={c8:.9}");
    }
}
