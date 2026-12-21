//! `.nnpu` binary format for Nemotron Cascade-3 on the Intel NPU 4.
//!
//! Layout (all little-endian):
//!
//! * 4096-byte header:
//!   `magic[8] = b"NNPU\0\0\0\x01"`, `version: u32 = 1`,
//!   `header_size: u32 = 4096`, `tensor_count: u32`,
//!   `desc_size: u32 = 128`, `data_start: u64`.
//! * Fixed 128-byte tensor descriptor table starting at offset 4096:
//!   `name[64]`, `kind: u32`, `rows: u32`, `cols: u32`, `n_experts: u32`,
//!   `data_off: u64`, `data_len: u64`, `scale_off: u64`, `scale_len: u64`,
//!   `expert_data_stride: u64`, `expert_scale_stride: u64`.
//! * Tensor data blobs, each 4096-byte aligned. KG/I8 tensors store packed
//!   codes (`KG_I4`: 4-bit nibbles, even channel low nibble; `KG_I8`: signed
//!   bytes) and separate `f32` per-output-channel scales. Runtime builds
//!   16-byte KG table entries on the fly from `(codes, scale)`.
//! * Expert tensors (`n_experts > 1`) store each expert contiguously at
//!   64-byte-aligned `expert_data_stride` / `expert_scale_stride`.

use crate::kg::{align_up, Quant};
use std::ffi::CString;
use std::fs::File;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::ptr;
use std::sync::Mutex;

/// 16 MiB 4 KiB-aligned bounce buffer for O_DIRECT startup weight paging.
pub const DIRECT_BOUNCE_BYTES: usize = 16 * 1024 * 1024;
const DIRECT_PAGE: usize = 4096;

fn is_einval_or_enotsup(e: &io::Error) -> bool {
    matches!(e.raw_os_error(), Some(libc::EINVAL) | Some(libc::ENOTSUP))
}

struct DirectBuf {
    ptr: *mut u8,
    len: usize,
}

impl DirectBuf {
    fn new(len: usize) -> io::Result<Self> {
        let mut ptr: *mut libc::c_void = ptr::null_mut();
        let rc = unsafe { libc::posix_memalign(&mut ptr, DIRECT_PAGE, len) };
        if rc != 0 || ptr.is_null() {
            return Err(io::Error::new(io::ErrorKind::OutOfMemory, "posix_memalign failed"));
        }
        Ok(Self { ptr: ptr as *mut u8, len })
    }
    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for DirectBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { libc::free(self.ptr as *mut libc::c_void) };
        }
    }
}

unsafe impl Send for DirectBuf {}

pub const MAGIC: [u8; 8] = *b"NNPU\0\0\0\x01";
pub const VERSION: u32 = 1;
pub const HEADER_SIZE: usize = 4096;
pub const DESC_SIZE: usize = 128;
pub const TENSOR_ALIGN: u64 = 4096;
pub const NAME_MAX: usize = 64;
pub const KIND_FLAG_H64_SIGNED: u32 = 0x8000_0000;
pub const H64_BLOCK: usize = 64;

/// Deterministic signed-H64 seed for a tensor name (matches repack/runtime).
/// Existing v1 files with no flag never consult this.
pub fn h64_seed_for_tensor(name: &str) -> u64 {
    if name == "output.weight" || name == "output" {
        return 0x7777_ABCD_1234_5678;
    }
    let mut layer: Option<usize> = None;
    if let Some(rest) = name.strip_prefix("blk.") {
        if let Some((idx, _)) = rest.split_once('.') {
            layer = idx.parse::<usize>().ok();
        }
    }
    let base = match layer {
        Some(i) => 0xA5A5_A5A5_0000_0000u64
            ^ ((i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        None => 0xA5A5_A5A5_0000_0000u64,
    };
    let role = if name.ends_with("ssm_in.weight")
        || name.ends_with("attn_qkv")
        || name.ends_with("ffn_up_exps.weight")
        || name.ends_with("ffn_up_shexp.weight")
    {
        0x1111u64
    } else if name.ends_with("ssm_out.weight") || name.ends_with("attn_output.weight") {
        0x2222u64
    } else if name.ends_with("ffn_down_exps.weight") {
        0x3333u64
    } else if name.ends_with("ffn_down_shexp.weight") {
        0x4444u64
    } else {
        0u64
    };
    base ^ role
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
#[allow(non_camel_case_types)]
pub enum TensorKind {
    F32 = 0,
    I8_EMBD = 1,
    KG_I8 = 2,
    KG_I4 = 3,
}

impl TensorKind {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v & !KIND_FLAG_H64_SIGNED {
            0 => Some(Self::F32),
            1 => Some(Self::I8_EMBD),
            2 => Some(Self::KG_I8),
            3 => Some(Self::KG_I4),
            _ => None,
        }
    }

    pub fn quant(self) -> Option<Quant> {
        match self {
            Self::KG_I8 | Self::I8_EMBD => Some(Quant::I8),
            Self::KG_I4 => Some(Quant::I4),
            Self::F32 => None,
        }
    }

    /// Packed bytes per row for one output channel.
    pub fn row_bytes(self, cols: usize) -> usize {
        match self {
            Self::F32 => cols * 4,
            Self::I8_EMBD => align_up(cols, 16),
            Self::KG_I8 => Quant::I8.stride(cols),
            Self::KG_I4 => Quant::I4.stride(cols),
        }
    }

    /// Scale bytes per row (one f32 per output channel).
    pub fn scale_bytes(self) -> usize {
        match self {
            Self::F32 => 0,
            _ => 4,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorDesc {
    pub name: String,
    pub kind: TensorKind,
    /// Per-expert output channels (rows, N).
    pub rows: u32,
    /// Input channels (cols, K).
    pub cols: u32,
    pub n_experts: u32,
    /// Absolute file offset of packed data.
    pub data_off: u64,
    /// Total data bytes in this tensor's blob.
    pub data_len: u64,
    /// Absolute file offset of f32 scales (0 if none).
    pub scale_off: u64,
    /// Total scale bytes in this tensor's blob.
    pub scale_len: u64,
    pub expert_data_stride: u64,
    pub expert_scale_stride: u64,
    /// Signed block-64 Walsh-Hadamard transform applied offline to this
    /// tensor's I4 weights (backward-compatible flag in descriptor kind word).
    pub h64_signed: bool,
}

impl TensorDesc {
    /// Build a descriptor with lengths and expert strides filled in
    /// (`data_off`/`scale_off` are set later by [`assign_offsets`]).
    pub fn new(name: &str, kind: TensorKind, rows: u32, cols: u32, n_experts: u32) -> Self {
        assert!(!name.is_empty() && name.len() <= NAME_MAX, "bad tensor name");
        assert!(rows > 0 && cols > 0 && n_experts > 0);
        let row_b = kind.row_bytes(cols as usize);
        let row_s = kind.scale_bytes();
        let per_expert_data = rows as usize * row_b;
        let per_expert_scale = rows as usize * row_s;
        let expert_data_stride = align_up(per_expert_data, 64);
        let expert_scale_stride = if row_s == 0 {
            0
        } else {
            align_up(per_expert_scale, 64)
        };
        let (data_len, scale_len) = if n_experts > 1 {
            (
                n_experts as usize * expert_data_stride,
                if row_s == 0 {
                    0
                } else {
                    n_experts as usize * expert_scale_stride
                },
            )
        } else {
            (per_expert_data, per_expert_scale)
        };
        Self {
            name: name.to_string(),
            kind,
            rows,
            cols,
            n_experts,
            data_off: 0,
            data_len: data_len as u64,
            scale_off: 0,
            scale_len: scale_len as u64,
            expert_data_stride: expert_data_stride as u64,
            expert_scale_stride: expert_scale_stride as u64,
            h64_signed: false,
        }
    }

    pub fn quant(&self) -> Option<Quant> {
        self.kind.quant()
    }

    /// Packed bytes per output row.
    pub fn row_stride(&self) -> usize {
        self.kind.row_bytes(self.cols as usize)
    }

    /// File offset of expert `e`'s data blob.
    pub fn expert_data_off(&self, e: u32) -> u64 {
        self.data_off + e as u64 * self.expert_data_stride
    }

    /// File offset of expert `e`'s scale blob.
    pub fn expert_scale_off(&self, e: u32) -> u64 {
        self.scale_off + e as u64 * self.expert_scale_stride
    }

    /// Total data + scales bytes if packed into a single contiguous buffer.
    pub fn packed_blob_len(&self) -> usize {
        self.data_len as usize + self.scale_len as usize
    }

    fn encode(&self, out: &mut [u8]) {
        debug_assert_eq!(out.len(), DESC_SIZE);
        out.fill(0);
        let nb = self.name.len();
        out[..nb].copy_from_slice(self.name.as_bytes());
        let kind_word = (self.kind as u32)
            | if self.h64_signed { KIND_FLAG_H64_SIGNED } else { 0 };
        out[64..68].copy_from_slice(&kind_word.to_le_bytes());
        out[68..72].copy_from_slice(&self.rows.to_le_bytes());
        out[72..76].copy_from_slice(&self.cols.to_le_bytes());
        out[76..80].copy_from_slice(&self.n_experts.to_le_bytes());
        out[80..88].copy_from_slice(&self.data_off.to_le_bytes());
        out[88..96].copy_from_slice(&self.data_len.to_le_bytes());
        out[96..104].copy_from_slice(&self.scale_off.to_le_bytes());
        out[104..112].copy_from_slice(&self.scale_len.to_le_bytes());
        out[112..120].copy_from_slice(&self.expert_data_stride.to_le_bytes());
        out[120..128].copy_from_slice(&self.expert_scale_stride.to_le_bytes());
    }

    fn decode(raw: &[u8]) -> io::Result<Self> {
        if raw.len() != DESC_SIZE {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "short descriptor"));
        }
        let name_bytes = &raw[..NAME_MAX];
        let end = name_bytes.iter().position(|&b| b == 0).unwrap_or(NAME_MAX);
        let name = std::str::from_utf8(&name_bytes[..end])
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad tensor name"))?
            .to_string();
        let u32_at = |o: usize| -> u32 {
            u32::from_le_bytes(raw[o..o + 4].try_into().unwrap())
        };
        let u64_at = |o: usize| -> u64 {
            u64::from_le_bytes(raw[o..o + 8].try_into().unwrap())
        };
        let kind_word = u32_at(64);
        let h64_signed = (kind_word & KIND_FLAG_H64_SIGNED) != 0;
        let kind = TensorKind::from_u32(kind_word)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "bad tensor kind"))?;
        Ok(Self {
            name,
            kind,
            rows: u32_at(68),
            cols: u32_at(72),
            n_experts: u32_at(76),
            data_off: u64_at(80),
            data_len: u64_at(88),
            scale_off: u64_at(96),
            scale_len: u64_at(104),
            expert_data_stride: u64_at(112),
            expert_scale_stride: u64_at(120),
            h64_signed,
        })
    }
}

fn align_up_u64(v: u64, a: u64) -> u64 {
    (v + a - 1) / a * a
}

/// Assign 4096-byte-aligned data/scales offsets sequentially.
/// Returns the total file length required.
pub fn assign_offsets(descs: &mut [TensorDesc]) -> u64 {
    let mut cur = align_up_u64(
        HEADER_SIZE as u64 + descs.len() as u64 * DESC_SIZE as u64,
        TENSOR_ALIGN,
    );
    for d in descs.iter_mut() {
        d.data_off = cur;
        cur += d.data_len;
        if d.scale_len > 0 {
            d.scale_off = align_up_u64(cur, TENSOR_ALIGN);
            cur = d.scale_off + d.scale_len;
        } else {
            d.scale_off = 0;
        }
    }
    cur
}

/// Encode the 4096-byte header plus descriptor table.
pub fn encode_header(descs: &[TensorDesc]) -> Vec<u8> {
    let mut out = vec![0u8; HEADER_SIZE + descs.len() * DESC_SIZE];
    out[0..8].copy_from_slice(&MAGIC);
    out[8..12].copy_from_slice(&VERSION.to_le_bytes());
    out[12..16].copy_from_slice(&(HEADER_SIZE as u32).to_le_bytes());
    out[16..20].copy_from_slice(&(descs.len() as u32).to_le_bytes());
    out[20..24].copy_from_slice(&(DESC_SIZE as u32).to_le_bytes());
    let data_start = align_up_u64(out.len() as u64, TENSOR_ALIGN);
    out[24..32].copy_from_slice(&data_start.to_le_bytes());
    for (i, d) in descs.iter().enumerate() {
        let off = HEADER_SIZE + i * DESC_SIZE;
        d.encode(&mut out[off..off + DESC_SIZE]);
    }
    out
}

/// Create `path` (truncated), write the header/descriptor table, and
/// pre-size the file to `total_len`. Data blobs can then be written with
/// `FileExt::write_all_at`.
pub fn create_with_header(path: &Path, descs: &[TensorDesc], total_len: u64) -> io::Result<File> {
    let file = File::create(path)?;
    file.set_len(total_len)?;
    let header = encode_header(descs);
    file.write_all_at(&header, 0)?;
    Ok(file)
}

/// Memory-mapped read-only `.nnpu` file with O_DIRECT streaming reads.
pub struct NnpuFile {
    file: File,
    direct_fd: Option<libc::c_int>,
    bounce: Mutex<DirectBuf>,
    ptr: *const u8,
    len: usize,
    data_start: u64,
    descs: Vec<TensorDesc>,
}

// The mapping is immutable read-only data.
unsafe impl Send for NnpuFile {}
unsafe impl Sync for NnpuFile {}

impl NnpuFile {
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if len < HEADER_SIZE {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "file too small"));
        }
        let ptr = unsafe {
            libc::mmap(
                ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                std::os::unix::io::AsRawFd::as_raw_fd(&file),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let ptr = ptr as *const u8;
        let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
        if bytes[0..8] != MAGIC {
            unsafe { libc::munmap(ptr as *mut libc::c_void, len) };
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad nnpu magic"));
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let header_size = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let count = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        let desc_size = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
        let data_start = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
        if version != VERSION
            || header_size != HEADER_SIZE
            || desc_size != DESC_SIZE
            || HEADER_SIZE + count * DESC_SIZE > len
        {
            unsafe { libc::munmap(ptr as *mut libc::c_void, len) };
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad nnpu header"));
        }
        let mut descs = Vec::with_capacity(count);
        for i in 0..count {
            let off = HEADER_SIZE + i * DESC_SIZE;
            let d = match TensorDesc::decode(&bytes[off..off + DESC_SIZE]) {
                Ok(d) => d,
                Err(e) => {
                    unsafe { libc::munmap(ptr as *mut libc::c_void, len) };
                    return Err(e);
                }
            };
            if d.data_off + d.data_len > len as u64
                || d.scale_len > 0 && d.scale_off + d.scale_len > len as u64
                || d.data_off < data_start
            {
                unsafe { libc::munmap(ptr as *mut libc::c_void, len) };
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "tensor descriptor out of bounds",
                ));
            }
            descs.push(d);
        }
        // Try to open a separate O_DIRECT descriptor for streaming data
        // copies without polluting the Linux page cache on the 15 GiB pack.
        let direct_fd = CString::new(path.as_os_str().as_bytes())
            .ok()
            .and_then(|cpath| {
                let fd = unsafe {
                    libc::open(
                        cpath.as_ptr(),
                        libc::O_RDONLY | libc::O_CLOEXEC | libc::O_DIRECT,
                    )
                };
                if fd >= 0 { Some(fd) } else { None }
            });
        let bounce = match DirectBuf::new(DIRECT_BOUNCE_BYTES) {
            Ok(b) => b,
            Err(_) => DirectBuf::new(DIRECT_PAGE).unwrap_or_else(|_| DirectBuf { ptr: ptr::null_mut(), len: 0 }),
        };
        let direct_fd = if bounce.len >= DIRECT_PAGE { direct_fd } else { None };
        Ok(Self {
            file,
            direct_fd,
            bounce: Mutex::new(bounce),
            ptr,
            len,
            data_start,
            descs,
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn data_start(&self) -> u64 {
        self.data_start
    }

    pub fn tensors(&self) -> &[TensorDesc] {
        &self.descs
    }

    pub fn find(&self, name: &str) -> Option<&TensorDesc> {
        if let Some(d) = self.descs.iter().find(|d| d.name == name) {
            return Some(d);
        }
        // Tolerate the optional `.weight` suffix on fused attention weights.
        if !name.ends_with(".weight") {
            let alt = format!("{name}.weight");
            return self.descs.iter().find(|d| d.name == alt);
        }
        let stripped = &name[..name.len() - ".weight".len()];
        self.descs.iter().find(|d| d.name == stripped)
    }

    pub fn tensor(&self, name: &str) -> io::Result<&TensorDesc> {
        self.find(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("missing tensor {name}")))
    }

    /// Read `[off, off+dst.len())` into `dst`, preferring a 16 MiB
    /// 4 KiB-aligned O_DIRECT `pread` bounce buffer. Falls back automatically
    /// to buffered `pread` when O_DIRECT is unsupported or on the unaligned
    /// tail of the file.
    pub fn read_range_into(&self, off: u64, dst: &mut [u8]) -> io::Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        if off.saturating_add(dst.len() as u64) > self.len as u64 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "nnpu read past EOF"));
        }
        if let Some(fd) = self.direct_fd {
            if let Ok(mut buf) = self.bounce.lock() {
                let mut done = 0usize;
                let mut usable = true;
                let direct_end = (self.len as u64) & !(DIRECT_PAGE as u64 - 1);
                while done < dst.len() {
                    let cur = off + done as u64;
                    if cur >= direct_end {
                        break;
                    }
                    let max_payload = buf.len.saturating_sub(2 * DIRECT_PAGE);
                    if max_payload == 0 {
                        usable = false;
                        break;
                    }
                    let want_payload = (dst.len() - done).min(max_payload);
                    let a_start = cur & !(DIRECT_PAGE as u64 - 1);
                    let desired_end = cur + want_payload as u64;
                    let a_end = ((desired_end + DIRECT_PAGE as u64 - 1)
                        & !(DIRECT_PAGE as u64 - 1))
                        .min(direct_end);
                    if a_end <= cur {
                        break;
                    }
                    let read_len = (a_end - a_start) as usize;
                    if read_len > buf.len {
                        usable = false;
                        break;
                    }
                    let ret = unsafe {
                        libc::pread(
                            fd,
                            buf.ptr as *mut libc::c_void,
                            read_len,
                            a_start as libc::off_t,
                        )
                    };
                    if ret < 0 {
                        let e = io::Error::last_os_error();
                        if is_einval_or_enotsup(&e) {
                            usable = false;
                            break;
                        }
                        if e.kind() == io::ErrorKind::Interrupted {
                            continue;
                        }
                        return Err(e);
                    }
                    let got = ret as usize;
                    if got == 0 {
                        break;
                    }
                    let src_lo = (cur - a_start) as usize;
                    if src_lo >= got {
                        break;
                    }
                    let take = (got - src_lo).min(dst.len() - done);
                    if take == 0 {
                        break;
                    }
                    let b = buf.as_mut_slice();
                    dst[done..done + take].copy_from_slice(&b[src_lo..src_lo + take]);
                    done += take;
                }
                if done == dst.len() {
                    return Ok(());
                }
                if !usable && done == 0 {
                    // O_DIRECT unsupported: buffered pread for the whole range.
                    return self.file.read_exact_at(dst, off);
                }
                if done > 0 {
                    return self.file.read_exact_at(&mut dst[done..], off + done as u64);
                }
            }
        }
        self.file.read_exact_at(dst, off)
    }

    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn direct_io_enabled(&self) -> bool {
        self.direct_fd.is_some()
    }

    fn slice_checked(&self, off: u64, len: usize) -> &[u8] {
        let start = off as usize;
        &self.as_bytes()[start..start + len]
    }

    /// Borrow a descriptor's packed data blob directly from the mapping.
    pub fn data(&self, desc: &TensorDesc) -> &[u8] {
        self.slice_checked(desc.data_off, desc.data_len as usize)
    }

    /// Borrow a descriptor's raw scale bytes.
    pub fn scale_bytes(&self, desc: &TensorDesc) -> &[u8] {
        if desc.scale_len == 0 {
            &[]
        } else {
            self.slice_checked(desc.scale_off, desc.scale_len as usize)
        }
    }

    /// Borrow f32 scales (valid because scale offsets are 4096-byte aligned
    /// and the file is mapped with at least page alignment).
    pub fn scales_f32(&self, desc: &TensorDesc) -> &[f32] {
        if desc.scale_len == 0 {
            return &[];
        }
        let raw = self.scale_bytes(desc);
        debug_assert!(raw.as_ptr() as usize % 4 == 0 && raw.len() % 4 == 0);
        unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const f32, raw.len() / 4) }
    }

    /// Raw scale value for `(expert, row)`.
    pub fn scale_at(&self, desc: &TensorDesc, expert: u32, row: u32) -> f32 {
        let raw = self.scale_bytes(desc);
        let off = (expert as usize * desc.expert_scale_stride as usize) + row as usize * 4;
        f32::from_le_bytes(raw[off..off + 4].try_into().unwrap())
    }

    /// Packed row bytes for `(expert, row)`.
    pub fn row_data(&self, desc: &TensorDesc, expert: u32, row: u32) -> &[u8] {
        let stride = desc.row_stride();
        let off = desc.expert_data_off(expert) as usize + row as usize * stride;
        let bytes = self.as_bytes();
        &bytes[off..off + stride]
    }

    /// Copy a tensor's data blob into an arbitrary slice (e.g. an NPU BO
    /// mmap) via O_DIRECT streaming reads. Returns an error if `dst` is small.
    pub fn copy_data_to(&self, desc: &TensorDesc, dst: &mut [u8]) -> io::Result<()> {
        let dlen = desc.data_len as usize;
        if dst.len() < dlen {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "dst slice too small"));
        }
        self.read_range_into(desc.data_off, &mut dst[..dlen])
    }

    /// Copy f32 scale bytes into `dst` via O_DIRECT streaming reads.
    pub fn copy_scales_to(&self, desc: &TensorDesc, dst: &mut [u8]) -> io::Result<()> {
        let slen = desc.scale_len as usize;
        if dst.len() < slen {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "dst slice too small"));
        }
        if slen == 0 {
            return Ok(());
        }
        self.read_range_into(desc.scale_off, &mut dst[..slen])
    }

    /// Stream data blob then scale blob into a single slice of at least
    /// `desc.packed_blob_len()` bytes.
    pub fn copy_tensor_to(&self, desc: &TensorDesc, dst: &mut [u8]) -> io::Result<()> {
        let dlen = desc.data_len as usize;
        let slen = desc.scale_len as usize;
        if dst.len() < dlen + slen {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "dst slice too small"));
        }
        self.read_range_into(desc.data_off, &mut dst[..dlen])?;
        if slen > 0 {
            self.read_range_into(desc.scale_off, &mut dst[dlen..dlen + slen])?;
        }
        Ok(())
    }

    /// Drop file-backed pages in `[off, off+len)` from this process's RSS.
    pub fn advise_range(&self, off: u64, len: usize) {
        if len == 0 {
            return;
        }
        let addr = self.ptr as usize + off as usize;
        let page = 4096usize;
        let start = addr & !(page - 1);
        let end = addr + len;
        if end > self.ptr as usize + self.len {
            return;
        }
        unsafe {
            let _ = libc::madvise(
                start as *mut libc::c_void,
                end - start,
                libc::MADV_DONTNEED,
            );
        }
    }

    /// Copy the whole file to `dst` via O_DIRECT streaming reads.
    pub fn copy_all_to(&self, dst: &mut [u8]) -> io::Result<usize> {
        let n = self.len.min(dst.len());
        self.read_range_into(0, &mut dst[..n])?;
        Ok(n)
    }
}

fn stream_copy(src: &[u8], dst: &mut [u8]) {
    const CHUNK: usize = 256 * 1024;
    let mut off = 0;
    while off < src.len() {
        let n = (src.len() - off).min(CHUNK);
        dst[off..off + n].copy_from_slice(&src[off..off + n]);
        off += n;
    }
}

impl Drop for NnpuFile {
    fn drop(&mut self) {
        if let Some(fd) = self.direct_fd.take() {
            unsafe {
                libc::close(fd);
            }
        }
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.len);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kg;

    #[test]
    fn descriptors_and_header_roundtrip() {
        let mut h64desc = TensorDesc::new("blk.0.ffn_up_exps.weight", TensorKind::KG_I4, 1856, 2688, 128);
        h64desc.h64_signed = true;
        let mut descs = vec![
            TensorDesc::new("output.weight", TensorKind::KG_I8, 131072, 2688, 1),
            h64desc,
            TensorDesc::new("token_embd.weight", TensorKind::I8_EMBD, 131072, 2688, 1),
            TensorDesc::new("blk.0.attn_norm.weight", TensorKind::F32, 1, 2688, 1),
        ];
        assert_eq!(descs[0].row_stride(), 2688);
        assert_eq!(descs[1].row_stride(), kg::kg_set_stride(2688));
        assert_eq!(descs[1].expert_data_stride, align_up(1856 * 1344, 64) as u64);
        assert_eq!(descs[1].expert_scale_stride, align_up(1856 * 4, 64) as u64);
        assert_eq!(descs[1].data_len, 128 * descs[1].expert_data_stride);
        let total = assign_offsets(&mut descs);
        let header = encode_header(&descs);
        assert_eq!(&header[0..8], &MAGIC);
        for (i, d) in descs.iter().enumerate() {
            let off = HEADER_SIZE + i * DESC_SIZE;
            let dec = TensorDesc::decode(&header[off..off + DESC_SIZE]).unwrap();
            assert_eq!(dec.name, d.name);
            assert_eq!(dec.kind, d.kind);
            assert_eq!(dec.h64_signed, d.h64_signed);
            assert_eq!(dec.rows, d.rows);
            assert_eq!(dec.cols, d.cols);
            assert_eq!(dec.n_experts, d.n_experts);
            assert_eq!(dec.data_off, d.data_off);
            assert_eq!(dec.scale_off, d.scale_off);
            assert_eq!(dec.data_off % TENSOR_ALIGN, 0);
            if dec.scale_len > 0 {
                assert_eq!(dec.scale_off % TENSOR_ALIGN, 0);
            }
        }
        let tmp = std::env::temp_dir().join(format!("nnpu_fmt_test_{}.nnpu", std::process::id()));
        {
            let f = create_with_header(&tmp, &descs, total).unwrap();
            // write a couple of bytes into the first data blob
            f.write_all_at(&[1u8, 2, 3, 4], descs[0].data_off).unwrap();
        }
        let m = NnpuFile::open(&tmp).unwrap();
        assert_eq!(m.tensors().len(), 4);
        assert_eq!(m.find("blk.0.attn_norm.weight").unwrap().kind, TensorKind::F32);
        assert_eq!(m.find("output").unwrap().name, "output.weight");
        let d = m.tensor("output.weight").unwrap();
        assert_eq!(d.data_len, 131072 * 2688);
        // Read a small F32 blob through copy_data_to.
        let f32d = m.tensor("blk.0.attn_norm.weight").unwrap();
        let mut buf = vec![0u8; f32d.data_len as usize];
        m.copy_data_to(f32d, &mut buf).unwrap();
        assert!(buf.iter().all(|&x| x == 0));
        let _ = d;
        let _ = std::fs::remove_file(&tmp);
    }
}
