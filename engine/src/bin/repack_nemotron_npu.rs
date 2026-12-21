//! Streaming multi-threaded GGUF v3 -> `.nnpu` repacker for Nemotron Cascade-3.
//!
//! Pure Rust (plus libc mmap/madvise), no external crates. Tensors are
//! repacked one at a time with parallel row workers and `pwrite`, so peak
//! RSS stays well below 2 GB.

use nemotron_npu::cpu_ops::{fwht64_signed_f32, h64_make_signs};
use nemotron_npu::kg::{self, Quant};
use nemotron_npu::nnpu_format::{
    assign_offsets, create_with_header, h64_seed_for_tensor, NnpuFile, TensorDesc, TensorKind,
};
use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::ptr;
use std::time::Instant;

// ---------------------------------------------------------------------------
// GGUF v3 reader
// ---------------------------------------------------------------------------

const GGUF_TYPE_F32: u32 = 0;
const GGUF_TYPE_F16: u32 = 1;
const GGUF_TYPE_Q8_0: u32 = 8;
const GGUF_TYPE_IQ4_NL: u32 = 20;

#[derive(Clone, Debug)]
struct GgufTensor {
    name: String,
    ty: u32,
    dims: Vec<u64>,
    offset: u64,
}

struct Gguf {
    _file: File,
    ptr: *const u8,
    len: usize,
    data_start: u64,
    tensors: Vec<GgufTensor>,
    by_name: HashMap<String, usize>,
}

unsafe impl Send for Gguf {}
unsafe impl Sync for Gguf {}

impl Gguf {
    fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if len < 32 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "gguf too small"));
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
        let res = Self::parse(file, ptr, len, bytes);
        if res.is_err() {
            unsafe { libc::munmap(ptr as *mut libc::c_void, len) };
        }
        res
    }

    fn parse(file: File, ptr: *const u8, len: usize, b: &[u8]) -> io::Result<Self> {
        if &b[0..4] != b"GGUF" {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not a GGUF file"));
        }
        let mut pos = 4usize;
        let version = rd_u32(b, &mut pos)?;
        if version != 3 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported GGUF version {version}"),
            ));
        }
        let n_tensors = rd_u64(b, &mut pos)? as usize;
        let n_kv = rd_u64(b, &mut pos)? as usize;
        let mut alignment = 32u64;
        for _ in 0..n_kv {
            let key = rd_str(b, &mut pos)?;
            let vty = rd_u32(b, &mut pos)?;
            if key == "general.alignment" && vty == 4 {
                alignment = rd_u32(b, &mut pos)? as u64;
            } else {
                skip_value(b, &mut pos, vty)?;
            }
        }
        let mut tensors = Vec::with_capacity(n_tensors);
        let mut by_name = HashMap::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = rd_str(b, &mut pos)?;
            let nd = rd_u32(b, &mut pos)? as usize;
            if !(1..=4).contains(&nd) {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "bad ndim"));
            }
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(rd_u64(b, &mut pos)?);
            }
            let ty = rd_u32(b, &mut pos)?;
            let offset = rd_u64(b, &mut pos)?;
            let idx = tensors.len();
            by_name.insert(name.clone(), idx);
            tensors.push(GgufTensor {
                name,
                ty,
                dims,
                offset,
            });
        }
        let data_start = gguf_align(pos as u64, alignment);
        // Validate tensor types and extents.
        for t in &tensors {
            let cols = t.dims[0] as usize;
            let rows = if t.dims.len() >= 2 { t.dims[1] as usize } else { 1 };
            let experts = if t.dims.len() >= 3 { t.dims[2] as usize } else { 1 };
            if t.dims.len() == 4 && t.dims[3] != 1 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unsupported 4D tensor {}", t.name),
                ));
            }
            let rb = gguf_row_bytes(t.ty, cols)?;
            let end = data_start
                .checked_add(t.offset)
                .and_then(|v| v.checked_add((rows * experts * rb) as u64))
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "tensor overflow"))?;
            if end > len as u64 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("tensor {} out of file bounds", t.name),
                ));
            }
        }
        Ok(Self {
            _file: file,
            ptr,
            len,
            data_start,
            tensors,
            by_name,
        })
    }

    fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    fn tensor_range(&self, idx: usize) -> (usize, usize) {
        let t = &self.tensors[idx];
        let cols = t.dims[0] as usize;
        let rows = if t.dims.len() >= 2 { t.dims[1] as usize } else { 1 };
        let experts = if t.dims.len() >= 3 { t.dims[2] as usize } else { 1 };
        let rb = gguf_row_bytes(t.ty, cols).unwrap();
        let off = self.data_start as usize + t.offset as usize;
        (off, rows * experts * rb)
    }

    fn advise_range(&self, off: usize, len: usize) {
        unsafe {
            advise_dontneed(self.ptr as usize + off, len);
        }
    }
}

impl Drop for Gguf {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.len);
        }
    }
}

fn gguf_align(v: u64, a: u64) -> u64 {
    if a == 0 {
        v
    } else {
        (v + a - 1) / a * a
    }
}

fn rd_u32(b: &[u8], pos: &mut usize) -> io::Result<u32> {
    if *pos + 4 > b.len() {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof"));
    }
    let v = u32::from_le_bytes(b[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    Ok(v)
}

fn rd_u64(b: &[u8], pos: &mut usize) -> io::Result<u64> {
    if *pos + 8 > b.len() {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof"));
    }
    let v = u64::from_le_bytes(b[*pos..*pos + 8].try_into().unwrap());
    *pos += 8;
    Ok(v)
}

fn rd_str(b: &[u8], pos: &mut usize) -> io::Result<String> {
    let n = rd_u64(b, pos)? as usize;
    if *pos + n > b.len() {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof in string"));
    }
    let s = std::str::from_utf8(&b[*pos..*pos + n])
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad utf8"))?
        .to_string();
    *pos += n;
    Ok(s)
}

fn skip_value(b: &[u8], pos: &mut usize, ty: u32) -> io::Result<()> {
    let sz = match ty {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4 | 5 | 6 => 4,
        10 | 11 | 12 => 8,
        8 => {
            let n = rd_u64(b, pos)? as usize;
            if *pos + n > b.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof string"));
            }
            *pos += n;
            return Ok(());
        }
        9 => {
            let et = rd_u32(b, pos)?;
            let n = rd_u64(b, pos)? as usize;
            // Fast path for primitive fixed-size arrays.
            let elem_sz = match et {
                0 | 1 | 7 => Some(1u64),
                2 | 3 => Some(2),
                4 | 5 | 6 => Some(4),
                10 | 11 | 12 => Some(8),
                _ => None,
            };
            if let Some(es) = elem_sz {
                let bytes = es
                    .checked_mul(n as u64)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "array overflow"))?;
                if *pos + bytes as usize > b.len() {
                    return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof array"));
                }
                *pos += bytes as usize;
            } else {
                for _ in 0..n {
                    skip_value(b, pos, et)?;
                }
            }
            return Ok(());
        }
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("bad gguf value type {ty}"),
            ))
        }
    };
    if *pos + sz > b.len() {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof value"));
    }
    *pos += sz;
    Ok(())
}

fn gguf_row_bytes(ty: u32, cols: usize) -> io::Result<usize> {
    match ty {
        GGUF_TYPE_F32 => Ok(cols * 4),
        GGUF_TYPE_F16 => Ok(cols * 2),
        GGUF_TYPE_Q8_0 => {
            if cols % 32 != 0 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "cols % 32 != 0"));
            }
            Ok((cols / 32) * 34)
        }
        GGUF_TYPE_IQ4_NL => {
            if cols % 32 != 0 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "cols % 32 != 0"));
            }
            Ok((cols / 32) * 18)
        }
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported GGUF tensor type {ty}"),
        )),
    }
}

#[inline]
fn fp16_to_fp32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut e = 127 - 15 + 1i32;
            let mut m = mant;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

const KV_TMP: [f32; 16] = [
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0,
    69.0, 89.0, 113.0,
];

fn dequant_row_gguf(gguf: &Gguf, info: &GgufTensor, row: usize, cols: usize, dst: &mut [f32]) {
    let rb = gguf_row_bytes(info.ty, cols).unwrap();
    let base = gguf.data_start as usize + info.offset as usize + row * rb;
    let src = &gguf.as_bytes()[base..base + rb];
    match info.ty {
        GGUF_TYPE_F32 => {
            for i in 0..cols {
                dst[i] = f32::from_le_bytes(src[i * 4..i * 4 + 4].try_into().unwrap());
            }
        }
        GGUF_TYPE_F16 => {
            for i in 0..cols {
                let h = u16::from_le_bytes(src[i * 2..i * 2 + 2].try_into().unwrap());
                dst[i] = fp16_to_fp32(h);
            }
        }
        GGUF_TYPE_Q8_0 => {
            for blk in 0..cols / 32 {
                let p = blk * 34;
                let d = fp16_to_fp32(u16::from_le_bytes(src[p..p + 2].try_into().unwrap()));
                let qs = &src[p + 2..p + 34];
                let o = blk * 32;
                for i in 0..32 {
                    dst[o + i] = d * (qs[i] as i8) as f32;
                }
            }
        }
        GGUF_TYPE_IQ4_NL => {
            for blk in 0..cols / 32 {
                let p = blk * 18;
                let d = fp16_to_fp32(u16::from_le_bytes(src[p..p + 2].try_into().unwrap()));
                let qs = &src[p + 2..p + 18];
                let o = blk * 32;
                for j in 0..16 {
                    let byte = qs[j];
                    dst[o + j] = d * KV_TMP[(byte & 0x0f) as usize];
                    dst[o + 16 + j] = d * KV_TMP[(byte >> 4) as usize];
                }
            }
        }
        _ => unreachable!(),
    }
}

unsafe fn advise_dontneed(addr: usize, len: usize) {
    if len == 0 {
        return;
    }
    let page = 4096usize;
    let start = addr & !(page - 1);
    let end = addr + len;
    let alen = end.saturating_sub(start);
    let _ = libc::madvise(start as *mut libc::c_void, alen, libc::MADV_DONTNEED);
}

// ---------------------------------------------------------------------------
// Repack plan
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum SourceMap {
    Single(usize),
    FusedQkv(usize, usize, usize),
}

struct PlanTensor {
    name: String,
    kind: TensorKind,
    rows: usize,
    cols: usize,
    n_experts: usize,
    source: SourceMap,
    desc: TensorDesc,
}

impl PlanTensor {
    fn dequant_row(&self, gguf: &Gguf, expert: usize, out_row: usize, dst: &mut [f32]) {
        match self.source {
            SourceMap::Single(idx) => {
                let info = &gguf.tensors[idx];
                let src_row = expert * self.rows + out_row;
                dequant_row_gguf(gguf, info, src_row, self.cols, dst);
            }
            SourceMap::FusedQkv(q, k, v) => {
                let (qi, kr, vr) = (q, k, v);
                let info_q = &gguf.tensors[qi];
                let rows_q = info_q.dims[1] as usize;
                if out_row < rows_q {
                    dequant_row_gguf(gguf, info_q, out_row, self.cols, dst);
                } else if out_row < rows_q + 256 {
                    let info_k = &gguf.tensors[kr];
                    dequant_row_gguf(
                        gguf,
                        info_k,
                        out_row - rows_q,
                        self.cols,
                        dst,
                    );
                } else {
                    let info_v = &gguf.tensors[vr];
                    dequant_row_gguf(
                        gguf,
                        info_v,
                        out_row - rows_q - 256,
                        self.cols,
                        dst,
                    );
                }
            }
        }
    }

    fn advise_source(&self, gguf: &Gguf) {
        match self.source {
            SourceMap::Single(idx) => {
                let (off, len) = gguf.tensor_range(idx);
                gguf.advise_range(off, len);
            }
            SourceMap::FusedQkv(q, k, v) => {
                for idx in [q, k, v] {
                    let (off, len) = gguf.tensor_range(idx);
                    gguf.advise_range(off, len);
                }
            }
        }
    }
}

struct Config {
    gguf: PathBuf,
    out: PathBuf,
    mamba: Quant,
    attn: Quant,
    shared: Quant,
    experts: Quant,
    lmhead: Quant,
    verify: bool,
    threads: usize,
    h64_signed: bool,
    mse_i4: bool,
    mamba_in_mid_i4: bool,
    imatrix: Option<PathBuf>,
}

const IMATRIX_PATTERN: &[u8; 52] = b"MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";
const IMATRIX_N_LAYERS: usize = 52;
const IMATRIX_HIDDEN: usize = 2688;
const IMATRIX_MAMBA_INNER: usize = 4096;
const IMATRIX_SHARED_INTER: usize = 3712;
const IMATRIX_EXPERT_INTER: usize = 1856;

struct Imatrix {
    im_h: Vec<f32>,
    im_mout: Vec<f32>,
    im_attno: Vec<f32>,
    im_shdown: Vec<f32>,
    im_exdown: Vec<f32>,
    im_lm: Vec<f32>,
    ntok: u32,
}

fn rd_u32_le(b: &[u8], pos: &mut usize) -> Result<u32, String> {
    if *pos + 4 > b.len() {
        return Err("imatrix truncated".to_string());
    }
    let v = u32::from_le_bytes(b[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    Ok(v)
}

fn rd_f32_vec(b: &[u8], pos: &mut usize, n: usize) -> Result<Vec<f32>, String> {
    let bytes = n
        .checked_mul(4)
        .ok_or_else(|| "imatrix size overflow".to_string())?;
    if *pos + bytes > b.len() {
        return Err("imatrix truncated".to_string());
    }
    let mut out = Vec::with_capacity(n);
    for chunk in b[*pos..*pos + bytes].chunks_exact(4) {
        out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
    }
    *pos += bytes;
    Ok(out)
}

impl Imatrix {
    fn load(path: &Path) -> Result<Self, String> {
        let b = std::fs::read(path)
            .map_err(|e| format!("read imatrix {}: {e}", path.display()))?;
        if b.len() < 8 || &b[..8] != b"NMIMH64\0" {
            return Err(format!("{}: bad imatrix magic", path.display()));
        }
        let mut pos = 8usize;
        let ver = rd_u32_le(&b, &mut pos)?;
        let nl = rd_u32_le(&b, &mut pos)? as usize;
        let hid = rd_u32_le(&b, &mut pos)? as usize;
        let mi = rd_u32_le(&b, &mut pos)? as usize;
        let si = rd_u32_le(&b, &mut pos)? as usize;
        let ei = rd_u32_le(&b, &mut pos)? as usize;
        let hb = rd_u32_le(&b, &mut pos)?;
        let hs = rd_u32_le(&b, &mut pos)?;
        let sm = rd_u32_le(&b, &mut pos)?;
        let ntok = rd_u32_le(&b, &mut pos)?;
        if ver != 1
            || nl != IMATRIX_N_LAYERS
            || hid != IMATRIX_HIDDEN
            || mi != IMATRIX_MAMBA_INNER
            || si != IMATRIX_SHARED_INTER
            || ei != IMATRIX_EXPERT_INTER
            || hb != 64
            || hs != 1
            || sm != 0
        {
            return Err(format!("{}: imatrix header mismatch", path.display()));
        }
        if pos + IMATRIX_N_LAYERS > b.len() || &b[pos..pos + IMATRIX_N_LAYERS] != IMATRIX_PATTERN.as_slice() {
            return Err(format!("{}: imatrix layer pattern mismatch", path.display()));
        }
        pos += IMATRIX_N_LAYERS;
        let im_h = rd_f32_vec(&b, &mut pos, IMATRIX_N_LAYERS * IMATRIX_HIDDEN)?;
        let mut im_mout = vec![0f32; IMATRIX_N_LAYERS * IMATRIX_MAMBA_INNER];
        let mut im_attno = vec![0f32; IMATRIX_N_LAYERS * IMATRIX_MAMBA_INNER];
        let mut im_shdown = vec![0f32; IMATRIX_N_LAYERS * IMATRIX_SHARED_INTER];
        let mut im_exdown = vec![0f32; IMATRIX_N_LAYERS * IMATRIX_EXPERT_INTER];
        for (i, &ch) in IMATRIX_PATTERN.iter().enumerate() {
            match ch {
                b'M' => {
                    let v = rd_f32_vec(&b, &mut pos, IMATRIX_MAMBA_INNER)?;
                    im_mout[i * IMATRIX_MAMBA_INNER..(i + 1) * IMATRIX_MAMBA_INNER]
                        .copy_from_slice(&v);
                }
                b'*' => {
                    let v = rd_f32_vec(&b, &mut pos, IMATRIX_MAMBA_INNER)?;
                    im_attno[i * IMATRIX_MAMBA_INNER..(i + 1) * IMATRIX_MAMBA_INNER]
                        .copy_from_slice(&v);
                }
                b'E' => {
                    let v = rd_f32_vec(&b, &mut pos, IMATRIX_SHARED_INTER)?;
                    im_shdown[i * IMATRIX_SHARED_INTER..(i + 1) * IMATRIX_SHARED_INTER]
                        .copy_from_slice(&v);
                    let v = rd_f32_vec(&b, &mut pos, IMATRIX_EXPERT_INTER)?;
                    im_exdown[i * IMATRIX_EXPERT_INTER..(i + 1) * IMATRIX_EXPERT_INTER]
                        .copy_from_slice(&v);
                }
                _ => {}
            }
        }
        let im_lm = rd_f32_vec(&b, &mut pos, IMATRIX_HIDDEN)?;
        if pos != b.len() {
            return Err(format!(
                "{}: imatrix has {} trailing bytes",
                path.display(),
                b.len() - pos
            ));
        }
        Ok(Self {
            im_h,
            im_mout,
            im_attno,
            im_shdown,
            im_exdown,
            im_lm,
            ntok,
        })
    }

    /// Importance vector for a plan tensor's input columns (H64s rotated space).
    fn importance_for(&self, name: &str, cols: usize) -> Option<&[f32]> {
        let slice = if name == "output.weight" || name == "output" {
            &self.im_lm[..]
        } else if let Some(rest) = name.strip_prefix("blk.") {
            let (idx_s, suffix) = rest.split_once('.')?;
            let i: usize = idx_s.parse().ok()?;
            if i >= IMATRIX_N_LAYERS {
                return None;
            }
            match suffix {
                "ssm_in.weight" | "attn_qkv" | "ffn_up_exps.weight" | "ffn_up_shexp.weight" => {
                    &self.im_h[i * IMATRIX_HIDDEN..(i + 1) * IMATRIX_HIDDEN]
                }
                "ssm_out.weight" => {
                    &self.im_mout[i * IMATRIX_MAMBA_INNER..(i + 1) * IMATRIX_MAMBA_INNER]
                }
                "attn_output.weight" => {
                    &self.im_attno[i * IMATRIX_MAMBA_INNER..(i + 1) * IMATRIX_MAMBA_INNER]
                }
                "ffn_down_exps.weight" => {
                    &self.im_exdown[i * IMATRIX_EXPERT_INTER..(i + 1) * IMATRIX_EXPERT_INTER]
                }
                "ffn_down_shexp.weight" => {
                    &self.im_shdown[i * IMATRIX_SHARED_INTER..(i + 1) * IMATRIX_SHARED_INTER]
                }
                _ => return None,
            }
        } else {
            return None;
        };
        if slice.len() == cols {
            Some(slice)
        } else {
            None
        }
    }
}

fn parse_quant(s: &str) -> Result<Quant, String> {
    match s {
        "i8" => Ok(Quant::I8),
        "i4" => Ok(Quant::I4),
        _ => Err(format!("expected i8 or i4, got {s}")),
    }
}

fn parse_args() -> Result<Config, String> {
    let mut cfg = Config {
        gguf: PathBuf::new(),
        out: PathBuf::new(),
        mamba: Quant::I8,
        attn: Quant::I8,
        shared: Quant::I8,
        experts: Quant::I4,
        lmhead: Quant::I8,
        verify: false,
        threads: std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8),
        h64_signed: false,
        mse_i4: false,
        mamba_in_mid_i4: false,
        imatrix: None,
    };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let need = |args: &mut std::iter::Skip<std::env::Args>, flag: &str| -> Result<String, String> {
            args.next().ok_or_else(|| format!("missing value for {flag}"))
        };
        match a.as_str() {
            "--gguf" => cfg.gguf = PathBuf::from(need(&mut args, "--gguf")?),
            "--out" => cfg.out = PathBuf::from(need(&mut args, "--out")?),
            "--mamba" => cfg.mamba = parse_quant(&need(&mut args, "--mamba")?)?,
            "--attn" => cfg.attn = parse_quant(&need(&mut args, "--attn")?)?,
            "--shared" => cfg.shared = parse_quant(&need(&mut args, "--shared")?)?,
            "--experts" => cfg.experts = parse_quant(&need(&mut args, "--experts")?)?,
            "--lmhead" => cfg.lmhead = parse_quant(&need(&mut args, "--lmhead")?)?,
            "--threads" => {
                cfg.threads = need(&mut args, "--threads")?
                    .parse::<usize>()
                    .map_err(|_| "bad --threads".to_string())?
                    .max(1)
            }
            "--verify" => cfg.verify = true,
            "--h64-signed" => cfg.h64_signed = true,
            "--mse-i4" => cfg.mse_i4 = true,
            "--mamba-in-mid-i4" => cfg.mamba_in_mid_i4 = true,
            "--imatrix" => cfg.imatrix = Some(PathBuf::from(need(&mut args, "--imatrix")?)),
            "-h" | "--help" => {
                return Err(
                    "usage: repack_nemotron_npu --gguf <path> --out <path> \
                     [--mamba i8|i4] [--attn i8|i4] [--shared i8|i4] \
                     [--experts i4|i8] [--lmhead i8|i4] [--threads N] [--verify] \
                     [--h64-signed] [--mse-i4] [--mamba-in-mid-i4] [--imatrix <path>]"
                        .to_string(),
                )
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    if cfg.gguf.as_os_str().is_empty() || cfg.out.as_os_str().is_empty() {
        return Err("both --gguf and --out are required".to_string());
    }
    Ok(cfg)
}

fn quant_kind(q: Quant) -> TensorKind {
    match q {
        Quant::I8 => TensorKind::KG_I8,
        Quant::I4 => TensorKind::KG_I4,
    }
}

fn build_plan(cfg: &Config, gguf: &Gguf) -> Result<Vec<PlanTensor>, String> {
    let mut used = vec![false; gguf.tensors.len()];
    let mut plan: Vec<PlanTensor> = Vec::new();
    let find = |name: &str| -> Result<usize, String> {
        gguf.by_name
            .get(name)
            .copied()
            .ok_or_else(|| format!("missing GGUF tensor {name}"))
    };
    let add_single = |plan: &mut Vec<PlanTensor>,
                          used: &mut Vec<bool>,
                          name: &str,
                          kind: TensorKind|
     -> Result<(), String> {
        let idx = find(name)?;
        used[idx] = true;
        let info = &gguf.tensors[idx];
        let cols = info.dims[0] as usize;
        let rows = if info.dims.len() >= 2 { info.dims[1] as usize } else { 1 };
        let n_experts = if info.dims.len() >= 3 { info.dims[2] as usize } else { 1 };
        if kind != TensorKind::F32 && info.ty == GGUF_TYPE_F32 {
            // allowed (quantizing raw F32)
        } else if info.ty != GGUF_TYPE_F32 && kind == TensorKind::F32 {
            // allowed (dequantizing to F32)
        }
        let desc = TensorDesc::new(name, kind, rows as u32, cols as u32, n_experts as u32);
        plan.push(PlanTensor {
            name: name.to_string(),
            kind,
            rows,
            cols,
            n_experts,
            source: SourceMap::Single(idx),
            desc,
        });
        Ok(())
    };

    add_single(&mut plan, &mut used, "output.weight", quant_kind(cfg.lmhead))?;
    add_single(&mut plan, &mut used, "output_norm.weight", TensorKind::F32)?;
    add_single(&mut plan, &mut used, "token_embd.weight", TensorKind::I8_EMBD)?;

    for i in 0..52usize {
        let p = format!("blk.{i}.");
        let has = |suffix: &str| gguf.by_name.contains_key(&format!("{p}{suffix}"));
        add_single(
            &mut plan,
            &mut used,
            &format!("{p}attn_norm.weight"),
            TensorKind::F32,
        )?;
        if has("ssm_in.weight") {
            let sin_kind = if cfg.mamba_in_mid_i4 && !matches!(i, 0 | 2 | 48 | 50) {
                TensorKind::KG_I4
            } else {
                quant_kind(cfg.mamba)
            };
            for (suffix, kind) in [
                ("ssm_a", TensorKind::F32),
                ("ssm_conv1d.bias", TensorKind::F32),
                ("ssm_conv1d.weight", TensorKind::F32),
                ("ssm_d", TensorKind::F32),
                ("ssm_dt.bias", TensorKind::F32),
                ("ssm_in.weight", sin_kind),
                ("ssm_norm.weight", TensorKind::F32),
                ("ssm_out.weight", quant_kind(cfg.mamba)),
            ] {
                add_single(&mut plan, &mut used, &format!("{p}{suffix}"), kind)?;
            }
        }
        if has("ffn_up_exps.weight") {
            for (suffix, kind) in [
                ("exp_probs_b.bias", TensorKind::F32),
                ("ffn_down_exps.weight", quant_kind(cfg.experts)),
                ("ffn_down_shexp.weight", quant_kind(cfg.shared)),
                ("ffn_gate_inp.weight", TensorKind::F32),
                ("ffn_up_exps.weight", quant_kind(cfg.experts)),
                ("ffn_up_shexp.weight", quant_kind(cfg.shared)),
            ] {
                add_single(&mut plan, &mut used, &format!("{p}{suffix}"), kind)?;
            }
        }
        if has("attn_q.weight") {
            let q = find(&format!("{p}attn_q.weight"))?;
            let k = find(&format!("{p}attn_k.weight"))?;
            let v = find(&format!("{p}attn_v.weight"))?;
            for idx in [q, k, v] {
                used[idx] = true;
            }
            let cols = gguf.tensors[q].dims[0] as usize;
            let rows = gguf.tensors[q].dims[1] as usize
                + gguf.tensors[k].dims[1] as usize
                + gguf.tensors[v].dims[1] as usize;
            if gguf.tensors[k].dims[0] as usize != cols
                || gguf.tensors[v].dims[0] as usize != cols
            {
                return Err(format!("blk.{i} attn q/k/v cols mismatch"));
            }
            let name = format!("blk.{i}.attn_qkv");
            let kind = quant_kind(cfg.attn);
            let desc = TensorDesc::new(&name, kind, rows as u32, cols as u32, 1);
            plan.push(PlanTensor {
                name,
                kind,
                rows,
                cols,
                n_experts: 1,
                source: SourceMap::FusedQkv(q, k, v),
                desc,
            });
            add_single(
                &mut plan,
                &mut used,
                &format!("{p}attn_output.weight"),
                quant_kind(cfg.attn),
            )?;
        }
    }
    for (idx, t) in gguf.tensors.iter().enumerate() {
        if !used[idx] {
            return Err(format!("unhandled GGUF tensor {}", t.name));
        }
    }
    for p in plan.iter_mut() {
        if cfg.h64_signed && p.kind == TensorKind::KG_I4 {
            p.desc.h64_signed = true;
        }
    }
    let mut descs: Vec<TensorDesc> = plan.iter().map(|p| p.desc.clone()).collect();
    assign_offsets(&mut descs);
    for (p, d) in plan.iter_mut().zip(descs.into_iter()) {
        p.desc = d;
    }
    Ok(plan)
}

// ---------------------------------------------------------------------------
// Quantization / repack
// ---------------------------------------------------------------------------

#[inline]
fn rnd_even(x: f32) -> f32 {
    // nearbyintf (round-half-to-even) matches Track 2 reference.
    x.round_ties_even()
}

fn quantize_i4_mse(w: &[f32], out: &mut [u8]) -> f32 {
    let mut amax = 0.0f32;
    for &x in w {
        let a = x.abs();
        if a > amax {
            amax = a;
        }
    }
    let mut best_s = if amax == 0.0 { 1.0 } else { amax / 7.5 };
    let mut best_err = f64::INFINITY;
    if amax > 0.0 {
        for step in 0..=20 {
            let alpha = 0.40f32 + 0.03f32 * step as f32;
            let s0 = alpha * amax / 7.5f32;
            if s0 <= 0.0 {
                continue;
            }
            let inv_s0 = 1.0f32 / s0;
            let mut wq_sum = 0.0f64;
            let mut qq_sum = 0.0f64;
            for &wv in w {
                let q = rnd_even(wv * inv_s0 + 8.0).clamp(0.0, 15.0) - 8.0;
                wq_sum += wv as f64 * q as f64;
                qq_sum += (q * q) as f64;
            }
            if qq_sum <= 0.0 {
                continue;
            }
            let s_opt = (wq_sum / qq_sum) as f32;
            if s_opt <= 0.0 {
                continue;
            }
            let inv_opt = 1.0f32 / s_opt;
            let mut err = 0.0f64;
            for &wv in w {
                let q = rnd_even(wv * inv_opt + 8.0).clamp(0.0, 15.0) - 8.0;
                let d = wv as f64 - q as f64 * s_opt as f64;
                err += d * d;
            }
            if err < best_err {
                best_err = err;
                best_s = s_opt;
            }
        }
    }
    let inv = 1.0f32 / best_s;
    for k in 0..w.len() {
        let q = (rnd_even(w[k] * inv + 8.0).clamp(0.0, 15.0) - 8.0) as i8;
        kg::write_set_code(out, Quant::I4, 0, k, q);
    }
    best_s
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn hsum_f64_8(v: std::arch::x86_64::__m256) -> f64 {
    use std::arch::x86_64::*;
    let mut a = [0f32; 8];
    _mm256_storeu_ps(a.as_mut_ptr(), v);
    a.iter().map(|&x| x as f64).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_i4_mse_avx(w: &[f32], out: &mut [u8]) -> f32 {
    use std::arch::x86_64::*;
    let n = w.len();
    let mut amax = 0.0f32;
    for &x in w {
        let a = x.abs();
        if a > amax {
            amax = a;
        }
    }
    let mut best_s = if amax == 0.0 { 1.0 } else { amax / 7.5 };
    let mut best_err = f64::INFINITY;
    let zero = _mm256_setzero_ps();
    let fifteen = _mm256_set1_ps(15.0);
    let eight = _mm256_set1_ps(8.0);
    let eight_i = _mm256_set1_epi32(8);
    let rnd = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
    let n8 = n & !7usize;
    if amax > 0.0 {
        for step in 0..=20 {
            let alpha = 0.40f32 + 0.03f32 * step as f32;
            let s0 = alpha * amax / 7.5f32;
            if s0 <= 0.0 {
                continue;
            }
            let inv_s0 = 1.0f32 / s0;
            let v_inv = _mm256_set1_ps(inv_s0);
            let mut aw = _mm256_setzero_ps();
            let mut aq = _mm256_setzero_ps();
            let mut k = 0usize;
            while k < n8 {
                let wv = _mm256_loadu_ps(w.as_ptr().add(k));
                let z = _mm256_add_ps(_mm256_mul_ps(wv, v_inv), eight);
                let r = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(z);
                let cl = _mm256_min_ps(_mm256_max_ps(r, zero), fifteen);
                let q = _mm256_sub_ps(cl, eight);
                aw = _mm256_add_ps(aw, _mm256_mul_ps(wv, q));
                aq = _mm256_add_ps(aq, _mm256_mul_ps(q, q));
                k += 8;
            }
            let mut wq_sum = hsum_f64_8(aw);
            let mut qq_sum = hsum_f64_8(aq);
            while k < n {
                let wv = w[k];
                let q = rnd_even(wv * inv_s0 + 8.0).clamp(0.0, 15.0) - 8.0;
                wq_sum += wv as f64 * q as f64;
                qq_sum += (q * q) as f64;
                k += 1;
            }
            let _ = rnd;
            if qq_sum <= 0.0 {
                continue;
            }
            let s_opt = (wq_sum / qq_sum) as f32;
            if s_opt <= 0.0 {
                continue;
            }
            let inv_opt = 1.0f32 / s_opt;
            let v_inv = _mm256_set1_ps(inv_opt);
            let v_s = _mm256_set1_ps(s_opt);
            let mut ae = _mm256_setzero_ps();
            let mut k = 0usize;
            while k < n8 {
                let wv = _mm256_loadu_ps(w.as_ptr().add(k));
                let z = _mm256_add_ps(_mm256_mul_ps(wv, v_inv), eight);
                let r = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(z);
                let cl = _mm256_min_ps(_mm256_max_ps(r, zero), fifteen);
                let q = _mm256_sub_ps(cl, eight);
                let d = _mm256_sub_ps(wv, _mm256_mul_ps(q, v_s));
                ae = _mm256_add_ps(ae, _mm256_mul_ps(d, d));
                k += 8;
            }
            let mut err = hsum_f64_8(ae);
            while k < n {
                let wv = w[k];
                let q = rnd_even(wv * inv_opt + 8.0).clamp(0.0, 15.0) - 8.0;
                let d = wv as f64 - q as f64 * s_opt as f64;
                err += d * d;
                k += 1;
            }
            if err < best_err {
                best_err = err;
                best_s = s_opt;
            }
        }
    }
    // Pack codes using AVX2 round + nibble packing (cols divisible by 8).
    let inv = 1.0f32 / best_s;
    let v_inv = _mm256_set1_ps(inv);
    let nib_mask = _mm256_set1_epi32(15);
    unsafe fn pack4(x: __m128i) -> u32 {
        use std::arch::x86_64::*;
        let p16 = _mm_packs_epi32(x, x);
        let p8 = _mm_packs_epi16(p16, p16);
        _mm_cvtsi128_si32(p8) as u32
    }
    let mut k = 0usize;
    while k < n8 {
        let wv = _mm256_loadu_ps(w.as_ptr().add(k));
        let z = _mm256_add_ps(_mm256_mul_ps(wv, v_inv), eight);
        let r = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(z);
        let cl = _mm256_min_ps(_mm256_max_ps(r, zero), fifteen);
        let qi = _mm256_cvtps_epi32(cl);
        let nib = _mm256_and_si256(_mm256_sub_epi32(qi, eight_i), nib_mask);
        let lo = _mm256_castsi256_si128(nib);
        let hi = _mm256_extracti128_si256(nib, 1);
        let b0 = pack4(lo);
        let b1 = pack4(hi);
        let c0 = (b0 & 0xf)
            | (((b0 >> 8) & 0xf) << 4)
            | (((b0 >> 16) & 0xf) << 8)
            | (((b0 >> 24) & 0xf) << 12);
        let c1 = (b1 & 0xf)
            | (((b1 >> 8) & 0xf) << 4)
            | (((b1 >> 16) & 0xf) << 8)
            | (((b1 >> 24) & 0xf) << 12);
        let packed = c0 | (c1 << 16);
        (out.as_mut_ptr().add(k / 2) as *mut u32).write_unaligned(packed);
        k += 8;
    }
    while k < n {
        let q = (rnd_even(w[k] * inv + 8.0).clamp(0.0, 15.0) - 8.0) as i8;
        kg::write_set_code(out, Quant::I4, 0, k, q);
        k += 1;
    }
    best_s
}

#[inline]
fn quantize_i4_mse_weighted(w: &[f32], imp: &[f32], out: &mut [u8]) -> f32 {
    let mut amax = 0.0f32;
    for &x in w {
        let a = x.abs();
        if a > amax {
            amax = a;
        }
    }
    let mut best_s = if amax == 0.0 { 1.0 } else { amax / 7.5 };
    let mut best_err = f64::INFINITY;
    if amax > 0.0 {
        for step in 0..=20 {
            let alpha = 0.40f32 + 0.03f32 * step as f32;
            let s0 = alpha * amax / 7.5f32;
            if s0 <= 0.0 {
                continue;
            }
            let inv_s0 = 1.0f32 / s0;
            let mut wq_sum = 0.0f64;
            let mut qq_sum = 0.0f64;
            for k in 0..w.len() {
                let wv = w[k];
                let q = rnd_even(wv * inv_s0 + 8.0).clamp(0.0, 15.0) - 8.0;
                let wk = imp[k] as f64;
                wq_sum += wk * wv as f64 * q as f64;
                qq_sum += wk * q as f64 * q as f64;
            }
            if qq_sum <= 0.0 {
                continue;
            }
            let s_opt = (wq_sum / qq_sum) as f32;
            if s_opt <= 0.0 {
                continue;
            }
            let inv_opt = 1.0f32 / s_opt;
            let mut err = 0.0f64;
            for k in 0..w.len() {
                let wv = w[k];
                let q = rnd_even(wv * inv_opt + 8.0).clamp(0.0, 15.0) - 8.0;
                let d = wv as f64 - ((q as f32) * s_opt) as f64;
                let wk = imp[k] as f64;
                err += wk * d * d;
            }
            if err < best_err {
                best_err = err;
                best_s = s_opt;
            }
        }
    }
    for k in 0..w.len() {
        let q = (rnd_even(w[k] / best_s + 8.0).clamp(0.0, 15.0) - 8.0) as i8;
        kg::write_set_code(out, Quant::I4, 0, k, q);
    }
    best_s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_i4_mse_weighted_avx(w: &[f32], imp: &[f32], out: &mut [u8]) -> f32 {
    use std::arch::x86_64::*;
    let n = w.len();
    let mut amax = 0.0f32;
    for &x in w {
        let a = x.abs();
        if a > amax {
            amax = a;
        }
    }
    let mut best_s = if amax == 0.0 { 1.0 } else { amax / 7.5 };
    let mut best_err = f64::INFINITY;
    let zero = _mm256_setzero_ps();
    let fifteen = _mm256_set1_ps(15.0);
    let eight = _mm256_set1_ps(8.0);
    let n8 = n & !7usize;
    if amax > 0.0 {
        for step in 0..=20 {
            let alpha = 0.40f32 + 0.03f32 * step as f32;
            let s0 = alpha * amax / 7.5f32;
            if s0 <= 0.0 {
                continue;
            }
            let inv_s0 = 1.0f32 / s0;
            let v_inv = _mm256_set1_ps(inv_s0);
            let mut aw = _mm256_setzero_ps();
            let mut aq = _mm256_setzero_ps();
            let mut k = 0usize;
            while k < n8 {
                let wv = _mm256_loadu_ps(w.as_ptr().add(k));
                let wk = _mm256_loadu_ps(imp.as_ptr().add(k));
                let z = _mm256_add_ps(_mm256_mul_ps(wv, v_inv), eight);
                let r = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(z);
                let cl = _mm256_min_ps(_mm256_max_ps(r, zero), fifteen);
                let q = _mm256_sub_ps(cl, eight);
                aw = _mm256_fmadd_ps(_mm256_mul_ps(wk, wv), q, aw);
                aq = _mm256_fmadd_ps(_mm256_mul_ps(wk, q), q, aq);
                k += 8;
            }
            let mut wq_sum = hsum_f64_8(aw);
            let mut qq_sum = hsum_f64_8(aq);
            while k < n {
                let wv = w[k];
                let q = rnd_even(wv * inv_s0 + 8.0).clamp(0.0, 15.0) - 8.0;
                let wk = imp[k] as f64;
                wq_sum += wk * wv as f64 * q as f64;
                qq_sum += wk * q as f64 * q as f64;
                k += 1;
            }
            if qq_sum <= 0.0 {
                continue;
            }
            let s_opt = (wq_sum / qq_sum) as f32;
            if s_opt <= 0.0 {
                continue;
            }
            let inv_opt = 1.0f32 / s_opt;
            let v_inv2 = _mm256_set1_ps(inv_opt);
            let v_s = _mm256_set1_ps(s_opt);
            let mut ae = _mm256_setzero_ps();
            let mut k = 0usize;
            while k < n8 {
                let wv = _mm256_loadu_ps(w.as_ptr().add(k));
                let wk = _mm256_loadu_ps(imp.as_ptr().add(k));
                let z = _mm256_add_ps(_mm256_mul_ps(wv, v_inv2), eight);
                let r = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(z);
                let cl = _mm256_min_ps(_mm256_max_ps(r, zero), fifteen);
                let q = _mm256_sub_ps(cl, eight);
                let d = _mm256_sub_ps(wv, _mm256_mul_ps(q, v_s));
                ae = _mm256_fmadd_ps(_mm256_mul_ps(wk, d), d, ae);
                k += 8;
            }
            let mut err = hsum_f64_8(ae);
            while k < n {
                let wv = w[k];
                let q = rnd_even(wv * inv_opt + 8.0).clamp(0.0, 15.0) - 8.0;
                let d = wv as f64 - ((q as f32) * s_opt) as f64;
                let wk = imp[k] as f64;
                err += wk * d * d;
                k += 1;
            }
            if err < best_err {
                best_err = err;
                best_s = s_opt;
            }
        }
    }
    // Pack codes using C's `nearbyintf(w[k] / best_s + 8.0f)` semantics.
    let v_best = _mm256_set1_ps(best_s);
    let nib_mask = _mm256_set1_epi32(15);
    let eight_i = _mm256_set1_epi32(8);
    unsafe fn pack4(x: __m128i) -> u32 {
        let p16 = _mm_packs_epi32(x, x);
        let p8 = _mm_packs_epi16(p16, p16);
        _mm_cvtsi128_si32(p8) as u32
    }
    let mut k = 0usize;
    while k < n8 {
        let wv = _mm256_loadu_ps(w.as_ptr().add(k));
        let z = _mm256_add_ps(_mm256_div_ps(wv, v_best), eight);
        let r = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(z);
        let cl = _mm256_min_ps(_mm256_max_ps(r, zero), fifteen);
        let qi = _mm256_cvtps_epi32(cl);
        let nib = _mm256_and_si256(_mm256_sub_epi32(qi, eight_i), nib_mask);
        let lo = _mm256_castsi256_si128(nib);
        let hi = _mm256_extracti128_si256(nib, 1);
        let b0 = pack4(lo);
        let b1 = pack4(hi);
        let c0 = (b0 & 0xf)
            | (((b0 >> 8) & 0xf) << 4)
            | (((b0 >> 16) & 0xf) << 8)
            | (((b0 >> 24) & 0xf) << 12);
        let c1 = (b1 & 0xf)
            | (((b1 >> 8) & 0xf) << 4)
            | (((b1 >> 16) & 0xf) << 8)
            | (((b1 >> 24) & 0xf) << 12);
        let packed = c0 | (c1 << 16);
        (out.as_mut_ptr().add(k / 2) as *mut u32).write_unaligned(packed);
        k += 8;
    }
    while k < n {
        let q = (rnd_even(w[k] / best_s + 8.0).clamp(0.0, 15.0) - 8.0) as i8;
        kg::write_set_code(out, Quant::I4, 0, k, q);
        k += 1;
    }
    best_s
}

#[inline]
fn quantize_row_opt(
    kind: TensorKind,
    w: &[f32],
    out: &mut [u8],
    mse_i4: bool,
    imp: Option<&[f32]>,
) -> f32 {
    if kind == TensorKind::KG_I4 && mse_i4 {
        if let Some(imp) = imp {
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
                && w.len() % 8 == 0
            {
                return unsafe { quantize_i4_mse_weighted_avx(w, imp, out) };
            }
            return quantize_i4_mse_weighted(w, imp, out);
        }
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && w.len() % 8 == 0 {
            return unsafe { quantize_i4_mse_avx(w, out) };
        }
        return quantize_i4_mse(w, out);
    }
    quantize_row(kind, w, out)
}

#[inline]
fn quantize_row(kind: TensorKind, w: &[f32], out: &mut [u8]) -> f32 {
    let mut amax = 0.0f32;
    for &x in w {
        let a = x.abs();
        if a > amax {
            amax = a;
        }
    }
    let q = match kind {
        TensorKind::KG_I8 | TensorKind::I8_EMBD => Quant::I8,
        TensorKind::KG_I4 => Quant::I4,
        TensorKind::F32 => unreachable!(),
    };
    let s = if amax == 0.0 {
        1.0
    } else {
        match q {
            Quant::I8 => amax / 127.0,
            Quant::I4 => amax / 7.5,
        }
    };
    let cols = w.len();
    match q {
        Quant::I8 => {
            for k in 0..cols {
                let code = kg::i8_code(w[k], s);
                kg::write_set_code(out, q, 0, k, code);
            }
        }
        Quant::I4 => {
            for k in 0..cols {
                let code = kg::i4_code(w[k], s);
                kg::write_set_code(out, q, 0, k, code);
            }
        }
    }
    s
}

fn block_chunk_rows(stride: usize) -> usize {
    (1_048_576 / stride.max(1)).clamp(1, 256)
}

fn process_quant_tensor(
    out: &File,
    gguf: &Gguf,
    plan: &PlanTensor,
    n_threads: usize,
    mse_i4: bool,
    imp: Option<&[f32]>,
) -> io::Result<()> {
    let desc = &plan.desc;
    let stride = desc.row_stride();
    let cols = plan.cols;
    let rows = plan.rows;
    let n_experts = plan.n_experts;
    let ch_rows = block_chunk_rows(stride);
    let chunks_per_expert = (rows + ch_rows - 1) / ch_rows;
    let total_units = n_experts * chunks_per_expert;
    let threads = n_threads.min(total_units.max(1));
    let h64 = desc.h64_signed;
    let signs = if h64 {
        h64_make_signs(h64_seed_for_tensor(&plan.name), cols)
    } else {
        Vec::new()
    };
    let signs_ref = &signs;
    let results: Vec<io::Result<()>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            handles.push(s.spawn(move || -> io::Result<()> {
                let mut fbuf = vec![0f32; cols];
                let mut tbuf = if h64 { vec![0f32; cols] } else { Vec::new() };
                let mut pbuf = vec![0u8; ch_rows * stride];
                let mut sbuf = vec![0u8; ch_rows * 4];
                let mut unit = tid;
                while unit < total_units {
                    let e = unit / chunks_per_expert;
                    let c = unit % chunks_per_expert;
                    let r0 = c * ch_rows;
                    let n = (rows - r0).min(ch_rows);
                    let pslice = &mut pbuf[..n * stride];
                    pslice.fill(0);
                    for rr in 0..n {
                        plan.dequant_row(gguf, e, r0 + rr, &mut fbuf);
                        let scale = if h64 {
                            fwht64_signed_f32(&fbuf, signs_ref, &mut tbuf);
                            quantize_row_opt(
                                plan.kind,
                                &tbuf,
                                &mut pslice[rr * stride..(rr + 1) * stride],
                                mse_i4,
                                imp,
                            )
                        } else {
                            quantize_row_opt(
                                plan.kind,
                                &fbuf,
                                &mut pslice[rr * stride..(rr + 1) * stride],
                                mse_i4,
                                imp,
                            )
                        };
                        sbuf[rr * 4..rr * 4 + 4].copy_from_slice(&scale.to_le_bytes());
                    }
                    let data_off = desc.data_off
                        + e as u64 * desc.expert_data_stride
                        + (r0 * stride) as u64;
                    out.write_all_at(pslice, data_off)?;
                    let scale_off = desc.scale_off
                        + e as u64 * desc.expert_scale_stride
                        + (r0 * 4) as u64;
                    out.write_all_at(&sbuf[..n * 4], scale_off)?;
                    unit += threads;
                }
                Ok(())
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("worker panicked"))
            .collect()
    });
    for r in results {
        r?;
    }
    Ok(())
}

fn process_f32_tensor(out: &File, gguf: &Gguf, plan: &PlanTensor) -> io::Result<()> {
    let desc = &plan.desc;
    let idx = match plan.source {
        SourceMap::Single(i) => i,
        SourceMap::FusedQkv(..) => unreachable!(),
    };
    let info = &gguf.tensors[idx];
    let total = plan.rows * plan.cols * 4;
    if info.ty == GGUF_TYPE_F32 {
        let base = gguf.data_start as usize + info.offset as usize;
        let src = &gguf.as_bytes()[base..base + total];
        const CHUNK: usize = 4 * 1024 * 1024;
        let mut off = 0;
        while off < total {
            let n = (total - off).min(CHUNK);
            out.write_all_at(&src[off..off + n], desc.data_off + off as u64)?;
            off += n;
        }
    } else {
        let mut fbuf = vec![0f32; plan.cols];
        let mut bytes = vec![0u8; plan.cols * 4];
        for r in 0..plan.rows {
            dequant_row_gguf(gguf, info, r, plan.cols, &mut fbuf);
            for (i, &v) in fbuf.iter().enumerate() {
                bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            out.write_all_at(&bytes, desc.data_off + (r * plan.cols * 4) as u64)?;
        }
    }
    Ok(())
}

fn process_tensor(
    out: &File,
    gguf: &Gguf,
    plan: &PlanTensor,
    n_threads: usize,
    mse_i4: bool,
    imp: Option<&[f32]>,
) -> io::Result<()> {
    let r = if plan.kind == TensorKind::F32 {
        process_f32_tensor(out, gguf, plan)
    } else {
        process_quant_tensor(out, gguf, plan, n_threads, mse_i4, imp)
    };
    r?;
    plan.advise_source(gguf);
    Ok(())
}

// ---------------------------------------------------------------------------
// Verification
// ---------------------------------------------------------------------------

fn decode_nnpu_row(nnpu: &NnpuFile, desc: &TensorDesc, expert: u32, row: u32, dst: &mut [f32]) {
    let cols = desc.cols as usize;
    match desc.kind {
        TensorKind::F32 => {
            let raw = nnpu.row_data(desc, expert, row);
            for i in 0..cols {
                dst[i] = f32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
            }
        }
        TensorKind::KG_I8 | TensorKind::I8_EMBD => {
            let s = nnpu.scale_at(desc, expert, row);
            let raw = nnpu.row_data(desc, expert, row);
            for i in 0..cols {
                dst[i] = (raw[i] as i8) as f32 * s;
            }
        }
        TensorKind::KG_I4 => {
            let s = nnpu.scale_at(desc, expert, row);
            let raw = nnpu.row_data(desc, expert, row);
            for k in 0..cols {
                let b = raw[k / 2];
                let nib = if k % 2 == 0 { b & 0x0f } else { b >> 4 };
                let q = if nib >= 8 { nib as i8 - 16 } else { nib as i8 };
                dst[k] = q as f32 * s;
            }
        }
    }
}

fn verify_tensor(
    gguf: &Gguf,
    nnpu: &NnpuFile,
    plan: &PlanTensor,
    n_threads: usize,
) -> io::Result<f64> {
    let desc = &plan.desc;
    let stride = desc.row_stride();
    let rows = plan.rows;
    let n_experts = plan.n_experts;
    let cols = plan.cols;
    let ch_rows = block_chunk_rows(stride).min(rows).max(1);
    let chunks_per_expert = (rows + ch_rows - 1) / ch_rows;
    let total_units = n_experts * chunks_per_expert;
    let threads = n_threads.min(total_units.max(1));
    let sums: Vec<(f64, f64, f64)> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            handles.push(s.spawn(move || -> (f64, f64, f64) {
                let mut a = vec![0f32; cols];
                let mut b = vec![0f32; cols];
                let mut dot = 0.0f64;
                let mut sa = 0.0f64;
                let mut sb = 0.0f64;
                let mut unit = tid;
                while unit < total_units {
                    let e = unit / chunks_per_expert;
                    let c = unit % chunks_per_expert;
                    let r0 = c * ch_rows;
                    let n = (rows - r0).min(ch_rows);
                    for rr in 0..n {
                        let r = r0 + rr;
                        plan.dequant_row(gguf, e, r, &mut a);
                        decode_nnpu_row(nnpu, desc, e as u32, r as u32, &mut b);
                        for i in 0..cols {
                            let x = a[i] as f64;
                            let y = b[i] as f64;
                            dot += x * y;
                            sa += x * x;
                            sb += y * y;
                        }
                    }
                    unit += threads;
                }
                (dot, sa, sb)
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("verify worker panicked"))
            .collect()
    });
    let (mut dot, mut sa, mut sb) = (0.0f64, 0.0f64, 0.0f64);
    for (d, a, b) in sums {
        dot += d;
        sa += a;
        sb += b;
    }
    let cos = if sa == 0.0 && sb == 0.0 {
        1.0
    } else if sa == 0.0 || sb == 0.0 {
        0.0
    } else {
        dot / (sa.sqrt() * sb.sqrt())
    };
    // Drop touched pages from our mappings to cap RSS during verification.
    plan.advise_source(gguf);
    nnpu.advise_range(desc.data_off, desc.data_len as usize);
    if desc.scale_len > 0 {
        nnpu.advise_range(desc.scale_off, desc.scale_len as usize);
    }
    Ok(cos)
}

fn verify_selected(
    gguf: &Gguf,
    cfg: &Config,
    plan: &[PlanTensor],
) -> Result<(), String> {
    let nnpu = NnpuFile::open(&cfg.out).map_err(|e| format!("open nnpu for verify: {e}"))?;
    // Check descriptor shape matches plan.
    if nnpu.tensors().len() != plan.len() {
        return Err("nnpu tensor count mismatch".to_string());
    }
    let mut min_cos = 1.0f64;
    let mut checked = 0usize;
    for p in plan {
        let sel = p.name == "output.weight"
            || p.name.starts_with("blk.0.")
            || p.name.starts_with("blk.1.")
            || p.name.starts_with("blk.5.");
        if !sel {
            continue;
        }
        let desc = nnpu
            .tensor(&p.name)
            .map_err(|e| format!("verify lookup {}: {e}", p.name))?;
        if desc.kind != p.kind
            || desc.rows as usize != p.rows
            || desc.cols as usize != p.cols
            || desc.n_experts as usize != p.n_experts
        {
            return Err(format!("descriptor mismatch for {}", p.name));
        }
        let t0 = Instant::now();
        let cos = verify_tensor(gguf, &nnpu, p, cfg.threads)
            .map_err(|e| format!("verify {}: {e}", p.name))?;
        min_cos = min_cos.min(cos);
        checked += 1;
        println!(
            "[verify] {:<34} {:8?} cos_sim={:.8} ({:.2?})",
            p.name,
            p.kind,
            cos,
            t0.elapsed()
        );
        if !cos.is_finite() || cos < 0.90 {
            return Err(format!("verification failed for {}: cos_sim={cos}", p.name));
        }
    }
    if checked == 0 {
        return Err("no tensors verified".to_string());
    }
    println!("[verify] OK: {checked} tensors checked, min cos_sim={min_cos:.8}");
    Ok(())
}

// ---------------------------------------------------------------------------

fn run() -> Result<(), String> {
    let cfg = parse_args()?;
    let t_start = Instant::now();
    println!(
        "[repack] opening GGUF {} (mamba={:?} attn={:?} shared={:?} experts={:?} lmhead={:?}, threads={})",
        cfg.gguf.display(),
        cfg.mamba,
        cfg.attn,
        cfg.shared,
        cfg.experts,
        cfg.lmhead,
        cfg.threads
    );
    let gguf = Gguf::open(&cfg.gguf).map_err(|e| format!("open GGUF: {e}"))?;
    let plan = build_plan(&cfg, &gguf)?;
    let imatrix = match &cfg.imatrix {
        Some(path) => {
            let im = Imatrix::load(path)?;
            println!(
                "[repack] imatrix {} loaded (ntok={}, H64s rotated-space)",
                path.display(),
                im.ntok
            );
            Some(im)
        }
        None => None,
    };
    let descs: Vec<TensorDesc> = plan.iter().map(|p| p.desc.clone()).collect();
    let total_len = descs
        .iter()
        .map(|d| {
            let mut end = d.data_off + d.data_len;
            if d.scale_len > 0 {
                end = end.max(d.scale_off + d.scale_len);
            }
            end
        })
        .max()
        .unwrap_or(4096);
    println!(
        "[repack] {} tensors, planned output {:.3} GiB ({} bytes)",
        plan.len(),
        total_len as f64 / (1024.0 * 1024.0 * 1024.0),
        total_len
    );
    if let Some(parent) = cfg.out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create dir: {e}"))?;
        }
    }
    let out_file = create_with_header(&cfg.out, &descs, total_len)
        .map_err(|e| format!("create output: {e}"))?;

    for (i, p) in plan.iter().enumerate() {
        let t0 = Instant::now();
        let imp = if p.kind == TensorKind::KG_I4 && p.desc.h64_signed {
            imatrix
                .as_ref()
                .and_then(|im| im.importance_for(&p.name, p.cols))
        } else {
            None
        };
        process_tensor(&out_file, &gguf, p, cfg.threads, cfg.mse_i4, imp)
            .map_err(|e| format!("repack {}: {e}", p.name))?;
        let mb = (p.desc.data_len + p.desc.scale_len) as f64 / (1024.0 * 1024.0);
        if mb >= 4.0 || i + 1 == plan.len() || i % 20 == 0 {
            println!(
                "[repack] {:>3}/{:<3} {:<34} {:8?} {:8.1} MiB {:.2?}",
                i + 1,
                plan.len(),
                p.name,
                p.kind,
                mb,
                t0.elapsed()
            );
        }
    }
    out_file
        .sync_all()
        .map_err(|e| format!("sync output: {e}"))?;
    let final_len = std::fs::metadata(&cfg.out)
        .map_err(|e| format!("stat output: {e}"))?
        .len();
    println!(
        "[repack] wrote {} ({final_len} bytes, {:.3} GiB) in {:.2?}",
        cfg.out.display(),
        final_len as f64 / (1024.0 * 1024.0 * 1024.0),
        t_start.elapsed()
    );
    if final_len != total_len {
        return Err(format!(
            "output size mismatch: expected {total_len}, got {final_len}"
        ));
    }
    if cfg.verify {
        verify_selected(&gguf, &cfg, &plan)?;
        println!("[repack] total time incl. verify: {:.2?}", t_start.elapsed());
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h64_seeds_and_signs_match_fast_nemotron_c() {
        // Reference values generated from fast_nemotron.c:
        // base = 0xA5A5A5A500000000 ^ ((i+1) * 0x9E3779B97F4A7C15)
        // and make_signs(seed, n) using splitmix64(seed + j*gamma).
        let expected: &[(&str, u64, &[i8])] = &[
            (
                "blk.0.ssm_in.weight",
                0x3b92_dc1c_7f4a_6d04,
                &[-1, -1, 1, 1, -1, -1],
            ),
            (
                "blk.51.ffn_down_exps.weight",
                0x86e1_1c08_db21_0777,
                &[-1, 1, -1, -1, 1, 1],
            ),
            (
                "blk.5.attn_qkv",
                0x10e9_7ffd_fbbe_f96f,
                &[-1, 1, -1, 1, 1, 1],
            ),
            (
                "blk.5.attn_output.weight",
                0x10e9_7ffd_fbbe_ca5c,
                &[-1, 1, -1, -1, 1, 1],
            ),
            (
                "blk.7.ffn_up_shexp.weight",
                0x541e_686e_fa53_f1b9,
                &[1, 1, 1, -1, 1, -1],
            ),
            (
                "output.weight",
                0x7777_abcd_1234_5678,
                &[-1, -1, 1, 1, 1, 1],
            ),
        ];
        for &(name, want_seed, want_signs) in expected {
            let seed = nemotron_npu::nnpu_format::h64_seed_for_tensor(name);
            assert_eq!(seed, want_seed, "seed mismatch for {name}");
            let got = h64_make_signs(seed, want_signs.len());
            for (j, &ws) in want_signs.iter().enumerate() {
                assert_eq!(got[j], ws as f32, "sign[{j}] mismatch for {name}");
            }
        }
    }
}

#[cfg(test)]
mod quant_tests {
    use super::*;

    #[test]
    fn weighted_mse_avx_matches_scalar_and_favours_important_columns() {
        let n = 256usize;
        let mut w = vec![0f32; n];
        let mut imp = vec![1f32; n];
        let mut st = 0x1234_5678_9abc_def0u64;
        for i in 0..n {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((st >> 33) as f32) / (u32::MAX as f32) - 0.5;
            w[i] = u * 2.0;
            if i % 16 == 0 {
                imp[i] = 64.0;
            }
        }
        let mut a = vec![0u8; n / 2];
        let mut b = vec![0u8; n / 2];
        let s1 = quantize_i4_mse_weighted(&w, &imp, &mut a);
        let s2 = if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe { quantize_i4_mse_weighted_avx(&w, &imp, &mut b) }
        } else {
            quantize_i4_mse_weighted(&w, &imp, &mut b)
        };
        assert!((s1 - s2).abs() <= 1e-5, "scalar {s1} avx {s2}");
        let mism = a.iter().zip(b.iter()).filter(|(x, y)| x != y).count();
        assert!(mism <= 2, "weighted quantizer code mismatch {mism}/{}", a.len());
    }

    #[test]
    fn imatrix_importance_mapping_matches_transformer_roles() {
        let z = |n: usize| vec![0f32; n];
        let im = Imatrix {
            im_h: z(IMATRIX_N_LAYERS * IMATRIX_HIDDEN),
            im_mout: z(IMATRIX_N_LAYERS * IMATRIX_MAMBA_INNER),
            im_attno: z(IMATRIX_N_LAYERS * IMATRIX_MAMBA_INNER),
            im_shdown: z(IMATRIX_N_LAYERS * IMATRIX_SHARED_INTER),
            im_exdown: z(IMATRIX_N_LAYERS * IMATRIX_EXPERT_INTER),
            im_lm: z(IMATRIX_HIDDEN),
            ntok: 1,
        };
        assert!(im.importance_for("blk.5.ssm_in.weight", IMATRIX_HIDDEN).is_some());
        assert!(im.importance_for("blk.5.ffn_up_exps.weight", IMATRIX_HIDDEN).is_some());
        assert!(im.importance_for("blk.5.ffn_down_exps.weight", IMATRIX_EXPERT_INTER).is_some());
        assert!(im.importance_for("blk.5.ffn_down_shexp.weight", IMATRIX_SHARED_INTER).is_some());
        assert!(im.importance_for("blk.5.ssm_out.weight", IMATRIX_MAMBA_INNER).is_some());
        assert!(im.importance_for("output.weight", IMATRIX_HIDDEN).is_some());
        assert!(im.importance_for("blk.5.ffn_up_exps.weight", IMATRIX_MAMBA_INNER).is_none());
        assert!(im.importance_for("token_embd.weight", IMATRIX_HIDDEN).is_none());
    }
}
