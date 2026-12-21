//! Minimal ELF loader: allocate SHF_ALLOC sections into BOs, apply relocs,
//! patch JIT input/output pointers, resolve the MappedInference entry.

use std::collections::HashMap;
use std::sync::Arc;

use crate::drm::{Bo, Device, Res};
use crate::elf_writer::*;
use crate::uapi::*;

pub struct SectionBuf {
    pub name: String,
    pub sh_type: u32,
    pub flags: u64,
    pub size: u64,
    pub vpu: u64,
    pub cpu: *mut u8,
    pub bo: Option<Arc<Bo>>,
    pub bo_off: usize,
}

pub struct LoadedBlob {
    pub sections: Vec<SectionBuf>,
    pub by_name: HashMap<String, usize>,
    pub entry_vpu: u64,
}

impl LoadedBlob {
    pub fn section(&self, name: &str) -> Option<&SectionBuf> {
        self.by_name.get(name).map(|&i| &self.sections[i])
    }

    pub fn all_bos(&self) -> Vec<Arc<Bo>> {
        let mut out: Vec<Arc<Bo>> = Vec::new();
        let mut seen: Vec<u32> = Vec::new();
        for s in &self.sections {
            if let Some(b) = &s.bo {
                if !seen.contains(&b.handle()) {
                    seen.push(b.handle());
                    out.push(b.clone());
                }
            }
        }
        out
    }
}

#[derive(Clone, Copy)]
struct Shdr {
    name: u32,
    ty: u32,
    flags: u64,
    offset: u64,
    size: u64,
    link: u32,
    info: u32,
    align: u64,
}

fn rd_u16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes(b[o..o + 2].try_into().unwrap())
}
fn rd_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn rd_u64(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

fn cstr(bytes: &[u8], off: usize) -> String {
    if off >= bytes.len() {
        return String::new();
    }
    let end = bytes[off..]
        .iter()
        .position(|&b| b == 0)
        .map(|p| off + p)
        .unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[off..end]).into_owned()
}

/// Load the ELF into BOs on `dev`. If `input_vpu` or `output_vpu` are nonzero
/// the JIT `.rlt.inputs` / `.rlt.outputs` relocations are applied immediately.
pub fn load_blob(
    dev: &Arc<Device>,
    blob: &[u8],
    input_vpu: u64,
    output_vpu: u64,
    input_off: usize,
    output_off: usize,
) -> Res<LoadedBlob> {
    if blob.len() < 64 || &blob[0..4] != b"\x7fELF" || blob[4] != 2 || blob[5] != 1 {
        return Err("not an ELF64 little-endian blob".to_string());
    }
    let shoff = rd_u64(blob, 40) as usize;
    let shentsize = rd_u16(blob, 58) as usize;
    let shnum = rd_u16(blob, 60) as usize;
    let shstrndx = rd_u16(blob, 62) as usize;
    if shentsize < 64 || shoff + shnum * shentsize > blob.len() || shstrndx >= shnum {
        return Err("bad ELF section table".to_string());
    }
    let mut shdrs = Vec::with_capacity(shnum);
    for i in 0..shnum {
        let o = shoff + i * shentsize;
        shdrs.push(Shdr {
            name: rd_u32(blob, o),
            ty: rd_u32(blob, o + 4),
            flags: rd_u64(blob, o + 8),
            offset: rd_u64(blob, o + 24),
            size: rd_u64(blob, o + 32),
            link: rd_u32(blob, o + 40),
            info: rd_u32(blob, o + 44),
            align: rd_u64(blob, o + 48),
        });
    }
    let shstr_sh = shdrs[shstrndx];
    let shstr = &blob[shstr_sh.offset as usize..(shstr_sh.offset + shstr_sh.size) as usize];
    let mut names = Vec::with_capacity(shnum);
    for s in &shdrs {
        names.push(cstr(shstr, s.name as usize));
    }

    // Pack all SHF_ALLOC sections into a small number of BOs grouped by
    // target memory attribute (FW exec / SHAVE / DMA / NOBITS profiler).
    // Fewer BO handles per submit lowers DRM ioctl overhead.
    let group_of = |sh: Shdr| -> u8 {
        if sh.flags & SHF_ALLOC == 0 { return 0; }
        if sh.ty == SHT_NOBITS { return 4; }
        if sh.flags & VPU_SHF_PROC_SHAVE != 0 { return 3; }
        if sh.flags & SHF_EXECINSTR != 0 { return 1; }
        2
    };
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); 5];
    for (i, sh) in shdrs.iter().enumerate() {
        let g = group_of(*sh) as usize;
        if g != 0 { groups[g].push(i); }
    }
    let mut sec_off = vec![0usize; shnum];
    let mut group_bo: Vec<Option<Arc<Bo>>> = vec![None; 5];
    let mut group_base: Vec<u64> = vec![0; 5];
    for g in 1..5 {
        if groups[g].is_empty() { continue; }
        let mut total = 0usize;
        for &i in &groups[g] {
            let a = shdrs[i].align.max(64) as usize;
            total = (total + a - 1) / a * a;
            sec_off[i] = total;
            total += shdrs[i].size as usize;
        }
        let flags = match g {
            1 => BO_WC_FW,
            3 => BO_WC_SHAVE,
            _ => BO_WC_DMA,
        };
        let bo = dev.create_bo(total.max(1), flags)?;
        if g == 4 {
            bo.zero();
        }
        for &i in &groups[g] {
            let sh = shdrs[i];
            let sz = sh.size as usize;
            if sh.ty != SHT_NOBITS && sz > 0 {
                let o = sh.offset as usize;
                if o + sz > blob.len() {
                    return Err(format!("section {} data out of bounds", names[i]));
                }
                bo.write(sec_off[i], &blob[o..o + sz]);
            }
        }
        group_base[g] = bo.vpu_addr();
        group_bo[g] = Some(bo);
    }
    let mut sections = Vec::with_capacity(shnum);
    let mut by_name = HashMap::new();
    let mut sec_vpu = vec![0u64; shnum];
    for i in 0..shnum {
        let sh = shdrs[i];
        let name = names[i].clone();
        let g = group_of(sh) as usize;
        if g != 0 {
            let bo = group_bo[g].as_ref().unwrap();
            let off = sec_off[i];
            let vpu = group_base[g] + off as u64;
            sec_vpu[i] = vpu;
            let cpu = if bo.cpu().is_null() { std::ptr::null_mut() } else { unsafe { bo.cpu().add(off) } };
            if !name.is_empty() {
                by_name.insert(name.clone(), sections.len());
            }
            sections.push(SectionBuf {
                name,
                sh_type: sh.ty,
                flags: sh.flags,
                size: sh.size,
                vpu,
                cpu,
                bo: Some(bo.clone()),
                bo_off: off,
            });
        } else {
            if !name.is_empty() {
                by_name.insert(name.clone(), sections.len());
            }
            sections.push(SectionBuf {
                name,
                sh_type: sh.ty,
                flags: sh.flags,
                size: sh.size,
                vpu: 0,
                cpu: std::ptr::null_mut(),
                bo: None,
                bo_off: 0,
            });
        }
    }

    // Apply all relocations.
    for (i, sh) in shdrs.iter().enumerate() {
        if sh.ty != SHT_RELA {
            continue;
        }
        let target = sh.info as usize;
        if target == 0 || target >= shnum || sections[target].bo.is_none() {
            continue;
        }
        let o = sh.offset as usize;
        let sz = sh.size as usize;
        if o + sz > blob.len() {
            return Err("rela section out of bounds".to_string());
        }
        let target_bo = sections[target].bo.as_ref().unwrap().clone();
        let is_jit = sh.flags & VPU_SHF_JIT != 0;
        let base = if is_jit {
            if sh.flags & VPU_SHF_USERINPUT != 0 {
                input_vpu.wrapping_add(input_off as u64)
            } else if sh.flags & VPU_SHF_USEROUTPUT != 0 {
                output_vpu.wrapping_add(output_off as u64)
            } else if sh.flags & VPU_SHF_PROFOUTPUT != 0 {
                0
            } else {
                return Err(format!("JIT reloc section {} without IO flag", names[i]));
            }
        } else {
            0
        };
        let symtab = sh.link as usize;
        let num = sz / 24;
        for j in 0..num {
            let ro = o + j * 24;
            let offset = rd_u64(blob, ro) as usize;
            let info = rd_u64(blob, ro + 8);
            let addend = rd_u64(blob, ro + 16) as i64;
            let sym = (info >> 32) as usize;
            let rtype = (info & 0xffff_ffff) as u32;
            let value = if is_jit {
                base.wrapping_add(addend as u64)
            } else {
                if symtab == 0 || symtab >= shnum || shdrs[symtab].ty != SHT_SYMTAB {
                    return Err("bad symtab link in rela".to_string());
                }
                let st = shdrs[symtab];
                let st_off = st.offset as usize + sym * 24;
                if sym == 0 || st_off + 24 > blob.len() {
                    return Err("symbol index out of bounds".to_string());
                }
                let shndx = rd_u16(blob, st_off + 6) as usize;
                let st_value = rd_u64(blob, st_off + 8);
                let sym_base = if shndx != 0 && shndx < shnum {
                    sec_vpu[shndx].wrapping_add(st_value)
                } else {
                    st_value
                };
                sym_base.wrapping_add(addend as u64)
            };
            if offset + 4 > sections[target].size as usize {
                return Err("relocation offset out of target section".to_string());
            }
            match rtype {
                R_VPU_64 => {
                    if offset + 8 > sections[target].size as usize {
                        return Err("R_VPU_64 out of bounds".to_string());
                    }
                    target_bo.write(sections[target].bo_off + offset, &value.to_le_bytes());
                }
                R_VPU_32 => {
                    target_bo.write(sections[target].bo_off + offset, &(value as u32).to_le_bytes());
                }
                other => return Err(format!("unsupported relocation type {other}")),
            }
        }
    }

    // Entry symbol: first STT_ENTRY in any SHT_SYMTAB.
    let mut entry_vpu = 0u64;
    'outer: for sh in &shdrs {
        if sh.ty != SHT_SYMTAB {
            continue;
        }
        let num = sh.size as usize / 24;
        let base = sh.offset as usize;
        for j in 0..num {
            let so = base + j * 24;
            if so + 24 > blob.len() {
                break;
            }
            let info = blob[so + 4];
            let typ = info & 0xf;
            if typ == VPU_STT_ENTRY {
                let shndx = rd_u16(blob, so + 6) as usize;
                let value = rd_u64(blob, so + 8);
                if shndx < shnum && sections[shndx].bo.is_some() {
                    entry_vpu = sec_vpu[shndx].wrapping_add(value);
                    break 'outer;
                }
            }
        }
    }
    if entry_vpu == 0 {
        return Err("no MappedInference entry symbol".to_string());
    }

    Ok(LoadedBlob {
        sections,
        by_name,
        entry_vpu,
    })
}
