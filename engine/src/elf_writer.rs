//! Minimal ELF64 writer with sections, symtabs and RELA relocations.

#![allow(dead_code)]

use std::mem::size_of;

pub const SHT_NULL: u32 = 0;
pub const SHT_PROGBITS: u32 = 1;
pub const SHT_SYMTAB: u32 = 2;
pub const SHT_STRTAB: u32 = 3;
pub const SHT_RELA: u32 = 4;
pub const SHT_NOTE: u32 = 7;
pub const SHT_NOBITS: u32 = 8;
pub const VPU_SHT_NETDESC: u32 = 0x8aaa_aaaa;
pub const VPU_SHT_PLATFORM_INFO: u32 = 0x8aaa_aaaf;

pub const SHF_WRITE: u64 = 0x1;
pub const SHF_ALLOC: u64 = 0x2;
pub const SHF_EXECINSTR: u64 = 0x4;
pub const SHF_INFO_LINK: u64 = 0x40;
pub const VPU_SHF_JIT: u64 = 0x0010_0000;
pub const VPU_SHF_USERINPUT: u64 = 0x0020_0000;
pub const VPU_SHF_USEROUTPUT: u64 = 0x0040_0000;
pub const VPU_SHF_PROFOUTPUT: u64 = 0x0080_0000;
pub const VPU_SHF_PROC_DPU: u64 = 0x1000_0000;
pub const VPU_SHF_PROC_DMA: u64 = 0x2000_0000;
pub const VPU_SHF_PROC_SHAVE: u64 = 0x4000_0000;

pub const STB_GLOBAL: u8 = 1;
pub const STT_OBJECT: u8 = 1;
pub const VPU_STT_ENTRY: u8 = 10;
pub const R_VPU_64: u32 = 0;
pub const R_VPU_32: u32 = 4;
pub const NT_NPU_MPI_VERSION: u32 = 0xa000;

#[derive(Clone)]
struct Sym {
    name: String,
    info: u8,
    other: u8,
    shndx: u16,
    value: u64,
    size: u64,
}

#[derive(Clone, Copy)]
struct Rela {
    offset: u64,
    info: u64,
    addend: i64,
}

struct Sec {
    name: String,
    ty: u32,
    flags: u64,
    align: u64,
    link: u32,
    info: u32,
    entsize: u64,
    nobits: bool,
    data: Vec<u8>,
    nobits_size: u64,
    symbols: Vec<Sym>,
    relocs: Vec<Rela>,
}

pub struct ElfWriter {
    sections: Vec<Sec>,
}

fn align_up(v: usize, a: usize) -> usize {
    if a <= 1 {
        v
    } else {
        (v + a - 1) / a * a
    }
}

pub fn version_note(name: &[u8; 4], note_type: u32, version: (u32, u32, u32)) -> Vec<u8> {
    let mut n = Vec::with_capacity(32);
    n.extend_from_slice(&4u32.to_le_bytes());
    n.extend_from_slice(&16u32.to_le_bytes());
    n.extend_from_slice(&note_type.to_le_bytes());
    n.extend_from_slice(name);
    n.extend_from_slice(&0u32.to_le_bytes());
    n.extend_from_slice(&version.0.to_le_bytes());
    n.extend_from_slice(&version.1.to_le_bytes());
    n.extend_from_slice(&version.2.to_le_bytes());
    n
}

/// VPU_SHT_PLATFORM_INFO: ArchKind::NPU4000 = 4.
pub fn build_platform_info() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&1u64.to_le_bytes()); // element count
    out.extend_from_slice(&8u64.to_le_bytes()); // element size
    out.extend_from_slice(&4u64.to_le_bytes());
    out
}

/// Minimal VPU_SHT_NETDESC payload: input/output TensorRefs.
pub fn build_network_metadata(
    input_name: &str,
    in_bytes: usize,
    output_name: &str,
    out_bytes: usize,
) -> Vec<u8> {
    fn tensor(name: &str, len: usize) -> Vec<u8> {
        let mut t = vec![0u8; 384];
        t[0..8].copy_from_slice(&(len as u64).to_le_bytes()); // strides[0]
        t[72..76].copy_from_slice(&1u32.to_le_bytes()); // dimensions[0]
        t[76..80].copy_from_slice(&(len as u32).to_le_bytes()); // dimensions[1]
        let n = name.len().min(255);
        t[104..104 + n].copy_from_slice(&name.as_bytes()[..n]); // name[256]
        t[368..372].copy_from_slice(&3u32.to_le_bytes()); // data_type = FP16
        t[372..376].copy_from_slice(&2u32.to_le_bytes()); // dims_size
        t[376..380].copy_from_slice(&2u32.to_le_bytes()); // strides_size
        t
    }
    let mut out = Vec::new();
    let mut desc_offs = Vec::new();
    let mut push = |count: u64, esize: u64, data: &[u8]| {
        let d_off = out.len();
        desc_offs.push(d_off);
        out.extend_from_slice(&(d_off as u64 + 32).to_le_bytes()); // data offset
        out.extend_from_slice(&0u64.to_le_bytes()); // next desc
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&esize.to_le_bytes());
        out.extend_from_slice(data);
        while out.len() % 8 != 0 {
            out.push(0);
        }
    };
    let mut ident = vec![0u8; 512];
    ident[..7].copy_from_slice(b"NPU4000");
    ident[256..259].copy_from_slice(b"ref");
    push(1, 512, &ident);
    let mut rr = vec![0u8; 12];
    rr[0..4].copy_from_slice(&1_375_232u32.to_le_bytes());
    rr[10] = 6;
    push(1, 12, &rr);
    let tin = tensor(input_name, in_bytes);
    let tout = tensor(output_name, out_bytes);
    for (data, cnt) in [
        (&tin[..], 1u64),
        (&tout[..], 1u64),
        (&tin[..], 1u64),
        (&tout[..], 1u64),
    ] {
        push(cnt, 384, data);
    }
    for _ in 0..4 {
        push(0, 0, &[]);
    }
    for i in 0..desc_offs.len() - 1 {
        let next = desc_offs[i + 1] as u64;
        out[desc_offs[i] + 8..desc_offs[i] + 16].copy_from_slice(&next.to_le_bytes());
    }
    out
}

impl ElfWriter {
    pub fn new() -> ElfWriter {
        ElfWriter {
            sections: vec![Sec {
                name: String::new(),
                ty: SHT_NULL,
                flags: 0,
                align: 0,
                link: 0,
                info: 0,
                entsize: 0,
                nobits: false,
                data: Vec::new(),
                nobits_size: 0,
                symbols: Vec::new(),
                relocs: Vec::new(),
            }],
        }
    }

    fn push(&mut self, sec: Sec) -> usize {
        self.sections.push(sec);
        self.sections.len() - 1
    }

    pub fn add_data(
        &mut self,
        name: &str,
        ty: u32,
        flags: u64,
        align: u64,
        data: Vec<u8>,
    ) -> usize {
        let size = data.len();
        self.push(Sec {
            name: name.to_string(),
            ty,
            flags,
            align,
            link: 0,
            info: 0,
            entsize: 0,
            nobits: false,
            data,
            nobits_size: size as u64,
            symbols: Vec::new(),
            relocs: Vec::new(),
        })
    }

    pub fn add_nobits(
        &mut self,
        name: &str,
        ty: u32,
        flags: u64,
        align: u64,
        size: u64,
    ) -> usize {
        self.push(Sec {
            name: name.to_string(),
            ty,
            flags,
            align,
            link: 0,
            info: 0,
            entsize: 0,
            nobits: true,
            data: Vec::new(),
            nobits_size: size,
            symbols: Vec::new(),
            relocs: Vec::new(),
        })
    }

    pub fn add_symtab(&mut self, name: &str, flags: u64) -> usize {
        self.push(Sec {
            name: name.to_string(),
            ty: SHT_SYMTAB,
            flags,
            align: 8,
            link: 0,
            info: 1,
            entsize: size_of::<Sym>() as u64,
            nobits: false,
            data: Vec::new(),
            nobits_size: 0,
            symbols: vec![Sym {
                name: String::new(),
                info: 0,
                other: 0,
                shndx: 0,
                value: 0,
                size: 0,
            }],
            relocs: Vec::new(),
        })
    }

    pub fn add_symbol(
        &mut self,
        symtab: usize,
        name: &str,
        typ: u8,
        shndx: u16,
        value: u64,
        size: u64,
    ) -> usize {
        let syms = &mut self.sections[symtab].symbols;
        syms.push(Sym {
            name: name.to_string(),
            info: (STB_GLOBAL << 4) | (typ & 0xf),
            other: 0,
            shndx,
            value,
            size,
        });
        syms.len() - 1
    }

    pub fn add_rela_section(
        &mut self,
        name: &str,
        flags: u64,
        target: usize,
        symtab: usize,
    ) -> usize {
        self.push(Sec {
            name: name.to_string(),
            ty: SHT_RELA,
            flags: flags | SHF_INFO_LINK,
            align: 8,
            link: symtab as u32,
            info: target as u32,
            entsize: 24,
            nobits: false,
            data: Vec::new(),
            nobits_size: 0,
            symbols: Vec::new(),
            relocs: Vec::new(),
        })
    }

    pub fn add_reloc(
        &mut self,
        rela: usize,
        offset: u64,
        sym: usize,
        addend: i64,
        r_type: u32,
    ) {
        self.sections[rela].relocs.push(Rela {
            offset,
            info: ((sym as u64) << 32) | r_type as u64,
            addend,
        });
    }

    fn build_string_table(names: impl Iterator<Item = String>) -> (Vec<u8>, Vec<u32>) {
        let mut data = vec![0u8];
        let mut offs = Vec::new();
        for n in names {
            let off = if n.is_empty() {
                0
            } else {
                let o = data.len() as u32;
                data.extend_from_slice(n.as_bytes());
                data.push(0);
                o
            };
            offs.push(off);
        }
        (data, offs)
    }

    pub fn finish(mut self) -> Vec<u8> {
        // 1. Materialize symtabs and relocation sections into data bytes.
        let mut sym_names = Vec::new();
        let mut sym_positions: Vec<Vec<usize>> = Vec::new();
        for (idx, sec) in self.sections.iter().enumerate() {
            if sec.ty == SHT_SYMTAB {
                let mut pos = Vec::with_capacity(sec.symbols.len());
                for s in &sec.symbols {
                    pos.push(sym_names.len());
                    sym_names.push(s.name.clone());
                }
                sym_positions.push(pos);
                let _ = idx;
            } else {
                sym_positions.push(Vec::new());
            }
        }
        let (strtab, str_offs) = Self::build_string_table(sym_names.into_iter());
        let mut str_cursor = 0usize;
        for (idx, sec) in self.sections.iter_mut().enumerate() {
            if sec.ty == SHT_SYMTAB {
                let mut data = Vec::with_capacity(sec.symbols.len() * 24);
                for (si, s) in sec.symbols.iter().enumerate() {
                    let noff = if si == 0 {
                        0u32
                    } else {
                        str_offs[str_cursor]
                    };
                    if si != 0 {
                        str_cursor += 1;
                    }
                    data.extend_from_slice(&noff.to_le_bytes());
                    data.push(s.info);
                    data.push(s.other);
                    data.extend_from_slice(&s.shndx.to_le_bytes());
                    data.extend_from_slice(&s.value.to_le_bytes());
                    data.extend_from_slice(&s.size.to_le_bytes());
                }
                sec.data = data;
                sec.nobits_size = sec.data.len() as u64;
            } else if sec.ty == SHT_RELA {
                let mut data = Vec::with_capacity(sec.relocs.len() * 24);
                for r in &sec.relocs {
                    data.extend_from_slice(&r.offset.to_le_bytes());
                    data.extend_from_slice(&r.info.to_le_bytes());
                    data.extend_from_slice(&r.addend.to_le_bytes());
                }
                sec.data = data;
                sec.nobits_size = sec.data.len() as u64;
            }
            let _ = idx;
        }
        let strtab_idx = self.add_data(".strtab", SHT_STRTAB, 0, 1, strtab);
        for sec in self.sections.iter_mut() {
            if sec.ty == SHT_SYMTAB {
                sec.link = strtab_idx as u32;
                sec.info = 1;
            }
        }

        // 2. Add .shstrtab.
        let shstr_idx = self.push(Sec {
            name: ".shstrtab".to_string(),
            ty: SHT_STRTAB,
            flags: 0,
            align: 1,
            link: 0,
            info: 0,
            entsize: 0,
            nobits: false,
            data: Vec::new(),
            nobits_size: 0,
            symbols: Vec::new(),
            relocs: Vec::new(),
        });
        let sec_names: Vec<String> = self.sections.iter().map(|s| s.name.clone()).collect();
        let (shstr, shstr_offs) = Self::build_string_table(sec_names.into_iter());
        self.sections[shstr_idx].data = shstr;
        self.sections[shstr_idx].nobits_size = self.sections[shstr_idx].data.len() as u64;

        // 3. Layout file.
        let nsec = self.sections.len();
        let mut off = 64usize;
        let mut sec_offsets = Vec::with_capacity(nsec);
        for sec in &self.sections {
            if sec.ty == SHT_NULL {
                sec_offsets.push(0);
                continue;
            }
            let a = sec.align.max(1) as usize;
            off = align_up(off, a);
            sec_offsets.push(off);
            if !sec.nobits {
                off += sec.data.len();
            }
        }
        let shoff = align_up(off, 8);
        let total = shoff + nsec * 64;
        let mut out = vec![0u8; total];

        // ELF header.
        out[0..4].copy_from_slice(b"\x7fELF");
        out[4] = 2; // ELFCLASS64
        out[5] = 1; // ELFDATA2LSB
        out[6] = 1; // EV_CURRENT
        out[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL
        out[20..24].copy_from_slice(&1u32.to_le_bytes());
        out[40..48].copy_from_slice(&(shoff as u64).to_le_bytes());
        out[52..54].copy_from_slice(&64u16.to_le_bytes());
        out[58..60].copy_from_slice(&64u16.to_le_bytes());
        out[60..62].copy_from_slice(&(nsec as u16).to_le_bytes());
        out[62..64].copy_from_slice(&(shstr_idx as u16).to_le_bytes());

        // Section data.
        for (i, sec) in self.sections.iter().enumerate() {
            if sec.ty == SHT_NULL {
                continue;
            }
            if !sec.nobits && !sec.data.is_empty() {
                let o = sec_offsets[i];
                out[o..o + sec.data.len()].copy_from_slice(&sec.data);
            }
        }
        // Section headers.
        for (i, sec) in self.sections.iter().enumerate() {
            let o = shoff + i * 64;
            let hdr = &mut out[o..o + 64];
            hdr[0..4].copy_from_slice(&shstr_offs[i].to_le_bytes());
            hdr[4..8].copy_from_slice(&sec.ty.to_le_bytes());
            hdr[8..16].copy_from_slice(&sec.flags.to_le_bytes());
            hdr[24..32].copy_from_slice(&(sec_offsets[i] as u64).to_le_bytes());
            hdr[32..40].copy_from_slice(&sec.nobits_size.to_le_bytes());
            hdr[40..44].copy_from_slice(&sec.link.to_le_bytes());
            hdr[44..48].copy_from_slice(&sec.info.to_le_bytes());
            hdr[48..56].copy_from_slice(&sec.align.to_le_bytes());
            hdr[56..64].copy_from_slice(&sec.entsize.to_le_bytes());
        }
        let _ = sym_positions;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writer_emit_and_section_table() {
        let mut w = ElfWriter::new();
        let text = w.add_data("text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 64, vec![1, 2, 3, 4]);
        let symtab = w.add_symtab(".symtab", 0);
        let s_text = w.add_symbol(symtab, "symText", STT_OBJECT, text as u16, 0, 4);
        let entry = w.add_symbol(symtab, "MappedInference", VPU_STT_ENTRY, text as u16, 0, 0);
        w.add_symbol(symtab, "entry2", VPU_STT_ENTRY, text as u16, 0, 0);
        let rela = w.add_rela_section(".rlt", SHF_INFO_LINK, text, symtab);
        w.add_reloc(rela, 0, s_text, 8, R_VPU_64);
        let _ = entry;
        let blob = w.finish();
        assert_eq!(&blob[0..4], b"\x7fELF");
        let shoff = u64::from_le_bytes(blob[40..48].try_into().unwrap()) as usize;
        let shnum = u16::from_le_bytes(blob[60..62].try_into().unwrap()) as usize;
        let shstrndx = u16::from_le_bytes(blob[62..64].try_into().unwrap()) as usize;
        let shstr_hdr = shoff + shstrndx * 64;
        let shstr_off = u64::from_le_bytes(blob[shstr_hdr + 24..shstr_hdr + 32].try_into().unwrap()) as usize;
        let shstr_size = u64::from_le_bytes(blob[shstr_hdr + 32..shstr_hdr + 40].try_into().unwrap()) as usize;
        let names = &blob[shstr_off..shstr_off + shstr_size];
        assert!(names.windows(7).any(|x| x == b".symtab"));
        assert_eq!(shnum, 6); // null + text + symtab + rela + strtab + shstrtab
    }
}
