//! Native NPU40xx KG table format for per-OC INT4 and INT8 weights.

pub const SPARSITY_PTR_WHEN_NO_SPARSITY: u32 = 0x00FF_FFFF;
pub const WMODE_I8: u32 = 0x2;
pub const WMODE_I4: u32 = 0x3;
pub const WEIGHT_SET_BYTE_ALIGNMENT: usize = 16;
pub const KG_ENTRY_BYTES: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quant {
    I4,
    I8,
}

impl Quant {
    pub fn wmode(self) -> u32 {
        match self {
            Quant::I4 => WMODE_I4,
            Quant::I8 => WMODE_I8,
        }
    }

    pub fn stride(self, k: usize) -> usize {
        match self {
            Quant::I4 => kg_set_stride(k),
            Quant::I8 => align_up(k, 16),
        }
    }

    pub fn code(self, w: f32, scale: f32) -> i8 {
        match self {
            Quant::I4 => i4_code(w, scale),
            Quant::I8 => i8_code(w, scale),
        }
    }
}

pub fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) / a * a
}

/// Per-OC INT4 code: clamp(round((w + 8s)/s), 0, 15) - 8.
pub fn i4_code(w: f32, scale: f32) -> i8 {
    let q = ((w + 8.0 * scale) / scale).round().clamp(0.0, 15.0) as i8;
    q - 8
}

/// Per-OC INT8 code: clamp(round(w/s), -127, 127).
pub fn i8_code(w: f32, scale: f32) -> i8 {
    (w / scale).round().clamp(-127.0, 127.0) as i8
}

/// INT4 KG data set stride: align16(ceil(K/2)).
pub fn kg_set_stride(k: usize) -> usize {
    align_up((k + 1) / 2, WEIGHT_SET_BYTE_ALIGNMENT)
}

/// Write one signed code into a packed KG weight set.
pub fn write_set_code(data: &mut [u8], q: Quant, set_off: usize, k: usize, code: i8) {
    match q {
        Quant::I4 => {
            let nib = (code & 0xF) as u8;
            let off = set_off + k / 2;
            if k % 2 == 0 {
                data[off] |= nib;
            } else {
                data[off] |= nib << 4;
            }
        }
        Quant::I8 => data[set_off + k] = code as u8,
    }
}

/// Write one 16-B KG table entry.
pub fn write_kg_entry(table: &mut [u8], entry: usize, data_off: u32, scale: f32) {
    let off = entry * KG_ENTRY_BYTES;
    table[off..off + 4].copy_from_slice(&data_off.to_le_bytes());
    table[off + 4..off + 8].copy_from_slice(&SPARSITY_PTR_WHEN_NO_SPARSITY.to_le_bytes());
    table[off + 8..off + 12].copy_from_slice(&scale.to_le_bytes());
    table[off + 12..off + 16].copy_from_slice(&0u32.to_le_bytes());
}

/// Table entry whose data offset is local within a streamed chunk.
pub fn write_kg_entry_local(
    table: &mut [u8],
    entry: usize,
    local_row: usize,
    stride: usize,
    scale: f32,
) {
    write_kg_entry(table, entry, 0x240 + (local_row * stride) as u32, scale);
}

pub fn kg_table_per_oc(data_offsets: &[usize], scales: &[f32], biases: &[f32]) -> Vec<u8> {
    assert_eq!(data_offsets.len(), scales.len());
    assert_eq!(data_offsets.len(), biases.len());
    let mut out = vec![0u8; data_offsets.len() * KG_ENTRY_BYTES];
    for (e, (&off, (&scale, &bias))) in data_offsets
        .iter()
        .zip(scales.iter().zip(biases.iter()))
        .enumerate()
    {
        let o = e * KG_ENTRY_BYTES;
        out[o..o + 4].copy_from_slice(&(off as u32).to_le_bytes());
        out[o + 4..o + 8].copy_from_slice(&SPARSITY_PTR_WHEN_NO_SPARSITY.to_le_bytes());
        out[o + 8..o + 12].copy_from_slice(&scale.to_le_bytes());
        out[o + 12..o + 16].copy_from_slice(&(bias / scale).to_le_bytes());
    }
    out
}

pub fn pack_i4_set(codes: &[i8]) -> Vec<u8> {
    assert!(codes.len() % 16 == 0);
    let mut out = vec![0u8; kg_set_stride(codes.len())];
    for (k, &code) in codes.iter().enumerate() {
        write_set_code(&mut out, Quant::I4, 0, k, code);
    }
    out
}

pub fn pack_i8_set(codes: &[i8]) -> Vec<u8> {
    let mut out = vec![0u8; align_up(codes.len(), 16)];
    for (k, &code) in codes.iter().enumerate() {
        write_set_code(&mut out, Quant::I8, 0, k, code);
    }
    out
}

pub fn decode_i4_set(bytes: &[u8], elems: usize) -> Vec<i8> {
    assert_eq!(bytes.len(), kg_set_stride(elems));
    let mut out = vec![0i8; elems];
    for k in 0..elems {
        let byte = bytes[k / 2];
        let nib = if k % 2 == 0 { byte & 0xF } else { (byte >> 4) & 0xF };
        out[k] = if nib >= 8 { nib as i8 - 16 } else { nib as i8 };
    }
    out
}

/// Pack `rows` output rows starting at `row_base` into a weight pool:
/// `data` is row-major `[rows_total][stride]`-sized storage starting at
/// `row_base`, `table` similarly `[rows_total][16]`. `local_row(row)` maps a
/// global row to its chunk-local index (for the KG word-0 data pointer).
#[allow(clippy::too_many_arguments)]
pub fn pack_pool_rows<F, L>(
    data: &mut [u8],
    table: &mut [u8],
    q: Quant,
    k: usize,
    row_base: usize,
    rows: usize,
    scales: &[f32],
    local_row: L,
    mut weight_at: F,
) where
    F: FnMut(usize, usize) -> f32,
    L: Fn(usize) -> usize,
{
    let stride = q.stride(k);
    for r in 0..rows {
        let row = row_base + r;
        let scale = scales[row];
        let set_off = row * stride;
        for kk in 0..k {
            let w = weight_at(row, kk);
            let code = q.code(w, scale);
            write_set_code(data, q, set_off, kk, code);
        }
        let t_off = row * KG_ENTRY_BYTES;
        let data_off = 0x240 + (local_row(row) * stride) as u32;
        let dst = &mut table[t_off..t_off + KG_ENTRY_BYTES];
        dst[0..4].copy_from_slice(&data_off.to_le_bytes());
        dst[4..8].copy_from_slice(&SPARSITY_PTR_WHEN_NO_SPARSITY.to_le_bytes());
        dst[8..12].copy_from_slice(&scale.to_le_bytes());
        dst[12..16].copy_from_slice(&0u32.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strides_and_codes() {
        assert_eq!(kg_set_stride(256), 128);
        assert_eq!(kg_set_stride(1536), 768);
        assert_eq!(kg_set_stride(2688), 1344);
        assert_eq!(kg_set_stride(1856), 928);
        assert_eq!(Quant::I8.stride(2688), 2688);
        let s = 0.25f32;
        assert_eq!(i4_code(0.0, s), 0);
        assert_eq!(i4_code(1.75, s), 7);
        assert_eq!(i4_code(-2.0, s), -8);
        assert_eq!(i4_code(8.0, s), 7);
        assert_eq!(i8_code(1.0, 1.0 / 127.0), 127);
        assert_eq!(i8_code(-1.0, 1.0 / 127.0), -127);
    }

    #[test]
    fn nibble_order_and_roundtrip() {
        let codes: Vec<i8> = (0..32).map(|i| (i % 16) as i8 - 8).collect();
        let packed = pack_i4_set(&codes);
        assert_eq!(packed.len(), 16);
        assert_eq!(decode_i4_set(&packed, 32), codes);
        let set = pack_i8_set(&[-127, -8, 0, 7, 127]);
        assert_eq!(set.len(), 16);
        assert_eq!(&set[..5], &[-127i8 as u8, 248, 0, 7, 127]);
    }

    #[test]
    fn table_entry_bias_predivided() {
        let e = kg_table_entry_for_test(0x240, 0.25, 4.0);
        assert_eq!(
            u32::from_le_bytes(e[0..4].try_into().unwrap()),
            0x240
        );
        assert_eq!(
            u32::from_le_bytes(e[4..8].try_into().unwrap()),
            SPARSITY_PTR_WHEN_NO_SPARSITY
        );
        assert_eq!(f32::from_le_bytes(e[8..12].try_into().unwrap()), 0.25);
        assert_eq!(f32::from_le_bytes(e[12..16].try_into().unwrap()), 16.0);
        let t = kg_table_per_oc(&[0x240, 0x260], &[0.5, 0.25], &[0.0, 0.0]);
        assert_eq!(t.len(), 32);
        assert_eq!(f32::from_le_bytes(t[8..12].try_into().unwrap()), 0.5);
        assert_eq!(f32::from_le_bytes(t[24..28].try_into().unwrap()), 0.25);
    }

    fn kg_table_entry_for_test(data_off: u32, scale: f32, bias: f32) -> [u8; 16] {
        let mut e = [0u8; 16];
        e[0..4].copy_from_slice(&data_off.to_le_bytes());
        e[4..8].copy_from_slice(&SPARSITY_PTR_WHEN_NO_SPARSITY.to_le_bytes());
        e[8..12].copy_from_slice(&scale.to_le_bytes());
        e[12..16].copy_from_slice(&(bias / scale).to_le_bytes());
        e
    }
}
