use super::*;
use crate::gguf::{GgmlType, dequantize};
use half::f16;

fn make_f16(v: f32) -> [u8; 2] {
    f16::from_f32(v).to_le_bytes()
}

fn build_synthetic_row(ty: GgmlType, cols: usize, seed: u64) -> Vec<u8> {
    let bv = ty.block_values();
    let bb = ty.block_bytes();
    let nb = cols / bv;
    let mut out = vec![0u8; nb * bb];
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let mut next_u8 = || -> u8 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 33) as u8
    };
    for b in 0..nb {
        let blk = &mut out[b * bb..(b + 1) * bb];
        for byte in blk.iter_mut() {
            *byte = next_u8();
        }
        let d = ((next_u8() as i32 - 128) as f32) * 0.002;
        let dm = ((next_u8() as i32 - 128) as f32) * 0.001;
        match ty {
            GgmlType::Q4K | GgmlType::Q5K => {
                blk[0..2].copy_from_slice(&make_f16(d));
                blk[2..4].copy_from_slice(&make_f16(dm));
            }
            GgmlType::Q6K => {
                blk[208..210].copy_from_slice(&make_f16(d));
            }
            GgmlType::Iq4Xs | GgmlType::Q8_0 | GgmlType::Iq4Nl => {
                blk[0..2].copy_from_slice(&make_f16(d));
            }
            _ => {}
        }
    }
    out
}

fn ref_dot_q8k(ty: GgmlType, row: &[u8], y: &[BlockQ8K], cols: usize) -> f32 {
    let mut w = vec![0.0f32; cols];
    dequantize(ty, row, &mut w).expect("dequantize");
    let mut sum = 0.0f32;
    for (b, blk) in y.iter().enumerate() {
        let mut s = 0.0f32;
        for i in 0..256 {
            s += w[b * 256 + i] * f32::from(blk.qs[i]);
        }
        sum += s * blk.d;
    }
    sum
}

#[test]
fn avx2_q8k_quant_dots_match_reference() {
    let cols = 512;
    let xs: Vec<Vec<f32>> = (0..4)
        .map(|t| {
            (0..cols).map(|i| (((i * 17 + t * 31) % 97) as f32 - 48.0) * 0.03).collect()
        })
        .collect();
    let xqs: Vec<Vec<BlockQ8K>> = xs
        .iter()
        .map(|v| {
            let mut out = vec![BlockQ8K::default(); cols / 256];
            quantize_row_q8_k(v, &mut out);
            out
        })
        .collect();
    let xf_refs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
    let xq_refs: Vec<&[BlockQ8K]> = xqs.iter().map(Vec::as_slice).collect();

    for ty in [
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Iq4Xs,
        GgmlType::Q8_0,
        GgmlType::Iq4Nl,
    ] {
        let r0 = build_synthetic_row(ty, cols, 11);
        let r1 = build_synthetic_row(ty, cols, 29);

        // Against dequantized Q8_K reference, AVX2 integer SIMD must be near-exact!
        let exp0 = ref_dot_q8k(ty, &r0, &xqs[0], cols);
        let exp1 = ref_dot_q8k(ty, &r1, &xqs[0], cols);

        let got0 = dot_1row(ty, &r0, &xqs[0], &xs[0], cols);
        assert!(
            (got0 - exp0).abs() < 1e-4 * exp0.abs().max(1.0),
            "{ty:?} dot_1row mismatch: got {got0}, expected {exp0}"
        );

        let (g2_0, g2_1) = dot_2rows(ty, &r0, &r1, &xqs[0], &xs[0], cols);
        assert!(
            (g2_0 - exp0).abs() < 1e-4 * exp0.abs().max(1.0)
                && (g2_1 - exp1).abs() < 1e-4 * exp1.abs().max(1.0),
            "{ty:?} dot_2rows mismatch: got ({g2_0}, {g2_1}), expected ({exp0}, {exp1})"
        );

        let batch = dot_row_batch(ty, &r0, &xq_refs, &xf_refs, cols);
        for t in 0..4 {
            let expt = ref_dot_q8k(ty, &r0, &xqs[t], cols);
            assert!(
                (batch[t] - expt).abs() < 1e-4 * expt.abs().max(1.0),
                "{ty:?} batch[{t}] mismatch: got {}, expected {expt}",
                batch[t]
            );
        }
    }
}
