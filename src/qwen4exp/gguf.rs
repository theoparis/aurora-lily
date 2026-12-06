//! Qwen3.8-Flash-Next from a GGUF file in llama.cpp's `qwen4exp` schema
//! (antirez's ds4 publishes it at Q2: IQ2_XXS gate/up and Q2_K down
//! experts, Q8_0 projections, F16 hyper-connection mixers, F32 norms and
//! routers). The blocks are read in place (`kernels::qwen_gguf`), except
//! where the file's layout differs from what lily's graph reads, which the
//! loader undoes with exact moves of whole rows or blocks, or with values
//! it checks round-trip:
//!
//! - The converter (llama.cpp's `conversion/qwen.py`,
//!   `_LinearAttentionVReorderBase`) reorders the GDN value heads from
//!   grouped by key head (v head `h` reads key head `h / 3`, lily's
//!   kernels) to tiled (key head `h % 16`): the v rows of `attn_qkv`,
//!   `attn_gate`, `ssm_alpha`/`ssm_beta`, `ssm_a`, `ssm_dt.bias`, the v
//!   channels of `ssm_conv1d` and the input columns of `ssm_out`. The loader
//!   puts them back in grouped order.
//! - Zero-centred norm weights are stored folded, `1 + w`; lily keeps `w`
//!   in bfloat16 and adds the 1 in its kernels. `w` is exact in bfloat16
//!   (checked per value), so the gains are the file's.
//! - `ssm_a` is `-exp(A_log)`; lily's kernels take `A_log`.
//! - Conv weights are channel-major; lily's are tap-major.
//! - The draft head's `fc_embedding | fc_hidden` are one `eh_proj` with
//!   `[e ; h]` input columns: two column views of it.
//!
//! The 95 GB BF16 n-gram table at the end of the file is not mapped. Its
//! rows are read on demand from lily's own checkpoint of the model (the
//! same table at 4 bits, `LILY_NGRAM_TABLE`: a q4-xl directory), whose
//! hashing constants must equal the file's.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context as _, Result, bail, ensure};
use half::{bf16, f16};
use rayon::prelude::*;

use super::config::{
    EosTokenIds, GateAct, IndexerConfig, LayerType, MtpConfig, PleConfig,
    QuantizationConfig, Qwen4ExpConfig, RopeParameters, StoragePolicy, VisionConfig,
};
use super::expert_cache::ExpertCache;
use super::expert_store::{
    GGUF_REGION_NAMES, GgufExpertStore, LiveUsage, UsageRanking,
};
use super::ngram::{self, NgramTable, PagedTable};
use super::weights::{
    AttnWeights, GdnWeights, HcWeights, IndexerWeights, LayerWeights, Mixer,
    ModelWeights, MtpWeights, PleWeights, SessionContext,
};
use crate::gguf::{GgmlType, Gguf, TensorInfo, Value};
use crate::kernels::qwen_gguf::QWeight;
use crate::metal::{Buffer, MetalContext};
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};
use crate::weights::{GgufLinear, LinearWeights, MlpWeights, MoeWeights};

/// The GGUF architecture name.
pub const ARCH: &str = "qwen4exp";

/// The n-gram table, which is never mapped.
const NGRAM_TABLE: &str = "per_layer_token_embd.weight";
const EMBED: &str = "token_embd.weight";

/// Tensors read and rearranged into owned buffers instead of mapped.
const COPIED: &[&str] = &[
    "attn_qkv.weight",
    "attn_gate.weight",
    "attn_qkv_gate.weight",
    "ssm_out.weight",
    "ssm_alpha.weight",
    "ssm_beta.weight",
    "ssm_beta_alpha.weight",
    "ffn_gate_inp.weight",
    "ffn_gate_inp_shexp.weight",
];

/// Mapped regions of at most this many bytes (a tensor larger than it gets
/// a region of its own).
const REGION_BYTES: u64 = 1 << 30;

/// Whether `path` is a GGUF of this architecture.
pub fn is_qwen_gguf(path: &Path) -> bool {
    crate::gguf::is_gguf(path)
        && Gguf::open(path).is_ok_and(|g| g.architecture().is_ok_and(|a| a == ARCH))
}

/// Metadata to read a config from: a GGUF's, or a map (tests).
pub trait Meta {
    fn value(&self, key: &str) -> Option<&Value>;
    /// Every key, sorted.
    fn keys(&self) -> Box<dyn Iterator<Item = &str> + '_>;
}

impl Meta for Gguf {
    fn value(&self, key: &str) -> Option<&Value> {
        self.get(key)
    }
    fn keys(&self) -> Box<dyn Iterator<Item = &str> + '_> {
        Box::new(self.metadata.keys().map(String::as_str))
    }
}

impl Meta for std::collections::BTreeMap<String, Value> {
    fn value(&self, key: &str) -> Option<&Value> {
        self.get(key)
    }
    fn keys(&self) -> Box<dyn Iterator<Item = &str> + '_> {
        Box::new(self.keys().map(String::as_str))
    }
}

fn meta_u64(g: &dyn Meta, key: &str) -> Result<u64> {
    g.value(key)
        .and_then(Value::as_u64)
        .with_context(|| format!("GGUF metadata {key} missing or not an integer"))
}

fn meta_f32(g: &dyn Meta, key: &str) -> Result<f32> {
    g.value(key)
        .and_then(Value::as_f32)
        .with_context(|| format!("GGUF metadata {key} missing or not a float"))
}

fn u64s(g: &dyn Meta, key: &str) -> Result<Vec<u64>> {
    match g.value(key) {
        Some(Value::Array(v)) => v
            .iter()
            .map(|x| x.as_u64().context("non-integer entry"))
            .collect::<Result<_>>()
            .with_context(|| format!("reading {key}")),
        _ => bail!("GGUF metadata {key} missing"),
    }
}

/// The largest value a dimension key may hold before anything is sized from
/// it (the exact shape is checked after, by `validate_flash_next`).
const MAX_DIM: u64 = 1 << 20;

/// An integer key of the architecture, at most `max`.
fn key_max(g: &dyn Meta, k: &str, max: u64) -> Result<usize> {
    let key = format!("{ARCH}.{k}");
    let v = meta_u64(g, &key)?;
    ensure!(v <= max, "GGUF metadata {key} = {v} exceeds {max}");
    Ok(usize::try_from(v)?)
}

/// A dimension key: at most [`MAX_DIM`].
fn key(g: &dyn Meta, k: &str) -> Result<usize> {
    key_max(g, k, MAX_DIM)
}

/// A positive finite float key.
fn positive(g: &dyn Meta, k: &str) -> Result<f32> {
    let v = meta_f32(g, &format!("{ARCH}.{k}"))?;
    ensure!(v.is_finite() && v > 0.0, "GGUF metadata {ARCH}.{k} = {v} is not positive");
    Ok(v)
}

/// The model's configuration from the file's metadata
/// ([`config_from_metadata`]), the routed down rows' stored width from the
/// tensor table.
pub fn config_from_gguf(g: &Gguf) -> Result<Qwen4ExpConfig> {
    config_from_metadata(g, g.require("blk.0.ffn_down_exps.weight")?.row_len())
}

/// The model's configuration from metadata (a GGUF's, or a map in the
/// tests), `down_cols` the routed down rows' stored width. Every count is
/// bounded before anything is sized from it; the exact shape the kernels
/// take is checked last (`validate_flash_next`). Qwen3.8-Flash-Next facts
/// the schema has no key for (the M-RoPE sections, the sigmoid GDN gate,
/// the renormalized top-k) are its HF config's.
pub fn config_from_metadata(g: &dyn Meta, down_cols: usize) -> Result<Qwen4ExpConfig> {
    let arch = g.value("general.architecture").and_then(Value::as_str);
    ensure!(arch == Some(ARCH), "not a {ARCH} GGUF");
    // Every count bounded before a vector is sized from it.
    let blocks = key_max(g, "block_count", 256)?;
    let nextn = match g.value(&format!("{ARCH}.nextn_predict_layers")) {
        None => 0,
        Some(_) => key_max(g, "nextn_predict_layers", 1)?,
    };
    ensure!(nextn < blocks, "{blocks} blocks with {nextn} MTP layers");
    let trunk = blocks - nextn;
    let mut layers = trunk;
    let mut nextn = nextn;
    // Diagnostic: the first N trunk layers only, without the draft head
    // (a partly downloaded file, a quick run).
    if let Some(n) = std::env::var("LILY_QWEN_LAYERS").ok().and_then(|v| v.parse().ok())
    {
        layers = layers.min(n);
        nextn = 0;
    }
    let interval = key_max(g, "full_attention_interval", 256)?;
    ensure!(interval > 0, "full attention interval 0");
    let layer_types = (0..layers)
        .map(|i| {
            if (i + 1) % interval == 0 {
                LayerType::FullAttention
            } else {
                LayerType::LinearAttention
            }
        })
        .collect();
    let head_dim = key(g, "attention.key_length")?;
    ensure!(head_dim == key(g, "attention.value_length")?, "k and v head dims differ");
    let rope_dim = key(g, "rope.dimension_count")?;
    let theta = positive(g, "rope.freq_base")?;
    // lily's RoPE is plain M-RoPE over its fixed sections, unscaled.
    if let Some(k) = g.keys().find(|k| {
        k.strip_prefix(ARCH)
            .and_then(|r| r.strip_prefix(".rope."))
            .is_some_and(|r| r.starts_with("scaling.") || r == "scale_linear")
    }) {
        bail!("{k}: lily does not implement RoPE scaling");
    }
    if g.value(&format!("{ARCH}.rope.dimension_sections")).is_some() {
        let sections = u64s(g, &format!("{ARCH}.rope.dimension_sections"))?;
        let ours = super::config::MROPE_SECTION.iter().map(|&s| s as u64);
        ensure!(
            sections.iter().copied().eq(ours.chain(std::iter::repeat_n(
                0,
                sections.len().saturating_sub(super::config::MROPE_SECTION.len())
            ))),
            "rope.dimension_sections {sections:?}; lily takes {:?}",
            super::config::MROPE_SECTION
        );
    }
    let n_k = key(g, "ssm.group_count")?;
    let n_v = key(g, "ssm.time_step_rank")?;
    let d_state = key(g, "ssm.state_size")?;
    ensure!(key(g, "ssm.inner_size")? == n_v * d_state, "GDN inner size");
    let vocab = match g.value(&format!("{ARCH}.vocab_size")) {
        Some(_) => key(g, "vocab_size")?,
        None => match g.value("tokenizer.ggml.tokens") {
            Some(Value::Array(v)) => {
                ensure!(
                    v.len() as u64 <= MAX_DIM,
                    "tokenizer.ggml.tokens = {} exceeds {MAX_DIM}",
                    v.len()
                );
                v.len()
            }
            _ => bail!(
                "GGUF metadata {ARCH}.vocab_size and tokenizer.ggml.tokens both missing"
            ),
        },
    };
    // One ratio for every attention layer, the draft head's included (the
    // graph has one), and none for the GDN layers.
    let ratios = u64s(g, &format!("{ARCH}.attention.compress_ratios"))?;
    ensure!(
        ratios.len() == blocks,
        "{} compression ratios for {blocks} blocks",
        ratios.len()
    );
    let ratio = ratios.iter().copied().find(|&r| r > 0).context("no QSA layer")?;
    ensure!(ratio <= 64, "QSA compress ratio {ratio}");
    for (i, &r) in ratios.iter().enumerate() {
        let attention = i >= trunk || (i + 1) % interval == 0;
        let want = if attention { ratio } else { 0 };
        ensure!(r == want, "layer {i}: compression ratio {r}, expected {want}");
    }
    let token = |k: &str| -> Result<u32> {
        let id = meta_u64(g, k)?;
        ensure!(id < vocab as u64, "{k} {id} is outside the vocabulary of {vocab}");
        Ok(id as u32)
    };
    let tok_eos = token("tokenizer.ggml.eos_token_id")?;
    let ple_layers = u64s(g, &format!("{ARCH}.ple.layers"))?;
    let ple = match ple_layers.as_slice() {
        [] => None,
        &[layer] => {
            let heads_per = key_max(g, "ple.heads_per_ngram", 64)?;
            let ngram = key_max(g, "ple.ngram_size", 8)?;
            ensure!(
                ngram >= 2 && heads_per > 0,
                "PLE n-gram {ngram}, {heads_per} heads each"
            );
            let dim = key_max(g, "embedding_length_per_layer_input", 4096)?;
            let heads = (ngram - 1) * heads_per;
            let multipliers = u64s(g, &format!("{ARCH}.ple.layer_multipliers"))?;
            let sizes = u64s(g, &format!("{ARCH}.ple.head_vocab_sizes"))?;
            let offsets = u64s(g, &format!("{ARCH}.ple.head_offsets"))?;
            ensure!(
                multipliers.len() == ngram
                    && sizes.len() == heads
                    && offsets.len() == heads,
                "PLE hashing constants: {} multipliers, {} sizes, {} offsets for {heads} heads",
                multipliers.len(),
                sizes.len(),
                offsets.len()
            );
            ensure!(layer < layers as u64, "PLE layer {layer} of {layers}");
            let mut min_rows = 0u64;
            for (i, (&s, &o)) in sizes.iter().zip(&offsets).enumerate() {
                ensure!(s > 0, "PLE head {i} has zero vocab size");
                let end = o.checked_add(s).with_context(|| {
                    format!("PLE head {i} range {o} + {s} overflows")
                })?;
                min_rows = min_rows.max(end);
            }
            let padded_vocab_size =
                if g.value(&format!("{ARCH}.ple.row_count")).is_some() {
                    let declared = key_max(g, "ple.row_count", u32::MAX.into())?;
                    ensure!(
                        declared as u64 >= min_rows,
                        "PLE row_count {declared} is smaller than head range {min_rows}"
                    );
                    declared
                } else {
                    usize::try_from(min_rows)?
                };
            Some(PleConfig {
                layer: usize::try_from(layer)?,
                embed_dim: dim * heads,
                conv_kernel_size: key_max(g, "ple.conv_kernel", 16)?,
                ngram_size: ngram,
                heads_per_ngram: heads_per,
                eos_token_id: {
                    let id = key(g, "ple.eos_token_id")?;
                    ensure!(id < vocab, "PLE eos {id} is outside the vocabulary");
                    id as u32
                },
                layer_multipliers: multipliers,
                head_vocab_sizes: sizes,
                head_offsets: offsets,
                padded_vocab_size,
                // The table this loader pages (split file 2, the GGUF itself,
                // or lily's q4-xl checkpoint dir).
                table_shards: 0,
                quantization: QuantizationConfig { group_size: 32, bits: 4 },
            })
        }
        more => bail!("only one PLE layer is supported, got {more:?}"),
    };
    let mut eos = vec![tok_eos];
    if let Some(p) = &ple
        && p.eos_token_id != tok_eos
    {
        eos.push(p.eos_token_id);
    }
    let config = Qwen4ExpConfig {
        hidden_size: key(g, "embedding_length")?,
        num_hidden_layers: layers,
        layer_types,
        vocab_size: vocab,
        rms_norm_eps: positive(g, "attention.layer_norm_rms_epsilon")?,
        max_position_embeddings: key_max(g, "context_length", 1 << 24)?,
        eos_token_id: EosTokenIds::Many(eos),
        num_experts: key(g, "expert_count")?,
        num_experts_per_tok: key(g, "expert_used_count")?,
        moe_intermediate_size: key(g, "expert_feed_forward_length")?,
        shared_expert_intermediate_size: key(g, "expert_shared_feed_forward_length")?,
        norm_topk_prob: true,
        num_attention_heads: key(g, "attention.head_count")?,
        num_key_value_heads: key(g, "attention.head_count_kv")?,
        head_dim,
        rope_parameters: RopeParameters {
            rope_theta: theta,
            partial_rotary_factor: rope_dim as f32 / head_dim as f32,
            mrope_section: Some(super::config::MROPE_SECTION.to_vec()),
            mrope_interleaved: Some(true),
        },
        linear_num_key_heads: n_k,
        linear_num_value_heads: n_v,
        linear_key_head_dim: d_state,
        linear_value_head_dim: d_state,
        linear_conv_kernel_dim: key(g, "ssm.conv_kernel")?,
        gdn_gate: GateAct::Sigmoid,
        hc_count: key(g, "hyper_connection.count")?,
        hc_lowrank: key(g, "hyper_connection.low_rank")?,
        ple,
        indexer: IndexerConfig {
            n_heads: key(g, "attention.indexer.head_count")?,
            head_dim: key(g, "attention.indexer.key_length")?,
            budget: key(g, "attention.indexer.top_k")?,
            compress_ratio: usize::try_from(ratio)?,
        },
        quantization: QuantizationConfig { group_size: 64, bits: 4 },
        storage: StoragePolicy::Q4,
        mtp: (nextn > 0).then_some(MtpConfig { layers: nextn, rope_theta: theta }),
        vision: None,
        gguf_down_cols: Some(down_cols),
    };
    config.validate_flash_next()?;
    Ok(config)
}

/// Projection types every path takes: the GEMVs (decode, verify) and the
/// dequantization of the staged prefill GEMM.
const DENSE: &[GgmlType] = &[
    GgmlType::Q8_0,
    GgmlType::Q6K,
    GgmlType::Q5K,
    GgmlType::Q4K,
    GgmlType::Iq4Nl,
    GgmlType::F16,
    GgmlType::F32,
    GgmlType::Bf16,
];
const F32: &[GgmlType] = &[GgmlType::F32];
const CONV_TYPES: &[GgmlType] = &[GgmlType::F32, GgmlType::F16, GgmlType::Bf16];
const EMBED_TYPES: &[GgmlType] = &[
    GgmlType::Bf16,
    GgmlType::Q8_0,
    GgmlType::Q6K,
    GgmlType::Q5K,
    GgmlType::Q4K,
    GgmlType::Iq4Nl,
];
/// Routed experts: gate/up and down types supported across Qwen3.8-Flash-Next
/// and Qwen4-35B-A3B tiers (both grouped prefill GEMMs and decode gathers).
const EXPERT_GATE_UP: &[GgmlType] = &[
    GgmlType::Q8_0,
    GgmlType::Q6K,
    GgmlType::Q5K,
    GgmlType::Q4K,
    GgmlType::Iq4Xs,
    GgmlType::Iq4Nl,
    GgmlType::Iq3Xxs,
    GgmlType::Iq2S,
    GgmlType::Iq2Xs,
    GgmlType::Iq2Xxs,
    GgmlType::Iq1M,
    GgmlType::Iq1S,
    GgmlType::Bf16,
];
const EXPERT_DOWN: &[GgmlType] = &[
    GgmlType::Q8_0,
    GgmlType::Q6K,
    GgmlType::Q5K,
    GgmlType::Q4K,
    GgmlType::Q2K,
    GgmlType::Iq4Xs,
    GgmlType::Iq4Nl,
    GgmlType::Iq3Xxs,
    GgmlType::Iq2S,
    GgmlType::Iq2Xs,
    GgmlType::Iq2Xxs,
    GgmlType::Mxfp4,
    GgmlType::Bf16,
];

/// Checks, before anything is mapped, that every tensor the graph reads is
/// in the file with a type its kernels take and exactly the dimensions the
/// config says, in ggml order (row length first: `[cols]` for a vector,
/// `[cols, rows]` for a matrix, `[cols, ff or hidden, experts]` for routed
/// experts, whose down rows may be padded past the experts' width by less
/// than a block of 256, ds4's Q2_K rows). The load reads nothing else and
/// nothing it reads goes past what this checked.
pub fn validate_schema(g: &Gguf, c: &Qwen4ExpConfig, with_mtp: bool) -> Result<()> {
    validate_tensors(
        &|name| {
            let t = g.require(name)?;
            Ok((t.ty, t.dims.clone()))
        },
        c,
        with_mtp,
    )
}

/// The tensor named `name`: its type and ggml dimensions.
type TensorLookup<'a> = dyn Fn(&str) -> Result<(GgmlType, Vec<u64>)> + 'a;

/// [`validate_schema`] over `tensor`.
fn validate_tensors(
    tensor: &TensorLookup<'_>,
    c: &Qwen4ExpConfig,
    with_mtp: bool,
) -> Result<()> {
    let (h, wide) = (c.hidden_size, c.hc_width());
    let typed = |name: &str, types: &[GgmlType]| -> Result<(GgmlType, Vec<u64>)> {
        let (ty, dims) = tensor(name)?;
        ensure!(types.contains(&ty), "{name} is {ty:?}; lily takes {types:?}");
        Ok((ty, dims))
    };
    let check_dims = |name: &str, types: &[GgmlType], want: &[usize]| -> Result<()> {
        let (_, dims) = typed(name, types)?;
        ensure!(
            dims.iter().copied().eq(want.iter().map(|&d| d as u64)),
            "{name} is {dims:?}, expected {want:?}"
        );
        Ok(())
    };
    let check =
        |name: &str, types: &[GgmlType], rows: usize, cols: usize| -> Result<()> {
            if rows == 1 {
                let (_, dims) = typed(name, types)?;
                let c = cols as u64;
                ensure!(
                    dims == [c] || dims == [c, 1],
                    "{name} is {dims:?}, expected [{cols}] or [{cols}, 1]"
                );
                Ok(())
            } else {
                check_dims(name, types, &[cols, rows])
            }
        };
    let hc = |p: &str, inject: bool| -> Result<()> {
        check(&format!("{p}_norm.weight"), F32, 1, wide)?;
        check(&format!("{p}_up.weight"), DENSE, wide, c.hc_lowrank)?;
        if inject && tensor(&format!("{p}_down_inject.weight")).is_ok() {
            check(
                &format!("{p}_down_inject.weight"),
                DENSE,
                c.hc_lowrank + c.hc_count,
                wide,
            )?;
        } else {
            check(&format!("{p}_down.weight"), DENSE, c.hc_lowrank, wide)?;
            if inject {
                check(&format!("{p}_inject.weight"), DENSE, c.hc_count, wide)?;
            }
        }
        Ok(())
    };
    let (e, f, fs) =
        (c.num_experts, c.moe_intermediate_size, c.shared_expert_intermediate_size);
    let (nq, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
    let (ih, id) = (c.indexer.n_heads, c.indexer.head_dim);
    let attn = |b: &str| -> Result<()> {
        check(&format!("{b}attn_q.weight"), DENSE, 2 * nq * hd, h)?;
        check(&format!("{b}attn_k.weight"), DENSE, nkv * hd, h)?;
        check(&format!("{b}attn_v.weight"), DENSE, nkv * hd, h)?;
        check(&format!("{b}attn_output.weight"), DENSE, h, nq * hd)?;
        check(&format!("{b}attn_q_norm.weight"), F32, 1, hd)?;
        check(&format!("{b}attn_k_norm.weight"), F32, 1, hd)?;
        check(&format!("{b}indexer.q_proj.weight"), DENSE, ih * id, h)?;
        check(&format!("{b}indexer.k_proj.weight"), DENSE, id, h)?;
        check(&format!("{b}indexer.q_norm.weight"), F32, 1, id)?;
        check(&format!("{b}indexer.k_norm.weight"), F32, 1, id)
    };
    let ffn = |b: &str| -> Result<()> {
        check(&format!("{b}ffn_gate_inp.weight"), F32, e, h)?;
        check_dims(&format!("{b}ffn_gate_exps.weight"), EXPERT_GATE_UP, &[h, f, e])?;
        check_dims(&format!("{b}ffn_up_exps.weight"), EXPERT_GATE_UP, &[h, f, e])?;
        let gate = tensor(&format!("{b}ffn_gate_exps.weight"))?.0;
        ensure!(
            tensor(&format!("{b}ffn_up_exps.weight"))?.0 == gate,
            "{b}: gate and up experts of different types"
        );
        let (ty, dims) = typed(&format!("{b}ffn_down_exps.weight"), EXPERT_DOWN)?;
        let (h64, e64, f64_) = (h as u64, e as u64, f as u64);
        ensure!(
            matches!(dims[..], [cols, hh, ee] if hh == h64 && ee == e64
                && cols >= f64_ && cols - f64_ < 256)
                && f.is_multiple_of(32),
            "{b}ffn_down_exps.weight is {ty:?} {dims:?}: lily takes [{f} to {}, {h}, {e}]",
            f + 255
        );
        check(&format!("{b}ffn_gate_shexp.weight"), DENSE, fs, h)?;
        check(&format!("{b}ffn_up_shexp.weight"), DENSE, fs, h)?;
        check(&format!("{b}ffn_down_shexp.weight"), DENSE, h, fs)?;
        check(&format!("{b}ffn_gate_inp_shexp.weight"), F32, 1, h)
    };
    let (n_v, dv) = (c.linear_num_value_heads, c.linear_value_head_dim);
    for (il, kind) in c.layer_types.iter().enumerate() {
        let b = format!("blk.{il}.");
        hc(&format!("{b}hc_attn"), true)?;
        hc(&format!("{b}hc_ffn"), true)?;
        match kind {
            LayerType::LinearAttention => {
                let conv = c.gdn_conv_channels();
                if tensor(&format!("{b}attn_qkv_gate.weight")).is_ok() {
                    check(
                        &format!("{b}attn_qkv_gate.weight"),
                        DENSE,
                        conv + n_v * dv,
                        h,
                    )?;
                } else {
                    check(&format!("{b}attn_qkv.weight"), DENSE, conv, h)?;
                    check(&format!("{b}attn_gate.weight"), DENSE, n_v * dv, h)?;
                }
                check(&format!("{b}ssm_out.weight"), DENSE, h, n_v * dv)?;
                if tensor(&format!("{b}ssm_beta_alpha.weight")).is_ok() {
                    check(&format!("{b}ssm_beta_alpha.weight"), DENSE, 2 * n_v, h)?;
                } else {
                    check(&format!("{b}ssm_alpha.weight"), DENSE, n_v, h)?;
                    check(&format!("{b}ssm_beta.weight"), DENSE, n_v, h)?;
                }
                check(&format!("{b}ssm_a"), F32, 1, n_v)?;
                check(&format!("{b}ssm_dt.bias"), F32, 1, n_v)?;
                check(&format!("{b}ssm_norm.weight"), F32, 1, dv)?;
                check(
                    &format!("{b}ssm_conv1d.weight"),
                    F32,
                    conv,
                    c.linear_conv_kernel_dim,
                )?;
            }
            LayerType::FullAttention => attn(&b)?,
        }
        ffn(&b)?;
        if let Some(p) = c.ple.as_ref().filter(|p| p.layer == il) {
            check(&format!("{b}ple_key.weight"), DENSE, wide, p.embed_dim)?;
            check(&format!("{b}ple_value.weight"), DENSE, h, p.embed_dim)?;
            for n in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
                check(&format!("{b}{n}.weight"), F32, 1, wide)?;
            }
            check(
                &format!("{b}ple_conv1d.weight"),
                CONV_TYPES,
                wide,
                p.conv_kernel_size,
            )?;
        }
    }
    check("token_embd.weight", EMBED_TYPES, c.vocab_size, h)?;
    check("output.weight", DENSE, c.vocab_size, h)?;
    hc("output_hc", false)?;
    if with_mtp && c.mtp.is_some() {
        let b = format!("blk.{}.", c.num_hidden_layers);
        // Its fc_embedding | fc_hidden halves are column views: whole blocks.
        let (eh, _) = typed(&format!("{b}nextn.eh_proj.weight"), DENSE)?;
        ensure!(
            h.is_multiple_of(eh.block_values()),
            "{b}nextn.eh_proj.weight is {eh:?}"
        );
        check(&format!("{b}nextn.eh_proj.weight"), DENSE, h, 2 * h)?;
        check(&format!("{b}nextn.enorm.weight"), F32, 1, h)?;
        check(&format!("{b}nextn.hnorm.weight"), F32, 1, wide)?;
        hc(&format!("{b}nextn.hc_head"), false)?;
        hc(&format!("{b}hc_attn"), true)?;
        hc(&format!("{b}hc_ffn"), true)?;
        attn(&b)?;
        ffn(&b)?;
    }
    Ok(())
}

/// The file's tensors in mapped regions (all but the n-gram table and the
/// tensors the loader rearranges into buffers of its own).
struct Mapped {
    tensors: std::collections::HashMap<String, (Buffer, usize, TensorInfo)>,
}

impl Mapped {
    /// Maps every tensor but the n-gram table, the copied ones, cached trunk
    /// expert tensors (when `skip_trunk_experts` is `Some(trunk_layers)`), and
    /// the blocks from `first_unused` on (the draft head when it is not
    /// loaded, or the layers `LILY_QWEN_LAYERS` leaves out).
    ///
    /// On discrete GPUs where the full model exceeds VRAM, `host_expert_from`
    /// places trunk routed expert tensors for layers `>= host_expert_from` in
    /// GPU-addressable host-visible system RAM (and `host_dense_from` spills
    /// mapped dense tensors for layers `>= host_dense_from` if even dense
    /// weights exceed VRAM), keeping hot dense layers, activations, and KV
    /// caches in `DEVICE_LOCAL` VRAM.
    #[allow(clippy::too_many_arguments)]
    fn map(
        ctx: &MetalContext,
        g: &Gguf,
        path: &Path,
        first_unused: usize,
        skip_embed: bool,
        skip_trunk_experts: Option<usize>,
        host_expert_from: Option<usize>,
        host_dense_from: Option<usize>,
        trunk_layers: usize,
    ) -> Result<Self> {
        let block_index = |name: &str| {
            name.strip_prefix("blk.")
                .and_then(|r| r.split('.').next())
                .and_then(|n| n.parse::<usize>().ok())
        };
        let is_trunk_expert = |name: &str| {
            block_index(name).is_some_and(|il| il < trunk_layers)
                && GGUF_REGION_NAMES.iter().any(|suffix| name.ends_with(suffix))
        };
        let unused =
            |name: &str| block_index(name).is_some_and(|il| il >= first_unused);
        let cached_expert = |name: &str| {
            let Some(cached_trunk) = skip_trunk_experts else { return false };
            block_index(name).is_some_and(|il| il < cached_trunk)
                && GGUF_REGION_NAMES.iter().any(|suffix| name.ends_with(suffix))
        };
        let skip = |t: &TensorInfo| {
            t.name == NGRAM_TABLE
                || (skip_embed && t.name == EMBED)
                || COPIED.iter().any(|c| t.name.ends_with(c))
                || unused(&t.name)
                || cached_expert(&t.name)
        };
        let host_spill = |t: &TensorInfo| -> bool {
            if is_trunk_expert(&t.name) {
                return host_expert_from.is_some_and(|from| {
                    block_index(&t.name).is_some_and(|il| il >= from)
                });
            }
            host_dense_from
                .is_some_and(|from| block_index(&t.name).is_some_and(|il| il >= from))
        };
        let mut order: Vec<&TensorInfo> = g.tensors.iter().collect();
        order.sort_by_key(|t| t.offset);
        let mut tensors = std::collections::HashMap::new();
        let mut i = 0;
        while i < order.len() {
            if skip(order[i]) {
                i += 1;
                continue;
            }
            let spill = host_spill(order[i]);
            let start = order[i].offset;
            let mut end = start + order[i].bytes;
            let mut j = i + 1;
            while j < order.len()
                && !skip(order[j])
                && host_spill(order[j]) == spill
                && order[j].offset + order[j].bytes - start <= REGION_BYTES
            {
                end = order[j].offset + order[j].bytes;
                j += 1;
            }
            let len = usize::try_from(end - start)?;
            let (buf, inner) = if spill {
                ctx.new_buffer_mapped_host(path, start, len)
            } else {
                ctx.new_buffer_mapped(path, start, len)
            }
            .with_context(|| format!("mapping {} bytes at {start}", end - start))?;
            for t in &order[i..j] {
                let at = inner + usize::try_from(t.offset - start)?;
                tensors.insert(t.name.clone(), (buf.clone(), at, (*t).clone()));
            }
            i = j;
        }
        Ok(Self { tensors })
    }

    fn get(&self, name: &str) -> Result<&(Buffer, usize, TensorInfo)> {
        self.tensors.get(name).with_context(|| format!("GGUF has no tensor {name}"))
    }

    fn q(&self, name: &str) -> Result<QWeight> {
        let (buf, at, t) = self.get(name)?;
        let whole = Tensor::from_buffer(buf.clone(), &[buf.length()], DType::I8)?;
        let view = whole.view(*at, &[t.bytes as usize])?;
        QWeight::new(view, t.ty, t.row_len(), t.rows())
    }

    fn lin(&self, names: &[&str]) -> Result<LinearWeights> {
        Ok(LinearWeights::Gguf(GgufLinear {
            parts: names.iter().map(|n| self.q(n)).collect::<Result<_>>()?,
        }))
    }
}

/// The f32 values of a small F32 tensor.
fn f32s(g: &Gguf, name: &str) -> Result<(Vec<f32>, TensorInfo)> {
    let t = g.require(name)?.clone();
    ensure!(t.ty == GgmlType::F32, "{name} is {:?}, expected F32", t.ty);
    let raw = g.read_bytes(t.offset, t.bytes as usize)?;
    Ok((
        raw.chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect(),
        t,
    ))
}

/// `v` as bfloat16, which must hold every value exactly.
fn exact_bf16(
    ctx: &MetalContext,
    v: &[f32],
    shape: &[usize],
    name: &str,
) -> Result<Tensor> {
    let b: Vec<bf16> = v.iter().map(|&x| bf16::from_f32(x)).collect();
    if let Some(i) = b.iter().zip(v).position(|(b, &x)| b.to_f32() != x) {
        bail!("{name}[{i}] = {} is not a bfloat16 value", v[i]);
    }
    Tensor::from_bytes(ctx, bytemuck::cast_slice(&b), shape, DType::BF16)
}

/// F32 weight values as a BF16 GGUF weight (half the bytes a GEMV
/// streams) when every one is a bfloat16 value, as the checkpoint's routers
/// and GDN alpha/beta are (bf16 originals stored as F32); else as F32.
fn exact_bf16_weight(
    ctx: &MetalContext,
    v: &[f32],
    cols: usize,
    rows: usize,
) -> Result<QWeight> {
    let b: Vec<bf16> = v.iter().map(|&x| bf16::from_f32(x)).collect();
    if b.iter().zip(v).all(|(b, &x)| b.to_f32() == x) {
        QWeight::from_bytes(ctx, bytemuck::cast_slice(&b), GgmlType::Bf16, cols, rows)
    } else {
        QWeight::from_bytes(ctx, bytemuck::cast_slice(v), GgmlType::F32, cols, rows)
    }
}

/// A small F32 GGUF weight, as [`exact_bf16_weight`] gives it.
fn small_weight(ctx: &MetalContext, g: &Gguf, name: &str) -> Result<LinearWeights> {
    let (v, t) = f32s(g, name)?;
    Ok(LinearWeights::Gguf(GgufLinear {
        parts: vec![exact_bf16_weight(ctx, &v, t.row_len(), t.rows())?],
    }))
}

/// A folded norm `1 + w` as lily's bfloat16 `w`.
fn norm(ctx: &MetalContext, g: &Gguf, name: &str) -> Result<Tensor> {
    let (v, _) = f32s(g, name)?;
    let w: Vec<f32> = v.iter().map(|&x| x - 1.0).collect();
    // `1 + w` was rounded to f32; `w` must come back exactly.
    if let Some(i) = w.iter().zip(&v).position(|(&w, &x)| w + 1.0 != x) {
        bail!("{name}[{i}] does not unfold exactly");
    }
    exact_bf16(ctx, &w, &[w.len()], name)
}

/// The grouped-order v head of tiled index... the tiled index of grouped
/// head `h` (`n_k` key heads, `r` value heads each).
fn tiled_of_grouped(h: usize, n_k: usize, r: usize) -> usize {
    (h % r) * n_k + h / r
}

/// Dequantizes a GGUF matrix tensor `name` into row-major `Vec<f32>`
/// (`[rows, cols]`).
#[cfg(target_os = "linux")]
fn dequant_gguf_matrix(g: &Gguf, name: &str) -> Result<(Vec<f32>, usize, usize)> {
    let t = g.require(name)?;
    let raw = g.read_bytes(t.offset, t.bytes as usize)?;
    let rows = t.rows();
    let cols = t.row_len();
    let rb = t.row_bytes();
    let mut out = vec![0.0f32; rows * cols];
    out.par_chunks_exact_mut(cols)
        .zip(raw.par_chunks_exact(rb))
        .try_for_each(|(dst, src)| crate::gguf::dequantize(t.ty, src, dst))?;
    Ok((out, rows, cols))
}

/// Dequantizes and head-regroups layer `il`'s GDN projections for ANE prefill:
/// returns `(fused_qkv_z [conv_c + n_v*dv, h], out [h, n_v*dv])`, matching
/// `Load::gdn`'s exact tiled value-head layout.
#[cfg(target_os = "linux")]
pub(super) fn dequant_gdn_ane(
    g: &Gguf,
    cfg: &Qwen4ExpConfig,
    il: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let b = format!("blk.{il}.");
    let h = cfg.hidden_size;
    let (n_k, n_v) = (cfg.linear_num_key_heads, cfg.linear_num_value_heads);
    let r = n_v / n_k;
    let dv = cfg.linear_value_head_dim;
    let qk = 2 * n_k * cfg.linear_key_head_dim;
    let conv_c = cfg.gdn_conv_channels();
    let z_rows = n_v * dv;
    let row_unit_bytes = dv * h * 4;

    let merged_qkvz = format!("{b}attn_qkv_gate.weight");
    let (qkv_raw, z_raw) = if g.tensor(&merged_qkvz).is_some() {
        let (all, rows, cols) = dequant_gguf_matrix(g, &merged_qkvz)?;
        ensure!(
            rows == conv_c + z_rows && cols == h,
            "{merged_qkvz} shape [{rows}, {cols}] != [{}, {h}]",
            conv_c + z_rows
        );
        let split = conv_c * h;
        (all[..split].to_vec(), all[split..].to_vec())
    } else {
        let (qkv, qr, qc) = dequant_gguf_matrix(g, &format!("{b}attn_qkv.weight"))?;
        let (z, zr, zc) = dequant_gguf_matrix(g, &format!("{b}attn_gate.weight"))?;
        ensure!(
            qr == conv_c && qc == h && zr == z_rows && zc == h,
            "layer {il} GDN shape mismatch"
        );
        (qkv, z)
    };

    let mut fused = vec![0.0f32; (conv_c + z_rows) * h];
    fused[..qk * h].copy_from_slice(&qkv_raw[..qk * h]);
    regroup(
        bytemuck::cast_slice(&qkv_raw[qk * h..]),
        row_unit_bytes,
        n_k,
        r,
        bytemuck::cast_slice_mut(&mut fused[qk * h..conv_c * h]),
    );
    regroup(
        bytemuck::cast_slice(&z_raw),
        row_unit_bytes,
        n_k,
        r,
        bytemuck::cast_slice_mut(&mut fused[conv_c * h..]),
    );

    let (out_raw, or, oc) = dequant_gguf_matrix(g, &format!("{b}ssm_out.weight"))?;
    ensure!(
        or == h && oc == z_rows,
        "layer {il} ssm_out shape [{or}, {oc}] != [{h}, {z_rows}]"
    );
    let mut out_regrouped = vec![0.0f32; h * z_rows];
    let col_unit_bytes = dv * 4;
    out_regrouped
        .par_chunks_exact_mut(z_rows)
        .zip(out_raw.par_chunks_exact(z_rows))
        .for_each(|(dst, src)| {
            regroup(
                bytemuck::cast_slice(src),
                col_unit_bytes,
                n_k,
                r,
                bytemuck::cast_slice_mut(dst),
            );
        });
    Ok((fused, out_regrouped))
}

/// Dequantizes layer `il`'s full-attention projections for ANE prefill:
/// returns `(fused_q_k_v [qg + 2*kv, h], o [h, hq])`.
#[cfg(target_os = "linux")]
pub(super) fn dequant_attn_ane(
    g: &Gguf,
    cfg: &Qwen4ExpConfig,
    il: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let b = format!("blk.{il}.");
    let h = cfg.hidden_size;
    let qg = 2 * cfg.num_attention_heads * cfg.head_dim;
    let kv = cfg.num_key_value_heads * cfg.head_dim;
    let hq = cfg.num_attention_heads * cfg.head_dim;

    let (q, qr, qc) = dequant_gguf_matrix(g, &format!("{b}attn_q.weight"))?;
    let (k, kr, kc) = dequant_gguf_matrix(g, &format!("{b}attn_k.weight"))?;
    let (v, vr, vc) = dequant_gguf_matrix(g, &format!("{b}attn_v.weight"))?;
    let (o, or, oc) = dequant_gguf_matrix(g, &format!("{b}attn_output.weight"))?;
    ensure!(
        qr == qg
            && qc == h
            && kr == kv
            && kc == h
            && vr == kv
            && vc == h
            && or == h
            && oc == hq,
        "layer {il} Attention ANE weight shape mismatch"
    );
    let mut fused = Vec::with_capacity((qg + 2 * kv) * h);
    fused.extend_from_slice(&q);
    fused.extend_from_slice(&k);
    fused.extend_from_slice(&v);
    Ok((fused, o))
}

/// Dequantizes layer `il`'s shared-expert SwiGLU FFN weights for ANE prefill:
/// returns `(gate [fs, h], up [fs, h], down [h, fs])`.
#[cfg(target_os = "linux")]
pub(super) fn dequant_shared_ffn_ane(
    g: &Gguf,
    cfg: &Qwen4ExpConfig,
    il: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let b = format!("blk.{il}.");
    let h = cfg.hidden_size;
    let fs = cfg.shared_expert_intermediate_size;
    let (gate, gr, gc) = dequant_gguf_matrix(g, &format!("{b}ffn_gate_shexp.weight"))?;
    let (up, ur, uc) = dequant_gguf_matrix(g, &format!("{b}ffn_up_shexp.weight"))?;
    let (down, dr, dc) = dequant_gguf_matrix(g, &format!("{b}ffn_down_shexp.weight"))?;
    ensure!(
        gr == fs && gc == h && ur == fs && uc == h && dr == h && dc == fs,
        "layer {il} shared FFN ANE weight shape mismatch"
    );
    Ok((gate, up, down))
}

/// `count` units of `unit` bytes: grouped unit `h` takes tiled unit
/// `tiled_of_grouped(h)`.
fn regroup(src: &[u8], unit: usize, n_k: usize, r: usize, dst: &mut [u8]) {
    for h in 0..n_k * r {
        let s = tiled_of_grouped(h, n_k, r);
        dst[h * unit..(h + 1) * unit].copy_from_slice(&src[s * unit..(s + 1) * unit]);
    }
}

/// Packs `src` (multiple of 32 f32 values) into `GgmlType::Q8_0` blocks.
fn quantize_q8_0_row(src: &[f32], dst: &mut [u8]) {
    for (vals, blk) in src.chunks_exact(32).zip(dst.chunks_exact_mut(34)) {
        let amax = vals.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let d = f16::from_f32(amax / 127.0);
        let id = if d.to_f32() != 0.0 { 1.0 / d.to_f32() } else { 0.0 };
        blk[0..2].copy_from_slice(&d.to_le_bytes());
        for (i, &x) in vals.iter().enumerate() {
            blk[2 + i] = (x * id).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
}

/// A GDN projection read into a buffer of its own with its value heads in
/// grouped order: rows from `first_v_row` on are `heads` heads of `head_rows`
/// rows (`attn_qkv`, `attn_gate`), or, with `columns`, every row's columns
/// are heads of `head_rows` values (`ssm_out`).
#[allow(clippy::too_many_arguments)]
fn regrouped(
    ctx: &MetalContext,
    g: &Gguf,
    name: &str,
    first_v_row: usize,
    head_rows: usize,
    n_k: usize,
    r: usize,
    columns: bool,
) -> Result<QWeight> {
    let t = g.require(name)?.clone();
    let raw = g.read_bytes(t.offset, t.bytes as usize)?;
    let rb = t.row_bytes();
    if columns {
        let cols = t.row_len();
        ensure!(head_rows * n_k * r == cols, "{name}: rows are not {} heads", n_k * r);
        if head_rows.is_multiple_of(t.ty.block_values()) {
            let unit = t.ty.row_bytes(head_rows)?;
            let mut out = vec![0u8; raw.len()];
            for (s, d) in raw.chunks_exact(rb).zip(out.chunks_exact_mut(rb)) {
                regroup(s, unit, n_k, r, d);
            }
            let buf = Tensor::from_bytes(ctx, &out, &[out.len()], DType::I8)?;
            return QWeight::new(buf, t.ty, cols, t.rows());
        }
        // A K-quant super-block (256 values) spans two 128-wide value heads, so
        // raw blocks cannot be permuted across heads. Dequantize each row,
        // regroup its heads, and repack into Q8_0 (32-value blocks: 8-bit
        // precision exceeds Q4_K/Q5_K/Q6_K at half the memory of BF16).
        ensure!(
            cols.is_multiple_of(GgmlType::Q8_0.block_values()),
            "{name}: column count {cols} is not a multiple of 32"
        );
        let q8_rb = GgmlType::Q8_0.row_bytes(cols)?;
        let mut out = vec![0u8; t.rows() * q8_rb];
        out.par_chunks_exact_mut(q8_rb).zip(raw.par_chunks_exact(rb)).try_for_each(
            |(dst_row, src_row)| -> Result<()> {
                let mut f = vec![0f32; cols];
                crate::gguf::dequantize(t.ty, src_row, &mut f)?;
                let mut g = vec![0f32; cols];
                regroup(
                    bytemuck::cast_slice(&f),
                    4 * head_rows,
                    n_k,
                    r,
                    bytemuck::cast_slice_mut(&mut g),
                );
                quantize_q8_0_row(&g, dst_row);
                Ok(())
            },
        )?;
        let buf = Tensor::from_bytes(ctx, &out, &[out.len()], DType::I8)?;
        return QWeight::new(buf, GgmlType::Q8_0, cols, t.rows());
    }
    let mut out = raw.clone();
    let at = first_v_row * rb;
    ensure!(
        t.rows() == first_v_row + n_k * r * head_rows,
        "{name}: {} rows are not {first_v_row} + {} heads",
        t.rows(),
        n_k * r
    );
    regroup(&raw[at..], head_rows * rb, n_k, r, &mut out[at..]);
    let buf = Tensor::from_bytes(ctx, &out, &[out.len()], DType::I8)?;
    QWeight::new(buf, t.ty, t.row_len(), t.rows())
}

/// A small F32 GDN weight of `n_k * r` heads of `head` values, regrouped.
fn regrouped_f32(
    g: &Gguf,
    name: &str,
    head: usize,
    n_k: usize,
    r: usize,
) -> Result<Vec<f32>> {
    let (v, _) = f32s(g, name)?;
    ensure!(v.len() == n_k * r * head, "{name} has {} values", v.len());
    let mut out = v.clone();
    regroup(
        bytemuck::cast_slice(&v),
        4 * head,
        n_k,
        r,
        bytemuck::cast_slice_mut(&mut out),
    );
    Ok(out)
}

/// A channel-major conv weight `[channels][taps]` as lily's tap-major
/// bfloat16 `[taps][channels]`. When `exact` is true, checks every value is
/// an exact bfloat16 (F32 source); F16 sources round to nearest bfloat16.
fn conv_tap_major_opt(
    ctx: &MetalContext,
    v: &[f32],
    channels: usize,
    taps: usize,
    name: &str,
    exact: bool,
) -> Result<Tensor> {
    ensure!(v.len() == channels * taps, "{name} has {} values", v.len());
    let mut t = vec![0f32; v.len()];
    for c in 0..channels {
        for k in 0..taps {
            t[k * channels + c] = v[c * taps + k];
        }
    }
    if exact {
        exact_bf16(ctx, &t, &[taps, channels], name)
    } else {
        let b: Vec<bf16> = t.iter().map(|&x| bf16::from_f32(x)).collect();
        Tensor::from_bytes(
            ctx,
            bytemuck::cast_slice(&b),
            &[taps, channels],
            DType::BF16,
        )
    }
}

fn conv_tap_major(
    ctx: &MetalContext,
    v: &[f32],
    channels: usize,
    taps: usize,
    name: &str,
) -> Result<Tensor> {
    conv_tap_major_opt(ctx, v, channels, taps, name, true)
}

/// Regroups raw quantized or float rows `[first_v_row + n_k * r * head_rows]`
/// from tiled to grouped v-head order into a new GPU `QWeight`.
#[allow(clippy::too_many_arguments)]
fn regrouped_raw(
    ctx: &MetalContext,
    raw: &[u8],
    ty: GgmlType,
    cols: usize,
    rows: usize,
    row_bytes: usize,
    first_v_row: usize,
    head_rows: usize,
    n_k: usize,
    r: usize,
    name: &str,
) -> Result<QWeight> {
    ensure!(
        rows == first_v_row + n_k * r * head_rows,
        "{name}: {rows} rows are not {first_v_row} + {} heads",
        n_k * r
    );
    ensure!(raw.len() == rows * row_bytes, "{name}: byte length mismatch");
    let mut out = raw.to_vec();
    let at = first_v_row * row_bytes;
    regroup(&raw[at..], head_rows * row_bytes, n_k, r, &mut out[at..]);
    if ty == GgmlType::F32 {
        let vals: Vec<f32> = out
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        return exact_bf16_weight(ctx, &vals, cols, rows);
    }
    let buf = Tensor::from_bytes(ctx, &out, &[out.len()], DType::I8)?;
    QWeight::new(buf, ty, cols, rows)
}

/// A zero-copy row-range view of a mapped [`QWeight`].
fn qweight_row_view(w: &QWeight, start_row: usize, rows: usize) -> Result<QWeight> {
    ensure!(
        start_row + rows <= w.rows,
        "row view {start_row}..{} past {}",
        start_row + rows,
        w.rows
    );
    let view = w.t.view(start_row * w.row_bytes, &[rows * w.row_bytes])?;
    QWeight::new(view, w.ty, w.cols, rows)
}

struct Load<'a> {
    ctx: &'a MetalContext,
    g: &'a Gguf,
    m: &'a Mapped,
    cfg: &'a Qwen4ExpConfig,
    expert_cache: Option<&'a ExpertCache>,
    cpu_moe: Option<std::rc::Rc<crate::cpu_moe::CpuMoeRunner>>,
}

impl Load<'_> {
    fn hc(&self, prefix: &str, side: &str, inject: bool) -> Result<HcWeights> {
        let merged = format!("{prefix}{side}_down_inject.weight");
        let (down, inj) = if inject && self.g.tensor(&merged).is_some() {
            let di = self.m.q(&merged)?;
            let lr = self.cfg.hc_lowrank;
            let g = self.cfg.hc_count;
            let d = LinearWeights::Gguf(GgufLinear {
                parts: vec![qweight_row_view(&di, 0, lr)?],
            });
            let i = LinearWeights::Gguf(GgufLinear {
                parts: vec![qweight_row_view(&di, lr, g)?],
            });
            (d, Some(i))
        } else {
            let d = self.m.lin(&[&format!("{prefix}{side}_down.weight")])?;
            let i = if inject {
                Some(self.m.lin(&[&format!("{prefix}{side}_inject.weight")])?)
            } else {
                None
            };
            (d, i)
        };
        Ok(HcWeights {
            norm: norm(self.ctx, self.g, &format!("{prefix}{side}_norm.weight"))?,
            down,
            up: self.m.lin(&[&format!("{prefix}{side}_up.weight")])?,
            inject: inj,
        })
    }

    fn gdn(&self, b: &str) -> Result<GdnWeights> {
        let c = self.cfg;
        let (n_k, n_v) = (c.linear_num_key_heads, c.linear_num_value_heads);
        let r = n_v / n_k;
        let dv = c.linear_value_head_dim;
        let qk = 2 * n_k * c.linear_key_head_dim;
        let conv_c = c.gdn_conv_channels();
        let merged_qkvz = format!("{b}attn_qkv_gate.weight");
        let (qkv, z) = if let Some(t) = self.g.tensor(&merged_qkvz).cloned() {
            let raw = self.g.read_bytes(t.offset, t.bytes as usize)?;
            let rb = t.row_bytes();
            let qkv_bytes = conv_c * rb;
            let qkv = regrouped_raw(
                self.ctx,
                &raw[..qkv_bytes],
                t.ty,
                t.row_len(),
                conv_c,
                rb,
                qk,
                dv,
                n_k,
                r,
                &merged_qkvz,
            )?;
            let z = regrouped_raw(
                self.ctx,
                &raw[qkv_bytes..],
                t.ty,
                t.row_len(),
                n_v * dv,
                rb,
                0,
                dv,
                n_k,
                r,
                &merged_qkvz,
            )?;
            (qkv, z)
        } else {
            let qkv = regrouped(
                self.ctx,
                self.g,
                &format!("{b}attn_qkv.weight"),
                qk,
                dv,
                n_k,
                r,
                false,
            )?;
            let z = regrouped(
                self.ctx,
                self.g,
                &format!("{b}attn_gate.weight"),
                0,
                dv,
                n_k,
                r,
                false,
            )?;
            (qkv, z)
        };
        let out = regrouped(
            self.ctx,
            self.g,
            &format!("{b}ssm_out.weight"),
            0,
            dv,
            n_k,
            r,
            true,
        )?;
        let merged_ba = format!("{b}ssm_beta_alpha.weight");
        let (alpha, beta) = if let Some(t) = self.g.tensor(&merged_ba).cloned() {
            // llama.cpp stores [beta ; alpha]; lily's GdnWeights expects [alpha ; beta].
            let raw = self.g.read_bytes(t.offset, t.bytes as usize)?;
            let rb = t.row_bytes();
            let half = n_v * rb;
            let beta = regrouped_raw(
                self.ctx,
                &raw[..half],
                t.ty,
                t.row_len(),
                n_v,
                rb,
                0,
                1,
                n_k,
                r,
                &merged_ba,
            )?;
            let alpha = regrouped_raw(
                self.ctx,
                &raw[half..],
                t.ty,
                t.row_len(),
                n_v,
                rb,
                0,
                1,
                n_k,
                r,
                &merged_ba,
            )?;
            (alpha, beta)
        } else {
            let ab = |name: &str| -> Result<QWeight> {
                let name = format!("{b}{name}.weight");
                let t = self.g.require(&name)?.clone();
                let raw = self.g.read_bytes(t.offset, t.bytes as usize)?;
                regrouped_raw(
                    self.ctx,
                    &raw,
                    t.ty,
                    t.row_len(),
                    n_v,
                    t.row_bytes(),
                    0,
                    1,
                    n_k,
                    r,
                    &name,
                )
            };
            (ab("ssm_alpha")?, ab("ssm_beta")?)
        };
        let in_proj =
            LinearWeights::Gguf(GgufLinear { parts: vec![qkv, z, alpha, beta] });
        let (conv, _) = f32s(self.g, &format!("{b}ssm_conv1d.weight"))?;
        let taps = c.linear_conv_kernel_dim;
        let mut conv_g = conv.clone();
        regroup(
            bytemuck::cast_slice(&conv[qk * taps..]),
            4 * dv * taps,
            n_k,
            r,
            bytemuck::cast_slice_mut(&mut conv_g[qk * taps..]),
        );
        let a = regrouped_f32(self.g, &format!("{b}ssm_a"), 1, n_k, r)?;
        let a_log: Vec<f32> = a
            .iter()
            .map(|&a| {
                ensure!(a < 0.0, "{b}ssm_a holds {a}, not -exp(A_log)");
                Ok((-f64::from(a)).ln() as f32)
            })
            .collect::<Result<_>>()?;
        let dt = regrouped_f32(self.g, &format!("{b}ssm_dt.bias"), 1, n_k, r)?;
        let (norm_w, _) = f32s(self.g, &format!("{b}ssm_norm.weight"))?;
        Ok(GdnWeights {
            in_proj_qkv: in_proj.view_rows(0, conv_c)?,
            in_proj_z: in_proj.view_rows(conv_c, n_v * dv)?,
            in_proj_a: in_proj.view_rows(conv_c + n_v * dv, n_v)?,
            in_proj_b: in_proj.view_rows(conv_c + n_v * dv + n_v, n_v)?,
            in_proj,
            conv_w: conv_tap_major(self.ctx, &conv_g, conv_c, taps, "ssm_conv1d")?,
            a_log: Tensor::from_f32(self.ctx, &a_log, &[n_v])?,
            dt_bias: exact_bf16(self.ctx, &dt, &[n_v], "ssm_dt.bias")?,
            norm_w: Tensor::from_f32(self.ctx, &norm_w, &[norm_w.len()])?,
            out_proj: LinearWeights::Gguf(GgufLinear { parts: vec![out] }),
        })
    }

    fn attn(&self, b: &str) -> Result<AttnWeights> {
        let n = |s: &str| format!("{b}{s}.weight");
        let qkv_proj = self.m.lin(&[&n("attn_q"), &n("attn_k"), &n("attn_v")])?;
        let c = self.cfg;
        let q_rows = 2 * c.num_attention_heads * c.head_dim;
        let kv = c.num_key_value_heads * c.head_dim;
        Ok(AttnWeights {
            q_proj: qkv_proj.view_rows(0, q_rows)?,
            k_proj: qkv_proj.view_rows(q_rows, kv)?,
            v_proj: qkv_proj.view_rows(q_rows + kv, kv)?,
            qkv_proj,
            q_norm: norm(self.ctx, self.g, &n("attn_q_norm"))?,
            k_norm: norm(self.ctx, self.g, &n("attn_k_norm"))?,
            o_proj: self.m.lin(&[&n("attn_output")])?,
            indexer: IndexerWeights {
                qk_proj: self.m.lin(&[&n("indexer.q_proj"), &n("indexer.k_proj")])?,
                q_norm: norm(self.ctx, self.g, &n("indexer.q_norm"))?,
                k_norm: norm(self.ctx, self.g, &n("indexer.k_norm"))?,
            },
        })
    }

    fn ffn(&self, b: &str, cached_layer: Option<usize>) -> Result<Box<MoeWeights>> {
        let n = |s: &str| format!("{b}{s}.weight");
        let gate_up_proj = self.m.lin(&[&n("ffn_gate_shexp"), &n("ffn_up_shexp")])?;
        let i = self.cfg.shared_expert_intermediate_size;
        let (expert_gate, expert_up, expert_down, slot_of, cache) =
            match (self.expert_cache, cached_layer) {
                (Some(cache), Some(layer)) => {
                    let (g, u, d, table) = cache.gguf_layer_weights(layer)?;
                    (
                        LinearWeights::Gguf(GgufLinear { parts: vec![g] }),
                        LinearWeights::Gguf(GgufLinear { parts: vec![u] }),
                        LinearWeights::Gguf(GgufLinear { parts: vec![d] }),
                        Some(table),
                        Some((cache.link(), layer)),
                    )
                }
                _ => (
                    self.m.lin(&[&n("ffn_gate_exps")])?,
                    self.m.lin(&[&n("ffn_up_exps")])?,
                    self.m.lin(&[&n("ffn_down_exps")])?,
                    None,
                    None,
                ),
            };
        let cpu_moe = if slot_of.is_none()
            && expert_gate
                .gguf()
                .and_then(|g| g.parts.first())
                .is_some_and(|p| !p.t.is_in_vram())
        {
            self.cpu_moe.clone()
        } else {
            None
        };
        let w = Box::new(MoeWeights {
            gate: small_weight(self.ctx, self.g, &n("ffn_gate_inp"))?,
            expert_gate,
            expert_up,
            expert_down,
            slot_of,
            cache,
            cpu_moe,
            shared: MlpWeights {
                gate_proj: gate_up_proj.view_rows(0, i)?,
                up_proj: gate_up_proj.view_rows(i, i)?,
                gate_up_proj,
                down_proj: self.m.lin(&[&n("ffn_down_shexp")])?,
            },
            shared_gate: small_weight(self.ctx, self.g, &n("ffn_gate_inp_shexp"))?,
        });
        let (e, f, h) = (
            self.cfg.num_experts,
            self.cfg.moe_intermediate_size,
            self.cfg.hidden_size,
        );
        w.gate.expect_features(e, h, "router")?;
        if w.slot_of.is_some() {
            ensure!(
                w.expert_gate.in_features() == h
                    && w.expert_up.in_features() == h
                    && w.expert_gate.out_features().is_multiple_of(f)
                    && w.expert_up.out_features() == w.expert_gate.out_features()
                    && w.expert_down.out_features().is_multiple_of(h)
                    && w.expert_down.in_features() >= f
                    && w.expert_gate.out_features() / f
                        == w.expert_down.out_features() / h,
                "cached GGUF expert slab dimensions inconsistent"
            );
        } else {
            w.expert_gate.expect_features(e * f, h, "expert gate")?;
            w.expert_up.expect_features(e * f, h, "expert up")?;
            ensure!(
                w.expert_down.out_features() == e * h
                    && w.expert_down.in_features() >= f,
                "expert down is [{}, {}]",
                w.expert_down.out_features(),
                w.expert_down.in_features()
            );
        }
        w.shared_gate.expect_features(1, h, "shared expert gate")?;
        Ok(w)
    }

    fn ple(&self, b: &str, table: NgramTable) -> Result<PleWeights> {
        let n = |s: &str| format!("{b}{s}.weight");
        let conv_name = n("ple_conv1d");
        let conv_t = self.g.require(&conv_name)?.clone();
        let conv = self.g.read_rows_f32(&conv_t, 0..conv_t.rows())?;
        let ple = self.cfg.ple.as_ref().context("PLE layer without PLE config")?;
        Ok(PleWeights {
            table,
            key_proj: self.m.lin(&[&n("ple_key")])?,
            value_proj: self.m.lin(&[&n("ple_value")])?,
            norm_key: norm(self.ctx, self.g, &n("ple_norm_key"))?,
            norm_query: norm(self.ctx, self.g, &n("ple_norm_query"))?,
            norm_conv: norm(self.ctx, self.g, &n("ple_norm_conv"))?,
            conv_w: conv_tap_major_opt(
                self.ctx,
                &conv,
                self.cfg.hc_width(),
                ple.conv_kernel_size,
                "ple_conv1d",
                conv_t.ty == GgmlType::F32,
            )?,
        })
    }

    fn layer(
        &self,
        il: usize,
        kind: LayerType,
        ple: Option<NgramTable>,
        cached_experts: bool,
    ) -> Result<LayerWeights> {
        let b = format!("blk.{il}.");
        Ok(LayerWeights {
            ple: ple.map(|t| self.ple(&b, t).map(Box::new)).transpose()?,
            attn_hc: self.hc(&b, "hc_attn", true)?,
            mixer: match kind {
                LayerType::LinearAttention => Mixer::Gdn(Box::new(self.gdn(&b)?)),
                LayerType::FullAttention => Mixer::Attn(Box::new(self.attn(&b)?)),
            },
            mlp_hc: self.hc(&b, "hc_ffn", true)?,
            ffn: self.ffn(&b, cached_experts.then_some(il))?,
        })
    }

    fn mtp(&self, il: usize) -> Result<MtpWeights> {
        let b = format!("blk.{il}.");
        let h = self.cfg.hidden_size;
        let eh = self.m.q(&format!("{b}nextn.eh_proj.weight"))?;
        ensure!(
            eh.cols == 2 * h && eh.rows == h,
            "eh_proj is [{}, {}]",
            eh.rows,
            eh.cols
        );
        let half = eh.ty.row_bytes(h)?;
        let column_view = |at: usize| -> Result<LinearWeights> {
            Ok(LinearWeights::Gguf(GgufLinear {
                parts: vec![QWeight {
                    t: eh.t.view(at, &[eh.t.numel() - at])?,
                    ty: eh.ty,
                    cols: h,
                    rows: h,
                    row_bytes: eh.row_bytes,
                }],
            }))
        };
        Ok(MtpWeights {
            norm_embedding: norm(self.ctx, self.g, &format!("{b}nextn.enorm.weight"))?,
            norm_hidden: norm(self.ctx, self.g, &format!("{b}nextn.hnorm.weight"))?,
            fc_embedding: column_view(0)?,
            fc_hidden: column_view(half)?,
            layer: self.layer(il, LayerType::FullAttention, None, false)?,
            mixer: self.hc(&b, "nextn.hc_head", false)?,
            lm_head: None,
        })
    }
}

/// The paged n-gram table from either a GGUF engram file (Qwen4-35B-A3B's
/// split file 2, a swapped `engram/*.gguf_file`, or the model GGUF itself) or
/// a lily safetensors checkpoint directory (Qwen3.8-Flash-Next Q2).
fn ngram_table(source: &Path, ple: &PleConfig) -> Result<NgramTable> {
    if source.is_file() {
        let table = PagedTable::open_gguf(source, NGRAM_TABLE)?;
        ensure!(
            table.rows() >= ple.padded_vocab_size && table.width() == ple.head_dim(),
            "the n-gram table in {} is [{}, {}], expected [>={}, {}]",
            source.display(),
            table.rows(),
            table.width(),
            ple.padded_vocab_size,
            ple.head_dim()
        );
        return Ok(NgramTable::Paged(Arc::new(table)));
    }
    let theirs = Qwen4ExpConfig::from_model_dir(source)
        .with_context(|| format!("n-gram table checkpoint {}", source.display()))?;
    let t = theirs.ple.context("the n-gram table checkpoint has no PLE")?;
    ensure!(
        t.layer_multipliers == ple.layer_multipliers
            && t.head_vocab_sizes == ple.head_vocab_sizes
            && t.head_offsets == ple.head_offsets
            && t.padded_vocab_size == ple.padded_vocab_size
            && t.embed_dim == ple.embed_dim
            && t.heads_per_ngram == ple.heads_per_ngram,
        "the n-gram table at {} hashes differently from the GGUF",
        source.display()
    );
    ensure!(
        t.quantization.bits == PagedTable::BITS,
        "the n-gram table at {} is not {}-bit",
        source.display(),
        PagedTable::BITS
    );
    let ckpt = Checkpoint::open(source)?;
    let bases = ngram::shard_bases(
        &format!("model.language_model.layers.{}.ple.", t.layer),
        t.table_shards,
    );
    let table = PagedTable::open(&ckpt, &bases, t.quantization.group_size)?;
    ensure!(
        table.rows() == ple.padded_vocab_size && table.width() == ple.head_dim(),
        "the n-gram table is [{}, {}]",
        table.rows(),
        table.width()
    );
    Ok(NgramTable::Paged(Arc::new(table)))
}

/// Bytes of tensor data hashed per sample, and the samples, for
/// [`gguf_identity`].
const IDENTITY_SAMPLE_BYTES: u64 = 64 << 10;
const IDENTITY_SAMPLES: u64 = 16;

fn hash_gguf_file(hash: &mut crate::sha256::Sha256, g: &Gguf) -> Result<()> {
    use std::io::{Read as _, Seek as _, SeekFrom};
    let mut file = std::fs::File::open(&g.path)
        .with_context(|| format!("opening {}", g.path.display()))?;
    let data = g.tensors.iter().map(|t| t.offset).min().unwrap_or(g.file_len);
    hash.update(&g.file_len.to_le_bytes());
    let mut buf = vec![0u8; 1 << 20];
    let mut hash_range =
        |file: &mut std::fs::File, start: u64, len: u64| -> Result<()> {
            file.seek(SeekFrom::Start(start))?;
            let mut left = len;
            while left > 0 {
                let n = left.min(buf.len() as u64) as usize;
                file.read_exact(&mut buf[..n])
                    .with_context(|| format!("reading {}", g.path.display()))?;
                hash.update(&buf[..n]);
                left -= n as u64;
            }
            Ok(())
        };
    hash_range(&mut file, 0, data)?;
    let span = g.file_len - data;
    for i in 0..IDENTITY_SAMPLES {
        let start = data + span / IDENTITY_SAMPLES * i;
        hash_range(&mut file, start, IDENTITY_SAMPLE_BYTES.min(g.file_len - start))?;
    }
    Ok(())
}

/// The disk tier's identity of a GGUF load, as
/// [`super::config::checkpoint_identity`] is a checkpoint directory's: the
/// SHA-256 of the file's length, its header and tensor table (every byte
/// before the first tensor's data), [`IDENTITY_SAMPLES`] blocks of
/// [`IDENTITY_SAMPLE_BYTES`] spread evenly over the tensor data, the
/// identity of the n-gram table source (`ngram`, either a checkpoint dir or
/// an engram GGUF file), and the identity of the loaded vision projector
/// (`mmproj`, when vision is enabled).
pub fn gguf_identity(
    g: &Gguf,
    ngram: Option<&Path>,
    mmproj: Option<&Gguf>,
) -> Result<String> {
    let mut hash = crate::sha256::Sha256::new();
    hash_gguf_file(&mut hash, g)?;
    if let Some(source) = ngram {
        if source.is_dir() {
            hash.update(b"ngram:");
            hash.update(super::config::checkpoint_identity(source)?.as_bytes());
        } else if source != g.path {
            hash.update(b"ngram-gguf:");
            let ng = Gguf::open(source)?;
            hash_gguf_file(&mut hash, &ng)?;
        }
    }
    if let Some(mm) = mmproj {
        hash.update(b"mmproj-gguf:");
        hash_gguf_file(&mut hash, mm)?;
    }
    let mut id = crate::sha256::hex(&hash.finish());
    id.truncate(super::config::CHECKPOINT_ID_HEX);
    Ok(id)
}

/// Resolves the n-gram table source for a GGUF model:
/// 1. explicit `--ngram-checkpoint` or `LILY_NGRAM_TABLE` (directory or GGUF file),
/// 2. sibling split file 2 (`-00002-of-00002.gguf`) for a 2-file GGUF split,
/// 3. the model GGUF itself when it embeds `per_layer_token_embd.weight`.
pub fn resolve_ngram_source(
    model_path: &Path,
    g: &Gguf,
    given: Option<&Path>,
) -> Result<PathBuf> {
    if let Some(p) = given
        .map(Path::to_path_buf)
        .or_else(|| std::env::var_os("LILY_NGRAM_TABLE").map(PathBuf::from))
    {
        return Ok(p);
    }
    if g.tensor(NGRAM_TABLE).is_some() {
        return Ok(model_path.to_path_buf());
    }
    if let Some(name) = model_path.file_name().and_then(|s| s.to_str())
        && let Some(stem) = name.strip_suffix("-00001-of-00002.gguf")
    {
        let sibling = model_path.with_file_name(format!("{stem}-00002-of-00002.gguf"));
        if sibling.is_file() {
            return Ok(sibling);
        }
    }
    bail!(
        "no n-gram table found beside {}: place the split table file \
         (*-00002-of-00002.gguf) beside the model or pass --ngram-checkpoint \
         (or set LILY_NGRAM_TABLE) to an engram GGUF file or lily checkpoint directory",
        model_path.display()
    )
}

pub fn ngram_table_dir(given: Option<&Path>) -> Result<PathBuf> {
    given
        .map(Path::to_path_buf)
        .or_else(|| std::env::var_os("LILY_NGRAM_TABLE").map(PathBuf::from))
        .context(
            "pass --ngram-checkpoint (or set LILY_NGRAM_TABLE) to an engram GGUF file or \
         a lily checkpoint directory",
        )
}

/// Checks that `mmproj` is a `qwen3vl_merger` CLIP vision projector matching
/// `text_hidden` and returns its parsed hyperparameters (without token ids).
fn check_mmproj_header(mmproj: &Gguf, text_hidden: usize) -> Result<VisionConfig> {
    let arch = mmproj.architecture()?;
    ensure!(arch == "clip", "mmproj architecture is {arch:?}, expected \"clip\"");
    if let Some(Value::Bool(has_v)) = mmproj.get("clip.has_vision_encoder") {
        ensure!(*has_v, "mmproj declares clip.has_vision_encoder = false");
    }
    let proj_type = mmproj
        .str("clip.projector_type")
        .or_else(|_| mmproj.str("clip.vision.projector_type"))?;
    ensure!(
        proj_type == "qwen3vl_merger",
        "mmproj projector_type is {proj_type:?}, expected \"qwen3vl_merger\""
    );
    let out_hidden_size = mmproj.u64("clip.vision.projection_dim")? as usize;
    ensure!(
        out_hidden_size == text_hidden,
        "mmproj clip.vision.projection_dim {out_hidden_size} != text hidden_size {text_hidden}"
    );
    let depth = mmproj.u64("clip.vision.block_count")? as usize;
    let hidden_size = mmproj.u64("clip.vision.embedding_length")? as usize;
    let num_heads = mmproj.u64("clip.vision.attention.head_count")? as usize;
    let intermediate_size = mmproj.u64("clip.vision.feed_forward_length")? as usize;
    let patch_size = mmproj.u64("clip.vision.patch_size")? as usize;
    let spatial_merge_size =
        mmproj.u64("clip.vision.spatial_merge_size").unwrap_or(2) as usize;
    ensure!(
        num_heads > 0
            && hidden_size.is_multiple_of(num_heads)
            && hidden_size / num_heads == crate::kernels::vision::ATTN_D,
        "mmproj head dim {} / {} != compiled attention head dim {}",
        hidden_size,
        num_heads,
        crate::kernels::vision::ATTN_D
    );
    if let Some(Value::Array(flags)) = mmproj.get("clip.vision.is_deepstack_layers") {
        ensure!(
            !flags.iter().any(|v| matches!(v, Value::Bool(true))),
            "mmproj enables deepstack vision layers, which lily does not support"
        );
    }
    if let Ok(eps) = mmproj.f32("clip.vision.attention.layer_norm_epsilon") {
        ensure!(
            (eps - 1e-6).abs() <= 1e-7,
            "mmproj layer_norm_epsilon {eps} != expected 1e-6"
        );
    }
    for key in ["clip.vision.image_mean", "clip.vision.image_std"] {
        if let Some(Value::Array(vals)) = mmproj.get(key) {
            ensure!(
                vals.len() == 3
                    && vals
                        .iter()
                        .all(|v| v.as_f32().is_some_and(|x| (x - 0.5).abs() <= 1e-4)),
                "mmproj {key} must be [0.5, 0.5, 0.5]"
            );
        }
    }
    let pos = mmproj.require("v.position_embd.weight")?;
    ensure!(
        pos.dims.len() == 2 && pos.dims[0] as usize == hidden_size,
        "mmproj v.position_embd.weight dims {:?} do not match hidden_size {hidden_size}",
        pos.dims
    );
    let num_position_embeddings = pos.dims[1] as usize;
    let p0 = mmproj.require("v.patch_embd.weight")?;
    let p1 = mmproj.require("v.patch_embd.weight.1")?;
    ensure!(
        p0.dims.len() == 4
            && p0.dims[0] as usize == patch_size
            && p0.dims[1] as usize == patch_size
            && p0.dims[3] as usize == hidden_size
            && p1.dims == p0.dims,
        "mmproj v.patch_embd.weight dims {:?} / {:?} do not match patch_size {patch_size} and hidden_size {hidden_size}",
        p0.dims,
        p1.dims
    );
    let in_channels = p0.dims[2] as usize;
    ensure!(in_channels == 3, "mmproj in_channels {in_channels} != 3");

    let cfg = VisionConfig {
        depth,
        hidden_size,
        num_heads,
        intermediate_size,
        patch_size,
        temporal_patch_size: 2,
        spatial_merge_size,
        in_channels,
        num_position_embeddings,
        out_hidden_size,
        hidden_act: "gelu_pytorch_tanh".to_owned(),
        deepstack_visual_indexes: Vec::new(),
        image_token_id: 0,
        video_token_id: 0,
        vision_start_token_id: 0,
        vision_end_token_id: 0,
        tensors: 3 + 12 * depth + 6,
    };
    cfg.validate(text_hidden)?;
    super::vision_weights::validate_gguf_tensors(mmproj, &cfg)?;
    Ok(cfg)
}

/// Parses a `VisionConfig` from a `qwen3vl_merger` `mmproj` GGUF and resolves
/// its special vision token ids from the companion text GGUF's vocabulary.
pub fn vision_config_from_mmproj(
    mmproj: &Gguf,
    text: &Gguf,
    text_hidden: usize,
) -> Result<VisionConfig> {
    let mut cfg = check_mmproj_header(mmproj, text_hidden)?;
    let Some(Value::Array(tokens)) = text.get("tokenizer.ggml.tokens") else {
        bail!("text GGUF has no tokenizer.ggml.tokens array");
    };
    let (mut start, mut end, mut image, mut video) = (None, None, None, None);
    for (idx, v) in tokens.iter().enumerate().rev() {
        let Some(s) = v.as_str() else { continue };
        match s {
            "<|vision_start|>" if start.is_none() => start = Some(idx),
            "<|vision_end|>" if end.is_none() => end = Some(idx),
            "<|image_pad|>" if image.is_none() => image = Some(idx),
            "<|video_pad|>" if video.is_none() => video = Some(idx),
            _ => continue,
        }
        if start.is_some() && end.is_some() && image.is_some() && video.is_some() {
            break;
        }
    }
    let to_u32 = |id: Option<usize>, name: &str| -> Result<u32> {
        let idx = id.with_context(|| format!("text GGUF vocabulary missing {name}"))?;
        Ok(u32::try_from(idx)?)
    };
    cfg.vision_start_token_id = to_u32(start, "<|vision_start|>")?;
    cfg.vision_end_token_id = to_u32(end, "<|vision_end|>")?;
    cfg.image_token_id = to_u32(image, "<|image_pad|>")?;
    cfg.video_token_id = to_u32(video, "<|video_pad|>")?;
    Ok(cfg)
}

fn mmproj_precision_rank(path: &Path, g: &Gguf) -> u8 {
    let ft = g.u64("general.file_type").ok();
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    if ft == Some(32) || name.contains("bf16") {
        0
    } else if ft == Some(1) || name.contains("f16") {
        1
    } else if ft == Some(0) || name.contains("f32") {
        2
    } else {
        3
    }
}

/// Resolves a compatible `qwen3vl_merger` `mmproj` GGUF for `model_path`:
/// 1. explicit `--mmproj <PATH>` (validated immediately),
/// 2. auto-discovered `mmproj*.gguf` in `model_path`'s directory,
/// 3. auto-discovered `mmproj*.gguf` in `model_path`'s parent directory
///    (matching Unsloth's repo layout where `mmproj-BF16.gguf` sits beside the
///    per-quant folders such as `UD-Q6_K_XL/`).
/// When several precisions exist in the same directory, prefers BF16 > F16 > F32.
pub fn resolve_mmproj(
    model_path: &Path,
    text_hidden: usize,
    given: Option<&Path>,
) -> Result<Option<PathBuf>> {
    if let Some(path) = given {
        let g = Gguf::open(path)
            .with_context(|| format!("opening mmproj {}", path.display()))?;
        check_mmproj_header(&g, text_hidden)
            .with_context(|| format!("invalid mmproj {}", path.display()))?;
        return Ok(Some(path.to_path_buf()));
    }
    let dirs = [model_path.parent(), model_path.parent().and_then(Path::parent)];
    for dir in dirs.into_iter().flatten() {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        let mut found: Vec<(u8, String, PathBuf)> = Vec::new();
        for entry in entries.flatten() {
            let p = entry.path();
            if p == model_path || p.extension().and_then(|e| e.to_str()) != Some("gguf")
            {
                continue;
            }
            let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if !name.to_ascii_lowercase().contains("mmproj") {
                continue;
            }
            let Ok(g) = Gguf::open(&p) else {
                continue;
            };
            if check_mmproj_header(&g, text_hidden).is_ok() {
                found.push((mmproj_precision_rank(&p, &g), name.to_owned(), p));
            }
        }
        if !found.is_empty() {
            found.sort_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));
            if let Some((_, _, best)) = found.into_iter().next() {
                return Ok(Some(best));
            }
        }
    }
    Ok(None)
}

/// Estimates GPU bytes of resident non-expert weights for a GGUF load
/// (excluding `NGRAM_TABLE`, unused blocks, trunk expert tensors, and paged
/// `token_embd`, while accounting for `ssm_out` K-quant → Q8_0 repacking and
/// narrow MTP embeddings).
fn gguf_resident_bytes(
    g: &Gguf,
    config: &Qwen4ExpConfig,
    first_unused: usize,
    paged_embed: bool,
    loads_mtp: bool,
) -> u64 {
    let trunk = config.num_hidden_layers;
    let dv = config.linear_value_head_dim;
    let mut bytes = 0u64;
    for t in &g.tensors {
        if t.name == NGRAM_TABLE {
            continue;
        }
        let blk = t
            .name
            .strip_prefix("blk.")
            .and_then(|r| r.split('.').next())
            .and_then(|n| n.parse::<usize>().ok());
        if blk.is_some_and(|il| il >= first_unused) {
            continue;
        }
        if blk.is_some_and(|il| il < trunk)
            && GGUF_REGION_NAMES.iter().any(|s| t.name.ends_with(s))
        {
            continue;
        }
        if paged_embed && t.name == EMBED {
            if loads_mtp {
                let low = super::spec::DRAFT_LOW_ROWS;
                let spec = super::spec::DRAFT_SPECIAL_FROM;
                let kept = low + config.vocab_size.saturating_sub(spec);
                bytes += (kept * t.row_bytes()) as u64;
            }
            continue;
        }
        if t.name.ends_with("ssm_out.weight") && !dv.is_multiple_of(t.ty.block_values())
        {
            let q8_rb = GgmlType::Q8_0.row_bytes(t.row_len()).unwrap_or(t.row_bytes());
            bytes += (t.rows() * q8_rb) as u64;
        } else {
            bytes += t.bytes;
        }
    }
    bytes
}

/// Conservative scratch + pipeline reserve under a memory limit (with 512-row
/// prefill chunks on tight machines): ~0.75 GiB for 2048-h models (no 32 MiB
/// dequant scratch on non-matrix-unit GPUs), ~2 GiB for 5120-h.
fn gguf_scratch_reserve(config: &Qwen4ExpConfig, has_matrix_units: bool) -> u64 {
    if config.hidden_size <= 2048 {
        if has_matrix_units { 1 << 30 } else { 768 << 20 }
    } else {
        2 << 30
    }
}

/// Allocates temporary probe buffers totaling `bytes` (in <= 512 MiB chunks)
/// to confirm that `bytes` of headroom for remaining resident weights, scratch,
/// and a working session actually fits on the GPU before reading experts from
/// disk.
fn probe_gpu_headroom(ctx: &MetalContext, bytes: u64) -> Result<()> {
    const CHUNK: u64 = 512 << 20;
    let mut left = bytes;
    let mut held = Vec::new();
    while left > 0 {
        let n = left.min(CHUNK) as usize;
        held.push(Tensor::zeros(ctx, &[n], DType::I8)?);
        left -= n as u64;
    }
    drop(held);
    Ok(())
}

/// Plans VRAM vs host-visible system RAM placement for discrete GPUs whose
/// `DEVICE_LOCAL` VRAM heap cannot hold the entire GGUF alongside scratch and
/// a working session. Keeps dense weights, LM head, MTP, scratch, and session
/// KV/GDN caches in VRAM first, places as many leading trunk routed-expert
/// layers as fit in remaining VRAM, and spills the rest (plus `mmproj` when
/// VRAM is tight) into GPU-addressable host-visible system RAM over PCIe.
#[derive(Clone, Copy, Debug, Default)]
struct DiscreteVramPlan {
    /// Place `mmproj` vision weights in host-visible system RAM.
    vision_host: bool,
    /// Trunk layers `>= host_expert_from` place their routed experts in
    /// host-visible system RAM (`None` keeps all mapped experts in VRAM).
    host_expert_from: Option<usize>,
    /// Fallback when even dense weights + scratch + session exceed VRAM:
    /// mapped dense tensors for layers `>= host_dense_from` spill to host RAM.
    host_dense_from: Option<usize>,
    /// Place `ExpertCache` slabs (when SSD streaming is also active) in
    /// host-visible system RAM instead of VRAM.
    expert_slab_host: bool,
    /// Usable VRAM budget planned against (bytes).
    vram_budget: u64,
}

#[allow(clippy::too_many_arguments)]
fn plan_discrete_vram_placement(
    ctx: &MetalContext,
    g: &Gguf,
    config: &Qwen4ExpConfig,
    non_vision_resident_bytes: u64,
    vision_bytes: u64,
    scratch_reserve: u64,
    plan_session: u64,
    expert_slab_bytes: Option<u64>,
) -> DiscreteVramPlan {
    if !ctx.has_host_spill_memory() {
        return DiscreteVramPlan::default();
    }
    let trunk = config.num_hidden_layers;
    let vram_budget = (ctx.vram_working_set() as u64)
        .saturating_sub(super::model::GPU_WORKING_SET_HEADROOM);
    let mut layer_exp_bytes = vec![0u64; trunk];
    let mut layer_mapped_dense_bytes = vec![0u64; trunk];
    for t in &g.tensors {
        let Some(il) = t
            .name
            .strip_prefix("blk.")
            .and_then(|r| r.split('.').next())
            .and_then(|n| n.parse::<usize>().ok())
        else {
            continue;
        };
        if il >= trunk {
            continue;
        }
        if GGUF_REGION_NAMES.iter().any(|s| t.name.ends_with(s)) {
            layer_exp_bytes[il] = layer_exp_bytes[il].saturating_add(t.bytes);
        } else if !COPIED.iter().any(|c| t.name.ends_with(c)) {
            layer_mapped_dense_bytes[il] =
                layer_mapped_dense_bytes[il].saturating_add(t.bytes);
        }
    }
    let total_exp_bytes: u64 = layer_exp_bytes.iter().sum();
    let vram_fixed = non_vision_resident_bytes
        .saturating_add(scratch_reserve)
        .saturating_add(plan_session);
    let needed_with_all = vram_fixed
        .saturating_add(vision_bytes)
        .saturating_add(expert_slab_bytes.unwrap_or(total_exp_bytes));
    if needed_with_all <= vram_budget {
        return DiscreteVramPlan { vram_budget, ..DiscreteVramPlan::default() };
    }
    // VRAM cannot hold everything: keep `mmproj` in host-visible system RAM so
    // rare image encoding does not crowd out hot text-generation weights/KV.
    let vision_host = vision_bytes > 0;
    // If even dense weights + scratch + session exceed VRAM, spill trailing
    // layers' mapped dense tensors until they fit.
    let mut host_dense_from = None;
    let mut vram_used = vram_fixed;
    if vram_used > vram_budget {
        for il in (0..trunk).rev() {
            if vram_used <= vram_budget {
                break;
            }
            vram_used = vram_used.saturating_sub(layer_mapped_dense_bytes[il]);
            host_dense_from = Some(il);
        }
    }
    let vram_spare = vram_budget.saturating_sub(vram_used);
    if let Some(slab_bytes) = expert_slab_bytes {
        let expert_slab_host = slab_bytes > vram_spare;
        return DiscreteVramPlan {
            vision_host,
            host_expert_from: None,
            host_dense_from,
            expert_slab_host,
            vram_budget,
        };
    }
    // Resident trunk experts: fit as many leading layers as stay within
    // `vram_spare`, or honor `LILY_VRAM_EXPERT_LAYERS=<n>` when set.
    let vram_layers = if let Some(n) = std::env::var("LILY_VRAM_EXPERT_LAYERS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        n.min(trunk)
    } else {
        let mut acc = 0u64;
        let mut count = 0usize;
        for &b in &layer_exp_bytes {
            if acc.saturating_add(b) <= vram_spare {
                acc = acc.saturating_add(b);
                count += 1;
            } else {
                break;
            }
        }
        count
    };
    let host_expert_from = (vram_layers < trunk).then_some(vram_layers);
    DiscreteVramPlan {
        vision_host,
        host_expert_from,
        host_dense_from,
        expert_slab_host: false,
        vram_budget,
    }
}

/// Allocates a GGUF `ExpertCache` for `bucket_slots` and verifies that
/// `probe_bytes` of remaining GPU headroom fits alongside it. When the first
/// attempt hits a tighter runtime GPU limit (for example an unconfigured
/// kernel cap on Linux) and `allow_shrink` is true, dynamically binary-searches
/// down to the largest slab that actually fits before reading anything from
/// disk. Returns `(cache, final_bucket_slots, backed_off)`.
fn alloc_gguf_cache_dynamic(
    ctx: &MetalContext,
    store: &GgufExpertStore,
    initial_buckets: Vec<usize>,
    probe_bytes: u64,
    allow_shrink: bool,
    host_spill: bool,
) -> Result<(ExpertCache, Vec<usize>, bool)> {
    let try_alloc = |buckets: &[usize]| -> Result<ExpertCache> {
        let cache = ExpertCache::new_gguf_in(ctx, store, buckets, host_spill)?;
        if probe_bytes > 0 {
            probe_gpu_headroom(ctx, probe_bytes)?;
        }
        Ok(cache)
    };
    let first_err = match try_alloc(&initial_buckets) {
        Ok(cache) => return Ok((cache, initial_buckets, false)),
        Err(e) if !allow_shrink => return Err(e),
        Err(e) => e,
    };
    let slab_bytes = |buckets: &[usize]| -> u64 {
        buckets
            .iter()
            .zip(store.buckets())
            .map(|(&n, b)| n as u64 * b.slice_bytes() as u64)
            .sum()
    };
    let min_buckets: Vec<usize> = store
        .buckets()
        .iter()
        .map(|b| store.experts().min(b.layers.len() * store.experts()))
        .collect();
    let min_bytes = slab_bytes(&min_buckets);
    let mut hi = slab_bytes(&initial_buckets);
    let mut lo = min_bytes;
    if hi <= lo {
        return Err(first_err);
    }
    // Check that the minimum 1-layer-per-bucket slab + headroom fits at all.
    let mut best_buckets = min_buckets;
    let best_cache = try_alloc(&best_buckets).map_err(|_| first_err)?;
    drop(best_cache);
    // Binary-search the exact runtime GPU ceiling to within 128 MiB (~5 steps).
    const GRANULARITY: u64 = 128 << 20;
    while hi.saturating_sub(lo) > GRANULARITY {
        let mid = lo + (hi - lo) / 2;
        let cand = store.split_slots_for_budget(mid)?;
        match try_alloc(&cand) {
            Ok(c) => {
                drop(c);
                best_buckets = cand;
                lo = mid;
            }
            Err(_) => {
                hi = mid;
            }
        }
    }
    // Re-allocate at the best budget found; if transient GPU pressure causes
    // the edge budget to fail, back off in `GRANULARITY` steps down to
    // `min_bytes`.
    let mut final_budget = slab_bytes(&best_buckets);
    loop {
        match try_alloc(&best_buckets) {
            Ok(cache) => return Ok((cache, best_buckets, true)),
            Err(e) => {
                if final_budget <= min_bytes {
                    return Err(e);
                }
                final_budget = final_budget.saturating_sub(GRANULARITY).max(min_bytes);
                best_buckets = store.split_slots_for_budget(final_budget)?;
            }
        }
    }
}

/// Plans per-bucket GGUF expert cache slot counts when explicit
/// `expert_slots` are requested or `memory_limit` cannot hold all trunk
/// experts alongside resident weights, scratch, and a working session.
/// Returns `None` when all trunk experts fit resident.
#[allow(clippy::too_many_arguments)]
fn plan_gguf_expert_buckets(
    store: &GgufExpertStore,
    config: &Qwen4ExpConfig,
    resident_bytes: u64,
    memory_limit: Option<u64>,
    expert_slots: Option<usize>,
    scratch_reserve: u64,
    session_reserve: u64,
) -> Result<Option<Vec<usize>>> {
    let total_slices = config.num_hidden_layers * config.num_experts;
    if let Some(n) = expert_slots {
        return Ok(Some(store.split_slots_for_total(n)?));
    }
    let Some(limit) = memory_limit else {
        return Ok(None);
    };
    let trunk_exps = store.total_expert_bytes();
    let fixed =
        resident_bytes.saturating_add(scratch_reserve).saturating_add(session_reserve);
    if fixed.saturating_add(trunk_exps) <= limit {
        return Ok(None);
    }
    let slab_budget = limit.saturating_sub(fixed);
    let min_slab = store.min_slab_bytes();
    ensure!(
        slab_budget >= min_slab,
        "memory limit {:.2} GiB cannot hold {:.2} GiB resident weights + {:.2} GiB \
         scratch/session + {:.2} GiB minimum GGUF expert slab",
        limit as f64 / (1u64 << 30) as f64,
        resident_bytes as f64 / (1u64 << 30) as f64,
        scratch_reserve.saturating_add(session_reserve) as f64 / (1u64 << 30) as f64,
        min_slab as f64 / (1u64 << 30) as f64,
    );
    let buckets = store.split_slots_for_budget(slab_budget)?;
    let chosen: usize = buckets.iter().sum();
    if chosen >= total_slices {
        return Ok(None);
    }
    Ok(Some(buckets))
}

/// Loads the model's weights from the GGUF at `path`, the draft head when
/// `with_mtp`, and the vision tower from `mmproj_path` when both it and
/// `config.vision` are present. Takes the machine's instance lock first.
#[allow(clippy::too_many_arguments)]
pub fn load(
    ctx: &MetalContext,
    path: &Path,
    config: &Qwen4ExpConfig,
    with_mtp: bool,
    ngram_checkpoint: Option<&Path>,
    expert_slots: Option<usize>,
    expert_usage: Option<PathBuf>,
    expert_usage_out: Option<PathBuf>,
    mmproj_path: Option<&Path>,
    memory_limit: Option<u64>,
    session_context: Option<SessionContext>,
) -> Result<ModelWeights> {
    crate::instance::acquire()?;
    let recording = ctx.record_buffers()?;
    let g = Gguf::open(path)?;
    validate_schema(&g, config, with_mtp)?;
    let loads_mtp = with_mtp && config.mtp.is_some();
    let first_unused = config.num_hidden_layers + usize::from(loads_mtp);
    // The n-gram table source is checked before anything is mapped.
    let mut table = match &config.ple {
        Some(p) => {
            let src = resolve_ngram_source(path, &g, ngram_checkpoint)?;
            Some(ngram_table(&src, p)?)
        }
        None => None,
    };
    // Under a memory limit the token embedding is read from the file
    // (`super::embed`) and only the draft head's narrow rows stay resident;
    // `LILY_EMBED_PAGED=0` maps it whole.
    let paged = memory_limit.is_some()
        && config.vocab_size == super::spec::QWEN38_VOCAB
        && std::env::var("LILY_EMBED_PAGED").map_or(true, |v| v != "0");

    // Reserve room for at least a usable session alongside resident weights
    // and the expert slab so `fit_context` succeeds with comfortable context.
    let default_session_ctx = 16384.min(config.max_position_embeddings);
    let default_session = super::model::session_bytes(
        config,
        loads_mtp,
        crate::kernels::attention::KvFormat::Q8,
        default_session_ctx,
        crate::serve::CHECKPOINTS_PER_SESSION
            + crate::serve::DECODE_CHECKPOINTS_PER_SESSION,
    )?;
    let plan_session = match session_context {
        Some(s) => super::model::session_bytes(
            config,
            loads_mtp,
            s.kv_format,
            s.max_seq,
            s.checkpoints,
        )?
        .min(default_session.max(512 << 20)),
        None => default_session,
    };
    let mmproj = match (&config.vision, mmproj_path) {
        (Some(v), Some(mp)) => Some((
            Gguf::open(mp)
                .with_context(|| format!("opening mmproj {}", mp.display()))?,
            v,
        )),
        _ => None,
    };
    let vision_bytes: u64 = mmproj
        .as_ref()
        .map(|(mm, _)| {
            mm.tensors
                .iter()
                .map(|t| t.dims.iter().product::<u64>().saturating_mul(2))
                .sum()
        })
        .unwrap_or(0);
    let scratch_reserve = gguf_scratch_reserve(config, ctx.matrix_units());
    let non_vision_resident_bytes =
        gguf_resident_bytes(&g, config, first_unused, paged, loads_mtp);
    let base_resident_bytes = non_vision_resident_bytes.saturating_add(vision_bytes);

    // Load ANE prefill programs before planning/allocating the GGUF expert
    // slab so imported ANE dma-buf surfaces are accounted for in both the
    // memory target and the runtime GPU headroom probe.
    #[cfg(target_os = "linux")]
    let ane_auto = std::env::var_os("LILY_ANE_PREFILL").is_none();
    #[cfg(target_os = "linux")]
    let mut ane_prefill = {
        let max_ane_surface_bytes = if let Some(limit) = memory_limit {
            let store = GgufExpertStore::open(&g, config)?;
            let fixed = base_resident_bytes
                .saturating_add(scratch_reserve)
                .saturating_add(plan_session);
            if let Some(n) = expert_slots {
                // Explicit `--expert-slots` disables shrinking; reserve the
                // requested slab first so automatic ANE cannot crowd it out.
                let req_buckets = store.split_slots_for_total(n)?;
                let req_slab: u64 = req_buckets
                    .iter()
                    .zip(store.buckets())
                    .map(|(&s, b)| s as u64 * b.slice_bytes() as u64)
                    .sum();
                Some(
                    limit.saturating_sub(fixed.saturating_add(req_slab)).min(512 << 20),
                )
            } else {
                let all_experts = store.total_expert_bytes();
                if fixed.saturating_add(all_experts) <= limit {
                    // All experts fit resident: cap ANE surfaces to spare headroom
                    // above all resident experts (at most 1 GiB) so ANE never
                    // pushes a resident model into SSD expert streaming.
                    Some(
                        limit
                            .saturating_sub(fixed.saturating_add(all_experts))
                            .min(1 << 30),
                    )
                } else {
                    // Streaming experts from SSD: cap ANE surfaces to 1/8 of the
                    // slab headroom (at most 512 MiB) so prefill gets ANE
                    // acceleration without evicting too many decode experts.
                    let spare = limit
                        .saturating_sub(fixed.saturating_add(store.min_slab_bytes()));
                    Some((spare / 8).min(512 << 20))
                }
            }
        } else if ane_auto {
            // Even on an unplanned resident load, cap automatic ANE surface
            // imports to 1 GiB so they stay bounded before the headroom probe.
            Some(1 << 30)
        } else {
            None
        };
        match super::ane_prefill::Qwen4AnePrefill::maybe_load(
            ctx,
            &g,
            config,
            max_ane_surface_bytes,
        ) {
            Ok(a) => a,
            Err(e) => {
                eprintln!(
                    "qwen4 ane: initialization failed ({e:#}); falling back to GPU prefill"
                );
                None
            }
        }
    };
    #[cfg(target_os = "linux")]
    let ane_surface_bytes = ane_prefill.as_ref().map_or(0u64, |a| a.surface_bytes);
    #[cfg(not(target_os = "linux"))]
    let ane_surface_bytes = 0u64;
    let mut resident_bytes = base_resident_bytes.saturating_add(ane_surface_bytes);

    let plan_buckets =
        |res_bytes: u64| -> Result<Option<(GgufExpertStore, Vec<usize>)>> {
            if expert_slots.is_some() || memory_limit.is_some() {
                let store = GgufExpertStore::open(&g, config)?;
                Ok(plan_gguf_expert_buckets(
                    &store,
                    config,
                    res_bytes,
                    memory_limit,
                    expert_slots,
                    scratch_reserve,
                    plan_session,
                )?
                .map(|buckets| (store, buckets)))
            } else {
                Ok(None)
            }
        };
    let mut planned = match plan_buckets(resident_bytes) {
        Ok(p) => p,
        #[cfg(target_os = "linux")]
        Err(e) if ane_auto && ane_prefill.is_some() => {
            eprintln!(
                "qwen4 ane: dropping auto-enabled ANE programs ({e:#}) and retrying plan on GPU"
            );
            ane_prefill = None;
            resident_bytes = base_resident_bytes;
            plan_buckets(resident_bytes)?
        }
        Err(e) => return Err(e),
    };

    // Plan VRAM vs host-visible system RAM placement on discrete GPUs once we
    // know whether trunk experts are fully resident or SSD-streamed.
    let planned_slab_bytes =
        |p: &Option<(GgufExpertStore, Vec<usize>)>| -> Option<u64> {
            p.as_ref().map(|(store, buckets)| {
                buckets
                    .iter()
                    .zip(store.buckets())
                    .map(|(&n, b)| n as u64 * b.slice_bytes() as u64)
                    .sum()
            })
        };
    let mut vram_plan = plan_discrete_vram_placement(
        ctx,
        &g,
        config,
        non_vision_resident_bytes,
        vision_bytes,
        scratch_reserve,
        plan_session,
        planned_slab_bytes(&planned),
    );

    // Map resident weights first so the dynamic expert-slab probe (or the
    // resident minimum-context headroom check when auto-ANE is active) sees
    // the real GPU allocation headroom. If automatic ANE surfaces crowd out
    // resident weights or their minimum context reserve, drop ANE and retry
    // mapping on GPU alone.
    let map_with_optional_headroom = |skip: Option<usize>,
                                      check_resident_headroom: bool,
                                      vp: DiscreteVramPlan|
     -> Result<(
        Mapped,
        Option<Box<super::vision_weights::VisionWeights>>,
        u64,
    )> {
        let before = ctx.current_allocated() as u64;
        let mapped = Mapped::map(
            ctx,
            &g,
            path,
            first_unused,
            paged,
            skip,
            vp.host_expert_from,
            vp.host_dense_from,
            config.num_hidden_layers,
        )?;
        let vision = match mmproj.as_ref() {
            Some((mm, v)) => Some(Box::new(super::vision_weights::load_gguf_in(
                ctx,
                mm,
                v,
                vp.vision_host,
            )?)),
            None => None,
        };
        let used = (ctx.current_allocated() as u64).saturating_sub(before);
        if check_resident_headroom {
            let rem = base_resident_bytes.saturating_sub(used);
            let need = rem.saturating_add(scratch_reserve).saturating_add(plan_session);
            if need > 0 {
                probe_gpu_headroom(ctx, need)?;
            }
        }
        Ok((mapped, vision, used))
    };
    let skip_trunk_experts = planned.as_ref().map(|_| config.num_hidden_layers);
    #[cfg(target_os = "linux")]
    let check_resident_headroom =
        planned.is_none() && ane_auto && ane_prefill.is_some();
    #[cfg(not(target_os = "linux"))]
    let check_resident_headroom = false;
    let (mapped, vision, mapped_bytes) = match map_with_optional_headroom(
        skip_trunk_experts,
        check_resident_headroom,
        vram_plan,
    ) {
        Ok(res) => res,
        #[cfg(target_os = "linux")]
        Err(e) if ane_auto && ane_prefill.is_some() => {
            eprintln!(
                "qwen4 ane: dropping auto-enabled ANE programs ({e:#}) and retrying model mapping on GPU"
            );
            ane_prefill = None;
            resident_bytes = base_resident_bytes;
            planned = plan_buckets(resident_bytes)?;
            vram_plan = plan_discrete_vram_placement(
                ctx,
                &g,
                config,
                non_vision_resident_bytes,
                vision_bytes,
                scratch_reserve,
                plan_session,
                planned_slab_bytes(&planned),
            );
            let retry_skip = planned.as_ref().map(|_| config.num_hidden_layers);
            map_with_optional_headroom(retry_skip, false, vram_plan)?
        }
        Err(e) => return Err(e),
    };
    let remaining_resident = base_resident_bytes.saturating_sub(mapped_bytes);
    if ctx.has_host_spill_memory()
        && (vram_plan.host_expert_from.is_some()
            || vram_plan.vision_host
            || vram_plan.host_dense_from.is_some()
            || vram_plan.expert_slab_host)
    {
        const GB: f64 = (1u64 << 30) as f64;
        let vram_exp_layers =
            vram_plan.host_expert_from.unwrap_or(config.num_hidden_layers);
        let host_exp_layers = config.num_hidden_layers.saturating_sub(vram_exp_layers);
        eprintln!(
            "qwen4 (hybrid VRAM+RAM on {}): VRAM {:.2}/{:.2} GiB (dense + {}/{} routed-expert layers), host RAM {:.2} GiB ({} expert layers{}{})",
            ctx.device_name(),
            ctx.vram_allocated() as f64 / GB,
            vram_plan.vram_budget as f64 / GB,
            if planned.is_some() { 0 } else { vram_exp_layers },
            config.num_hidden_layers,
            ctx.host_allocated() as f64 / GB,
            if planned.is_some() { 0 } else { host_exp_layers },
            if vram_plan.vision_host { " + vision" } else { "" },
            if vram_plan.expert_slab_host { " + expert cache slab" } else { "" },
        );
    }

    let mut effective_limit = memory_limit;
    let expert_cache = match planned {
        Some((store, initial_buckets)) => {
            let probe_bytes = remaining_resident
                .saturating_add(scratch_reserve)
                .saturating_add(plan_session);
            let allow_shrink = expert_slots.is_none();
            let (mut cache, bucket_slots, backed_off) = match alloc_gguf_cache_dynamic(
                ctx,
                &store,
                initial_buckets,
                probe_bytes,
                allow_shrink,
                vram_plan.expert_slab_host,
            ) {
                Ok(res) => res,
                #[cfg(target_os = "linux")]
                Err(e) if ane_auto && ane_prefill.is_some() => {
                    eprintln!(
                        "qwen4 ane: dropping auto-enabled ANE programs ({e:#}) and retrying expert slab on GPU"
                    );
                    ane_prefill = None;
                    resident_bytes = base_resident_bytes;
                    let retry_buckets = plan_gguf_expert_buckets(
                        &store,
                        config,
                        resident_bytes,
                        memory_limit,
                        expert_slots,
                        scratch_reserve,
                        plan_session,
                    )?
                    .unwrap_or_else(|| {
                        store
                            .buckets()
                            .iter()
                            .map(|b| b.layers.len() * store.experts())
                            .collect()
                    });
                    alloc_gguf_cache_dynamic(
                        ctx,
                        &store,
                        retry_buckets,
                        probe_bytes,
                        allow_shrink,
                        vram_plan.expert_slab_host,
                    )?
                }
                Err(e) => return Err(e),
            };
            let chosen: usize = bucket_slots.iter().sum();
            let total_slices = config.num_hidden_layers * config.num_experts;
            let slab_bytes: u64 = bucket_slots
                .iter()
                .zip(store.buckets())
                .map(|(&n, b)| n as u64 * b.slice_bytes() as u64)
                .sum();
            let trunk_exps = store.total_expert_bytes();
            let actual_target = resident_bytes
                .saturating_add(slab_bytes)
                .saturating_add(scratch_reserve)
                .saturating_add(plan_session);
            if backed_off {
                effective_limit = Some(
                    effective_limit.map_or(actual_target, |l| l.min(actual_target)),
                );
            }
            const GB: f64 = (1u64 << 30) as f64;
            eprintln!(
                "expert cache (GGUF): a {:.1} GiB target{} holds {:.2} GiB of resident weights, {:.2} GiB scratch+session and {chosen} of {total_slices} experts ({:.2} of {:.2} GiB); the rest is streamed from disk",
                effective_limit.unwrap_or(actual_target) as f64 / GB,
                if backed_off { " (fitted to GPU allocation ceiling)" } else { "" },
                resident_bytes as f64 / GB,
                (scratch_reserve + plan_session) as f64 / GB,
                slab_bytes as f64 / GB,
                trunk_exps as f64 / GB,
            );
            let nocache = std::env::var("LILY_EXPERT_NOCACHE").is_ok_and(|v| v == "1");
            if nocache {
                store.set_nocache(true)?;
            }
            let usage_out = std::env::var_os("LILY_EXPERT_USAGE_OUT")
                .map(PathBuf::from)
                .or(expert_usage_out);
            let (usage_path, usage_explicit) = match expert_usage {
                Some(p) => (Some(p), true),
                None => (
                    usage_out.clone().filter(|p| p.exists()).or_else(|| {
                        let next_to_it = path.parent()?.join("expert-usage.json");
                        next_to_it.exists().then_some(next_to_it)
                    }),
                    false,
                ),
            };
            let ranking = match &usage_path {
                Some(p) => {
                    let loaded = UsageRanking::load(p)
                        .with_context(|| format!("expert usage {}", p.display()))?;
                    if loaded.layers == config.num_hidden_layers
                        && loaded.experts == config.num_experts
                    {
                        loaded
                    } else if usage_explicit {
                        anyhow::bail!(
                            "expert usage {} ({} layers, {} experts) does not match \
                             model ({} layers, {} experts)",
                            p.display(),
                            loaded.layers,
                            loaded.experts,
                            config.num_hidden_layers,
                            config.num_experts
                        );
                    } else {
                        eprintln!(
                            "expert cache (GGUF): ignoring {} ({} layers, {} experts; \
                             model has {} layers, {} experts)",
                            p.display(),
                            loaded.layers,
                            loaded.experts,
                            config.num_hidden_layers,
                            config.num_experts
                        );
                        UsageRanking::uniform(
                            config.num_hidden_layers,
                            config.num_experts,
                        )
                    }
                }
                None => {
                    UsageRanking::uniform(config.num_hidden_layers, config.num_experts)
                }
            };
            let adapt = std::env::var("LILY_EXPERT_ADAPT").map_or(true, |v| v != "0");
            let half_life = std::env::var("LILY_EXPERT_HALF_LIFE")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(LiveUsage::HALF_LIFE_TOKENS);
            let lru_share = std::env::var("LILY_EXPERT_LRU_SHARE")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(0.1);
            cache.fill_and_serve_gguf(
                store,
                &ranking,
                config.num_experts_per_tok,
                lru_share,
                half_life,
                adapt,
                usage_out,
            )?;
            Some(cache)
        }
        None => None,
    };

    let cpu_moe = if ctx.has_host_spill_memory()
        && vram_plan.host_expert_from.is_some()
        && expert_cache.is_none()
        && crate::cpu_moe::enabled()
    {
        Some(std::rc::Rc::new(crate::cpu_moe::CpuMoeRunner::new(ctx)?))
    } else {
        None
    };

    let l = Load {
        ctx,
        g: &g,
        m: &mapped,
        cfg: config,
        expert_cache: expert_cache.as_ref(),
        cpu_moe,
    };
    let cached_trunk = expert_cache.is_some();
    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for (il, kind) in config.layer_types.iter().enumerate() {
        let ple = match &config.ple {
            Some(p) if p.layer == il => table.take(),
            _ => None,
        };
        layers.push(l.layer(il, *kind, ple, cached_trunk)?);
    }
    let mtp = match (&config.mtp, with_mtp) {
        (Some(_), true) => Some(Box::new(l.mtp(config.num_hidden_layers)?)),
        _ => None,
    };
    let h = config.hidden_size;
    let (embed_tokens, embed_paged) = if paged {
        let t = g.require(EMBED)?;
        ensure!(
            EMBED_TYPES.contains(&t.ty)
                && t.rows() == config.vocab_size
                && t.row_len() == h,
            "token_embd is {:?} {} x {}",
            t.ty,
            t.rows(),
            t.row_len()
        );
        let table =
            super::embed::PagedEmbed::open_typed(path, t.offset, t.rows(), h, t.ty)?;
        // The draft head's resident rows (its narrow LM head's ids), only
        // when it is loaded: nothing else reads them. Without it
        // `embed_tokens` holds no rows at all.
        let parts = if loads_mtp {
            let (low, spec) =
                (super::spec::DRAFT_LOW_ROWS, super::spec::DRAFT_SPECIAL_FROM);
            let mut rows = table.read_rows(0, low)?;
            rows.extend(table.read_rows(spec, config.vocab_size - spec)?);
            let n = low + config.vocab_size - spec;
            vec![QWeight::new(
                Tensor::from_bytes(ctx, &rows, &[rows.len()], DType::I8)?,
                t.ty,
                h,
                n,
            )?]
        } else {
            Vec::new()
        };
        (LinearWeights::Gguf(GgufLinear { parts }), Some(std::sync::Arc::new(table)))
    } else {
        let e = mapped.lin(&[EMBED])?;
        e.expect_features(config.vocab_size, config.hidden_size, "token_embd")?;
        (e, None)
    };
    let lm_head = mapped.lin(&["output.weight"])?;
    lm_head.expect_features(config.vocab_size, config.hidden_size, "output")?;
    let final_mixer = l.hc("", "output_hc", false)?;
    drop(mapped);
    let slab =
        expert_cache.as_ref().map(ExpertCache::buffer_addresses).unwrap_or_default();
    let buffers = recording
        .finish()
        .into_iter()
        .filter(|b| !slab.contains(&b.address()))
        .collect();
    Ok(ModelWeights {
        embed_tokens,
        embed_paged,
        lm_head,
        final_mixer,
        layers,
        mtp,
        vision,
        expert_cache,
        #[cfg(target_os = "linux")]
        ane_prefill,
        buffers,
        planned_memory: super::weights::physical_memory(),
        memory_limit: effective_limit,
        session_reserve: None,
    })
}

#[cfg(test)]
#[path = "../../tests/unit/qwen4exp/gguf.rs"]
mod tests;
