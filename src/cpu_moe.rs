//! CPU-side GGUF routed-MoE execution for discrete-GPU hybrid VRAM + system RAM
//! loads.
//!
//! On discrete GPUs with limited VRAM (e.g. an 8 GiB RTX 5050 paired with
//! 32 GiB DDR5 RAM), PCIe bandwidth from host RAM to the GPU is typically
//! 10–20 GB/s whereas the host CPU reads local DDR5 at 50–70+ GB/s. Executing
//! host-resident routed-expert layers directly on the CPU with AVX2 `Q8_K`
//! integer dot products (`vpmaddubsw` + `vpmaddwd`) and a lightweight
//! spin-wait work-stealing thread pool avoids both the PCIe bottleneck and
//! per-layer OS futex wakeup latency.
//!
//! Synchronization follows the same [`SharedEvent`] handshake as
//! `qwen4exp::expert_cache`: the GPU copies the tiny layer activations into
//! `HOST_CACHED` staging buffers, signals `routed`, and waits on `ready`; the
//! coordinator wakes the worker pool, runs the layer's active experts in
//! parallel with dynamic work-stealing (balancing hybrid P-cores and E-cores),
//! writes the combined output back to `HOST_CACHED` staging, and signals
//! `ready`.

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use half::bf16;

use crate::gguf::{GgmlType, KVALUES_IQ4NL, dequantize};
use crate::kernels::qwen_gguf::QWeight;
use crate::metal::{MetalContext, SharedEvent};
use crate::tensor::{DType, Tensor};

/// Whether CPU MoE offload for host-spilled GGUF expert layers is enabled
/// (defaults to `true` on discrete GPUs; set `LILY_CPU_MOE=0` to force GPU
/// reads over PCIe for comparison).
pub(crate) fn enabled() -> bool {
    std::env::var_os("LILY_CPU_MOE").is_none_or(|v| v != "0")
}

/// Number of CPU threads to use for host-RAM MoE execution.
///
/// Defaults to physical-like concurrency capped at 10 on desktop/laptop CPUs
/// (override with `LILY_CPU_MOE_THREADS=<n>`). On hybrid Intel CPUs such as
/// the 10-core/16-thread i5-13450HX, 10 dynamic work-stealing threads saturate
/// DDR5 bandwidth without hyperthread thrashing.
fn cpu_moe_threads() -> usize {
    if let Some(n) = std::env::var("LILY_CPU_MOE_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v > 0)
    {
        return n;
    }
    let avail = std::thread::available_parallelism().map_or(4, usize::from);
    if avail >= 16 { (avail * 5 / 8).max(8) } else { avail.max(1) }
}

/// Reusable `HOST_CACHED` staging buffers for `io.x` and `io.out` during one
/// GPU <-> CPU MoE handoff (`indices`, `scores`, `shared_out`, and
/// `shared_gate` are already allocated in `HOST_CACHED` RAM on discrete GPUs).
pub(crate) struct CpuMoeStaging {
    /// `[max_m, H]` (or `[H]` for decode) BF16 input activations copied from GPU.
    pub x: Tensor,
    /// `[max_m, H]` (or `[H]` for decode) BF16 combined MoE output written by CPU.
    pub out: Tensor,
}

impl CpuMoeStaging {
    /// Allocates staging for single-token decode (`m = 1`).
    pub fn new_decode(ctx: &MetalContext, hidden: usize) -> Result<Self> {
        Ok(Self {
            x: Tensor::zeros_host(ctx, &[hidden], DType::BF16)?,
            out: Tensor::zeros_host(ctx, &[hidden], DType::BF16)?,
        })
    }

    /// Allocates staging for batched prefill / verify (`1..=max_m`).
    pub fn new_prefill(
        ctx: &MetalContext,
        max_m: usize,
        hidden: usize,
    ) -> Result<Self> {
        Ok(Self {
            x: Tensor::zeros_host(ctx, &[max_m, hidden], DType::BF16)?,
            out: Tensor::zeros_host(ctx, &[max_m, hidden], DType::BF16)?,
        })
    }

    /// Per-chunk prefix views for `m` rows of prefill/verify.
    pub fn chunk(&self, m: usize) -> Result<Self> {
        let h = self.x.shape()[1];
        Ok(Self { x: self.x.view(0, &[m, h])?, out: self.out.view(0, &[m, h])? })
    }
}

// ===========================================================================
// Lightweight spin-wait work-stealing thread pool
// ===========================================================================

/// Duration helper threads spin waiting for the next layer before parking on a
/// `Condvar`. Covers the ~0.3–1.5 ms GPU gap between consecutive MoE layers so
/// active decode pays ~1–2 us barrier latency instead of OS futex wakeups,
/// while idling at 0% CPU between requests.
const SPIN_BEFORE_PARK: Duration = Duration::from_millis(5);

type TaskFn = unsafe fn(usize, usize, usize);

struct PoolTask {
    func: TaskFn,
    ctx_ptr: usize,
    total_units: usize,
    chunk: usize,
}

struct SpinPoolShared {
    n_threads: usize,
    epoch: AtomicU64,
    next_unit: AtomicUsize,
    done_threads: AtomicUsize,
    shutdown: AtomicBool,
    task: Mutex<PoolTask>,
    wake_lock: Mutex<()>,
    wake_cv: Condvar,
}

struct SpinPool {
    shared: Arc<SpinPoolShared>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl SpinPool {
    fn new(n_threads: usize) -> Result<Self> {
        let n_threads = n_threads.max(1);
        let shared = Arc::new(SpinPoolShared {
            n_threads,
            epoch: AtomicU64::new(0),
            next_unit: AtomicUsize::new(0),
            done_threads: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            task: Mutex::new(PoolTask {
                func: noop_task,
                ctx_ptr: 0,
                total_units: 0,
                chunk: 1,
            }),
            wake_lock: Mutex::new(()),
            wake_cv: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(n_threads - 1);
        for tid in 1..n_threads {
            let s = shared.clone();
            workers.push(
                std::thread::Builder::new()
                    .name(format!("lily-moe-w{tid}"))
                    .spawn(move || pool_worker_loop(s))?,
            );
        }
        Ok(Self { shared, workers })
    }

    /// Runs `f(start, end)` across all threads in dynamic chunks of `chunk`
    /// over `0..total_units`, blocking until every unit finishes.
    fn run<F: Fn(usize, usize) + Sync>(&self, total_units: usize, chunk: usize, f: &F) {
        if total_units == 0 {
            return;
        }
        let chunk = chunk.max(1);
        if self.shared.n_threads == 1 || total_units <= chunk {
            f(0, total_units);
            return;
        }
        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(
            start: usize,
            end: usize,
            ctx_ptr: usize,
        ) {
            let f = unsafe { &*(ctx_ptr as *const F) };
            f(start, end);
        }
        {
            let mut t = self.shared.task.lock().unwrap_or_else(|e| e.into_inner());
            t.func = trampoline::<F>;
            t.ctx_ptr = (f as *const F) as usize;
            t.total_units = total_units;
            t.chunk = chunk;
        }
        self.shared.next_unit.store(0, Ordering::Relaxed);
        self.shared.done_threads.store(0, Ordering::Relaxed);
        self.shared.epoch.fetch_add(1, Ordering::Release);
        {
            let _g = self.shared.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.wake_cv.notify_all();
        }
        // Coordinator participates as worker 0.
        loop {
            let start = self.shared.next_unit.fetch_add(chunk, Ordering::Relaxed);
            if start >= total_units {
                break;
            }
            let end = (start + chunk).min(total_units);
            f(start, end);
        }
        let need = self.shared.n_threads - 1;
        while self.shared.done_threads.load(Ordering::Acquire) < need {
            core::hint::spin_loop();
        }
    }
}

impl Drop for SpinPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        self.shared.epoch.fetch_add(1, Ordering::Release);
        {
            let _g = self.shared.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.wake_cv.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

unsafe fn noop_task(_: usize, _: usize, _: usize) {}

fn pool_worker_loop(shared: Arc<SpinPoolShared>) {
    let mut seen_gen = 0u64;
    loop {
        let mut cur_gen = shared.epoch.load(Ordering::Acquire);
        if cur_gen == seen_gen {
            let spin_start = Instant::now();
            while cur_gen == seen_gen {
                if shared.shutdown.load(Ordering::Acquire) {
                    return;
                }
                if spin_start.elapsed() >= SPIN_BEFORE_PARK {
                    let mut g =
                        shared.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
                    loop {
                        cur_gen = shared.epoch.load(Ordering::Acquire);
                        if cur_gen != seen_gen
                            || shared.shutdown.load(Ordering::Acquire)
                        {
                            break;
                        }
                        g = shared.wake_cv.wait(g).unwrap_or_else(|e| e.into_inner());
                    }
                    break;
                }
                for _ in 0..32 {
                    core::hint::spin_loop();
                }
                cur_gen = shared.epoch.load(Ordering::Acquire);
            }
        }
        if shared.shutdown.load(Ordering::Acquire) {
            return;
        }
        seen_gen = cur_gen;
        let (func, ctx_ptr, total_units, chunk) = {
            let t = shared.task.lock().unwrap_or_else(|e| e.into_inner());
            (t.func, t.ctx_ptr, t.total_units, t.chunk)
        };
        loop {
            let start = shared.next_unit.fetch_add(chunk, Ordering::Relaxed);
            if start >= total_units {
                break;
            }
            let end = (start + chunk).min(total_units);
            // SAFETY: coordinator stays in `SpinPool::run` until `done_threads`
            // reaches `n_threads - 1`, so `ctx_ptr` outlives this call.
            unsafe { func(start, end, ctx_ptr) };
        }
        shared.done_threads.fetch_add(1, Ordering::Release);
    }
}

// ===========================================================================
// Job queue & runner
// ===========================================================================

#[derive(Clone, Copy)]
struct WeightPtr {
    ptr: usize,
    ty: GgmlType,
    row_bytes: usize,
    expert_stride: usize,
}

struct CpuMoeJob {
    seq: u64,
    cancelled: Arc<AtomicBool>,
    m: usize,
    hidden: usize,
    inter: usize,
    top_k: usize,
    num_experts: usize,
    gate: WeightPtr,
    up: WeightPtr,
    down: WeightPtr,
    x_ptr: usize,
    indices_ptr: usize,
    scores_ptr: usize,
    shared_out_ptr: usize,
    shared_gate_ptr: usize,
    shared_gate_bf16: bool,
    out_ptr: usize,
}

struct QueueState {
    jobs: VecDeque<CpuMoeJob>,
    shutdown: bool,
}

/// Persistent background coordinator executing host-RAM routed MoE layers on
/// the host CPU via [`SpinPool`] + AVX2 `Q8_K` dot products.
pub struct CpuMoeRunner {
    pub routed: SharedEvent,
    pub ready: SharedEvent,
    next_seq: Cell<u64>,
    state: Arc<(Mutex<QueueState>, Condvar)>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl CpuMoeRunner {
    pub fn new(ctx: &MetalContext) -> Result<Self> {
        let routed = ctx.new_shared_event()?;
        let ready = ctx.new_shared_event()?;
        let n_threads = cpu_moe_threads();
        let pool = SpinPool::new(n_threads)?;
        let state = Arc::new((
            Mutex::new(QueueState { jobs: VecDeque::new(), shutdown: false }),
            Condvar::new(),
        ));
        let worker_state = state.clone();
        let worker_routed = routed.clone();
        let worker_ready = ready.clone();
        let thread = std::thread::Builder::new().name("lily-cpu-moe".into()).spawn(
            move || worker_loop(worker_state, worker_routed, worker_ready, pool),
        )?;
        Ok(Self { routed, ready, next_seq: Cell::new(0), state, thread: Some(thread) })
    }

    /// Enqueues a host-RAM MoE layer execution and returns `(seq, canceller)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue(
        &self,
        m: usize,
        hidden: usize,
        inter: usize,
        top_k: usize,
        num_experts: usize,
        gate: &QWeight,
        up: &QWeight,
        down: &QWeight,
        x: &Tensor,
        indices: &Tensor,
        scores: &Tensor,
        shared_out: &Tensor,
        shared_gate: &Tensor,
        shared_gate_bf16: bool,
        out: &Tensor,
    ) -> (u64, Box<dyn FnOnce() + Send>) {
        let seq = self.next_seq.get() + 1;
        self.next_seq.set(seq);
        let cancelled = Arc::new(AtomicBool::new(false));
        let job = CpuMoeJob {
            seq,
            cancelled: cancelled.clone(),
            m,
            hidden,
            inter,
            top_k,
            num_experts,
            gate: WeightPtr {
                ptr: gate.t.contents_ptr() as usize,
                ty: gate.ty,
                row_bytes: gate.row_bytes,
                expert_stride: inter * gate.row_bytes,
            },
            up: WeightPtr {
                ptr: up.t.contents_ptr() as usize,
                ty: up.ty,
                row_bytes: up.row_bytes,
                expert_stride: inter * up.row_bytes,
            },
            down: WeightPtr {
                ptr: down.t.contents_ptr() as usize,
                ty: down.ty,
                row_bytes: down.row_bytes,
                expert_stride: hidden * down.row_bytes,
            },
            x_ptr: x.contents_ptr() as usize,
            indices_ptr: indices.contents_ptr() as usize,
            scores_ptr: scores.contents_ptr() as usize,
            shared_out_ptr: shared_out.contents_ptr() as usize,
            shared_gate_ptr: shared_gate.contents_ptr() as usize,
            shared_gate_bf16,
            out_ptr: out.contents_ptr() as usize,
        };
        {
            let (lock, cv) = &*self.state;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            guard.jobs.push_back(job);
            cv.notify_one();
        }
        let routed = self.routed.clone();
        let state = self.state.clone();
        let canceller = Box::new(move || {
            cancelled.store(true, Ordering::Release);
            routed.signal(seq);
            state.1.notify_one();
        });
        (seq, canceller)
    }
}

impl Drop for CpuMoeRunner {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.state;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            for job in &guard.jobs {
                job.cancelled.store(true, Ordering::Release);
            }
            guard.shutdown = true;
            cv.notify_all();
        }
        self.routed.signal(u64::MAX);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn worker_loop(
    state: Arc<(Mutex<QueueState>, Condvar)>,
    routed: SharedEvent,
    ready: SharedEvent,
    pool: SpinPool,
) {
    let mut scratch = WorkerScratch::default();
    loop {
        let job = {
            let (lock, cv) = &*state;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(j) = guard.jobs.pop_front() {
                    break Some(j);
                }
                if guard.shutdown {
                    break None;
                }
                guard = cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
        };
        let Some(job) = job else { break };
        if job.cancelled.load(Ordering::Acquire) {
            ready.signal(job.seq);
            continue;
        }
        // Spin briefly for the GPU's `routed` signal before blocking on the
        // condvar, matching `SpinPool`'s low-latency decode path.
        if routed.signaled_value() < job.seq {
            let spin_start = Instant::now();
            while routed.signaled_value() < job.seq
                && !job.cancelled.load(Ordering::Acquire)
            {
                if spin_start.elapsed() >= SPIN_BEFORE_PARK {
                    while !routed.wait_until(job.seq, 500)
                        && !job.cancelled.load(Ordering::Acquire)
                    {}
                    break;
                }
                for _ in 0..32 {
                    core::hint::spin_loop();
                }
            }
        }
        if !job.cancelled.load(Ordering::Acquire) {
            // SAFETY: GPU has completed writing staging buffers before
            // signalling `routed(seq)`, and caller keeps weights + staging
            // alive until `ready(seq)` completes.
            unsafe { execute_job(&job, &mut scratch, &pool) };
        }
        ready.signal(job.seq);
    }
}

// ===========================================================================
// Q8_K activation quantization
// ===========================================================================

/// ggml's `block_q8_K`: 256 activations quantized symmetrically to `i8` with a
/// shared f32 scale `d` and sixteen 16-element `i16` block sums (`bsums`) for
/// zero-cost min/offset subtraction in K-quant dot products.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub(crate) struct BlockQ8K {
    pub d: f32,
    pub qs: [i8; 256],
    pub bsums: [i16; 16],
}

impl Default for BlockQ8K {
    fn default() -> Self {
        Self { d: 0.0, qs: [0; 256], bsums: [0; 16] }
    }
}

pub(crate) fn quantize_row_q8_k(src: &[f32], dst: &mut [BlockQ8K]) {
    debug_assert_eq!(src.len(), dst.len() * 256);
    let (chunks, _) = src.as_chunks::<256>();
    for (chunk, blk) in chunks.iter().zip(dst.iter_mut()) {
        let mut max_abs = 0.0f32;
        let mut max_val = 0.0f32;
        for &v in chunk {
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
                max_val = v;
            }
        }
        if max_abs == 0.0 {
            blk.d = 0.0;
            blk.qs = [0; 256];
            blk.bsums = [0; 16];
            continue;
        }
        let iscale = -127.0f32 / max_val;
        blk.d = 1.0 / iscale;
        let (subs, _) = chunk.as_chunks::<16>();
        for (g, (sub, bsum)) in subs.iter().zip(blk.bsums.iter_mut()).enumerate() {
            let mut s = 0i32;
            let dst_q = &mut blk.qs[g * 16..g * 16 + 16];
            for (q, &v) in dst_q.iter_mut().zip(sub) {
                let iv = (v * iscale).round().clamp(-127.0, 127.0) as i32;
                *q = iv as i8;
                s += iv;
            }
            *bsum = s as i16;
        }
    }
}

#[derive(Default)]
struct WorkerScratch {
    x_f32: Vec<f32>,
    x_q8: Vec<BlockQ8K>,
    act_f32: Vec<f32>,
    act_q8: Vec<BlockQ8K>,
    down_out: Vec<f32>,
}

/// Executes a queued MoE job over `job.m` rows.
///
/// # Safety
///
/// All raw pointers in `job` must point to valid, non-overlapping slices of the
/// expected sizes, and no concurrent GPU access may occur until this returns.
unsafe fn execute_job(job: &CpuMoeJob, sc: &mut WorkerScratch, pool: &SpinPool) {
    let m = job.m;
    let h = job.hidden;
    let k = job.top_k;
    let e_max = job.num_experts;

    let x_bf16 =
        unsafe { core::slice::from_raw_parts(job.x_ptr as *const bf16, m * h) };
    let indices =
        unsafe { core::slice::from_raw_parts(job.indices_ptr as *const u32, m * k) };
    let scores =
        unsafe { core::slice::from_raw_parts(job.scores_ptr as *const f32, m * k) };
    let shared_out = unsafe {
        core::slice::from_raw_parts(job.shared_out_ptr as *const bf16, m * h)
    };
    let out_bf16 =
        unsafe { core::slice::from_raw_parts_mut(job.out_ptr as *mut bf16, m * h) };

    let read_shared_gate = |i: usize| -> f32 {
        let gl = if job.shared_gate_bf16 {
            unsafe { *(job.shared_gate_ptr as *const bf16).add(i) }.to_f32()
        } else {
            unsafe { *(job.shared_gate_ptr as *const f32).add(i) }
        };
        1.0 / (1.0 + (-gl).exp())
    };

    if m == 1 {
        let gate_s = read_shared_gate(0);
        execute_decode_m1(
            job, sc, pool, x_bf16, indices, scores, shared_out, gate_s, out_bf16, e_max,
        );
    } else {
        let gates: Vec<f32> = (0..m).map(read_shared_gate).collect();
        execute_batched(
            job, sc, pool, x_bf16, indices, scores, shared_out, &gates, out_bf16, e_max,
        );
    }
}

/// Single-token decode (`m = 1`): quantizes `x` once into `Q8_K`, then runs
/// gate+up+SwiGLU and down+combine+shared across `pool` with dynamic
/// work-stealing chunks.
#[allow(clippy::too_many_arguments)]
fn execute_decode_m1(
    job: &CpuMoeJob,
    sc: &mut WorkerScratch,
    pool: &SpinPool,
    x_bf16: &[bf16],
    indices: &[u32],
    scores: &[f32],
    shared_out: &[bf16],
    shared_gate: f32,
    out_bf16: &mut [bf16],
    e_max: usize,
) {
    let h = job.hidden;
    let inter = job.inter;
    let k = job.top_k;
    let h_nb = h / 256;
    let inter_nb = inter / 256;

    sc.x_f32.resize(h, 0.0);
    for (d, &v) in sc.x_f32.iter_mut().zip(x_bf16) {
        *d = v.to_f32();
    }
    sc.x_q8.resize(h_nb, BlockQ8K::default());
    quantize_row_q8_k(&sc.x_f32[..h], &mut sc.x_q8[..h_nb]);

    let mut experts = [0usize; 32];
    debug_assert!(k <= experts.len());
    for s in 0..k {
        experts[s] = (indices[s] as usize).min(e_max - 1);
    }

    sc.act_f32.resize(k * inter, 0.0);
    let x_f32 = &sc.x_f32[..h];
    let x_q8 = &sc.x_q8[..h_nb];
    let act_base = sc.act_f32.as_mut_ptr() as usize;
    let gate = job.gate;
    let up = job.up;
    let same_gu_ty = gate.ty == up.ty;

    // Phase 1: gate + up + SwiGLU over `k * inter` rows in 32-row chunks.
    pool.run(k * inter, 32, &|start, end| {
        for idx in start..end {
            let slot = idx / inter;
            let r = idx % inter;
            let e = experts[slot];
            let g_row = unsafe {
                core::slice::from_raw_parts(
                    (gate.ptr + e * gate.expert_stride + r * gate.row_bytes)
                        as *const u8,
                    gate.row_bytes,
                )
            };
            let u_row = unsafe {
                core::slice::from_raw_parts(
                    (up.ptr + e * up.expert_stride + r * up.row_bytes) as *const u8,
                    up.row_bytes,
                )
            };
            let (gv, uv) = if same_gu_ty {
                dot_2rows(gate.ty, g_row, u_row, x_q8, x_f32, h)
            } else {
                (
                    dot_1row(gate.ty, g_row, x_q8, x_f32, h),
                    dot_1row(up.ty, u_row, x_q8, x_f32, h),
                )
            };
            let g = bf16::from_f32(gv).to_f32();
            let u = bf16::from_f32(uv).to_f32();
            let sv = g / (1.0 + (-g).exp());
            unsafe {
                *(act_base as *mut f32).add(idx) = bf16::from_f32(sv * u).to_f32();
            }
        }
    });

    sc.act_q8.resize(k * inter_nb, BlockQ8K::default());
    for s in 0..k {
        quantize_row_q8_k(
            &sc.act_f32[s * inter..(s + 1) * inter],
            &mut sc.act_q8[s * inter_nb..(s + 1) * inter_nb],
        );
    }

    // Phase 2: down projection + score-weighted combine + shared expert add.
    let down = job.down;
    let act_f32 = &sc.act_f32[..k * inter];
    let act_q8 = &sc.act_q8[..k * inter_nb];
    let out_base = out_bf16.as_mut_ptr() as usize;
    const DN_CHUNK: usize = 32;
    pool.run(h, DN_CHUNK, &|r_start, r_end| {
        let len = r_end - r_start;
        let mut acc = [0.0f32; DN_CHUNK];
        for s in 0..k {
            let w_score = scores[s];
            let e = experts[s];
            let d_exp = down.ptr + e * down.expert_stride;
            let a_f = &act_f32[s * inter..(s + 1) * inter];
            let a_q = &act_q8[s * inter_nb..(s + 1) * inter_nb];
            let mut j = 0;
            while j + 1 < len {
                let row0 = unsafe {
                    core::slice::from_raw_parts(
                        (d_exp + (r_start + j) * down.row_bytes) as *const u8,
                        down.row_bytes,
                    )
                };
                let row1 = unsafe {
                    core::slice::from_raw_parts(
                        (d_exp + (r_start + j + 1) * down.row_bytes) as *const u8,
                        down.row_bytes,
                    )
                };
                let (d0, d1) = dot_2rows(down.ty, row0, row1, a_q, a_f, inter);
                acc[j] += w_score * bf16::from_f32(d0).to_f32();
                acc[j + 1] += w_score * bf16::from_f32(d1).to_f32();
                j += 2;
            }
            if j < len {
                let row = unsafe {
                    core::slice::from_raw_parts(
                        (d_exp + (r_start + j) * down.row_bytes) as *const u8,
                        down.row_bytes,
                    )
                };
                let d0 = dot_1row(down.ty, row, a_q, a_f, inter);
                acc[j] += w_score * bf16::from_f32(d0).to_f32();
            }
        }
        for j in 0..len {
            let v = acc[j] + shared_gate * shared_out[r_start + j].to_f32();
            unsafe {
                *(out_base as *mut bf16).add(r_start + j) = bf16::from_f32(v);
            }
        }
    });
}

/// Multi-token prefill / MTP verify (`m >= 2`): groups all `m * k` routed pairs
/// by expert id so each active expert's weights are read ONCE from DDR5 across
/// all tokens routed to it (processing up to 4 tokens per weight load).
#[allow(clippy::too_many_arguments)]
fn execute_batched(
    job: &CpuMoeJob,
    sc: &mut WorkerScratch,
    pool: &SpinPool,
    x_bf16: &[bf16],
    indices: &[u32],
    scores: &[f32],
    shared_out: &[bf16],
    shared_gates: &[f32],
    out_bf16: &mut [bf16],
    e_max: usize,
) {
    let m = job.m;
    let h = job.hidden;
    let inter = job.inter;
    let k = job.top_k;
    let h_nb = h / 256;
    let inter_nb = inter / 256;
    let total_pairs = m * k;

    sc.x_f32.resize(m * h, 0.0);
    sc.x_q8.resize(m * h_nb, BlockQ8K::default());
    let xf_base = sc.x_f32.as_mut_ptr() as usize;
    let xq_base = sc.x_q8.as_mut_ptr() as usize;
    let prep_x = |start: usize, end: usize| {
        for i in start..end {
            let src = &x_bf16[i * h..(i + 1) * h];
            let xf = unsafe {
                core::slice::from_raw_parts_mut((xf_base as *mut f32).add(i * h), h)
            };
            for (d, &v) in xf.iter_mut().zip(src) {
                *d = v.to_f32();
            }
            let xq = unsafe {
                core::slice::from_raw_parts_mut(
                    (xq_base as *mut BlockQ8K).add(i * h_nb),
                    h_nb,
                )
            };
            quantize_row_q8_k(xf, xq);
        }
    };
    if m <= 4 {
        prep_x(0, m);
    } else {
        pool.run(m, 4, &prep_x);
    }

    let mut counts = vec![0usize; e_max];
    for &idx in indices {
        counts[(idx as usize).min(e_max - 1)] += 1;
    }
    let mut offsets = vec![0usize; e_max + 1];
    let mut active_experts = Vec::with_capacity(e_max.min(total_pairs));
    for e in 0..e_max {
        offsets[e + 1] = offsets[e] + counts[e];
        if counts[e] > 0 {
            active_experts.push(e);
        }
    }
    let mut cursors = offsets[..e_max].to_vec();
    let mut sorted_pairs = vec![0u32; total_pairs];
    for (p, &idx) in indices.iter().enumerate() {
        let e = (idx as usize).min(e_max - 1);
        sorted_pairs[cursors[e]] = p as u32;
        cursors[e] += 1;
    }

    sc.act_f32.resize(total_pairs * inter, 0.0);
    sc.act_q8.resize(total_pairs * inter_nb, BlockQ8K::default());
    sc.down_out.resize(total_pairs * h, 0.0);

    let x_f32 = &sc.x_f32[..m * h];
    let x_q8 = &sc.x_q8[..m * h_nb];
    let act_base = sc.act_f32.as_mut_ptr() as usize;
    let act_q8_base = sc.act_q8.as_mut_ptr() as usize;
    let down_base = sc.down_out.as_mut_ptr() as usize;
    let gate = job.gate;
    let up = job.up;
    let down = job.down;

    if active_experts.len() < 32 {
        const ROW_TILE: usize = 64;
        let gu_tiles = inter.div_ceil(ROW_TILE);
        pool.run(active_experts.len() * gu_tiles, 1, &|start, end| {
            for task in start..end {
                let e = active_experts[task / gu_tiles];
                let r_start = (task % gu_tiles) * ROW_TILE;
                let r_end = (r_start + ROW_TILE).min(inter);
                let pairs = &sorted_pairs[offsets[e]..offsets[e + 1]];
                run_expert_gate_up(
                    gate, up, e, r_start, r_end, pairs, k, h, inter, x_q8, x_f32,
                    act_base,
                );
            }
        });
        pool.run(total_pairs, 2, &|start, end| {
            for p in start..end {
                let act_p = unsafe {
                    core::slice::from_raw_parts(
                        (act_base as *const f32).add(p * inter),
                        inter,
                    )
                };
                let aq_p = unsafe {
                    core::slice::from_raw_parts_mut(
                        (act_q8_base as *mut BlockQ8K).add(p * inter_nb),
                        inter_nb,
                    )
                };
                quantize_row_q8_k(act_p, aq_p);
            }
        });
        let dn_tiles = h.div_ceil(ROW_TILE);
        pool.run(active_experts.len() * dn_tiles, 1, &|start, end| {
            for task in start..end {
                let e = active_experts[task / dn_tiles];
                let r_start = (task % dn_tiles) * ROW_TILE;
                let r_end = (r_start + ROW_TILE).min(h);
                let pairs = &sorted_pairs[offsets[e]..offsets[e + 1]];
                run_expert_down(
                    down,
                    e,
                    r_start,
                    r_end,
                    pairs,
                    inter,
                    h,
                    act_q8_base,
                    act_base,
                    down_base,
                );
            }
        });
    } else {
        pool.run(active_experts.len(), 1, &|start, end| {
            for &e in &active_experts[start..end] {
                let pairs = &sorted_pairs[offsets[e]..offsets[e + 1]];
                run_expert_gate_up(
                    gate, up, e, 0, inter, pairs, k, h, inter, x_q8, x_f32, act_base,
                );
                for &p_u32 in pairs {
                    let p = p_u32 as usize;
                    let act_p = unsafe {
                        core::slice::from_raw_parts(
                            (act_base as *const f32).add(p * inter),
                            inter,
                        )
                    };
                    let aq_p = unsafe {
                        core::slice::from_raw_parts_mut(
                            (act_q8_base as *mut BlockQ8K).add(p * inter_nb),
                            inter_nb,
                        )
                    };
                    quantize_row_q8_k(act_p, aq_p);
                }
                run_expert_down(
                    down,
                    e,
                    0,
                    h,
                    pairs,
                    inter,
                    h,
                    act_q8_base,
                    act_base,
                    down_base,
                );
            }
        });
    }

    let down_out = &sc.down_out[..total_pairs * h];
    let out_base = out_bf16.as_mut_ptr() as usize;
    let combine = |start: usize, end: usize| {
        for i in start..end {
            let g = shared_gates[i];
            let sh = &shared_out[i * h..(i + 1) * h];
            let dst = unsafe {
                core::slice::from_raw_parts_mut((out_base as *mut bf16).add(i * h), h)
            };
            for r in 0..h {
                let mut sum = 0.0f32;
                for s in 0..k {
                    let p = i * k + s;
                    sum += scores[p] * down_out[p * h + r];
                }
                sum += g * sh[r].to_f32();
                dst[r] = bf16::from_f32(sum);
            }
        }
    };
    if m <= 4 {
        combine(0, m);
    } else {
        pool.run(m, 4, &combine);
    }
}

#[allow(clippy::too_many_arguments)]
fn run_expert_gate_up(
    gate: WeightPtr,
    up: WeightPtr,
    e: usize,
    r_start: usize,
    r_end: usize,
    pairs: &[u32],
    k: usize,
    h: usize,
    inter: usize,
    x_q8: &[BlockQ8K],
    x_f32: &[f32],
    act_base: usize,
) {
    let h_nb = h / 256;
    let g_exp = gate.ptr + e * gate.expert_stride;
    let u_exp = up.ptr + e * up.expert_stride;
    let mut b = 0;
    while b < pairs.len() {
        let batch = (pairs.len() - b).min(4);
        let mut xqs = [&x_q8[..h_nb]; 4];
        let mut xfs = [&x_f32[..h]; 4];
        let mut p_idx = [0usize; 4];
        for t in 0..batch {
            let p = pairs[b + t] as usize;
            let tok = p / k;
            p_idx[t] = p;
            xqs[t] = &x_q8[tok * h_nb..(tok + 1) * h_nb];
            xfs[t] = &x_f32[tok * h..(tok + 1) * h];
        }
        for r in r_start..r_end {
            let g_row = unsafe {
                core::slice::from_raw_parts(
                    (g_exp + r * gate.row_bytes) as *const u8,
                    gate.row_bytes,
                )
            };
            let u_row = unsafe {
                core::slice::from_raw_parts(
                    (u_exp + r * up.row_bytes) as *const u8,
                    up.row_bytes,
                )
            };
            let (gvs, uvs) = if batch == 1 && gate.ty == up.ty {
                let (gv, uv) = dot_2rows(gate.ty, g_row, u_row, xqs[0], xfs[0], h);
                ([gv, 0.0, 0.0, 0.0], [uv, 0.0, 0.0, 0.0])
            } else {
                (
                    dot_row_batch(gate.ty, g_row, &xqs[..batch], &xfs[..batch], h),
                    dot_row_batch(up.ty, u_row, &xqs[..batch], &xfs[..batch], h),
                )
            };
            for t in 0..batch {
                let g = bf16::from_f32(gvs[t]).to_f32();
                let u = bf16::from_f32(uvs[t]).to_f32();
                let sv = g / (1.0 + (-g).exp());
                let act = bf16::from_f32(sv * u).to_f32();
                unsafe {
                    *(act_base as *mut f32).add(p_idx[t] * inter + r) = act;
                }
            }
        }
        b += batch;
    }
}

#[allow(clippy::too_many_arguments)]
fn run_expert_down(
    down: WeightPtr,
    e: usize,
    r_start: usize,
    r_end: usize,
    pairs: &[u32],
    inter: usize,
    h: usize,
    act_q8_base: usize,
    act_base: usize,
    down_base: usize,
) {
    let inter_nb = inter / 256;
    let d_exp = down.ptr + e * down.expert_stride;
    let mut b = 0;
    while b < pairs.len() {
        let batch = (pairs.len() - b).min(4);
        let mut p_idx = [0usize; 4];
        let mut xqs: [&[BlockQ8K]; 4] = [&[]; 4];
        let mut xfs: [&[f32]; 4] = [&[]; 4];
        for t in 0..batch {
            let p = pairs[b + t] as usize;
            p_idx[t] = p;
            xqs[t] = unsafe {
                core::slice::from_raw_parts(
                    (act_q8_base as *const BlockQ8K).add(p * inter_nb),
                    inter_nb,
                )
            };
            xfs[t] = unsafe {
                core::slice::from_raw_parts(
                    (act_base as *const f32).add(p * inter),
                    inter,
                )
            };
        }
        if batch == 1 {
            let mut r = r_start;
            while r + 1 < r_end {
                let row0 = unsafe {
                    core::slice::from_raw_parts(
                        (d_exp + r * down.row_bytes) as *const u8,
                        down.row_bytes,
                    )
                };
                let row1 = unsafe {
                    core::slice::from_raw_parts(
                        (d_exp + (r + 1) * down.row_bytes) as *const u8,
                        down.row_bytes,
                    )
                };
                let (d0, d1) = dot_2rows(down.ty, row0, row1, xqs[0], xfs[0], inter);
                unsafe {
                    *(down_base as *mut f32).add(p_idx[0] * h + r) =
                        bf16::from_f32(d0).to_f32();
                    *(down_base as *mut f32).add(p_idx[0] * h + r + 1) =
                        bf16::from_f32(d1).to_f32();
                }
                r += 2;
            }
            if r < r_end {
                let row = unsafe {
                    core::slice::from_raw_parts(
                        (d_exp + r * down.row_bytes) as *const u8,
                        down.row_bytes,
                    )
                };
                let d0 = dot_1row(down.ty, row, xqs[0], xfs[0], inter);
                unsafe {
                    *(down_base as *mut f32).add(p_idx[0] * h + r) =
                        bf16::from_f32(d0).to_f32();
                }
            }
        } else {
            for r in r_start..r_end {
                let row = unsafe {
                    core::slice::from_raw_parts(
                        (d_exp + r * down.row_bytes) as *const u8,
                        down.row_bytes,
                    )
                };
                let vals =
                    dot_row_batch(down.ty, row, &xqs[..batch], &xfs[..batch], inter);
                for t in 0..batch {
                    unsafe {
                        *(down_base as *mut f32).add(p_idx[t] * h + r) =
                            bf16::from_f32(vals[t]).to_f32();
                    }
                }
            }
        }
        b += batch;
    }
}

// ===========================================================================
// Quantized dot products (AVX2 Q8_K integer SIMD + portable scalar fallback)
// ===========================================================================

#[inline]
pub(crate) fn dot_1row(
    ty: GgmlType,
    row: &[u8],
    x_q8: &[BlockQ8K],
    x_f32: &[f32],
    cols: usize,
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if avx2_ready() {
        // SAFETY: CPU features checked once via `avx2_ready`.
        unsafe {
            return match ty {
                GgmlType::Q4K => avx2::dot_q4k_q8k_1(row, x_q8, cols),
                GgmlType::Q5K => avx2::dot_q5k_q8k_1(row, x_q8, cols),
                GgmlType::Q6K => avx2::dot_q6k_q8k_1(row, x_q8, cols),
                GgmlType::Iq4Xs => avx2::dot_iq4xs_q8k_1(row, x_q8, cols),
                GgmlType::Q8_0 => avx2::dot_q8_0_q8k_1(row, x_q8, cols),
                GgmlType::Iq4Nl => avx2::dot_iq4nl_q8k_1(row, x_q8, cols),
                _ => dot_generic_1(ty, row, x_f32, cols),
            };
        }
    }
    dot_generic_1(ty, row, x_f32, cols)
}

#[inline]
pub(crate) fn dot_2rows(
    ty: GgmlType,
    r0: &[u8],
    r1: &[u8],
    x_q8: &[BlockQ8K],
    x_f32: &[f32],
    cols: usize,
) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    if avx2_ready() {
        // SAFETY: CPU features checked once via `avx2_ready`.
        unsafe {
            return match ty {
                GgmlType::Q4K => avx2::dot_q4k_q8k_2(r0, r1, x_q8, cols),
                GgmlType::Q5K => avx2::dot_q5k_q8k_2(r0, r1, x_q8, cols),
                GgmlType::Q6K => avx2::dot_q6k_q8k_2(r0, r1, x_q8, cols),
                GgmlType::Iq4Xs => avx2::dot_iq4xs_q8k_2(r0, r1, x_q8, cols),
                GgmlType::Q8_0 => (
                    avx2::dot_q8_0_q8k_1(r0, x_q8, cols),
                    avx2::dot_q8_0_q8k_1(r1, x_q8, cols),
                ),
                GgmlType::Iq4Nl => (
                    avx2::dot_iq4nl_q8k_1(r0, x_q8, cols),
                    avx2::dot_iq4nl_q8k_1(r1, x_q8, cols),
                ),
                _ => (
                    dot_generic_1(ty, r0, x_f32, cols),
                    dot_generic_1(ty, r1, x_f32, cols),
                ),
            };
        }
    }
    (dot_generic_1(ty, r0, x_f32, cols), dot_generic_1(ty, r1, x_f32, cols))
}

#[inline]
pub(crate) fn dot_row_batch(
    ty: GgmlType,
    row: &[u8],
    xqs: &[&[BlockQ8K]],
    xfs: &[&[f32]],
    cols: usize,
) -> [f32; 4] {
    let mut out = [0.0f32; 4];
    let n = xqs.len();
    #[cfg(target_arch = "x86_64")]
    if avx2_ready() && n > 1 {
        // SAFETY: CPU features checked once via `avx2_ready`.
        unsafe {
            match ty {
                GgmlType::Q4K => {
                    avx2::dot_q4k_q8k_batch(row, xqs, cols, &mut out[..n]);
                    return out;
                }
                GgmlType::Q5K => {
                    avx2::dot_q5k_q8k_batch(row, xqs, cols, &mut out[..n]);
                    return out;
                }
                GgmlType::Q6K => {
                    avx2::dot_q6k_q8k_batch(row, xqs, cols, &mut out[..n]);
                    return out;
                }
                GgmlType::Iq4Xs => {
                    avx2::dot_iq4xs_q8k_batch(row, xqs, cols, &mut out[..n]);
                    return out;
                }
                _ => {}
            }
        }
    }
    for i in 0..n {
        out[i] = dot_1row(ty, row, xqs[i], xfs[i], cols);
    }
    out
}

fn dot_generic_1(ty: GgmlType, row: &[u8], x: &[f32], cols: usize) -> f32 {
    if ty == GgmlType::Bf16 {
        let mut sum = 0.0f32;
        for (i, &xv) in x.iter().take(cols).enumerate() {
            let bits = u16::from_le_bytes([row[2 * i], row[2 * i + 1]]);
            sum += bf16::from_bits(bits).to_f32() * xv;
        }
        return sum;
    }
    let bv = ty.block_values();
    let bb = ty.block_bytes();
    let nb = cols / bv;
    let mut buf = [0.0f32; 256];
    let mut sum = 0.0f32;
    for b in 0..nb {
        let blk = &row[b * bb..(b + 1) * bb];
        let dst = &mut buf[..bv];
        if dequantize(ty, blk, dst).is_ok() {
            let xb = &x[b * bv..(b + 1) * bv];
            for (&w, &xv) in dst.iter().zip(xb) {
                sum += w * xv;
            }
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn avx2_ready() -> bool {
    static READY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *READY.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
    })
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn, clippy::needless_range_loop)]
mod avx2 {
    use core::arch::x86_64::*;

    use super::*;

    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn f16_to_f32(b: *const u8) -> f32 {
        let bits = core::ptr::read_unaligned(b as *const u16);
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(bits))))
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn hsum256(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps::<1>(v);
        let sum = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum);
        let sums = _mm_add_ps(sum, shuf);
        let shuf2 = _mm_movehl_ps(shuf, sums);
        _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
    }

    /// Fully inlined Q4_K / Q5_K 12-byte scale/min unpack into `(scales[8], mins[8])`.
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn unpack_k_scales_mins(sc: *const u8) -> ([u8; 8], [u8; 8]) {
        let u0 = core::ptr::read_unaligned(sc as *const u32);
        let u1 = core::ptr::read_unaligned(sc.add(4) as *const u32);
        let u2 = core::ptr::read_unaligned(sc.add(8) as *const u32);
        const KM1: u32 = 0x3f3f_3f3f;
        const KM2: u32 = 0x0f0f_0f0f;
        const KM3: u32 = 0x0303_0303;
        let s_lo = u0 & KM1;
        let s_hi = (u2 & KM2) | (((u0 >> 6) & KM3) << 4);
        let m_lo = u1 & KM1;
        let m_hi = ((u2 >> 4) & KM2) | (((u1 >> 6) & KM3) << 4);
        let mut scales = [0u8; 8];
        let mut mins = [0u8; 8];
        scales[0..4].copy_from_slice(&s_lo.to_le_bytes());
        scales[4..8].copy_from_slice(&s_hi.to_le_bytes());
        mins[0..4].copy_from_slice(&m_lo.to_le_bytes());
        mins[4..8].copy_from_slice(&m_hi.to_le_bytes());
        (scales, mins)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn min_bsum_dot(mins: &[u8; 8], bsums: &[i16; 16]) -> i32 {
        let mut s = 0i32;
        for j in 0..8 {
            s += i32::from(mins[j])
                * (i32::from(bsums[2 * j]) + i32::from(bsums[2 * j + 1]));
        }
        s
    }

    // ---- Q4_K x Q8_K ----

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q4k_q8k_1(row: &[u8], y: &[BlockQ8K], cols: usize) -> f32 {
        let nb = cols / 256;
        let m4 = _mm256_set1_epi8(0x0f);
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps();
        let mut min_tot = 0.0f32;
        let r_ptr = row.as_ptr();
        for b in 0..nb {
            let blk = r_ptr.add(b * 144);
            let yb = &y[b];
            let d = f16_to_f32(blk) * yb.d;
            let dmin = f16_to_f32(blk.add(2)) * yb.d;
            let (scales, mins) = unpack_k_scales_mins(blk.add(4));
            min_tot += dmin * (min_bsum_dot(&mins, &yb.bsums) as f32);
            let q4 = blk.add(16);
            let q8 = yb.qs.as_ptr();
            let mut sumi = _mm256_setzero_si256();
            for j in 0..4 {
                let bits = _mm256_loadu_si256(q4.add(j * 32) as *const __m256i);
                let ql = _mm256_and_si256(bits, m4);
                let qh = _mm256_and_si256(_mm256_srli_epi16::<4>(bits), m4);
                let x0 = _mm256_loadu_si256(q8.add(j * 64) as *const __m256i);
                let x1 = _mm256_loadu_si256(q8.add(j * 64 + 32) as *const __m256i);
                let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ql, x0), ones);
                let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qh, x1), ones);
                sumi = _mm256_add_epi32(
                    sumi,
                    _mm256_mullo_epi32(p0, _mm256_set1_epi32(i32::from(scales[2 * j]))),
                );
                sumi = _mm256_add_epi32(
                    sumi,
                    _mm256_mullo_epi32(
                        p1,
                        _mm256_set1_epi32(i32::from(scales[2 * j + 1])),
                    ),
                );
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
        }
        hsum256(acc) - min_tot
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q4k_q8k_2(
        r0: &[u8],
        r1: &[u8],
        y: &[BlockQ8K],
        cols: usize,
    ) -> (f32, f32) {
        let nb = cols / 256;
        let m4 = _mm256_set1_epi8(0x0f);
        let ones = _mm256_set1_epi16(1);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut m0 = 0.0f32;
        let mut m1 = 0.0f32;
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        for b in 0..nb {
            let b0 = p0.add(b * 144);
            let b1 = p1.add(b * 144);
            let yb = &y[b];
            let d0 = f16_to_f32(b0) * yb.d;
            let dm0 = f16_to_f32(b0.add(2)) * yb.d;
            let d1 = f16_to_f32(b1) * yb.d;
            let dm1 = f16_to_f32(b1.add(2)) * yb.d;
            let (sc0, mn0) = unpack_k_scales_mins(b0.add(4));
            let (sc1, mn1) = unpack_k_scales_mins(b1.add(4));
            m0 += dm0 * (min_bsum_dot(&mn0, &yb.bsums) as f32);
            m1 += dm1 * (min_bsum_dot(&mn1, &yb.bsums) as f32);
            let q0 = b0.add(16);
            let q1 = b1.add(16);
            let q8 = yb.qs.as_ptr();
            let mut s0 = _mm256_setzero_si256();
            let mut s1 = _mm256_setzero_si256();
            for j in 0..4 {
                let x0 = _mm256_loadu_si256(q8.add(j * 64) as *const __m256i);
                let x1 = _mm256_loadu_si256(q8.add(j * 64 + 32) as *const __m256i);

                let bits0 = _mm256_loadu_si256(q0.add(j * 32) as *const __m256i);
                let q0l = _mm256_and_si256(bits0, m4);
                let q0h = _mm256_and_si256(_mm256_srli_epi16::<4>(bits0), m4);
                let r00 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0l, x0), ones);
                let r01 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0h, x1), ones);
                s0 = _mm256_add_epi32(
                    s0,
                    _mm256_mullo_epi32(r00, _mm256_set1_epi32(i32::from(sc0[2 * j]))),
                );
                s0 = _mm256_add_epi32(
                    s0,
                    _mm256_mullo_epi32(
                        r01,
                        _mm256_set1_epi32(i32::from(sc0[2 * j + 1])),
                    ),
                );

                let bits1 = _mm256_loadu_si256(q1.add(j * 32) as *const __m256i);
                let q1l = _mm256_and_si256(bits1, m4);
                let q1h = _mm256_and_si256(_mm256_srli_epi16::<4>(bits1), m4);
                let r10 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1l, x0), ones);
                let r11 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1h, x1), ones);
                s1 = _mm256_add_epi32(
                    s1,
                    _mm256_mullo_epi32(r10, _mm256_set1_epi32(i32::from(sc1[2 * j]))),
                );
                s1 = _mm256_add_epi32(
                    s1,
                    _mm256_mullo_epi32(
                        r11,
                        _mm256_set1_epi32(i32::from(sc1[2 * j + 1])),
                    ),
                );
            }
            a0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(s0), a0);
            a1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(s1), a1);
        }
        (hsum256(a0) - m0, hsum256(a1) - m1)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q4k_q8k_batch(
        row: &[u8],
        ys: &[&[BlockQ8K]],
        cols: usize,
        out: &mut [f32],
    ) {
        let nb = cols / 256;
        let nt = ys.len();
        let m4 = _mm256_set1_epi8(0x0f);
        let ones = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut min_tot = [0.0f32; 4];
        let r_ptr = row.as_ptr();
        for b in 0..nb {
            let blk = r_ptr.add(b * 144);
            let bd = f16_to_f32(blk);
            let bdm = f16_to_f32(blk.add(2));
            let (scales, mins) = unpack_k_scales_mins(blk.add(4));
            let q4 = blk.add(16);
            let mut sumi = [_mm256_setzero_si256(); 4];
            for t in 0..nt {
                let yb = &ys[t][b];
                min_tot[t] += (bdm * yb.d) * (min_bsum_dot(&mins, &yb.bsums) as f32);
            }
            for j in 0..4 {
                let bits = _mm256_loadu_si256(q4.add(j * 32) as *const __m256i);
                let ql = _mm256_and_si256(bits, m4);
                let qh = _mm256_and_si256(_mm256_srli_epi16::<4>(bits), m4);
                let s0 = _mm256_set1_epi32(i32::from(scales[2 * j]));
                let s1 = _mm256_set1_epi32(i32::from(scales[2 * j + 1]));
                for t in 0..nt {
                    let q8 = ys[t][b].qs.as_ptr();
                    let x0 = _mm256_loadu_si256(q8.add(j * 64) as *const __m256i);
                    let x1 = _mm256_loadu_si256(q8.add(j * 64 + 32) as *const __m256i);
                    let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ql, x0), ones);
                    let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qh, x1), ones);
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_mullo_epi32(p0, s0));
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_mullo_epi32(p1, s1));
                }
            }
            for t in 0..nt {
                acc[t] = _mm256_fmadd_ps(
                    _mm256_set1_ps(bd * ys[t][b].d),
                    _mm256_cvtepi32_ps(sumi[t]),
                    acc[t],
                );
            }
        }
        for t in 0..nt {
            out[t] = hsum256(acc[t]) - min_tot[t];
        }
    }

    // ---- Q5_K x Q8_K ----

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q5k_q8k_1(row: &[u8], y: &[BlockQ8K], cols: usize) -> f32 {
        let nb = cols / 256;
        let m4 = _mm256_set1_epi8(0x0f);
        let b16 = _mm256_set1_epi8(0x10);
        let zero = _mm256_setzero_si256();
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps();
        let mut min_tot = 0.0f32;
        let r_ptr = row.as_ptr();
        for b in 0..nb {
            let blk = r_ptr.add(b * 176);
            let yb = &y[b];
            let d = f16_to_f32(blk) * yb.d;
            let dmin = f16_to_f32(blk.add(2)) * yb.d;
            let (scales, mins) = unpack_k_scales_mins(blk.add(4));
            min_tot += dmin * (min_bsum_dot(&mins, &yb.bsums) as f32);
            let qh_vec = _mm256_loadu_si256(blk.add(16) as *const __m256i);
            let qs = blk.add(48);
            let q8 = yb.qs.as_ptr();
            let mut sumi = _mm256_setzero_si256();
            for j in 0..4 {
                let u0 = _mm256_set1_epi8((1u8 << (2 * j)) as i8);
                let u1 = _mm256_set1_epi8((1u8 << (2 * j + 1)) as i8);
                let hb0 = _mm256_andnot_si256(
                    _mm256_cmpeq_epi8(_mm256_and_si256(qh_vec, u0), zero),
                    b16,
                );
                let hb1 = _mm256_andnot_si256(
                    _mm256_cmpeq_epi8(_mm256_and_si256(qh_vec, u1), zero),
                    b16,
                );
                let bits = _mm256_loadu_si256(qs.add(j * 32) as *const __m256i);
                let q5l = _mm256_or_si256(_mm256_and_si256(bits, m4), hb0);
                let q5h = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(bits), m4),
                    hb1,
                );
                let x0 = _mm256_loadu_si256(q8.add(j * 64) as *const __m256i);
                let x1 = _mm256_loadu_si256(q8.add(j * 64 + 32) as *const __m256i);
                let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q5l, x0), ones);
                let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q5h, x1), ones);
                sumi = _mm256_add_epi32(
                    sumi,
                    _mm256_mullo_epi32(p0, _mm256_set1_epi32(i32::from(scales[2 * j]))),
                );
                sumi = _mm256_add_epi32(
                    sumi,
                    _mm256_mullo_epi32(
                        p1,
                        _mm256_set1_epi32(i32::from(scales[2 * j + 1])),
                    ),
                );
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
        }
        hsum256(acc) - min_tot
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q5k_q8k_2(
        r0: &[u8],
        r1: &[u8],
        y: &[BlockQ8K],
        cols: usize,
    ) -> (f32, f32) {
        let nb = cols / 256;
        let m4 = _mm256_set1_epi8(0x0f);
        let b16 = _mm256_set1_epi8(0x10);
        let zero = _mm256_setzero_si256();
        let ones = _mm256_set1_epi16(1);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut m0 = 0.0f32;
        let mut m1 = 0.0f32;
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        for b in 0..nb {
            let b0 = p0.add(b * 176);
            let b1 = p1.add(b * 176);
            let yb = &y[b];
            let d0 = f16_to_f32(b0) * yb.d;
            let dm0 = f16_to_f32(b0.add(2)) * yb.d;
            let d1 = f16_to_f32(b1) * yb.d;
            let dm1 = f16_to_f32(b1.add(2)) * yb.d;
            let (sc0, mn0) = unpack_k_scales_mins(b0.add(4));
            let (sc1, mn1) = unpack_k_scales_mins(b1.add(4));
            m0 += dm0 * (min_bsum_dot(&mn0, &yb.bsums) as f32);
            m1 += dm1 * (min_bsum_dot(&mn1, &yb.bsums) as f32);
            let qh0 = _mm256_loadu_si256(b0.add(16) as *const __m256i);
            let qh1 = _mm256_loadu_si256(b1.add(16) as *const __m256i);
            let qs0 = b0.add(48);
            let qs1 = b1.add(48);
            let q8 = yb.qs.as_ptr();
            let mut s0 = _mm256_setzero_si256();
            let mut s1 = _mm256_setzero_si256();
            for j in 0..4 {
                let u0 = _mm256_set1_epi8((1u8 << (2 * j)) as i8);
                let u1 = _mm256_set1_epi8((1u8 << (2 * j + 1)) as i8);
                let x0 = _mm256_loadu_si256(q8.add(j * 64) as *const __m256i);
                let x1 = _mm256_loadu_si256(q8.add(j * 64 + 32) as *const __m256i);

                let hb00 = _mm256_andnot_si256(
                    _mm256_cmpeq_epi8(_mm256_and_si256(qh0, u0), zero),
                    b16,
                );
                let hb01 = _mm256_andnot_si256(
                    _mm256_cmpeq_epi8(_mm256_and_si256(qh0, u1), zero),
                    b16,
                );
                let bits0 = _mm256_loadu_si256(qs0.add(j * 32) as *const __m256i);
                let q0l = _mm256_or_si256(_mm256_and_si256(bits0, m4), hb00);
                let q0h = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(bits0), m4),
                    hb01,
                );
                let r00 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0l, x0), ones);
                let r01 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0h, x1), ones);
                s0 = _mm256_add_epi32(
                    s0,
                    _mm256_mullo_epi32(r00, _mm256_set1_epi32(i32::from(sc0[2 * j]))),
                );
                s0 = _mm256_add_epi32(
                    s0,
                    _mm256_mullo_epi32(
                        r01,
                        _mm256_set1_epi32(i32::from(sc0[2 * j + 1])),
                    ),
                );

                let hb10 = _mm256_andnot_si256(
                    _mm256_cmpeq_epi8(_mm256_and_si256(qh1, u0), zero),
                    b16,
                );
                let hb11 = _mm256_andnot_si256(
                    _mm256_cmpeq_epi8(_mm256_and_si256(qh1, u1), zero),
                    b16,
                );
                let bits1 = _mm256_loadu_si256(qs1.add(j * 32) as *const __m256i);
                let q1l = _mm256_or_si256(_mm256_and_si256(bits1, m4), hb10);
                let q1h = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(bits1), m4),
                    hb11,
                );
                let r10 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1l, x0), ones);
                let r11 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1h, x1), ones);
                s1 = _mm256_add_epi32(
                    s1,
                    _mm256_mullo_epi32(r10, _mm256_set1_epi32(i32::from(sc1[2 * j]))),
                );
                s1 = _mm256_add_epi32(
                    s1,
                    _mm256_mullo_epi32(
                        r11,
                        _mm256_set1_epi32(i32::from(sc1[2 * j + 1])),
                    ),
                );
            }
            a0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(s0), a0);
            a1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(s1), a1);
        }
        (hsum256(a0) - m0, hsum256(a1) - m1)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q5k_q8k_batch(
        row: &[u8],
        ys: &[&[BlockQ8K]],
        cols: usize,
        out: &mut [f32],
    ) {
        let nb = cols / 256;
        let nt = ys.len();
        let m4 = _mm256_set1_epi8(0x0f);
        let b16 = _mm256_set1_epi8(0x10);
        let zero = _mm256_setzero_si256();
        let ones = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut min_tot = [0.0f32; 4];
        let r_ptr = row.as_ptr();
        for b in 0..nb {
            let blk = r_ptr.add(b * 176);
            let bd = f16_to_f32(blk);
            let bdm = f16_to_f32(blk.add(2));
            let (scales, mins) = unpack_k_scales_mins(blk.add(4));
            let qh_vec = _mm256_loadu_si256(blk.add(16) as *const __m256i);
            let qs = blk.add(48);
            let mut sumi = [_mm256_setzero_si256(); 4];
            for t in 0..nt {
                let yb = &ys[t][b];
                min_tot[t] += (bdm * yb.d) * (min_bsum_dot(&mins, &yb.bsums) as f32);
            }
            for j in 0..4 {
                let u0 = _mm256_set1_epi8((1u8 << (2 * j)) as i8);
                let u1 = _mm256_set1_epi8((1u8 << (2 * j + 1)) as i8);
                let hb0 = _mm256_andnot_si256(
                    _mm256_cmpeq_epi8(_mm256_and_si256(qh_vec, u0), zero),
                    b16,
                );
                let hb1 = _mm256_andnot_si256(
                    _mm256_cmpeq_epi8(_mm256_and_si256(qh_vec, u1), zero),
                    b16,
                );
                let bits = _mm256_loadu_si256(qs.add(j * 32) as *const __m256i);
                let q5l = _mm256_or_si256(_mm256_and_si256(bits, m4), hb0);
                let q5h = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(bits), m4),
                    hb1,
                );
                let s0 = _mm256_set1_epi32(i32::from(scales[2 * j]));
                let s1 = _mm256_set1_epi32(i32::from(scales[2 * j + 1]));
                for t in 0..nt {
                    let q8 = ys[t][b].qs.as_ptr();
                    let x0 = _mm256_loadu_si256(q8.add(j * 64) as *const __m256i);
                    let x1 = _mm256_loadu_si256(q8.add(j * 64 + 32) as *const __m256i);
                    let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q5l, x0), ones);
                    let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q5h, x1), ones);
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_mullo_epi32(p0, s0));
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_mullo_epi32(p1, s1));
                }
            }
            for t in 0..nt {
                acc[t] = _mm256_fmadd_ps(
                    _mm256_set1_ps(bd * ys[t][b].d),
                    _mm256_cvtepi32_ps(sumi[t]),
                    acc[t],
                );
            }
        }
        for t in 0..nt {
            out[t] = hsum256(acc[t]) - min_tot[t];
        }
    }

    // ---- Q6_K x Q8_K ----

    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn q6k_pair_scale(s_lo: i8, s_hi: i8) -> __m256i {
        // Low 128-bit lane (elements 0..16) gets `s_lo`, high 128-bit lane (elements 16..32) gets `s_hi`.
        _mm256_set_m128i(
            _mm_set1_epi32(i32::from(s_hi)),
            _mm_set1_epi32(i32::from(s_lo)),
        )
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q6k_q8k_1(row: &[u8], y: &[BlockQ8K], cols: usize) -> f32 {
        let nb = cols / 256;
        let m4 = _mm256_set1_epi8(0x0f);
        let m2 = _mm256_set1_epi8(0x03);
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps();
        let mut off_tot = 0.0f32;
        let r_ptr = row.as_ptr();
        for b in 0..nb {
            let blk = r_ptr.add(b * 210);
            let yb = &y[b];
            let ql = blk;
            let qh = blk.add(128);
            let sc = blk.add(192) as *const i8;
            let d = f16_to_f32(blk.add(208)) * yb.d;
            let mut bsum_sc = 0i32;
            for g in 0..16 {
                bsum_sc += i32::from(*sc.add(g)) * i32::from(yb.bsums[g]);
            }
            off_tot += (32.0 * d) * (bsum_sc as f32);

            let q8 = yb.qs.as_ptr();
            let mut sumi = _mm256_setzero_si256();
            for n in 0..2 {
                let qln = ql.add(64 * n);
                let qhn = qh.add(32 * n);
                let scn = sc.add(8 * n);
                let xn = q8.add(128 * n);
                let lo0 = _mm256_loadu_si256(qln as *const __m256i);
                let lo1 = _mm256_loadu_si256(qln.add(32) as *const __m256i);
                let hi = _mm256_loadu_si256(qhn as *const __m256i);

                let q0 = _mm256_or_si256(
                    _mm256_and_si256(lo0, m4),
                    _mm256_slli_epi16::<4>(_mm256_and_si256(hi, m2)),
                );
                let q1 = _mm256_or_si256(
                    _mm256_and_si256(lo1, m4),
                    _mm256_slli_epi16::<4>(_mm256_and_si256(
                        _mm256_srli_epi16::<2>(hi),
                        m2,
                    )),
                );
                let q2 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(lo0), m4),
                    _mm256_slli_epi16::<4>(_mm256_and_si256(
                        _mm256_srli_epi16::<4>(hi),
                        m2,
                    )),
                );
                let q3 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(lo1), m4),
                    _mm256_slli_epi16::<4>(_mm256_and_si256(
                        _mm256_srli_epi16::<6>(hi),
                        m2,
                    )),
                );

                let p0 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(q0, _mm256_loadu_si256(xn as *const __m256i)),
                    ones,
                );
                let p1 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(
                        q1,
                        _mm256_loadu_si256(xn.add(32) as *const __m256i),
                    ),
                    ones,
                );
                let p2 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(
                        q2,
                        _mm256_loadu_si256(xn.add(64) as *const __m256i),
                    ),
                    ones,
                );
                let p3 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(
                        q3,
                        _mm256_loadu_si256(xn.add(96) as *const __m256i),
                    ),
                    ones,
                );

                sumi = _mm256_add_epi32(
                    sumi,
                    _mm256_mullo_epi32(p0, q6k_pair_scale(*scn, *scn.add(1))),
                );
                sumi = _mm256_add_epi32(
                    sumi,
                    _mm256_mullo_epi32(p1, q6k_pair_scale(*scn.add(2), *scn.add(3))),
                );
                sumi = _mm256_add_epi32(
                    sumi,
                    _mm256_mullo_epi32(p2, q6k_pair_scale(*scn.add(4), *scn.add(5))),
                );
                sumi = _mm256_add_epi32(
                    sumi,
                    _mm256_mullo_epi32(p3, q6k_pair_scale(*scn.add(6), *scn.add(7))),
                );
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
        }
        hsum256(acc) - off_tot
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q6k_q8k_2(
        r0: &[u8],
        r1: &[u8],
        y: &[BlockQ8K],
        cols: usize,
    ) -> (f32, f32) {
        let nb = cols / 256;
        let m4 = _mm256_set1_epi8(0x0f);
        let m2 = _mm256_set1_epi8(0x03);
        let ones = _mm256_set1_epi16(1);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut o0 = 0.0f32;
        let mut o1 = 0.0f32;
        let ptr0 = r0.as_ptr();
        let ptr1 = r1.as_ptr();
        for b in 0..nb {
            let b0 = ptr0.add(b * 210);
            let b1 = ptr1.add(b * 210);
            let yb = &y[b];
            let sc0 = b0.add(192) as *const i8;
            let sc1 = b1.add(192) as *const i8;
            let d0 = f16_to_f32(b0.add(208)) * yb.d;
            let d1 = f16_to_f32(b1.add(208)) * yb.d;
            let mut bs0 = 0i32;
            let mut bs1 = 0i32;
            for g in 0..16 {
                let bv = i32::from(yb.bsums[g]);
                bs0 += i32::from(*sc0.add(g)) * bv;
                bs1 += i32::from(*sc1.add(g)) * bv;
            }
            o0 += (32.0 * d0) * (bs0 as f32);
            o1 += (32.0 * d1) * (bs1 as f32);

            let q8 = yb.qs.as_ptr();
            let mut s0 = _mm256_setzero_si256();
            let mut s1 = _mm256_setzero_si256();
            for n in 0..2 {
                let xn = q8.add(128 * n);
                let x0 = _mm256_loadu_si256(xn as *const __m256i);
                let x1 = _mm256_loadu_si256(xn.add(32) as *const __m256i);
                let x2 = _mm256_loadu_si256(xn.add(64) as *const __m256i);
                let x3 = _mm256_loadu_si256(xn.add(96) as *const __m256i);

                for (blk, sc_base, acc_i) in [(b0, sc0, &mut s0), (b1, sc1, &mut s1)] {
                    let qln = blk.add(64 * n);
                    let qhn = blk.add(128 + 32 * n);
                    let scn = sc_base.add(8 * n);
                    let lo0 = _mm256_loadu_si256(qln as *const __m256i);
                    let lo1 = _mm256_loadu_si256(qln.add(32) as *const __m256i);
                    let hi = _mm256_loadu_si256(qhn as *const __m256i);
                    let q0 = _mm256_or_si256(
                        _mm256_and_si256(lo0, m4),
                        _mm256_slli_epi16::<4>(_mm256_and_si256(hi, m2)),
                    );
                    let q1 = _mm256_or_si256(
                        _mm256_and_si256(lo1, m4),
                        _mm256_slli_epi16::<4>(_mm256_and_si256(
                            _mm256_srli_epi16::<2>(hi),
                            m2,
                        )),
                    );
                    let q2 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(lo0), m4),
                        _mm256_slli_epi16::<4>(_mm256_and_si256(
                            _mm256_srli_epi16::<4>(hi),
                            m2,
                        )),
                    );
                    let q3 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(lo1), m4),
                        _mm256_slli_epi16::<4>(_mm256_and_si256(
                            _mm256_srli_epi16::<6>(hi),
                            m2,
                        )),
                    );
                    let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, x0), ones);
                    let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, x1), ones);
                    let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, x2), ones);
                    let p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3, x3), ones);
                    *acc_i = _mm256_add_epi32(
                        *acc_i,
                        _mm256_mullo_epi32(p0, q6k_pair_scale(*scn, *scn.add(1))),
                    );
                    *acc_i = _mm256_add_epi32(
                        *acc_i,
                        _mm256_mullo_epi32(
                            p1,
                            q6k_pair_scale(*scn.add(2), *scn.add(3)),
                        ),
                    );
                    *acc_i = _mm256_add_epi32(
                        *acc_i,
                        _mm256_mullo_epi32(
                            p2,
                            q6k_pair_scale(*scn.add(4), *scn.add(5)),
                        ),
                    );
                    *acc_i = _mm256_add_epi32(
                        *acc_i,
                        _mm256_mullo_epi32(
                            p3,
                            q6k_pair_scale(*scn.add(6), *scn.add(7)),
                        ),
                    );
                }
            }
            a0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(s0), a0);
            a1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(s1), a1);
        }
        (hsum256(a0) - o0, hsum256(a1) - o1)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q6k_q8k_batch(
        row: &[u8],
        ys: &[&[BlockQ8K]],
        cols: usize,
        out: &mut [f32],
    ) {
        let nb = cols / 256;
        let nt = ys.len();
        let m4 = _mm256_set1_epi8(0x0f);
        let m2 = _mm256_set1_epi8(0x03);
        let ones = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut off_tot = [0.0f32; 4];
        let r_ptr = row.as_ptr();
        for b in 0..nb {
            let blk = r_ptr.add(b * 210);
            let ql = blk;
            let qh = blk.add(128);
            let sc = blk.add(192) as *const i8;
            let bd = f16_to_f32(blk.add(208));
            let mut sumi = [_mm256_setzero_si256(); 4];
            for t in 0..nt {
                let yb = &ys[t][b];
                let mut bsum_sc = 0i32;
                for g in 0..16 {
                    bsum_sc += i32::from(*sc.add(g)) * i32::from(yb.bsums[g]);
                }
                off_tot[t] += (32.0 * bd * yb.d) * (bsum_sc as f32);
            }
            for n in 0..2 {
                let qln = ql.add(64 * n);
                let qhn = qh.add(32 * n);
                let scn = sc.add(8 * n);
                let lo0 = _mm256_loadu_si256(qln as *const __m256i);
                let lo1 = _mm256_loadu_si256(qln.add(32) as *const __m256i);
                let hi = _mm256_loadu_si256(qhn as *const __m256i);
                let q0 = _mm256_or_si256(
                    _mm256_and_si256(lo0, m4),
                    _mm256_slli_epi16::<4>(_mm256_and_si256(hi, m2)),
                );
                let q1 = _mm256_or_si256(
                    _mm256_and_si256(lo1, m4),
                    _mm256_slli_epi16::<4>(_mm256_and_si256(
                        _mm256_srli_epi16::<2>(hi),
                        m2,
                    )),
                );
                let q2 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(lo0), m4),
                    _mm256_slli_epi16::<4>(_mm256_and_si256(
                        _mm256_srli_epi16::<4>(hi),
                        m2,
                    )),
                );
                let q3 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(lo1), m4),
                    _mm256_slli_epi16::<4>(_mm256_and_si256(
                        _mm256_srli_epi16::<6>(hi),
                        m2,
                    )),
                );
                let s0 = q6k_pair_scale(*scn, *scn.add(1));
                let s1 = q6k_pair_scale(*scn.add(2), *scn.add(3));
                let s2 = q6k_pair_scale(*scn.add(4), *scn.add(5));
                let s3 = q6k_pair_scale(*scn.add(6), *scn.add(7));
                for t in 0..nt {
                    let xn = ys[t][b].qs.as_ptr().add(128 * n);
                    let p0 = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                            q0,
                            _mm256_loadu_si256(xn as *const __m256i),
                        ),
                        ones,
                    );
                    let p1 = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                            q1,
                            _mm256_loadu_si256(xn.add(32) as *const __m256i),
                        ),
                        ones,
                    );
                    let p2 = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                            q2,
                            _mm256_loadu_si256(xn.add(64) as *const __m256i),
                        ),
                        ones,
                    );
                    let p3 = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                            q3,
                            _mm256_loadu_si256(xn.add(96) as *const __m256i),
                        ),
                        ones,
                    );
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_mullo_epi32(p0, s0));
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_mullo_epi32(p1, s1));
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_mullo_epi32(p2, s2));
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_mullo_epi32(p3, s3));
                }
            }
            for t in 0..nt {
                acc[t] = _mm256_fmadd_ps(
                    _mm256_set1_ps(bd * ys[t][b].d),
                    _mm256_cvtepi32_ps(sumi[t]),
                    acc[t],
                );
            }
        }
        for t in 0..nt {
            out[t] = hsum256(acc[t]) - off_tot[t];
        }
    }

    // ---- IQ4_XS x Q8_K ----

    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn iq4_decode32(q16: __m128i, lut: __m256i, m4: __m256i) -> __m256i {
        // Low 16 values in low 128-bit lane, high 16 values in high 128-bit lane.
        let dup = _mm256_set_m128i(_mm_srli_epi16::<4>(q16), q16);
        _mm256_shuffle_epi8(lut, _mm256_and_si256(dup, m4))
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_iq4xs_q8k_1(row: &[u8], y: &[BlockQ8K], cols: usize) -> f32 {
        let nb = cols / 256;
        let lut128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let lut = _mm256_broadcastsi128_si256(lut128);
        let m4 = _mm256_set1_epi8(0x0f);
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps();
        let r_ptr = row.as_ptr();
        for b in 0..nb {
            let blk = r_ptr.add(b * 136);
            let yb = &y[b];
            let d = f16_to_f32(blk) * yb.d;
            let sh = core::ptr::read_unaligned(blk.add(2) as *const u16);
            let sl = blk.add(4);
            let qs = blk.add(8);
            let q8 = yb.qs.as_ptr();
            let mut sumi = _mm256_setzero_si256();
            for ib in 0..8 {
                let ls = i32::from((*sl.add(ib / 2) >> (4 * (ib % 2))) & 0xf)
                    | (i32::from((sh >> (2 * ib)) & 3) << 4);
                let w = iq4_decode32(
                    _mm_loadu_si128(qs.add(ib * 16) as *const __m128i),
                    lut,
                    m4,
                );
                let x = _mm256_loadu_si256(q8.add(ib * 32) as *const __m256i);
                let p = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w)),
                    ones,
                );
                sumi = _mm256_add_epi32(
                    sumi,
                    _mm256_mullo_epi32(p, _mm256_set1_epi32(ls - 32)),
                );
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
        }
        hsum256(acc)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_iq4xs_q8k_2(
        r0: &[u8],
        r1: &[u8],
        y: &[BlockQ8K],
        cols: usize,
    ) -> (f32, f32) {
        let nb = cols / 256;
        let lut128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let lut = _mm256_broadcastsi128_si256(lut128);
        let m4 = _mm256_set1_epi8(0x0f);
        let ones = _mm256_set1_epi16(1);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        for b in 0..nb {
            let b0 = p0.add(b * 136);
            let b1 = p1.add(b * 136);
            let yb = &y[b];
            let d0 = f16_to_f32(b0) * yb.d;
            let d1 = f16_to_f32(b1) * yb.d;
            let sh0 = core::ptr::read_unaligned(b0.add(2) as *const u16);
            let sh1 = core::ptr::read_unaligned(b1.add(2) as *const u16);
            let sl0 = b0.add(4);
            let sl1 = b1.add(4);
            let qs0 = b0.add(8);
            let qs1 = b1.add(8);
            let q8 = yb.qs.as_ptr();
            let mut s0 = _mm256_setzero_si256();
            let mut s1 = _mm256_setzero_si256();
            for ib in 0..8 {
                let x = _mm256_loadu_si256(q8.add(ib * 32) as *const __m256i);

                let ls0 = i32::from((*sl0.add(ib / 2) >> (4 * (ib % 2))) & 0xf)
                    | (i32::from((sh0 >> (2 * ib)) & 3) << 4);
                let w0 = iq4_decode32(
                    _mm_loadu_si128(qs0.add(ib * 16) as *const __m128i),
                    lut,
                    m4,
                );
                let pr0 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(x, w0)),
                    ones,
                );
                s0 = _mm256_add_epi32(
                    s0,
                    _mm256_mullo_epi32(pr0, _mm256_set1_epi32(ls0 - 32)),
                );

                let ls1 = i32::from((*sl1.add(ib / 2) >> (4 * (ib % 2))) & 0xf)
                    | (i32::from((sh1 >> (2 * ib)) & 3) << 4);
                let w1 = iq4_decode32(
                    _mm_loadu_si128(qs1.add(ib * 16) as *const __m128i),
                    lut,
                    m4,
                );
                let pr1 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(x, w1)),
                    ones,
                );
                s1 = _mm256_add_epi32(
                    s1,
                    _mm256_mullo_epi32(pr1, _mm256_set1_epi32(ls1 - 32)),
                );
            }
            a0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(s0), a0);
            a1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(s1), a1);
        }
        (hsum256(a0), hsum256(a1))
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_iq4xs_q8k_batch(
        row: &[u8],
        ys: &[&[BlockQ8K]],
        cols: usize,
        out: &mut [f32],
    ) {
        let nb = cols / 256;
        let nt = ys.len();
        let lut128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let lut = _mm256_broadcastsi128_si256(lut128);
        let m4 = _mm256_set1_epi8(0x0f);
        let ones = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_ps(); 4];
        let r_ptr = row.as_ptr();
        for b in 0..nb {
            let blk = r_ptr.add(b * 136);
            let bd = f16_to_f32(blk);
            let sh = core::ptr::read_unaligned(blk.add(2) as *const u16);
            let sl = blk.add(4);
            let qs = blk.add(8);
            let mut sumi = [_mm256_setzero_si256(); 4];
            for ib in 0..8 {
                let ls = i32::from((*sl.add(ib / 2) >> (4 * (ib % 2))) & 0xf)
                    | (i32::from((sh >> (2 * ib)) & 3) << 4);
                let lsv = _mm256_set1_epi32(ls - 32);
                let w = iq4_decode32(
                    _mm_loadu_si128(qs.add(ib * 16) as *const __m128i),
                    lut,
                    m4,
                );
                let aw = _mm256_abs_epi8(w);
                for t in 0..nt {
                    let x = _mm256_loadu_si256(
                        ys[t][b].qs.as_ptr().add(ib * 32) as *const __m256i
                    );
                    let p = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(aw, _mm256_sign_epi8(x, w)),
                        ones,
                    );
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_mullo_epi32(p, lsv));
                }
            }
            for t in 0..nt {
                acc[t] = _mm256_fmadd_ps(
                    _mm256_set1_ps(bd * ys[t][b].d),
                    _mm256_cvtepi32_ps(sumi[t]),
                    acc[t],
                );
            }
        }
        for t in 0..nt {
            out[t] = hsum256(acc[t]);
        }
    }

    // ---- Q8_0 x Q8_K ----

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q8_0_q8k_1(row: &[u8], y: &[BlockQ8K], cols: usize) -> f32 {
        let nb = cols / 256;
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps();
        let r_ptr = row.as_ptr();
        for b in 0..nb {
            let yb = &y[b];
            let q8 = yb.qs.as_ptr();
            for sb in 0..8 {
                let blk = r_ptr.add((b * 8 + sb) * 34);
                let d = f16_to_f32(blk) * yb.d;
                let w = _mm256_loadu_si256(blk.add(2) as *const __m256i);
                let x = _mm256_loadu_si256(q8.add(sb * 32) as *const __m256i);
                let p = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w)),
                    ones,
                );
                acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(p), acc);
            }
        }
        hsum256(acc)
    }

    // ---- IQ4_NL x Q8_K ----

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_iq4nl_q8k_1(row: &[u8], y: &[BlockQ8K], cols: usize) -> f32 {
        let nb = cols / 256;
        let lut128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let lut = _mm256_broadcastsi128_si256(lut128);
        let m4 = _mm256_set1_epi8(0x0f);
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps();
        let r_ptr = row.as_ptr();
        for b in 0..nb {
            let yb = &y[b];
            let q8 = yb.qs.as_ptr();
            for sb in 0..8 {
                let blk = r_ptr.add((b * 8 + sb) * 18);
                let d = f16_to_f32(blk) * yb.d;
                let w = iq4_decode32(
                    _mm_loadu_si128(blk.add(2) as *const __m128i),
                    lut,
                    m4,
                );
                let x = _mm256_loadu_si256(q8.add(sb * 32) as *const __m256i);
                let p = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w)),
                    ones,
                );
                acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(p), acc);
            }
        }
        hsum256(acc)
    }
}

#[cfg(test)]
#[path = "../tests/unit/cpu_moe.rs"]
mod tests;
