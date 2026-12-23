// SPDX-License-Identifier: MIT OR Apache-2.0
//! Device check of the 17 `fishstringer-kernels-source` kernels that combine subgroup partials
//! through `n_sg` (ThinkersJournal/fishstringer#14, moved from vulkane#133; ROADMAP row 7).
//!
//! Those kernels once read `(tid < n_sg) ? partial[tid] : identity`, which sums only subgroup
//! 0's lanes and is wrong whenever the subgroup size is below 16 (Lavapipe reports 8). The
//! source now strides (`for (sgi = tid; sgi < n_sg; sgi += WaveGetLaneCount())`); this runs each
//! kernel on the device and compares it with a CPU reference.
//!
//! The comparison is only evidence about the fix on a device whose subgroup size is below 16,
//! so the test prints that size, and `old_single_read_combine_is_caught` re-introduces the old
//! read into a kernel and requires the same comparison to reject it there.
//!
//! Needs `slangc`; without it the tests declare a skip, fatal under `VULKANE_REQUIRE_SLANGC`.
//! Device handling follows `VULKANE_REQUIRE_DEVICE` like every other live test. A dtype whose
//! shader features the device lacks is skipped by name (a capability gap, printed).

use vulkane_test_support::common;

use std::path::PathBuf;
use std::process::Command;

use vulkane::safe::{
    AccessFlags, ApiVersion, Buffer, BufferCreateInfo, BufferUsage, CommandPool, ComputePipeline,
    DescriptorPool, DescriptorPoolSize, DescriptorSet, DescriptorSetLayout,
    DescriptorSetLayoutBinding, DescriptorType, DeviceFeatures, DeviceMemory, Fence,
    MemoryPropertyFlags, PipelineLayout, PipelineStage, ShaderModule, ShaderStageFlags,
};

const REQUIRE_SLANGC: &str = "VULKANE_REQUIRE_SLANGC";

fn slangc() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("SLANGC") {
        return Some(PathBuf::from(p));
    }
    let name = if cfg!(windows) {
        "slangc.exe"
    } else {
        "slangc"
    };
    if let Some(sdk) = std::env::var_os("VULKAN_SDK") {
        for sub in ["Bin", "bin"] {
            let p = PathBuf::from(&sdk).join(sub).join(name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|d| d.join(name))
        .find(|p| p.is_file())
}

fn slangc_or_skip() -> Option<PathBuf> {
    let found = slangc();
    if found.is_none() {
        let msg = "SKIP: no slangc (set SLANGC, VULKAN_SDK, or put it on PATH)";
        if std::env::var(REQUIRE_SLANGC).is_ok_and(|v| !v.is_empty() && v != "0") {
            panic!("{msg}, and {REQUIRE_SLANGC} is set");
        }
        eprintln!("{msg}");
    }
    found
}

/// The directory of the locked `fishstringer-kernels-source` package's `kernels/`.
fn kernel_dir() -> String {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let out = Command::new(cargo)
        .args(["metadata", "--format-version", "1", "--locked"])
        .arg("--manifest-path")
        .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"))
        .output()
        .expect("run cargo metadata");
    assert!(out.status.success(), "cargo metadata failed");
    let json = String::from_utf8(out.stdout).expect("utf8 metadata");
    let manifest = json
        .split("\"manifest_path\":\"")
        .skip(1)
        .filter_map(|rest| rest.split('"').next())
        .find(|p| p.contains("fishstringer-kernels-source"))
        .expect("fishstringer-kernels-source is in the dependency graph")
        .replace("\\\\", "/")
        .replace('\\', "/");
    format!("{}/kernels", manifest.trim_end_matches("/Cargo.toml"))
}

/// Compile `source` exactly as `compile.sh` does. `name` is only used for the temp file.
fn compile(slangc: &PathBuf, include: &str, name: &str, source: &str) -> Vec<u8> {
    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join(format!("{name}.slang"));
    std::fs::write(&src, source).expect("write slang");
    let out = dir.path().join(format!("{name}.spv"));
    let st = Command::new(slangc)
        .arg(&src)
        .args(["-I", include])
        .args([
            "-target", "spirv", "-profile", "glsl_450", "-entry", "main", "-o",
        ])
        .arg(&out)
        .output()
        .expect("spawn slangc");
    assert!(
        st.status.success(),
        "slangc failed on {name}: {}",
        String::from_utf8_lossy(&st.stderr)
    );
    std::fs::read(&out).expect("read spv")
}

// ---------------------------------------------------------------- element types

#[derive(Clone, Copy, PartialEq, Debug)]
enum Dt {
    F32,
    F64,
    Bf16,
    F16,
}

fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7FFF + lsb)) >> 16) as u16
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Round-to-nearest-even f32 -> IEEE binary16 bits (finite inputs in the test's ranges).
fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let man = bits & 0x7F_FFFF;
    if exp >= 31 {
        return sign | 0x7C00;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - exp) as u32;
        let half = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let mid = 1 << (shift - 1);
        let r = if rem > mid || (rem == mid && half & 1 == 1) {
            half + 1
        } else {
            half
        };
        return sign | r as u16;
    }
    let half = ((exp as u32) << 10) | (man >> 13);
    let rem = man & 0x1FFF;
    let r = if rem > 0x1000 || (rem == 0x1000 && half & 1 == 1) {
        half + 1
    } else {
        half
    };
    sign | r as u16
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let man = (h & 0x3FF) as u32;
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, m) => {
            let v = m as f32 * 2f32.powi(-24);
            return if sign != 0 { -v } else { v };
        }
        (31, 0) => sign | 0x7F80_0000,
        (31, _) => sign | 0x7FC0_0000,
        (e, m) => sign | ((e + 127 - 15) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

impl Dt {
    fn suffix(self) -> &'static str {
        match self {
            Dt::F32 => "",
            Dt::F64 => "_f64",
            Dt::Bf16 => "_bf16",
            Dt::F16 => "_f16",
        }
    }
    fn bytes(self) -> usize {
        match self {
            Dt::F32 => 4,
            Dt::F64 => 8,
            Dt::Bf16 | Dt::F16 => 2,
        }
    }
    fn encode(self, v: &[f64]) -> Vec<u8> {
        match self {
            Dt::F32 => v.iter().flat_map(|x| (*x as f32).to_le_bytes()).collect(),
            Dt::F64 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Dt::Bf16 => v
                .iter()
                .flat_map(|x| f32_to_bf16(*x as f32).to_le_bytes())
                .collect(),
            Dt::F16 => v
                .iter()
                .flat_map(|x| f32_to_f16(*x as f32).to_le_bytes())
                .collect(),
        }
    }
    fn decode(self, raw: &[u8]) -> Vec<f64> {
        match self {
            Dt::F32 => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c) as f64)
                .collect(),
            Dt::F64 => raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| f64::from_le_bytes(*c))
                .collect(),
            Dt::Bf16 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16_to_f32(u16::from_le_bytes(*c)) as f64)
                .collect(),
            Dt::F16 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_to_f32(u16::from_le_bytes(*c)) as f64)
                .collect(),
        }
    }
    /// The value as the device will see it.
    fn quantize(self, v: &[f64]) -> Vec<f64> {
        self.decode(&self.encode(v))
    }
    /// Relative tolerance against the f64 reference of the dequantised inputs. A missing
    /// subgroup partial changes a row's result by tens of percent, far outside these.
    fn tol(self) -> f64 {
        match self {
            Dt::F64 => 1e-11,
            Dt::F32 => 2e-4,
            Dt::F16 => 2e-2,
            Dt::Bf16 => 6e-2,
        }
    }
}

// ---------------------------------------------------------------- kernels

#[derive(Clone, Copy, Debug)]
enum Kind {
    Softmax,
    /// op_id: 0 sum, 1 max, 2 min, 3 mean.
    Reduce(u32),
    SoftmaxBwd,
    LnBwd,
    RmsBwd,
}

impl Kind {
    fn base(self) -> &'static str {
        match self {
            Kind::Softmax => "softmax",
            Kind::Reduce(_) => "reduce_last_dim",
            Kind::SoftmaxBwd => "softmax_last_dim_backward",
            Kind::LnBwd => "layer_norm_last_dim_backward",
            Kind::RmsBwd => "rms_norm_last_dim_backward",
        }
    }
}

const EPS: f64 = 1e-5;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// `n_rows * n_cols` values in `[lo, hi)`.
fn data(rng: &mut Rng, n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n).map(|_| lo + rng.next() * (hi - lo)).collect()
}

/// CPU reference over already-dequantised inputs. `ins` are row-major `[n_rows, n_cols]`.
fn reference(kind: Kind, ins: &[Vec<f64>], n_rows: usize, n_cols: usize) -> Vec<f64> {
    let row = |v: &Vec<f64>, r: usize| v[r * n_cols..(r + 1) * n_cols].to_vec();
    let n = n_cols as f64;
    let mut out = Vec::new();
    for r in 0..n_rows {
        let x = row(&ins[0], r);
        match kind {
            Kind::Softmax => {
                let m = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = x.iter().map(|v| (v - m).exp()).collect();
                let s: f64 = e.iter().sum();
                out.extend(e.iter().map(|v| v / s));
            }
            Kind::Reduce(op) => out.push(match op {
                0 => x.iter().sum(),
                1 => x.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
                2 => x.iter().cloned().fold(f64::INFINITY, f64::min),
                _ => x.iter().sum::<f64>() / n,
            }),
            Kind::SoftmaxBwd => {
                let g = row(&ins[1], r);
                let dot: f64 = x.iter().zip(&g).map(|(a, b)| a * b).sum();
                out.extend(x.iter().zip(&g).map(|(y, g)| y * (g - dot)));
            }
            Kind::LnBwd => {
                let g = row(&ins[1], r);
                let mu = x.iter().sum::<f64>() / n;
                let var = x.iter().map(|v| v * v).sum::<f64>() / n - mu * mu;
                let rstd = 1.0 / (var + EPS).sqrt();
                let mean_g = g.iter().sum::<f64>() / n;
                let mean_gxc = (x.iter().zip(&g).map(|(a, b)| a * b).sum::<f64>()
                    - g.iter().sum::<f64>() * mu)
                    / n;
                out.extend(
                    x.iter()
                        .zip(&g)
                        .map(|(xi, gi)| rstd * (gi - mean_g - (xi - mu) * rstd * rstd * mean_gxc)),
                );
            }
            Kind::RmsBwd => {
                let g = row(&ins[1], r);
                let mean_sq = x.iter().map(|v| v * v).sum::<f64>() / n;
                let denom = mean_sq + EPS;
                let r_rms = 1.0 / denom.sqrt();
                let coeff = x.iter().zip(&g).map(|(a, b)| a * b).sum::<f64>() / (n * denom);
                out.extend(x.iter().zip(&g).map(|(xi, gi)| r_rms * (gi - xi * coeff)));
            }
        }
    }
    out
}

/// Inputs for one case, as generated (before quantising). Chosen so each kernel's result
/// depends on every thread's partial: positive or well-spread values, no cancellation to ~0.
fn inputs(kind: Kind, rng: &mut Rng, n: usize) -> Vec<Vec<f64>> {
    match kind {
        Kind::Softmax => vec![data(rng, n, -6.0, 6.0)],
        Kind::Reduce(op) => vec![if op == 0 || op == 3 {
            data(rng, n, 0.5, 1.5)
        } else {
            data(rng, n, -4.0, 4.0)
        }],
        // y is a probability-like vector; g is spread around a nonzero mean so `dot` matters.
        Kind::SoftmaxBwd => vec![data(rng, n, 0.0, 1.0), data(rng, n, 0.5, 2.5)],
        // Means well away from 0 so the sums are not near-cancelling.
        Kind::LnBwd | Kind::RmsBwd => vec![data(rng, n, 1.0, 3.0), data(rng, n, -1.0, 2.0)],
    }
}

fn params_bytes(kind: Kind, dt: Dt, n_rows: u32, n_cols: u32) -> Vec<u8> {
    let mut p: Vec<u8> = [n_rows, n_cols]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    match kind {
        Kind::Softmax | Kind::SoftmaxBwd => {}
        Kind::Reduce(op) => p.extend(op.to_le_bytes().into_iter().chain(0u32.to_le_bytes())),
        Kind::LnBwd | Kind::RmsBwd => {
            if dt == Dt::F64 {
                p.extend(EPS.to_le_bytes()); // offset 8, struct padded to 16
            } else {
                p.extend(
                    (EPS as f32)
                        .to_le_bytes()
                        .into_iter()
                        .chain(0u32.to_le_bytes()),
                );
            }
        }
    }
    p.resize(p.len().max(16), 0);
    p
}

// ---------------------------------------------------------------- device

fn host_buffer(
    device: &vulkane::safe::Device,
    physical: &vulkane::safe::PhysicalDevice,
    size: u64,
    usage: BufferUsage,
) -> (Buffer, DeviceMemory) {
    let buffer = Buffer::new(device, BufferCreateInfo { size, usage }).unwrap();
    let req = buffer.memory_requirements();
    let mt = physical
        .find_memory_type(
            req.memory_type_bits,
            MemoryPropertyFlags::HOST_VISIBLE | MemoryPropertyFlags::HOST_COHERENT,
        )
        .unwrap();
    let memory = DeviceMemory::allocate(device, req.size, mt).unwrap();
    buffer.bind_memory(&memory, 0).unwrap();
    (buffer, memory)
}

fn write_bytes(mem: &mut DeviceMemory, bytes: &[u8]) {
    let mut m = mem.map().unwrap();
    m.as_slice_mut()[..bytes.len()].copy_from_slice(bytes);
}

struct Gpu {
    _inst: vulkane::safe::Instance,
    physical: vulkane::safe::PhysicalDevice,
    device: vulkane::safe::Device,
    queue: vulkane::safe::Queue,
    qf: u32,
    subgroup: u32,
}

/// A device with what `dt` needs, or `None` after declaring the skip.
fn open(dt: Dt) -> Option<Gpu> {
    let (inst, devices) = match common::instance_and_devices("n_sg_kernels", ApiVersion::V1_1) {
        Ok(x) => x,
        Err(cause) => {
            common::skip(cause);
            return None;
        }
    };
    let (physical, qf) = match common::first_compute(devices) {
        Ok(x) => x,
        Err(cause) => {
            common::skip(cause);
            return None;
        }
    };
    let (features, label) = match dt {
        Dt::F64 => (DeviceFeatures::new().with_shader_float64(), "shaderFloat64"),
        Dt::F16 => (
            DeviceFeatures::new()
                .with_shader_float16()
                .with_storage_buffer16_bit_access(),
            "shaderFloat16 + storageBuffer16BitAccess",
        ),
        Dt::F32 | Dt::Bf16 => (DeviceFeatures::new(), "base features"),
    };
    let device = match common::create_device_on(&physical, qf, Some((&features, label))) {
        Ok(d) => d,
        Err(cause) => {
            common::skip(cause);
            return None;
        }
    };
    let queue = device.get_queue(qf, 0);
    let subgroup = physical
        .subgroup_properties()
        .map(|s| s.subgroup_size)
        .unwrap_or(0);
    Some(Gpu {
        _inst: inst,
        physical,
        device,
        queue,
        qf,
        subgroup,
    })
}

/// Run `spv` over `ins` (raw bytes per storage input, bindings `0..k`), with a zero-filled
/// output of `out_bytes` at binding `k` and `params` at binding `k + 1`.
fn run(
    gpu: &Gpu,
    spv: &[u8],
    n_rows: u32,
    ins: &[Vec<u8>],
    out_bytes: usize,
    params: &[u8],
) -> Vec<u8> {
    let device = &gpu.device;
    let k = ins.len();
    let storage = BufferUsage::STORAGE_BUFFER;
    let mut bufs = Vec::new();
    for bytes in ins {
        let (b, mut m) = host_buffer(device, &gpu.physical, bytes.len() as u64, storage);
        write_bytes(&mut m, bytes);
        bufs.push((b, m, bytes.len() as u64));
    }
    let out_size = out_bytes.max(4).next_multiple_of(4);
    let (out_buf, mut out_mem) = host_buffer(device, &gpu.physical, out_size as u64, storage);
    write_bytes(&mut out_mem, &vec![0u8; out_size]);
    let (par_buf, mut par_mem) = host_buffer(
        device,
        &gpu.physical,
        params.len() as u64,
        BufferUsage::UNIFORM_BUFFER,
    );
    write_bytes(&mut par_mem, params);

    let binding = |binding: usize, descriptor_type| DescriptorSetLayoutBinding {
        binding: binding as u32,
        descriptor_type,
        descriptor_count: 1,
        stage_flags: ShaderStageFlags::COMPUTE,
    };
    let mut lb: Vec<_> = (0..=k)
        .map(|i| binding(i, DescriptorType::STORAGE_BUFFER))
        .collect();
    lb.push(binding(k + 1, DescriptorType::UNIFORM_BUFFER));
    let set_layout = DescriptorSetLayout::new(device, &lb).unwrap();
    let pool = DescriptorPool::new(
        device,
        1,
        &[
            DescriptorPoolSize {
                descriptor_type: DescriptorType::STORAGE_BUFFER,
                descriptor_count: (k + 1) as u32,
            },
            DescriptorPoolSize {
                descriptor_type: DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 1,
            },
        ],
    )
    .unwrap();
    let dset: DescriptorSet = pool.allocate(&set_layout).unwrap();
    for (i, (b, _, len)) in bufs.iter().enumerate() {
        dset.write_buffer(i as u32, DescriptorType::STORAGE_BUFFER, b, 0, *len);
    }
    dset.write_buffer(
        k as u32,
        DescriptorType::STORAGE_BUFFER,
        &out_buf,
        0,
        out_size as u64,
    );
    dset.write_buffer(
        (k + 1) as u32,
        DescriptorType::UNIFORM_BUFFER,
        &par_buf,
        0,
        params.len() as u64,
    );
    let layout = PipelineLayout::new(device, &[&set_layout]).unwrap();
    let shader = ShaderModule::from_spirv_bytes(device, spv).unwrap();
    let pipeline = ComputePipeline::new(device, &layout, &shader, "main").unwrap();

    let cmd_pool = CommandPool::new(device, gpu.qf).unwrap();
    let mut cmd = cmd_pool.allocate_primary().unwrap();
    {
        let mut rec = cmd.begin().unwrap();
        rec.compute().bind_compute_pipeline(&pipeline);
        rec.compute()
            .bind_compute_descriptor_sets(&layout, 0, &[&dset]);
        rec.compute().dispatch(n_rows, 1, 1);
        rec.sync().memory_barrier(
            PipelineStage::COMPUTE_SHADER,
            PipelineStage::HOST,
            AccessFlags::SHADER_WRITE,
            AccessFlags::HOST_READ,
        );
        rec.end().unwrap();
    }
    let fence = Fence::new(device).unwrap();
    gpu.queue.submit(&[&cmd], Some(&fence)).unwrap();
    fence.wait(u64::MAX).unwrap();

    let m = out_mem.map().unwrap();
    m.as_slice()[..out_bytes].to_vec()
}

/// What one case produced.
struct Outcome {
    worst: f64,
    first_bad: Option<String>,
}

/// Run `kind` at `dt` from `source` (the kernel text) and compare with the CPU reference.
fn check(gpu: &Gpu, spv: &[u8], kind: Kind, dt: Dt, n_rows: usize, n_cols: usize) -> Outcome {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ (n_cols as u64) << 8 ^ n_rows as u64);
    let raw = inputs(kind, &mut rng, n_rows * n_cols);
    let deq: Vec<Vec<f64>> = raw.iter().map(|v| dt.quantize(v)).collect();
    let want = reference(kind, &deq, n_rows, n_cols);
    let ins: Vec<Vec<u8>> = deq.iter().map(|v| dt.encode(v)).collect();
    let out_n = want.len();
    let out_bytes = if matches!(kind, Kind::Reduce(_)) && dt == Dt::Bf16 {
        // two bf16 per u32, zero-filled; the kernel ORs each row into its half-word
        out_n.div_ceil(2) * 4
    } else {
        out_n * dt.bytes()
    };
    let params = params_bytes(kind, dt, n_rows as u32, n_cols as u32);
    let got = dt.decode(&run(gpu, spv, n_rows as u32, &ins, out_bytes, &params))[..out_n].to_vec();

    // Tolerance is relative to the larger of the element and its row's scale, so near-zero
    // outputs (a gradient that happens to cancel) are judged against what the row can produce.
    let per_row = out_n / n_rows;
    let tol = dt.tol();
    let mut worst = 0.0f64;
    let mut first_bad = None;
    for r in 0..n_rows {
        let w = &want[r * per_row..(r + 1) * per_row];
        let scale = w.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        for (c, wv) in w.iter().enumerate() {
            let g = got[r * per_row + c];
            let err = (g - wv).abs() / wv.abs().max(scale * 0.25).max(1e-30);
            if !g.is_finite() || err.is_nan() {
                worst = f64::INFINITY;
            } else {
                worst = worst.max(err);
            }
            if (!g.is_finite() || err > tol) && first_bad.is_none() {
                first_bad = Some(format!(
                    "row {r} col {c}: got {g:e}, want {wv:e} (rel {err:e})"
                ));
            }
        }
    }
    Outcome { worst, first_bad }
}

fn cases() -> Vec<(Kind, Dt)> {
    let mut v = Vec::new();
    for dt in [Dt::F32, Dt::F64, Dt::Bf16, Dt::F16] {
        v.push((Kind::Softmax, dt));
        for op in 0..4 {
            v.push((Kind::Reduce(op), dt));
        }
        v.push((Kind::SoftmaxBwd, dt));
        v.push((Kind::LnBwd, dt));
    }
    v.push((Kind::RmsBwd, Dt::F32));
    v
}

const SHAPES: &[(usize, usize)] = &[(3, 256), (3, 1000), (2, 4096)];

fn file_of(kind: Kind, dt: Dt) -> String {
    format!("{}{}.slang", kind.base(), dt.suffix())
}

#[test]
fn n_sg_kernels_match_cpu_reference_on_device() {
    common::require_serialization_lock();
    let Some(slangc) = slangc_or_skip() else {
        return;
    };
    let dir = kernel_dir();
    let mut kernels = std::collections::BTreeSet::new();
    let mut failures = Vec::new();
    let mut gpus: Vec<(Dt, Option<Gpu>)> = Vec::new();
    for (kind, dt) in cases() {
        let file = file_of(kind, dt);
        let src = std::fs::read_to_string(format!("{dir}/{file}")).expect("kernel source");
        assert!(
            src.contains("n_sg"),
            "{file} no longer combines through n_sg"
        );
        if !gpus.iter().any(|(d, _)| *d == dt) {
            gpus.push((dt, open(dt)));
        }
        let Some(gpu) = gpus
            .iter()
            .find(|(d, _)| *d == dt)
            .and_then(|(_, g)| g.as_ref())
        else {
            eprintln!("SKIP {file}: device lacks the features for {dt:?}");
            continue;
        };
        let spv = compile(&slangc, &dir, &file.replace(".slang", ""), &src);
        let mut worst = 0.0f64;
        for &(n_rows, n_cols) in SHAPES {
            let o = check(gpu, &spv, kind, dt, n_rows, n_cols);
            worst = worst.max(o.worst);
            if let Some(bad) = o.first_bad {
                failures.push(format!("{file} {kind:?} {n_rows}x{n_cols}: {bad}"));
            }
        }
        // The same kernel file serves every reduce op; count the file once.
        kernels.insert(file.clone());
        eprintln!(
            "{file} {kind:?}: worst relative error {worst:e} at subgroup size {}",
            gpu.subgroup
        );
    }
    eprintln!("{} distinct kernel files exercised", kernels.len());
    assert!(
        failures.is_empty(),
        "kernels disagree with the CPU reference:\n{}",
        failures.join("\n")
    );
}

/// Positive control: a kernel that reads only `partial[tid]` (the pre-fix combine) must be
/// rejected by the same comparison on a device whose subgroup size is below 16. Where the
/// subgroup size is 16 or more the old read is correct, so there is nothing to catch.
#[test]
fn old_single_read_combine_is_caught() {
    common::require_serialization_lock();
    let Some(slangc) = slangc_or_skip() else {
        return;
    };
    let Some(gpu) = open(Dt::F32) else {
        return;
    };
    let dir = kernel_dir();
    let file = file_of(Kind::Reduce(0), Dt::F32);
    let src = std::fs::read_to_string(format!("{dir}/{file}")).expect("kernel source");
    let stride = "sgi += WaveGetLaneCount()";
    assert_eq!(src.matches(stride).count(), 1, "mutation anchor in {file}");
    // Stride 256 runs the loop body once for tid < n_sg only: the old single read.
    let mutant = src.replace(stride, "sgi += 256u");
    let spv = compile(&slangc, &dir, "reduce_last_dim_old_combine", &mutant);
    let o = check(&gpu, &spv, Kind::Reduce(0), Dt::F32, 3, 1000);
    eprintln!(
        "old combine at subgroup size {}: worst relative error {:e}",
        gpu.subgroup, o.worst
    );
    // Armed on every device: a combine that drops partials (two instead of `n_sg`) is wrong at
    // any subgroup size, so this proves the comparison can fail on the device in hand.
    let anchor = "uint n_sg = 256u / WaveGetLaneCount();";
    assert_eq!(src.matches(anchor).count(), 1, "mutation anchor in {file}");
    let dropped = src.replace(anchor, "uint n_sg = 2u;");
    let spv = compile(&slangc, &dir, "reduce_last_dim_two_partials", &dropped);
    let d = check(&gpu, &spv, Kind::Reduce(0), Dt::F32, 3, 1000);
    assert!(
        d.first_bad.is_some(),
        "a combine over two partials passed (worst {:e}): the comparison cannot fail",
        d.worst
    );
    if gpu.subgroup != 0 && gpu.subgroup < 16 {
        assert!(
            o.first_bad.is_some(),
            "the pre-fix combine passed at subgroup size {}: the comparison cannot see the defect",
            gpu.subgroup
        );
    } else {
        eprintln!(
            "control not armed: subgroup size {} is not below 16",
            gpu.subgroup
        );
    }
}
