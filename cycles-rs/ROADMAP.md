# Rust rewrite roadmap

## Goal and boundaries

The goal is a Rust renderer that reaches behavioral parity with the Cycles renderer in this repository. The existing C++ implementation remains the reference and must not be removed until the Rust implementation passes the parity gates below. `cycles-rs` is currently an early prototype: its crate layout covers several pipeline areas, but a number of algorithms are still placeholders and the standalone binary is only a smoke-test scene.

“Full rewrite” means more than making the current demo render: it includes scene representation, geometry, materials, lighting, sampling, film/output, supported CPU/GPU execution paths, and the host-facing integration needed to use the renderer. Work is split into independently testable packages; each package needs a known reference behavior and regression coverage before the next layer depends on it.

## Work packages

### 0. Inventory and parity contract

- Map the upstream C++ implementation and public behavior to Rust crates.
- Mark each feature as implemented, partial, missing, or intentionally out of scope.
- Select small deterministic reference scenes and define image/geometry tolerances against C++.
- Keep the C++ implementation available as the oracle throughout the port.

**Exit gate:** the feature matrix and reference test procedure are documented; no prototype-only feature is described as complete.

### 1. Correctness foundation and end-to-end CPU slice — in progress

- [x] Keep ray state and intersection records separate from path throughput.
- [x] Preserve hit records during SoA compaction and use traversal-provided IDs/normals in shading setup.
- [ ] Keep accumulated radiance separate from path throughput throughout the integrator.
- [ ] Make camera-ray generation, closest-hit, shading, and film accumulation pass a deterministic end-to-end test.

**Exit gate:** regression tests prove closest-hit data survives compaction and does not corrupt throughput; one small scene produces finite, repeatable pixels.

### 2. Scene and geometry model — in progress

- [x] Add per-mesh object transforms; compile positions into world space and retain inverse transforms for shading.
- [x] Reject non-finite/singular transforms, non-finite vertices, out-of-range indices, and flattened-index overflow.
- [x] Carry per-vertex smooth normals and primary UVs through scene compilation, triangle traversal, and shading setup; transform normals with the inverse transpose and validate attribute arrays.
- [ ] Add face-varying/multiple UV sets, tangent data, materials, instances, and stable IDs.
- [ ] Add deformation and motion-time data needed by motion blur.
- [ ] Extend scene compiler tests to cover all mesh attributes, transforms, instances, and invalid input.

**Exit gate:** scene compiler tests cover multiple meshes, transforms, instances, normals, UVs, and invalid input.

### 3. Geometry and acceleration parity

- Complete the CPU QBVH builder/traverser, including robust quantization, any-hit/visibility masks, self-intersection handling, and instancing.
- Add supported primitive types in a deliberate order: triangles first, then curves/hair, points, and volumes as their data models land.
- Compare hit/miss, IDs, barycentrics, normals, and distance with upstream reference cases.

**Exit gate:** deterministic intersection corpus agrees with the reference within documented floating-point tolerances; fuzz/property tests find no invalid memory access or traversal loops.

### 4. Shader graph, SVM, and materials

- Define a typed shader graph and compile it to validated bytecode.
- Implement the supported Cycles SVM instruction set with explicit bytecode validation; remove neutral-value texture placeholders.
- Implement closure construction/evaluation and sampling for diffuse, glossy, glass, transparent, emission, and principled materials.
- Add texture/image lookup, coordinate transforms, and shader parameters.

**Exit gate:** compiler/VM conformance tests cover valid and malformed programs; BSDF evaluation and sampling tests check PDF, energy, and reciprocity properties.

### 5. Camera and sampling

- Implement camera models and transforms, pixel filters, lens/depth-of-field, clipping, and motion time.
- Replace the hash-based sampler placeholder with the intended low-discrepancy sampler and scrambling.
- Make sample streams deterministic across tile order and thread count.

**Exit gate:** sampling and camera tests match deterministic reference sequences and expected projection/lens behavior.

### 6. Light transport and integrator

- Implement path throughput/radiance semantics, bounce limits, Russian roulette, next-event estimation, MIS, emissive hits, and environment lighting.
- Add shadow-ray visibility and transparent-shadow handling.
- Add volume transport and subsurface behavior only after surface transport is validated.

**Exit gate:** analytic/simple-scene tests validate energy, PDFs, MIS, and convergence; image regressions cover direct and indirect light.

### 7. Film, output, and image quality

- Complete accumulation, reconstruction filters, AOVs, sample counts, adaptive sampling, and color transforms.
- Add checkpoint/progressive output and denoiser integration behind explicit feature detection.
- Validate output formats and color management against the reference renderer.

**Exit gate:** output buffers and final images match declared reference expectations; no uninitialized or NaN pixels in the regression corpus.

### 8. Execution backends and performance

- Establish a correct scalar CPU backend, then parallel CPU scheduling and profiling.
- Add GPU backends as separate packages with explicit capability detection and CPU fallback. Preserve one algorithmic contract across backends.
- Benchmark representative scenes and kernels; optimize only after correctness gates pass.

**Exit gate:** backend conformance suite passes; performance claims include reproducible scene/configuration data.

### 9. Application, import, and host integration

- Add a usable command-line renderer, scene loading, settings, diagnostics, and stable output paths.
- Build the Blender-facing integration/API needed to replace the existing Cycles backend in real workflows.
- Keep legacy C++ fallback until supported features and backend parity are demonstrated.

**Exit gate:** documented user workflows run on the Rust implementation without relying on the hard-coded smoke-test scene; cutover is reversible and feature-gated.

## Current implementation snapshot

Existing crates provide an initial skeleton for math/core, triangle BVH, SVM, a wavefront integrator, device/film helpers, a minimal scene container, and a hard-coded PPM smoke test. Known examples of unfinished behavior include placeholder BSDF direction/shading, shadow-light sampling, texture sampling, and the sampler. These are tracked as missing work, not Cycles parity.

The first code slice was package 1: preserve the actual intersection as a `Hit` field instead of temporarily packing `(t, u, v)` into path throughput. Its regression test ensures path compaction carries the hit record. The current package-2 slice carries per-vertex normals and primary UVs through compilation, BVH interpolation, and `ShaderData`; face-varying/multiple UV sets and broader Cycles geometry attributes remain open.
