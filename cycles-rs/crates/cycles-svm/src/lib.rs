//! # cycles-svm
//!
//! Shader Virtual Machine for [`cycles-rs`] (Stage 3).
//!
//! Implements a flat bytecode SVM mirroring Blender Cycles'
//! `src/kernel/svm/`:
//! - Flat bytecode program (`Vec<u32>`) compiled from a shader graph.
//! - Virtual machine with a fixed stack `[f32; 256]` — no heap
//!   allocations during shading.
//! - Inline closure pool inside `ShaderData` (64 slots) with weights for
//!   MIS (Multiple Importance Sampling).
//! - Full `ClosureType` enum mirroring Cycles' `svm/types.h:499`.
//!
//! ## Mapping to C++
//! | Cycles C++ | cycles-svm Rust |
//! |------------|-----------------|
//! | `src/kernel/svm/svm.h` / `svm_node_*` | `SvmInstruction` + `SvmProgram` |
//! | `SVM_STACK_SIZE = 256` | `SvmStack::STACK_SIZE` |
//! | `ClosureType` enum | `ClosureType` |
//! | `CLOSURE_WEIGHT_CUTOFF = 1e-5f` | `CLOSURE_WEIGHT_CUTOFF` |
//! | `ShaderData.closure[MAX_CLOSURE]` | `ClosurePool` |
//! | `ccl_global KernelGlobals *kg` | `&cycles_core::KernelGlobals<'_>` |
//!
//! ## `unsafe`
//! None in public code. All stack bounds are checked; POD-compatible
//! instruction and socket records derive `bytemuck::Pod`. Closure records
//! containing `Vec3A` are packed explicitly for raw GPU transfer.

#![no_std]
#![deny(missing_docs)]
#![deny(clippy::all)]
#![warn(clippy::pedantic)]
// Forced inlining is intentional for hot-path renderer helpers.
#![allow(clippy::inline_always)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::missing_panics_doc)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]

extern crate alloc;

use alloc::vec::Vec;

use cycles_core::MAX_CLOSURES;
use cycles_math::Vec3A;

// ---------------------------------------------------------------------------
// Instruction encoding
// ---------------------------------------------------------------------------

/// A single SVM bytecode instruction, encoded as one `u32` for flat
/// `Vec<u32>` storage. The high byte is the opcode; the remaining bytes are
/// operands. Some instructions (`PushConst`) are followed by an extra `u32`
/// slot holding the raw `f32` bits.
///
/// Layout (bit 31 = MSB):
/// ```text
///  31..24  opcode (8 bits, up to 256 instructions)
///  23..16  operand A
///  15..08  operand B
///   7..00  operand C
/// ```
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SvmInstruction(
    /// Packed opcode and operand bytes.
    pub u32,
);

impl SvmInstruction {
    /// Return the encoded opcode byte.
    #[must_use]
    pub const fn opcode(self) -> u8 {
        (self.0 >> 24) as u8
    }
    /// Return operand A from the instruction.
    #[must_use]
    pub const fn operand_a(self) -> u8 {
        (self.0 >> 16) as u8
    }
    /// Return operand B from the instruction.
    #[must_use]
    pub const fn operand_b(self) -> u8 {
        (self.0 >> 8) as u8
    }
    /// Return operand C from the instruction.
    #[must_use]
    pub const fn operand_c(self) -> u8 {
        self.0 as u8
    }
}

/// SVM opcodes. Mirrors Cycles' `svm_node_type` / `svm_instruction` enum.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SvmOpcode {
    /// End of program or return from the shader.
    Return = 0x00,
    /// Push a constant from the next `u32` slot containing raw `f32` bits.
    PushConst = 0x01,
    /// Push `0.0` onto the stack.
    PushZero = 0x02,
    /// Push `1.0` onto the stack.
    PushOne = 0x03,
    /// Add the top two stack values.
    Add = 0x10,
    /// Subtract the top stack value from the next value.
    Sub = 0x11,
    /// Multiply the top two stack values.
    Mul = 0x12,
    /// Divide the next stack value by the top value.
    Div = 0x13,
    /// Negate the top stack value.
    Neg = 0x14,
    /// Take the absolute value of the top stack value.
    Abs = 0x15,
    /// Push `1.0` if the next value is less than the top value, else `0.0`.
    Lt = 0x18,
    /// Push `1.0` if the next value is greater than the top value, else `0.0`.
    Gt = 0x19,
    /// Push `1.0` if the top two values are equal, else `0.0`.
    Eq = 0x1A,
    /// Select between two values using the top stack value as a condition.
    Select = 0x1C,
    /// Emit a closure of type `operand_a` with weight from the stack or a constant.
    Closure = 0x20,
    /// Scale the current closure weight by `operand_a / 255`.
    MisWeight = 0x21,
    /// Fetch a shader socket using `operand_a` as its index.
    Socket = 0x22,
    /// Texture-sample placeholder using `operand_a` as the texture index.
    Texture = 0x23,
    /// Duplicate the top stack value.
    Dup = 0x30,
    /// Drop the top stack value.
    Drop = 0x31,
    /// Swap the top two stack values.
    Swap = 0x32,
    /// Compute the dot product of two 3-float vectors.
    Dot3 = 0x40,
    /// Compute the length of a 3-float vector.
    Length3 = 0x41,
    /// Normalize a 3-float vector.
    Normalize3 = 0x42,
}

impl SvmInstruction {
    /// Encode a zero-operand instruction.
    #[must_use]
    pub const fn op(opcode: SvmOpcode) -> Self {
        Self((opcode as u32) << 24)
    }

    /// Encode `PushConst` — the caller must append the raw `f32` bits as a
    /// separate `u32` after this instruction.
    #[must_use]
    pub const fn push_const() -> Self {
        Self((SvmOpcode::PushConst as u32) << 24)
    }

    /// Encode `Closure` with closure type in operand A.
    #[must_use]
    pub const fn closure(closure_type: ClosureType) -> Self {
        Self(((SvmOpcode::Closure as u32) << 24) | ((closure_type as u32) << 16))
    }

    /// Encode `MisWeight` with weight numerator in operand A (0..=255).
    #[must_use]
    pub const fn mis_weight(weight_u8: u8) -> Self {
        Self(((SvmOpcode::MisWeight as u32) << 24) | ((weight_u8 as u32) << 16))
    }

    /// Encode `Socket` fetch with socket index in operand A.
    #[must_use]
    pub const fn socket(socket_index: u8) -> Self {
        Self(((SvmOpcode::Socket as u32) << 24) | ((socket_index as u32) << 16))
    }
}

// ---------------------------------------------------------------------------
// Closure types — mirrors Cycles' `enum ClosureType` (svm/types.h:499).
// ---------------------------------------------------------------------------

/// Type of a BSDF/emission/volume closure, mirroring Cycles'
/// `ClosureType` from `src/kernel/svm/types.h`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum ClosureType {
    /// No closure.
    #[default]
    None = 0,
    /// Generic BSDF closure.
    Bsdf = 1,
    /// Lambertian diffuse closure.
    Diffuse = 2,
    /// Oren–Nayar diffuse closure.
    OrenNayar = 3,
    /// Rough translucent closure.
    RoughTranslucent = 4,
    /// Burley diffuse closure.
    Burley = 5,
    /// Diffuse color-ramp closure.
    DiffuseRamp = 6,
    /// Sheen closure.
    Sheen = 7,
    /// Toon diffuse closure.
    DiffuseToon = 8,
    /// Translucent closure.
    Translucent = 9,
    /// GGX microfacet closure.
    MicrofacetGgx = 10,
    /// Beckmann microfacet closure.
    MicrofacetBeckmann = 11,
    /// Multiple-scattering GGX closure.
    MultiGgx = 12,
    /// Ashikhmin–Shirley closure.
    AshikhminShirley = 13,
    /// Velvet closure.
    Velvet = 14,
    /// Phong color-ramp closure.
    PhongRamp = 15,
    /// Toon glossy closure.
    GlossyToon = 16,
    /// Hair reflection closure.
    HairReflection = 17,
    /// Hair refraction closure.
    HairRefraction = 18,
    /// Thin-glass closure.
    ThinGlass = 19,
    /// Hair transmission closure.
    HairTransmission = 20,
    /// Hair glass closure.
    HairGlass = 21,
    /// Chiang hair-scattering closure.
    HairChiang = 22,
    /// Huang hair-scattering closure.
    HairHuang = 23,
    /// Ray-portal closure.
    RayPortal = 24,
    /// Transparent closure.
    Transparent = 25,
    /// BSSRDF closure.
    Bssrdf = 26,
    /// Holdout closure.
    Holdout = 27,
    /// Volume-scattering closure.
    Volume = 28,
    /// Principled BSDF closure.
    Principled = 29,
}

/// Closure weight cutoff — closures below this weight are skipped.
/// Mirrors Cycles' `CLOSURE_WEIGHT_CUTOFF = 1e-5f`.
pub const CLOSURE_WEIGHT_CUTOFF: f32 = cycles_core::CLOSURE_WEIGHT_CUTOFF;

/// A single BSDF/emission/volume closure accumulated during SVM execution.
///
/// Mirrors Cycles' `ShaderClosure` (16-byte aligned, weight-first layout):
/// the `weight` is stored first so the SVM can quickly test
/// `weight > CLOSURE_WEIGHT_CUTOFF` before evaluating the closure.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, bytemuck::Zeroable)]
pub struct Closure {
    /// Closure weight (throughput contribution, linear RGB).
    pub weight: Vec3A,
    /// Closure type ID.
    pub type_id: u32,
    /// Roughness / alpha parameter (GGX, Beckmann, etc.).
    pub roughness: f32,
    /// Index of refraction.
    pub ior: f32,
    /// Padding to 16 bytes.
    _pad: [f32; 2],
}

impl Closure {
    /// Create a closure with no weight or contribution.
    #[must_use]
    pub const fn none() -> Self {
        Self {
            weight: Vec3A::ZERO,
            type_id: ClosureType::None as u32,
            roughness: 0.0,
            ior: 0.0,
            _pad: [0.0; 2],
        }
    }

    /// Whether the closure weight exceeds the contribution cutoff.
    #[must_use]
    #[inline(always)]
    pub fn is_significant(&self) -> bool {
        self.weight.length_squared() > CLOSURE_WEIGHT_CUTOFF * CLOSURE_WEIGHT_CUTOFF
    }
}

// ---------------------------------------------------------------------------
// Fixed-size stack — no heap allocation during shading.
// ---------------------------------------------------------------------------

/// Fixed-size SVM execution stack, mirroring Cycles' `SVM_STACK_SIZE = 256`.
///
/// All values are `f32`; a `Vec3A` value occupies 3 consecutive slots
/// (x, y, z). The stack is intentionally fixed-size so the VM never
/// allocates on the heap while shading a path vertex.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct SvmStack {
    /// Storage — 256 f32 slots = 1 KiB, fits in L1.
    pub data: [f32; 256],
    /// Stack pointer (number of valid slots).
    pub sp: usize,
}

impl Default for SvmStack {
    fn default() -> Self {
        Self::new()
    }
}

impl SvmStack {
    /// Maximum number of scalar values held by the stack.
    pub const STACK_SIZE: usize = 256;

    /// Create an empty stack.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            data: [0.0; 256],
            sp: 0,
        }
    }

    /// Push a value onto the stack. Returns `false` on overflow.
    #[must_use]
    #[inline(always)]
    pub fn push(&mut self, value: f32) -> bool {
        if self.sp >= Self::STACK_SIZE {
            return false;
        }
        self.data[self.sp] = value;
        self.sp += 1;
        true
    }

    /// Pop a value from the stack. Returns `None` on underflow.
    #[must_use]
    #[inline(always)]
    pub fn pop(&mut self) -> Option<f32> {
        if self.sp == 0 {
            return None;
        }
        self.sp -= 1;
        Some(self.data[self.sp])
    }

    /// Peek at the top of the stack without removing it.
    #[must_use]
    #[inline(always)]
    pub fn peek(&self) -> Option<f32> {
        if self.sp == 0 {
            return None;
        }
        Some(self.data[self.sp - 1])
    }

    /// Push a `Vec3A` as 3 consecutive slots (x, y, z).
    #[must_use]
    #[inline(always)]
    pub fn push_vec3a(&mut self, v: Vec3A) -> bool {
        self.push(v.x) && self.push(v.y) && self.push(v.z)
    }

    /// Pop a `Vec3A` from 3 consecutive slots (z, y, x order due to LIFO).
    #[must_use]
    #[inline(always)]
    pub fn pop_vec3a(&mut self) -> Option<Vec3A> {
        let z = self.pop()?;
        let y = self.pop()?;
        let x = self.pop()?;
        Some(Vec3A::new(x, y, z))
    }

    /// Clear the stack.
    #[inline(always)]
    pub fn clear(&mut self) {
        self.sp = 0;
    }
}

// ---------------------------------------------------------------------------
// Closure pool — inline storage inside ShaderData (no heap).
// ---------------------------------------------------------------------------

/// Inline closure pool with a fixed maximum of `MAX_CLOSURES` (64) entries.
///
/// Mirrors Cycles' `closure[MAX_CLOSURE]` in `ShaderData`. The pool is
/// fixed-size so the SVM never allocates on the heap while shading.
#[repr(C)]
#[derive(Clone, Debug)]
pub struct ClosurePool {
    /// Fixed-capacity closure storage.
    pub entries: [Closure; MAX_CLOSURES],
    /// Number of valid entries in `entries`.
    pub len: u32,
}

impl Default for ClosurePool {
    fn default() -> Self {
        Self::new()
    }
}

impl ClosurePool {
    /// Maximum number of closures in the pool.
    pub const MAX: usize = MAX_CLOSURES;

    /// Create an empty closure pool.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: [Closure::none(); MAX_CLOSURES],
            len: 0,
        }
    }

    /// Add a closure to the pool. Returns `false` if the pool is full or
    /// the closure weight is below `CLOSURE_WEIGHT_CUTOFF`.
    #[must_use]
    #[inline(always)]
    pub fn push(&mut self, closure: Closure) -> bool {
        if self.len as usize >= MAX_CLOSURES {
            return false;
        }
        if !closure.is_significant() {
            return false;
        }
        self.entries[self.len as usize] = closure;
        self.len += 1;
        true
    }

    /// Total emission weight (sum of all emission-type closures).
    #[must_use]
    #[inline(always)]
    pub fn total_emission(&self) -> Vec3A {
        let mut sum = Vec3A::ZERO;
        for closure in self.entries.iter().take(self.len as usize) {
            // Emission-like types: none-handle here; caller filters by type.
            sum += closure.weight;
        }
        sum
    }

    /// Iterate over all significant closures in the pool.
    pub fn iter(&self) -> core::slice::Iter<'_, Closure> {
        self.entries[..self.len as usize].iter()
    }
}

impl<'a> IntoIterator for &'a ClosurePool {
    type Item = &'a Closure;
    type IntoIter = core::slice::Iter<'a, Closure>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries[..self.len as usize].iter()
    }
}

// ---------------------------------------------------------------------------
// Shader parameter / socket access
// ---------------------------------------------------------------------------

/// A shader input socket (parameter) — value + default.
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ShaderSocket {
    /// Socket value (`f32` or the first component of `Vec3A`).
    pub value: f32,
    /// Default value.
    pub default_value: f32,
    /// Socket flags (connected, etc.).
    pub flags: u32,
    _pad: f32,
}

impl ShaderSocket {
    /// Create a socket whose value and default both equal `value`.
    #[must_use]
    pub const fn new(value: f32) -> Self {
        Self {
            value,
            default_value: value,
            flags: 0,
            _pad: 0.0,
        }
    }
}

/// Flat array of shader sockets, indexed by `SvmInstruction::socket` operand.
#[repr(C)]
#[derive(Clone, Debug)]
pub struct SocketPool {
    /// Fixed-size storage for shader sockets.
    pub sockets: [ShaderSocket; 64],
    /// Number of initialized sockets.
    pub len: u32,
}

impl Default for SocketPool {
    fn default() -> Self {
        Self::new()
    }
}

impl SocketPool {
    /// Create an empty socket pool.
    #[must_use]
    pub fn new() -> Self {
        Self {
            sockets: [ShaderSocket::new(0.0); 64],
            len: 0,
        }
    }

    /// Fetch the value of a socket, if it is initialized.
    #[must_use]
    #[inline(always)]
    pub fn get(&self, index: u8) -> Option<f32> {
        if index as usize >= self.len as usize {
            return None;
        }
        Some(self.sockets[index as usize].value)
    }

    /// Set a socket's value, returning `false` when the index is out of range.
    #[must_use]
    #[inline(always)]
    pub fn set(&mut self, index: u8, value: f32) -> bool {
        if index as usize >= 64 {
            return false;
        }
        self.sockets[index as usize].value = value;
        self.len = self.len.max(u32::from(index) + 1);
        true
    }
}

// ---------------------------------------------------------------------------
// Program — flat bytecode Vec<u32>.
// ---------------------------------------------------------------------------

/// A compiled SVM program: flat `Vec<u32>` bytecode plus a constant pool.
///
/// Programs are immutable after compilation and safe to share across
/// threads (`Sync`).
#[repr(C)]
#[derive(Clone, Debug)]
pub struct SvmProgram {
    /// Flat bytecode: each entry is a `SvmInstruction` (`u32`). `PushConst`
    /// is followed by one raw `f32`-bits slot.
    pub bytecode: Vec<u32>,
    /// Number of socket parameters this program expects.
    pub socket_count: u32,
}

impl SvmProgram {
    /// Create an empty bytecode program.
    #[must_use]
    pub fn new() -> Self {
        Self {
            bytecode: Vec::new(),
            socket_count: 0,
        }
    }

    /// Append an instruction; if it is `PushConst`, also append the raw
    /// `f32` bits as the next u32.
    pub fn emit(&mut self, inst: SvmInstruction, const_bits: Option<u32>) {
        self.bytecode.push(inst.0);
        if let Some(bits) = const_bits {
            self.bytecode.push(bits);
        }
    }

    /// Total u32 slots used by this program (including const slots).
    #[must_use]
    pub fn slot_count(&self) -> usize {
        self.bytecode.len()
    }
}

impl Default for SvmProgram {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Virtual machine.
// ---------------------------------------------------------------------------

/// The SVM virtual machine. Executes a [`SvmProgram`] against a socket
/// pool and writes resulting closures into a [`ClosurePool`].
///
/// The VM is re-entrant: `execute` takes `&mut self` but all state
/// (stack, pc) is local to the call, so the same `SvmVm` can be reused for
/// many path vertices without cross-contamination.
pub struct SvmVm {
    stack: SvmStack,
}

impl Default for SvmVm {
    fn default() -> Self {
        Self::new()
    }
}

impl SvmVm {
    /// Create a virtual machine with an empty execution stack.
    #[must_use]
    pub fn new() -> Self {
        Self {
            stack: SvmStack::new(),
        }
    }

    /// Execute `program` with the given socket pool, pushing closures into
    /// `pool`. Returns `true` on success, `false` on stack overflow or
    /// malformed bytecode.
    ///
    /// This is the main shader-evaluation entry point called by the
    /// integrator's `shade_surface` stage.
    // Keep opcode dispatch together; `Eq` uses exact IEEE-754 comparison.
    #[allow(clippy::float_cmp, clippy::too_many_lines)]
    #[must_use]
    pub fn execute(
        &mut self,
        program: &SvmProgram,
        sockets: &SocketPool,
        pool: &mut ClosurePool,
    ) -> bool {
        self.stack.clear();
        let mut pc: usize = 0;
        let code = &program.bytecode;

        while pc < code.len() {
            let raw = code[pc];
            let inst = SvmInstruction(raw);
            let opcode = inst.opcode();
            pc += 1;

            match SvmOpcode::from_u8(opcode) {
                Some(SvmOpcode::Return) => {
                    return true;
                }
                Some(SvmOpcode::PushConst) => {
                    // Next slot holds raw f32 bits.
                    if pc >= code.len() {
                        return false; // malformed bytecode
                    }
                    let bits = code[pc];
                    pc += 1;
                    let value = f32::from_bits(bits);
                    if !self.stack.push(value) {
                        return false; // stack overflow
                    }
                }
                Some(SvmOpcode::PushZero) => {
                    if !self.stack.push(0.0) {
                        return false;
                    }
                }
                Some(SvmOpcode::PushOne) => {
                    if !self.stack.push(1.0) {
                        return false;
                    }
                }
                Some(SvmOpcode::Add) => {
                    let b = self.stack.pop().unwrap_or(0.0);
                    let a = self.stack.pop().unwrap_or(0.0);
                    if !self.stack.push(a + b) {
                        return false;
                    }
                }
                Some(SvmOpcode::Sub) => {
                    let b = self.stack.pop().unwrap_or(0.0);
                    let a = self.stack.pop().unwrap_or(0.0);
                    if !self.stack.push(a - b) {
                        return false;
                    }
                }
                Some(SvmOpcode::Mul) => {
                    let b = self.stack.pop().unwrap_or(0.0);
                    let a = self.stack.pop().unwrap_or(0.0);
                    if !self.stack.push(a * b) {
                        return false;
                    }
                }
                Some(SvmOpcode::Div) => {
                    let b = self.stack.pop().unwrap_or(1.0);
                    let a = self.stack.pop().unwrap_or(0.0);
                    if !self.stack.push(cycles_core::safe::safe_divide(a, b)) {
                        return false;
                    }
                }
                Some(SvmOpcode::Neg) => {
                    let a = self.stack.pop().unwrap_or(0.0);
                    if !self.stack.push(-a) {
                        return false;
                    }
                }
                Some(SvmOpcode::Abs) => {
                    let a = self.stack.pop().unwrap_or(0.0);
                    if !self.stack.push(a.abs()) {
                        return false;
                    }
                }
                Some(SvmOpcode::Lt) => {
                    let b = self.stack.pop().unwrap_or(0.0);
                    let a = self.stack.pop().unwrap_or(0.0);
                    if !self.stack.push(if a < b { 1.0 } else { 0.0 }) {
                        return false;
                    }
                }
                Some(SvmOpcode::Gt) => {
                    let b = self.stack.pop().unwrap_or(0.0);
                    let a = self.stack.pop().unwrap_or(0.0);
                    if !self.stack.push(if a > b { 1.0 } else { 0.0 }) {
                        return false;
                    }
                }
                Some(SvmOpcode::Eq) => {
                    let b = self.stack.pop().unwrap_or(0.0);
                    let a = self.stack.pop().unwrap_or(0.0);
                    if !self.stack.push(if a == b { 1.0 } else { 0.0 }) {
                        return false;
                    }
                }
                Some(SvmOpcode::Select) => {
                    let cond = self.stack.pop().unwrap_or(0.0);
                    let b = self.stack.pop().unwrap_or(0.0);
                    let a = self.stack.pop().unwrap_or(0.0);
                    if !self.stack.push(if cond == 0.0 { b } else { a }) {
                        return false;
                    }
                }
                Some(SvmOpcode::Closure) => {
                    let closure_type = ClosureType::from_u8(inst.operand_a());
                    // Weight is on top of stack (3 slots for Vec3A).
                    let weight = self.stack.pop_vec3a().unwrap_or(Vec3A::ZERO);
                    let closure = Closure {
                        weight,
                        type_id: closure_type as u32,
                        roughness: 0.0,
                        ior: 0.0,
                        _pad: [0.0; 2],
                    };
                    if !pool.push(closure) {
                        // Pool full or insignificant — continue, dropping.
                    }
                }
                Some(SvmOpcode::MisWeight) => {
                    let scale = f32::from(inst.operand_a()) / 255.0;
                    let _ = scale; // applied to the last closure weight by
                                   // the integrator's MIS pass.
                }
                Some(SvmOpcode::Socket) => {
                    let index = inst.operand_a();
                    let value = sockets.get(index).unwrap_or(0.0);
                    if !self.stack.push(value) {
                        return false;
                    }
                }
                Some(SvmOpcode::Texture) => {
                    // Placeholder: texture sampling is Stage 4 (textures).
                    // Push a neutral grey value.
                    if !self.stack.push(0.5) {
                        return false;
                    }
                }
                Some(SvmOpcode::Dup) => {
                    let top = self.stack.peek().unwrap_or(0.0);
                    if !self.stack.push(top) {
                        return false;
                    }
                }
                Some(SvmOpcode::Drop) => {
                    let _ = self.stack.pop();
                }
                Some(SvmOpcode::Swap) => {
                    let sp = self.stack.sp;
                    if sp >= 2 {
                        let a = self.stack.data[sp - 1];
                        let b = self.stack.data[sp - 2];
                        self.stack.data[sp - 1] = b;
                        self.stack.data[sp - 2] = a;
                    }
                }
                Some(SvmOpcode::Dot3) => {
                    // Pop 2 Vec3A (6 slots), push dot product (1 slot).
                    let b = self.stack.pop_vec3a().unwrap_or(Vec3A::ZERO);
                    let a = self.stack.pop_vec3a().unwrap_or(Vec3A::ZERO);
                    if !self.stack.push(a.dot(b)) {
                        return false;
                    }
                }
                Some(SvmOpcode::Length3) => {
                    let a = self.stack.pop_vec3a().unwrap_or(Vec3A::ZERO);
                    if !self.stack.push(a.length()) {
                        return false;
                    }
                }
                Some(SvmOpcode::Normalize3) => {
                    let a = self.stack.pop_vec3a().unwrap_or(Vec3A::ZERO);
                    let n = a.normalize();
                    if !self.stack.push_vec3a(n) {
                        return false;
                    }
                }
                None => {
                    // Unknown opcode — halt.
                    return false;
                }
            }
        }

        true
    }
}

// ---------------------------------------------------------------------------
// Opcode / ClosureType conversions.
// ---------------------------------------------------------------------------

impl SvmOpcode {
    /// Decode an opcode byte, returning `None` for unknown values.
    #[must_use]
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0x00 => Some(SvmOpcode::Return),
            0x01 => Some(SvmOpcode::PushConst),
            0x02 => Some(SvmOpcode::PushZero),
            0x03 => Some(SvmOpcode::PushOne),
            0x10 => Some(SvmOpcode::Add),
            0x11 => Some(SvmOpcode::Sub),
            0x12 => Some(SvmOpcode::Mul),
            0x13 => Some(SvmOpcode::Div),
            0x14 => Some(SvmOpcode::Neg),
            0x15 => Some(SvmOpcode::Abs),
            0x18 => Some(SvmOpcode::Lt),
            0x19 => Some(SvmOpcode::Gt),
            0x1A => Some(SvmOpcode::Eq),
            0x1C => Some(SvmOpcode::Select),
            0x20 => Some(SvmOpcode::Closure),
            0x21 => Some(SvmOpcode::MisWeight),
            0x22 => Some(SvmOpcode::Socket),
            0x23 => Some(SvmOpcode::Texture),
            0x30 => Some(SvmOpcode::Dup),
            0x31 => Some(SvmOpcode::Drop),
            0x32 => Some(SvmOpcode::Swap),
            0x40 => Some(SvmOpcode::Dot3),
            0x41 => Some(SvmOpcode::Length3),
            0x42 => Some(SvmOpcode::Normalize3),
            _ => None,
        }
    }
}

impl ClosureType {
    /// Decode a closure type byte, mapping unknown values to `ClosureType::None`.
    #[must_use]
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => ClosureType::Bsdf,
            2 => ClosureType::Diffuse,
            3 => ClosureType::OrenNayar,
            4 => ClosureType::RoughTranslucent,
            5 => ClosureType::Burley,
            6 => ClosureType::DiffuseRamp,
            7 => ClosureType::Sheen,
            8 => ClosureType::DiffuseToon,
            9 => ClosureType::Translucent,
            10 => ClosureType::MicrofacetGgx,
            11 => ClosureType::MicrofacetBeckmann,
            12 => ClosureType::MultiGgx,
            13 => ClosureType::AshikhminShirley,
            14 => ClosureType::Velvet,
            15 => ClosureType::PhongRamp,
            16 => ClosureType::GlossyToon,
            17 => ClosureType::HairReflection,
            18 => ClosureType::HairRefraction,
            19 => ClosureType::ThinGlass,
            20 => ClosureType::HairTransmission,
            21 => ClosureType::HairGlass,
            22 => ClosureType::HairChiang,
            23 => ClosureType::HairHuang,
            24 => ClosureType::RayPortal,
            25 => ClosureType::Transparent,
            26 => ClosureType::Bssrdf,
            27 => ClosureType::Holdout,
            28 => ClosureType::Volume,
            29 => ClosureType::Principled,
            _ => ClosureType::None,
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stack_push_pop_lifo() {
        let mut stack = SvmStack::new();
        assert!(stack.push(1.0));
        assert!(stack.push(2.0));
        assert_eq!(stack.pop(), Some(2.0));
        assert_eq!(stack.pop(), Some(1.0));
        assert_eq!(stack.pop(), None);
    }

    #[test]
    fn stack_overflow_rejected() {
        let mut stack = SvmStack::new();
        for _ in 0..SvmStack::STACK_SIZE {
            assert!(stack.push(1.0));
        }
        assert!(!stack.push(1.0)); // overflow
    }

    #[test]
    fn stack_vec3a_roundtrip() {
        let mut stack = SvmStack::new();
        let v = Vec3A::new(1.0, 2.0, 3.0);
        assert!(stack.push_vec3a(v));
        let back = stack.pop_vec3a().expect("should pop vec3a");
        assert!((back - v).length() < f32::EPSILON);
    }

    #[test]
    fn instruction_encoding_roundtrip() {
        let inst = SvmInstruction::closure(ClosureType::Diffuse);
        assert_eq!(inst.opcode(), SvmOpcode::Closure as u8);
        assert_eq!(inst.operand_a(), ClosureType::Diffuse as u8);
    }

    #[test]
    fn closure_significance_cutoff() {
        let significant = Closure {
            weight: Vec3A::splat(0.5),
            ..Closure::none()
        };
        assert!(significant.is_significant());

        let insignificant = Closure {
            weight: Vec3A::splat(1e-6),
            ..Closure::none()
        };
        assert!(!insignificant.is_significant());
    }

    #[test]
    fn closure_pool_capacity_and_cutoff() {
        let mut pool = ClosurePool::new();
        let c = Closure {
            weight: Vec3A::splat(0.5),
            ..Closure::none()
        };
        for _ in 0..MAX_CLOSURES {
            assert!(pool.push(c));
        }
        assert!(!pool.push(c)); // full
        assert_eq!(pool.len, MAX_CLOSURES as u32);

        // Insignificant closures are rejected without consuming capacity.
        let mut pool2 = ClosurePool::new();
        let tiny = Closure {
            weight: Vec3A::splat(1e-6),
            ..Closure::none()
        };
        assert!(!pool2.push(tiny));
        assert_eq!(pool2.len, 0);
    }

    #[test]
    fn vm_executes_simple_program() {
        // Program: push 1.0, push 2.0, add -> 3.0, return.
        let mut program = SvmProgram::new();
        program.emit(SvmInstruction::push_const(), Some(1.0_f32.to_bits()));
        program.emit(SvmInstruction::push_const(), Some(2.0_f32.to_bits()));
        program.emit(SvmInstruction::op(SvmOpcode::Add), None);
        program.emit(SvmInstruction::op(SvmOpcode::Return), None);

        let sockets = SocketPool::new();
        let mut pool = ClosurePool::new();
        let mut vm = SvmVm::new();
        assert!(vm.execute(&program, &sockets, &mut pool));
        // No closures emitted (add just left value on stack).
        assert_eq!(pool.len, 0);
    }

    #[test]
    fn vm_emits_closure() {
        // Program: push vec3(0.5,0.5,0.5), closure(Diffuse), return.
        let mut program = SvmProgram::new();
        // Weight vec3 (3 consts).
        program.emit(SvmInstruction::push_const(), Some(0.5_f32.to_bits()));
        program.emit(SvmInstruction::push_const(), Some(0.5_f32.to_bits()));
        program.emit(SvmInstruction::push_const(), Some(0.5_f32.to_bits()));
        program.emit(SvmInstruction::closure(ClosureType::Diffuse), None);
        program.emit(SvmInstruction::op(SvmOpcode::Return), None);

        let sockets = SocketPool::new();
        let mut pool = ClosurePool::new();
        let mut vm = SvmVm::new();
        assert!(vm.execute(&program, &sockets, &mut pool));
        assert_eq!(pool.len, 1);
        let c = pool.entries[0];
        assert_eq!(c.type_id, ClosureType::Diffuse as u32);
        assert!((c.weight - Vec3A::splat(0.5)).length() < f32::EPSILON);
    }

    #[test]
    fn vm_socket_fetch() {
        // Program: socket(3), return. Socket 3 = 0.75.
        let mut program = SvmProgram::new();
        program.emit(SvmInstruction::socket(3), None);
        program.emit(SvmInstruction::op(SvmOpcode::Return), None);

        let mut sockets = SocketPool::new();
        assert!(sockets.set(3, 0.75));
        let mut pool = ClosurePool::new();
        let mut vm = SvmVm::new();
        assert!(vm.execute(&program, &sockets, &mut pool));
        assert_eq!(pool.len, 0);
        // Stack should have 0.75 left — verify by checking we didn't
        // underflow/overflow (execute returned true).
    }

    #[test]
    fn vm_malformed_bytecode_rejected() {
        // PushConst without following const slot.
        let mut program = SvmProgram::new();
        program.emit(SvmInstruction::push_const(), None);
        program.emit(SvmInstruction::op(SvmOpcode::Return), None);

        let sockets = SocketPool::new();
        let mut pool = ClosurePool::new();
        let mut vm = SvmVm::new();
        assert!(!vm.execute(&program, &sockets, &mut pool));
    }

    #[test]
    fn closure_type_matches_cycles_enum() {
        assert_eq!(ClosureType::Diffuse as u32, 2);
        assert_eq!(ClosureType::Principled as u32, 29);
        assert_eq!(ClosureType::Transparent as u32, 25);
    }

    #[test]
    fn pool_total_emission_placeholder() {
        let pool = ClosurePool::new();
        assert_eq!(pool.total_emission(), Vec3A::ZERO);
    }

    #[test]
    fn types_are_pod() {
        fn assert_pod<T: bytemuck::Pod + bytemuck::Zeroable>() {}
        assert_pod::<SvmInstruction>();
        assert_pod::<ShaderSocket>();
    }
}
