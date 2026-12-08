//! Forward-mode automatic differentiation types `Dual1` and `Dual2`.
//!
//! Port of Blender Cycles `src/util/types_dual.h` (`dual<T>{val,dx,dy}`)
//! and `src/util/math_dual.h` operators. Used in Cycles for texture
//! coordinate differentiation (`dPdx`, `dPdy`) driving mipmap level
//! selection in image textures.
//!
//! `Dual1` carries value + one derivative (1D); `Dual2` carries value +
//! two partial derivatives (2D, for `du/dv` texture gradients).
//!
//! All arithmetic implements the product/quotient rules:
//! - `(u * v)' = u' * v + u * v'`
//! - `(u / v)' = (u' * v - u * v') / v^2`
//!
//! ## `unsafe`
//! None — pure value types, all `Copy`.

use glam::Vec3A;

/// A dual number `val + dx * ε` with `ε² = 0`.
///
/// Generic over the value type `T` so it can hold `f32`, `Vec3A`, etc.
/// Cycles specializes `dual` for `float, float2, float3, float4, Quaternion`;
/// here we support `f32` and `Vec3A` (the hot cases for texture gradients).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
#[must_use]
pub struct Dual1<T> {
    /// The primal value.
    pub val: T,
    /// The derivative with respect to the independent variable.
    pub dx: T,
}

impl<T: Dual1Arithmetic> Dual1<T> {
    /// Create a dual number representing an independent variable `x`
    /// (derivative `dx = 1`).
    pub fn var(x: T) -> Self {
        Self {
            val: x,
            dx: T::one(),
        }
    }

    /// Create a constant dual number (derivative `dx = 0`).
    pub fn val(x: T) -> Self {
        Self {
            val: x,
            dx: T::zero(),
        }
    }
}

/// Arithmetic traits for dual-number value types.
pub trait Dual1Arithmetic: Copy {
    /// Return the additive identity.
    #[must_use]
    fn zero() -> Self;
    /// Return the multiplicative identity.
    #[must_use]
    fn one() -> Self;
    /// Add two values.
    #[must_use]
    fn add(self, other: Self) -> Self;
    /// Subtract another value.
    #[must_use]
    fn sub(self, other: Self) -> Self;
    /// Multiply by another value.
    #[must_use]
    fn mul(self, other: Self) -> Self;
    /// Divide by another value.
    #[must_use]
    fn div(self, other: Self) -> Self;
}

impl Dual1Arithmetic for f32 {
    #[inline(always)]
    fn zero() -> Self {
        0.0
    }
    #[inline(always)]
    fn one() -> Self {
        1.0
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        self + o
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        self - o
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        self * o
    }
    #[inline(always)]
    fn div(self, o: Self) -> Self {
        self / o
    }
}

impl Dual1Arithmetic for Vec3A {
    #[inline(always)]
    fn zero() -> Self {
        Vec3A::ZERO
    }
    #[inline(always)]
    fn one() -> Self {
        Vec3A::ONE
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        self + o
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        self - o
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        self * o
    }
    #[inline(always)]
    fn div(self, o: Self) -> Self {
        self / o
    }
}

// ---- Dual1 arithmetic: (u+v)' = u' + v', (u*v)' = u'v + uv', etc. ----

impl<T: Dual1Arithmetic> core::ops::Add for Dual1<T> {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self {
            val: self.val.add(rhs.val),
            dx: self.dx.add(rhs.dx),
        }
    }
}

impl<T: Dual1Arithmetic> core::ops::Sub for Dual1<T> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self {
            val: self.val.sub(rhs.val),
            dx: self.dx.sub(rhs.dx),
        }
    }
}

impl<T: Dual1Arithmetic> core::ops::Mul for Dual1<T> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        // (u*v)' = u'*v + u*v'
        Self {
            val: self.val.mul(rhs.val),
            dx: self.dx.mul(rhs.val).add(self.val.mul(rhs.dx)),
        }
    }
}

impl<T: Dual1Arithmetic> core::ops::Div for Dual1<T> {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        // (u/v)' = (u'*v - u*v') / v^2
        let v2 = rhs.val.mul(rhs.val);
        Self {
            val: self.val.div(rhs.val),
            dx: self.dx.mul(rhs.val).sub(self.val.mul(rhs.dx)).div(v2),
        }
    }
}

/// A dual number with two partial derivatives: `val + dx * εx + dy * εy`,
/// `εx² = εy² = εx*εy = 0`.
///
/// Used for 2D texture gradients (`dPdx`, `dPdy`) in Cycles' dual-number
/// texture differentiation.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
#[must_use]
pub struct Dual2<T> {
    /// The primal value.
    pub val: T,
    /// The derivative with respect to `x`.
    pub dx: T,
    /// The derivative with respect to `y`.
    pub dy: T,
}

impl<T: Dual2Arithmetic> Dual2<T> {
    /// Independent variable `x`: `(x, dx=1, dy=0)`.
    pub fn var_x(x: T) -> Self {
        Self {
            val: x,
            dx: T::one(),
            dy: T::zero(),
        }
    }

    /// Independent variable `y`: `(y, dx=0, dy=1)`.
    pub fn var_y(y: T) -> Self {
        Self {
            val: y,
            dx: T::zero(),
            dy: T::one(),
        }
    }

    /// Constant `(c, 0, 0)`.
    pub fn val(c: T) -> Self {
        Self {
            val: c,
            dx: T::zero(),
            dy: T::zero(),
        }
    }
}

/// Arithmetic operations required by [`Dual2`] value types.
pub trait Dual2Arithmetic: Copy {
    /// Return the additive identity.
    #[must_use]
    fn zero() -> Self;
    /// Return the multiplicative identity.
    #[must_use]
    fn one() -> Self;
    /// Add two values.
    #[must_use]
    fn add(self, other: Self) -> Self;
    /// Subtract another value.
    #[must_use]
    fn sub(self, other: Self) -> Self;
    /// Multiply by another value.
    #[must_use]
    fn mul(self, other: Self) -> Self;
    /// Divide by another value.
    #[must_use]
    fn div(self, other: Self) -> Self;
}

impl Dual2Arithmetic for f32 {
    #[inline(always)]
    fn zero() -> Self {
        0.0
    }
    #[inline(always)]
    fn one() -> Self {
        1.0
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        self + o
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        self - o
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        self * o
    }
    #[inline(always)]
    fn div(self, o: Self) -> Self {
        self / o
    }
}

impl Dual2Arithmetic for Vec3A {
    #[inline(always)]
    fn zero() -> Self {
        Vec3A::ZERO
    }
    #[inline(always)]
    fn one() -> Self {
        Vec3A::ONE
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        self + o
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        self - o
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        self * o
    }
    #[inline(always)]
    fn div(self, o: Self) -> Self {
        self / o
    }
}

impl<T: Dual2Arithmetic> core::ops::Add for Dual2<T> {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self {
            val: self.val.add(rhs.val),
            dx: self.dx.add(rhs.dx),
            dy: self.dy.add(rhs.dy),
        }
    }
}

impl<T: Dual2Arithmetic> core::ops::Sub for Dual2<T> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self {
            val: self.val.sub(rhs.val),
            dx: self.dx.sub(rhs.dx),
            dy: self.dy.sub(rhs.dy),
        }
    }
}

impl<T: Dual2Arithmetic> core::ops::Mul for Dual2<T> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        // (u*v)'x = u'x*v + u*v'x ; same for y
        Self {
            val: self.val.mul(rhs.val),
            dx: self.dx.mul(rhs.val).add(self.val.mul(rhs.dx)),
            dy: self.dy.mul(rhs.val).add(self.val.mul(rhs.dy)),
        }
    }
}

impl<T: Dual2Arithmetic> core::ops::Div for Dual2<T> {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        // (u/v)'x = (u'x*v - u*v'x) / v^2
        let v2 = rhs.val.mul(rhs.val);
        Self {
            val: self.val.div(rhs.val),
            dx: self.dx.mul(rhs.val).sub(self.val.mul(rhs.dx)).div(v2),
            dy: self.dy.mul(rhs.val).sub(self.val.mul(rhs.dy)).div(v2),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dual1_add_derivative_adds() {
        // f(x) = x + c, f'(x) = 1
        let x = Dual1::var(3.0_f32);
        let c = Dual1::val(2.0);
        let r = x + c;
        assert!((r.val - 5.0).abs() < f32::EPSILON);
        assert!((r.dx - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn dual1_mul_product_rule() {
        // f(x) = x * x, f'(x) = 2x -> at x=3: 6
        let x = Dual1::var(3.0_f32);
        let r = x * x;
        assert!((r.val - 9.0).abs() < f32::EPSILON);
        assert!((r.dx - 6.0).abs() < f32::EPSILON);
    }

    #[test]
    fn dual1_div_quotient_rule() {
        // f(x) = 1 / x, f'(x) = -1/x^2 -> at x=2: -0.25
        let x = Dual1::var(2.0_f32);
        let r = Dual1::val(1.0) / x;
        assert!((r.val - 0.5).abs() < f32::EPSILON);
        assert!((r.dx - (-0.25)).abs() < f32::EPSILON);
    }

    #[test]
    fn dual2_mul_both_derivatives() {
        // f(x,y) = x * y, df/dx = y, df/dy = x; at (2,3): (6, 3, 2)
        let x = Dual2::var_x(2.0_f32);
        let y = Dual2::var_y(3.0);
        let r = x * y;
        assert!((r.val - 6.0).abs() < f32::EPSILON);
        assert!((r.dx - 3.0).abs() < f32::EPSILON);
        assert!((r.dy - 2.0).abs() < f32::EPSILON);
    }

    #[test]
    fn dual2_div_both_derivatives() {
        // f(x,y) = x / y, df/dx = 1/y, df/dy = -x/y^2; at (6,3): (2, 1/3, -2/3)
        let x = Dual2::var_x(6.0_f32);
        let y = Dual2::var_y(3.0);
        let r = x / y;
        assert!((r.val - 2.0).abs() < f32::EPSILON);
        assert!((r.dx - (1.0 / 3.0)).abs() < f32::EPSILON);
        assert!((r.dy - (-2.0 / 3.0)).abs() < f32::EPSILON);
    }

    #[test]
    fn dual1_vec3a_works() {
        let x = Dual1::var(Vec3A::new(1.0, 2.0, 3.0));
        let c = Dual1::val(Vec3A::new(1.0, 1.0, 1.0));
        let r = x + c;
        assert!((r.val - Vec3A::new(2.0, 3.0, 4.0)).length() < f32::EPSILON);
        assert!((r.dx - Vec3A::ONE).length() < f32::EPSILON);
    }
}
