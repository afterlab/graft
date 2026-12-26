//! Three-component vectors in single precision. Only +, -, *, / and square roots (exactly rounded everywhere),
//! so a result has the same bits on every system.

use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct V3(pub f32, pub f32, pub f32);

/// Below this a length is taken for zero (its reciprocal overflows).
pub const TINY: f32 = f32::MIN_POSITIVE / 4.0;

impl V3 {
    pub const ZERO: Self = Self(0.0, 0.0, 0.0);
    pub const X: Self = Self(1.0, 0.0, 0.0);

    pub fn dot(self, o: Self) -> f32 {
        self.0 * o.0 + self.1 * o.1 + self.2 * o.2
    }

    pub fn cross(self, o: Self) -> Self {
        Self(
            self.1 * o.2 - self.2 * o.1,
            self.2 * o.0 - self.0 * o.2,
            self.0 * o.1 - self.1 * o.0,
        )
    }

    pub fn norm2(self) -> f32 {
        self.dot(self)
    }

    pub fn norm(self) -> f32 {
        self.norm2().sqrt()
    }

    /// At unit length; zero stays zero.
    pub fn unit(self) -> Self {
        let n = self.norm();
        if n > TINY { self / n } else { self }
    }

    /// Without its part along the unit vector `n`.
    pub fn off(self, n: Self) -> Self {
        self - n * n.dot(self)
    }

    pub fn min(self, o: Self) -> Self {
        Self(self.0.min(o.0), self.1.min(o.1), self.2.min(o.2))
    }

    pub fn max(self, o: Self) -> Self {
        Self(self.0.max(o.0), self.1.max(o.1), self.2.max(o.2))
    }

    pub fn array(self) -> [f32; 3] {
        [self.0, self.1, self.2]
    }

    pub fn finite(self) -> bool {
        self.0.is_finite() && self.1.is_finite() && self.2.is_finite()
    }
}

impl From<[f32; 3]> for V3 {
    fn from(a: [f32; 3]) -> Self {
        Self(a[0], a[1], a[2])
    }
}

impl Add for V3 {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self(self.0 + o.0, self.1 + o.1, self.2 + o.2)
    }
}

impl Sub for V3 {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self(self.0 - o.0, self.1 - o.1, self.2 - o.2)
    }
}

impl Mul<f32> for V3 {
    type Output = Self;
    fn mul(self, s: f32) -> Self {
        Self(self.0 * s, self.1 * s, self.2 * s)
    }
}

impl Div<f32> for V3 {
    type Output = Self;
    fn div(self, s: f32) -> Self {
        Self(self.0 / s, self.1 / s, self.2 / s)
    }
}

impl Neg for V3 {
    type Output = Self;
    fn neg(self) -> Self {
        Self(-self.0, -self.1, -self.2)
    }
}

impl AddAssign for V3 {
    fn add_assign(&mut self, o: Self) {
        *self = *self + o;
    }
}

impl SubAssign for V3 {
    fn sub_assign(&mut self, o: Self) {
        *self = *self - o;
    }
}

/// The unit normal of the plane that fits `points` best (the direction they spread least in), by Jacobi
/// rotations of their covariance.
pub fn plane_normal(points: &[V3]) -> V3 {
    let mut c = [0.0f64; 3];
    for p in points {
        for (k, x) in p.array().into_iter().enumerate() {
            c[k] += f64::from(x);
        }
    }
    let n = points.len().max(1) as f64;
    c = c.map(|x| x / n);
    let mut a = [[0.0f64; 3]; 3];
    for p in points {
        let d = p.array();
        let d = [0, 1, 2].map(|k| f64::from(d[k]) - c[k]);
        for i in 0..3 {
            for j in 0..3 {
                a[i][j] += d[i] * d[j];
            }
        }
    }
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0f64]];
    for _ in 0..12 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q] == 0.0 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = 1.0f64.copysign(theta) / (theta.abs() + (theta * theta + 1.0).sqrt());
            let cos = 1.0 / (t * t + 1.0).sqrt();
            let sin = t * cos;
            if !(cos.is_finite() && sin.is_finite()) {
                continue;
            }
            for row in &mut a {
                let (x, y) = (row[p], row[q]);
                (row[p], row[q]) = (cos * x - sin * y, sin * x + cos * y);
            }
            for k in 0..3 {
                let (x, y) = (a[p][k], a[q][k]);
                (a[p][k], a[q][k]) = (cos * x - sin * y, sin * x + cos * y);
            }
            for row in &mut v {
                let (x, y) = (row[p], row[q]);
                (row[p], row[q]) = (cos * x - sin * y, sin * x + cos * y);
            }
        }
    }
    let least = (0..3)
        .min_by(|&i, &j| a[i][i].total_cmp(&a[j][j]))
        .unwrap_or(0);
    V3(v[0][least] as f32, v[1][least] as f32, v[2][least] as f32).unit()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plane_has_its_normal() {
        let points = [
            V3(0.0, 0.0, 1.0),
            V3(2.0, 0.0, 1.0),
            V3(2.0, 1.0, 1.0),
            V3(0.0, 1.0, 1.0),
        ];
        assert!(plane_normal(&points).2.abs() > 0.999_99);
        let tilted = points.map(|p| V3(p.0, p.1, p.0));
        let n = plane_normal(&tilted);
        assert!(
            (n.dot(V3(1.0, 0.0, -1.0).unit()).abs() - 1.0).abs() < 1e-6,
            "{n:?}"
        );
    }
}
