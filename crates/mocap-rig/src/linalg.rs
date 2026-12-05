//! Small dense and banded Cholesky solvers for the whole-body IK (no external dependency).
//! Matrices are row-major `f64` slices; sizes are bounded by the rig (about 168 unknowns per frame).

// Index loops below address several parallel arrays (or do index arithmetic) with the
// same counter, so iterating one of them would obscure rather than clarify.
#![allow(clippy::needless_range_loop)]

/// In-place Cholesky factorisation of the `n x n` symmetric positive definite matrix `a`
/// (lower triangle `L` with `a = L L^T` is written into the lower triangle). Returns `false`
/// if the matrix is not positive definite.
pub fn cholesky(a: &mut [f64], n: usize) -> bool {
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= a[j * n + k] * a[j * n + k];
        }
        if d <= 0.0 || !d.is_finite() {
            return false;
        }
        let d = d.sqrt();
        a[j * n + j] = d;
        for i in j + 1..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = s / d;
        }
    }
    true
}

/// Solve `L L^T x = b` in place, given the factor from [`cholesky`].
pub fn cholesky_solve(l: &[f64], n: usize, b: &mut [f64]) {
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * n + k] * b[k];
        }
        b[i] = s / l[i * n + i];
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for k in i + 1..n {
            s -= l[k * n + i] * b[k];
        }
        b[i] = s / l[i * n + i];
    }
}

/// Symmetric positive definite band matrix of size `n` with half-bandwidth `bw` (entries with
/// `|i - j| > bw` are zero). Storage: row `i` keeps columns `i - bw ..= i`.
pub struct Banded {
    pub n: usize,
    pub bw: usize,
    data: Vec<f64>,
}

impl Banded {
    pub fn new(n: usize, bw: usize) -> Banded {
        Banded {
            n,
            bw,
            data: vec![0.0; n * (bw + 1)],
        }
    }

    pub fn clear(&mut self) {
        self.data.iter_mut().for_each(|v| *v = 0.0);
    }

    fn slot(&self, i: usize, j: usize) -> usize {
        debug_assert!(j <= i && i - j <= self.bw);
        i * (self.bw + 1) + (self.bw - (i - j))
    }

    /// Add `v` at `(i, j)` for `j <= i` (the lower triangle; the matrix is symmetric).
    pub fn add(&mut self, i: usize, j: usize, v: f64) {
        let (i, j) = if j <= i { (i, j) } else { (j, i) };
        let s = self.slot(i, j);
        self.data[s] += v;
    }

    pub fn get(&self, i: usize, j: usize) -> f64 {
        let (i, j) = if j <= i { (i, j) } else { (j, i) };
        if i - j > self.bw {
            return 0.0;
        }
        self.data[self.slot(i, j)]
    }

    /// In-place banded Cholesky; `false` if not positive definite.
    pub fn factor(&mut self) -> bool {
        let (n, bw) = (self.n, self.bw);
        for j in 0..n {
            let k0 = j.saturating_sub(bw);
            let mut d = self.data[self.slot(j, j)];
            for k in k0..j {
                let v = self.data[self.slot(j, k)];
                d -= v * v;
            }
            if d <= 0.0 || !d.is_finite() {
                return false;
            }
            let d = d.sqrt();
            let sj = self.slot(j, j);
            self.data[sj] = d;
            for i in j + 1..(j + bw + 1).min(n) {
                let mut s = self.data[self.slot(i, j)];
                let k0 = i.saturating_sub(bw);
                for k in k0..j {
                    s -= self.data[self.slot(i, k)] * self.data[self.slot(j, k)];
                }
                let sij = self.slot(i, j);
                self.data[sij] = s / d;
            }
        }
        true
    }

    /// Solve with the factor from [`Banded::factor`], in place.
    pub fn solve(&self, b: &mut [f64]) {
        let (n, bw) = (self.n, self.bw);
        for i in 0..n {
            let mut s = b[i];
            for k in i.saturating_sub(bw)..i {
                s -= self.data[self.slot(i, k)] * b[k];
            }
            b[i] = s / self.data[self.slot(i, i)];
        }
        for i in (0..n).rev() {
            let mut s = b[i];
            for k in i + 1..(i + bw + 1).min(n) {
                s -= self.data[self.slot(k, i)] * b[k];
            }
            b[i] = s / self.data[self.slot(i, i)];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spd(n: usize, bw: usize) -> Vec<f64> {
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                if i.abs_diff(j) <= bw {
                    a[i * n + j] = 1.0 / (1.0 + (i + j) as f64);
                }
            }
            a[i * n + i] += n as f64;
        }
        a
    }

    fn mul(a: &[f64], x: &[f64], n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| (0..n).map(|j| a[i * n + j] * x[j]).sum())
            .collect()
    }

    #[test]
    fn dense_solves() {
        let n = 7;
        let a = spd(n, n);
        let x: Vec<f64> = (0..n).map(|i| i as f64 - 3.0).collect();
        let mut b = mul(&a, &x, n);
        let mut l = a.clone();
        assert!(cholesky(&mut l, n));
        cholesky_solve(&l, n, &mut b);
        for i in 0..n {
            assert!((b[i] - x[i]).abs() < 1e-10);
        }
    }

    #[test]
    fn banded_matches_dense() {
        let (n, bw) = (12, 3);
        let a = spd(n, bw);
        let mut band = Banded::new(n, bw);
        for i in 0..n {
            for j in 0..=i {
                if a[i * n + j] != 0.0 {
                    band.add(i, j, a[i * n + j]);
                }
            }
        }
        assert_eq!(band.get(2, 5), a[2 * n + 5]);
        let x: Vec<f64> = (0..n).map(|i| (i as f64).sin()).collect();
        let mut b = mul(&a, &x, n);
        assert!(band.factor());
        band.solve(&mut b);
        for i in 0..n {
            assert!((b[i] - x[i]).abs() < 1e-10);
        }
    }

    #[test]
    fn rejects_indefinite() {
        let mut a = vec![1.0, 2.0, 2.0, 1.0];
        assert!(!cholesky(&mut a, 2));
    }
}
