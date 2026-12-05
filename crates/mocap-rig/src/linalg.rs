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
    fn cholesky_rejects_matrices_that_are_not_positive_definite() {
        // All zeros: the very first pivot is not positive.
        let mut a = vec![0.0; 9];
        assert!(!cholesky(&mut a, 3));
        // Positive semi-definite but singular (rank 1): the second pivot vanishes.
        let mut a = vec![1.0, 1.0, 1.0, 1.0];
        assert!(!cholesky(&mut a, 2));
        // A negative diagonal entry.
        let mut a = vec![1.0, 0.0, 0.0, -1.0];
        assert!(!cholesky(&mut a, 2));
        // Non-finite input is rejected rather than propagated as NaN.
        let mut a = vec![f64::NAN, 0.0, 0.0, 1.0];
        assert!(!cholesky(&mut a, 2));
        let mut a = vec![f64::INFINITY, 0.0, 0.0, 1.0];
        assert!(!cholesky(&mut a, 2));
        // A 1x1 system is the smallest accepted one.
        let mut a = vec![4.0];
        assert!(cholesky(&mut a, 1));
        assert_eq!(a[0], 2.0);
    }

    #[test]
    fn banded_rejects_a_system_that_is_not_positive_definite() {
        let mut b = Banded::new(3, 1);
        for i in 0..3 {
            b.add(i, i, 1.0);
        }
        b.add(2, 2, -3.0);
        assert!(!b.factor());
        // Zero diagonal, within the band.
        let mut b = Banded::new(2, 1);
        b.add(1, 0, 1.0);
        assert!(!b.factor());
    }

    #[test]
    fn banded_entries_outside_the_band_read_as_zero_and_add_is_symmetric() {
        let mut b = Banded::new(6, 2);
        b.add(4, 2, 7.0);
        // Either index order addresses the same (symmetric) entry.
        assert_eq!(b.get(4, 2), 7.0);
        assert_eq!(b.get(2, 4), 7.0);
        b.add(2, 4, 1.0);
        assert_eq!(b.get(4, 2), 8.0);
        // Outside the half-bandwidth, both orders read zero.
        assert_eq!(b.get(5, 0), 0.0);
        assert_eq!(b.get(0, 5), 0.0);
        b.clear();
        assert_eq!(b.get(4, 2), 0.0);
    }

    /// The shape the windowed solve actually builds: per-frame diagonal blocks coupled to the
    /// next frame. The banded factorisation must agree with the dense one on it.
    #[test]
    fn banded_matches_dense_on_a_block_coupled_window() {
        let (frames, vars) = (4, 3);
        let n = frames * vars;
        let mut a = vec![0.0; n * n];
        let mut band = Banded::new(n, vars);
        let put = |a: &mut Vec<f64>, band: &mut Banded, i: usize, j: usize, v: f64| {
            a[i * n + j] += v;
            if i != j {
                a[j * n + i] += v;
            }
            band.add(i, j, v);
        };
        for t in 0..frames {
            let off = t * vars;
            // A dense symmetric block per frame.
            for r in 0..vars {
                for c in 0..=r {
                    let v = 1.0 / (2.0 + (r + c) as f64);
                    put(&mut a, &mut band, off + r, off + c, v);
                }
                put(&mut a, &mut band, off + r, off + r, 10.0);
            }
            // Smoothness coupling to the next frame, as solve_window adds it.
            if t + 1 < frames {
                for v in 0..vars {
                    let (i0, i1) = (off + v, off + vars + v);
                    put(&mut a, &mut band, i0, i0, 0.5);
                    put(&mut a, &mut band, i1, i1, 0.5);
                    put(&mut a, &mut band, i1, i0, -0.5);
                }
            }
        }
        for i in 0..n {
            for j in 0..n {
                assert_eq!(band.get(i, j), a[i * n + j], "({i}, {j})");
            }
        }
        let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.7).cos()).collect();
        let b = mul(&a, &x, n);
        let mut dense = a.clone();
        assert!(cholesky(&mut dense, n));
        let mut bd = b.clone();
        cholesky_solve(&dense, n, &mut bd);
        assert!(band.factor());
        let mut bb = b.clone();
        band.solve(&mut bb);
        for i in 0..n {
            assert!((bb[i] - x[i]).abs() < 1e-10, "banded {i}");
            assert!((bb[i] - bd[i]).abs() < 1e-10, "banded vs dense {i}");
        }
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
