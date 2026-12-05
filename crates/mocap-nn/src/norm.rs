//! Running input normalisation, framework-free.
//!
//! Observation statistics drift over a reinforcement-learning run, so the normaliser has to be
//! updated online and has to travel with the policy in its checkpoint. Welford's method keeps
//! the mean and the sum of squared deviations in one pass without ever accumulating the raw
//! sums, which stays accurate over the millions of samples a run produces.
//!
//! No Burn type appears here: the mapper side feeds it slices, and it is plain `serde`, so it
//! serialises next to a policy's configuration rather than into a tensor record.

use serde::{Deserialize, Serialize};

/// Added to the variance before the square root, so a dimension that never varies normalises
/// to zero instead of dividing by zero.
const EPS: f32 = 1e-8;

/// Per-dimension mean and variance of everything observed so far.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunningNorm {
    mean: Vec<f32>,
    /// Sum of squared deviations from the running mean (Welford's `M2`).
    m2: Vec<f32>,
    count: u64,
}

impl RunningNorm {
    /// A normaliser over `dims` dimensions that has seen nothing yet.
    pub fn new(dims: usize) -> RunningNorm {
        RunningNorm {
            mean: vec![0.0; dims],
            m2: vec![0.0; dims],
            count: 0,
        }
    }

    /// How many dimensions this normaliser covers.
    pub fn dims(&self) -> usize {
        self.mean.len()
    }

    /// How many samples have been observed.
    pub fn count(&self) -> u64 {
        self.count
    }

    /// The running mean. All zeros before the first sample.
    pub fn mean(&self) -> &[f32] {
        &self.mean
    }

    /// The population variance, per dimension. All zeros with fewer than two samples.
    pub fn variance(&self) -> Vec<f32> {
        if self.count < 2 {
            return vec![0.0; self.dims()];
        }
        let n = self.count as f32;
        self.m2.iter().map(|m| m / n).collect()
    }

    /// Folds one sample in.
    ///
    /// # Panics
    /// If `x` is not [`dims`](Self::dims) long: a mismatch is a wiring bug, not input data.
    pub fn observe(&mut self, x: &[f32]) {
        assert_eq!(
            x.len(),
            self.dims(),
            "observing {} values in a {} dimensional normaliser",
            x.len(),
            self.dims()
        );
        self.count += 1;
        let n = self.count as f32;
        for ((xi, mean), m2) in x.iter().zip(&mut self.mean).zip(&mut self.m2) {
            let delta = xi - *mean;
            *mean += delta / n;
            *m2 += delta * (xi - *mean);
        }
    }

    /// Writes `(x - mean) / sqrt(variance + eps)` into `out`.
    ///
    /// Below two samples there is no variance to divide by, so this is the identity: a policy
    /// started from a fresh normaliser sees its raw observations rather than a normalisation
    /// by whatever the first sample happened to be.
    ///
    /// # Panics
    /// If `x` or `out` is not [`dims`](Self::dims) long.
    pub fn normalise_into(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.dims(), "input length");
        assert_eq!(out.len(), self.dims(), "output length");
        if self.count < 2 {
            out.copy_from_slice(x);
            return;
        }
        let n = self.count as f32;
        for ((o, xi), (mean, m2)) in out.iter_mut().zip(x).zip(self.mean.iter().zip(&self.m2)) {
            *o = (xi - mean) / (m2 / n + EPS).sqrt();
        }
    }

    /// [`normalise_into`](Self::normalise_into) into a fresh vector.
    pub fn normalise(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0; self.dims()];
        self.normalise_into(x, &mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mocap_data::rng::Rng;

    fn samples(n: usize, dims: usize, seed: u64) -> Vec<Vec<f32>> {
        let mut rng = Rng::new(seed);
        (0..n)
            .map(|_| (0..dims).map(|_| rng.range_f32(-5.0, 9.0)).collect())
            .collect()
    }

    #[test]
    fn mean_and_variance_match_a_two_pass_computation() {
        let (n, dims) = (1000, 3);
        let xs = samples(n, dims, 42);
        let mut norm = RunningNorm::new(dims);
        for x in &xs {
            norm.observe(x);
        }
        let variance = norm.variance();
        for d in 0..dims {
            let mean = xs.iter().map(|x| x[d] as f64).sum::<f64>() / n as f64;
            let var = xs.iter().map(|x| (x[d] as f64 - mean).powi(2)).sum::<f64>() / n as f64;
            assert!(
                (norm.mean()[d] as f64 - mean).abs() < 1e-4,
                "dim {d}: {} vs {mean}",
                norm.mean()[d]
            );
            assert!(
                (variance[d] as f64 - var).abs() < 1e-4,
                "dim {d}: {} vs {var}",
                variance[d]
            );
        }
    }

    #[test]
    fn count_zero_is_exactly_the_identity() {
        let norm = RunningNorm::new(4);
        let x = [1.5, -2.0, 0.0, 1e6];
        let mut out = [f32::NAN; 4];
        norm.normalise_into(&x, &mut out);
        assert_eq!(norm.count(), 0);
        assert_eq!(out, x);
    }

    #[test]
    fn one_sample_is_still_the_identity() {
        let mut norm = RunningNorm::new(2);
        norm.observe(&[3.0, -1.0]);
        assert_eq!(norm.count(), 1);
        assert_eq!(norm.normalise(&[3.0, -1.0]), vec![3.0, -1.0]);
    }

    #[test]
    fn constant_input_normalises_to_a_finite_value_and_never_nan() {
        let mut norm = RunningNorm::new(2);
        for _ in 0..100 {
            norm.observe(&[7.0, -7.0]);
        }
        let out = norm.normalise(&[7.0, -7.0]);
        assert!(out.iter().all(|v| v.is_finite()), "{out:?}");
        assert_eq!(out, vec![0.0, 0.0]);
        let off = norm.normalise(&[8.0, -7.0]);
        assert!(off.iter().all(|v| v.is_finite()), "{off:?}");
    }

    #[test]
    fn normalised_samples_have_zero_mean_and_unit_variance() {
        let (n, dims) = (500, 2);
        let xs = samples(n, dims, 7);
        let mut norm = RunningNorm::new(dims);
        for x in &xs {
            norm.observe(x);
        }
        for d in 0..dims {
            let zs: Vec<f32> = xs.iter().map(|x| norm.normalise(x)[d]).collect();
            let mean = zs.iter().sum::<f32>() / n as f32;
            let var = zs.iter().map(|z| (z - mean).powi(2)).sum::<f32>() / n as f32;
            assert!(mean.abs() < 1e-3, "dim {d} mean {mean}");
            assert!((var - 1.0).abs() < 1e-3, "dim {d} variance {var}");
        }
    }

    /// No serialisation format crate is a dependency here, so this asserts the bounds a
    /// checkpoint needs rather than running a round trip: the format is the caller's choice.
    #[test]
    fn the_statistics_satisfy_the_serde_bounds_a_checkpoint_needs() {
        fn assert_serde<T: Serialize + serde::de::DeserializeOwned>() {}
        assert_serde::<RunningNorm>();
    }
}
