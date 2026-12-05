//! Learning-rate schedules. The recipe the legacy prototype used, and the starting point of
//! every run here, is "lr 0.1, 50 epochs, cosine to 1e-5" (`mocap-burn`'s SPEC): a cosine
//! anneal from the peak down to a floor that is never crossed.

/// Cosine annealing, closed form (matches `torch.optim.lr_scheduler.CosineAnnealingLR`):
/// `eta_min + (lr0 - eta_min) * (1 + cos(pi * t / t_max)) / 2`.
///
/// `eta_min` is a floor, not an offset: the result stays within `[eta_min, lr0]`, and steps
/// past `t_max` stay at `eta_min` rather than rising again as the raw cosine would.
pub fn cosine_lr(lr0: f32, eta_min: f32, step: usize, t_max: usize) -> f32 {
    if t_max == 0 {
        return lr0;
    }
    let t = step.min(t_max) as f32 / t_max as f32;
    eta_min + (lr0 - eta_min) * (1.0 + (std::f32::consts::PI * t).cos()) / 2.0
}

/// Linear warmup over `warmup` steps to `lr0`, then [`cosine_lr`] over the remaining
/// `t_max - warmup` steps down to `eta_min`.
///
/// Step `0` starts at `lr0 / (warmup + 1)` rather than at zero, so the first step still
/// learns something; step `warmup` is exactly `lr0`, and step `t_max` is exactly `eta_min`.
/// A `warmup` of zero is plain cosine annealing, and a warmup that swallows the whole run
/// leaves the peak as the final value.
pub fn warmup_cosine_lr(lr0: f32, eta_min: f32, step: usize, t_max: usize, warmup: usize) -> f32 {
    if step < warmup {
        return lr0 * (step + 1) as f32 / (warmup + 1) as f32;
    }
    cosine_lr(lr0, eta_min, step - warmup, t_max.saturating_sub(warmup))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32) {
        assert!((a - b).abs() < 1e-7, "{a} != {b}");
    }

    #[test]
    fn endpoints_and_midpoint() {
        assert!((cosine_lr(0.1, 1e-5, 0, 50) - 0.1).abs() < 1e-7);
        assert!((cosine_lr(0.1, 1e-5, 50, 50) - 1e-5).abs() < 1e-7);
        assert!((cosine_lr(0.1, 0.0, 25, 50) - 0.05).abs() < 1e-6);
    }

    #[test]
    fn monotonically_decreasing_and_clamped() {
        let v: Vec<_> = (0..=50).map(|s| cosine_lr(0.1, 1e-5, s, 50)).collect();
        assert!(v.windows(2).all(|w| w[1] <= w[0]));
        assert_eq!(cosine_lr(0.1, 1e-5, 99, 50), cosine_lr(0.1, 1e-5, 50, 50));
    }

    #[test]
    fn the_recipes_schedule_stays_between_its_floor_and_its_peak() {
        // "lr 0.1, 50 epochs, cosine to 1e-5".
        for step in 0..=200 {
            let lr = cosine_lr(0.1, 1e-5, step, 50);
            assert!((1e-5..=0.1).contains(&lr), "step {step}: {lr}");
        }
    }

    #[test]
    fn a_single_step_schedule_is_the_two_endpoints() {
        close(cosine_lr(0.1, 1e-5, 0, 1), 0.1);
        close(cosine_lr(0.1, 1e-5, 1, 1), 1e-5);
    }

    #[test]
    fn a_zero_length_schedule_holds_the_peak() {
        assert_eq!(cosine_lr(0.1, 1e-5, 0, 0), 0.1);
        assert_eq!(cosine_lr(0.1, 1e-5, 7, 0), 0.1);
    }

    #[test]
    fn a_floor_at_the_peak_is_a_constant_schedule() {
        for step in 0..=50 {
            close(cosine_lr(0.1, 0.1, step, 50), 0.1);
        }
    }

    #[test]
    fn warmup_rises_to_the_peak_then_anneals_to_the_floor() {
        let v: Vec<_> = (0..=50)
            .map(|s| warmup_cosine_lr(0.1, 1e-5, s, 50, 5))
            .collect();
        assert!(v[0] < v[1] && v[1] < v[5], "{:?}", &v[..6]);
        close(v[5], 0.1);
        close(v[50], 1e-5);
        assert!(v[..6].windows(2).all(|w| w[1] > w[0]), "{:?}", &v[..6]);
        assert!(v[5..].windows(2).all(|w| w[1] <= w[0]));
        assert!(v.iter().all(|lr| (1e-5..=0.1).contains(lr)));
    }

    #[test]
    fn the_first_warmup_step_is_not_zero() {
        close(warmup_cosine_lr(0.1, 1e-5, 0, 50, 4), 0.1 / 5.0);
        close(warmup_cosine_lr(0.1, 1e-5, 0, 50, 0), 0.1);
    }

    #[test]
    fn no_warmup_is_plain_cosine_annealing() {
        for step in 0..=50 {
            assert_eq!(
                warmup_cosine_lr(0.1, 1e-5, step, 50, 0),
                cosine_lr(0.1, 1e-5, step, 50)
            );
        }
    }

    #[test]
    fn a_warmup_longer_than_the_run_never_anneals() {
        let v: Vec<_> = (0..=10)
            .map(|s| warmup_cosine_lr(0.1, 1e-5, s, 10, 20))
            .collect();
        assert!(v.windows(2).all(|w| w[1] > w[0]));
        assert!(v.iter().all(|lr| *lr <= 0.1));
        // Past the warmup the degenerate cosine holds the peak rather than dividing by zero.
        assert_eq!(warmup_cosine_lr(0.1, 1e-5, 20, 10, 20), 0.1);
    }
}
