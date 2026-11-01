/// Cosine annealing, closed form (matches `torch.optim.lr_scheduler.CosineAnnealingLR`):
/// `eta_min + (lr0 - eta_min) * (1 + cos(pi * t / t_max)) / 2`.
pub fn cosine_lr(lr0: f32, eta_min: f32, step: usize, t_max: usize) -> f32 {
    if t_max == 0 {
        return lr0;
    }
    let t = step.min(t_max) as f32 / t_max as f32;
    eta_min + (lr0 - eta_min) * (1.0 + (std::f32::consts::PI * t).cos()) / 2.0
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
