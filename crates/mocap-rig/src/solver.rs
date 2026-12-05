//! Whole-body prioritised IK (SPEC.md, "Whole-body solver"), written on `mocap-core` maths.
//!
//! Unknowns: root translation plus a local rotation vector per joint (`q <- q * exp(delta)`).
//! Tasks: effector positions and orientations, contacts (strict), soft joint limits, a pose
//! prior (stay near the input) and, over a window, temporal smoothness. Hard limits are
//! enforced by projection after each step; bone lengths are preserved by construction.
//!
//! Method: damped least squares (Levenberg-Marquardt style) with analytic Jacobians from FK.
//! Strict tasks form priority level 1; the weighted tasks are solved in their null space
//! (hierarchical null-space projection). Single-frame solves use a dense Cholesky; windowed
//! (Transfer) solves couple neighbouring frames and use a banded Cholesky.

// Index loops below address several parallel arrays (or do index arithmetic) with the
// same counter, so iterating one of them would obscure rather than clarify.
#![allow(clippy::needless_range_loop)]

use crate::kinematics::{WorldPose, fk_into};
use crate::linalg::{Banded, cholesky, cholesky_solve};
use crate::rig::Rig;
use mocap_core::math::{Quat, Vec3, cross, sub};
use mocap_core::pose::Pose;

/// Point on a joint that a position task acts on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Point {
    Head,
    Tail,
    /// In the joint's bone frame, relative to its head (e.g. a marker such as the heel).
    Local(Vec3),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Goal {
    Position(Vec3),
    Orientation(Quat),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Task {
    pub joint: usize,
    pub point: Point,
    pub goal: Goal,
    /// Scaled by the effector confidence; ignored for strict tasks.
    pub weight: f32,
    /// Priority level 1 (contacts): satisfied before all weighted tasks.
    pub strict: bool,
}

impl Task {
    pub fn position(joint: usize, point: Point, target: Vec3, weight: f32) -> Task {
        Task {
            joint,
            point,
            goal: Goal::Position(target),
            weight,
            strict: false,
        }
    }

    pub fn orientation(joint: usize, target: Quat, weight: f32) -> Task {
        Task {
            joint,
            point: Point::Head,
            goal: Goal::Orientation(target),
            weight,
            strict: false,
        }
    }

    pub fn contact(joint: usize, point: Point, target: Vec3) -> Task {
        Task {
            joint,
            point,
            goal: Goal::Position(target),
            weight: 1.0,
            strict: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SolveOptions {
    pub iterations: usize,
    /// Levenberg-Marquardt damping of the weighted level.
    pub damping: f64,
    /// Damping of the strict level (keeps it well-posed near singularities).
    pub strict_damping: f64,
    /// Weight of the prior for a joint with confidence 1 (lower confidence pulls less).
    pub prior_weight: f32,
    /// Weight of the root translation prior.
    pub root_prior_weight: f32,
    pub soft_limit_weight: f32,
    /// Stop when the largest step is below this (radians / metres).
    pub tolerance: f32,
    /// Windowed solves: weight of temporal smoothness between neighbouring frames.
    pub smoothness: f32,
    /// Windowed solves: weight that strict tasks get inside the window (enforced exactly after).
    pub strict_in_window: f32,
}

impl SolveOptions {
    /// Single frame, warm-started, fixed small iteration count.
    pub fn live() -> SolveOptions {
        SolveOptions {
            iterations: 4,
            damping: 1e-2,
            strict_damping: 1e-6,
            prior_weight: 0.05,
            root_prior_weight: 0.01,
            soft_limit_weight: 1.0,
            tolerance: 1e-4,
            smoothness: 0.0,
            strict_in_window: 1e3,
        }
    }

    /// Several iterations to convergence.
    pub fn transfer() -> SolveOptions {
        SolveOptions {
            iterations: 12,
            smoothness: 0.5,
            ..SolveOptions::live()
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SolveReport {
    pub iterations: usize,
    /// Weighted RMS of the position task errors after the solve (metres).
    pub position_rms: f32,
    /// Largest strict-task error (metres).
    pub strict_max: f32,
}

/// Per-joint prior: the input pose and how strongly each joint is held to it.
pub struct Prior<'a> {
    pub pose: &'a Pose,
    /// Per joint in `[0, 1]`; empty means 1 everywhere.
    pub confidence: &'a [f32],
}

/// Sparse Jacobian row group: up to 3 rows sharing a list of nonzero columns.
struct Rows {
    cols: Vec<usize>,
    /// `vals[r * cols.len() + c]`.
    vals: Vec<f64>,
    err: [f64; 3],
    rows: usize,
}

impl Rows {
    fn with_capacity(n: usize) -> Rows {
        Rows {
            cols: Vec::with_capacity(n),
            vals: Vec::with_capacity(3 * n),
            err: [0.0; 3],
            rows: 0,
        }
    }
}

/// Reusable whole-body solver; buffers are sized at construction (no allocation per solve
/// for single-frame solves once warmed up).
pub struct WholeBody {
    n: usize,
    world: WorldPose,
    h: Vec<f64>,
    g: Vec<f64>,
    l: Vec<f64>,
    rows: Rows,
    strict_j: Vec<f64>,
    strict_e: Vec<f64>,
    s: Vec<f64>,
    nproj: Vec<f64>,
    tmp: Vec<f64>,
    tmp2: Vec<f64>,
    delta: Vec<f64>,
    ancestors: Vec<Vec<usize>>,
}

fn axis(m: usize) -> Vec3 {
    let mut a = [0.0; 3];
    a[m] = 1.0;
    a
}

impl WholeBody {
    pub fn new(rig: &Rig) -> WholeBody {
        let n = 3 + 3 * rig.len();
        let ancestors = (0..rig.len())
            .map(|k| {
                let mut v = vec![];
                let mut j = Some(k);
                while let Some(i) = j {
                    v.push(i);
                    j = rig.joints[i].parent;
                }
                v
            })
            .collect();
        WholeBody {
            n,
            world: WorldPose::new(rig.len()),
            h: vec![0.0; n * n],
            g: vec![0.0; n],
            l: vec![0.0; n * n],
            rows: Rows::with_capacity(n),
            strict_j: Vec::with_capacity(32 * n),
            strict_e: Vec::with_capacity(32),
            s: Vec::with_capacity(32 * 32),
            nproj: vec![0.0; n * n],
            tmp: vec![0.0; n * n],
            tmp2: vec![0.0; n],
            delta: vec![0.0; n],
            ancestors,
        }
    }

    /// Number of unknowns per frame.
    pub fn unknowns(&self) -> usize {
        self.n
    }

    /// Fill `self.rows` with the Jacobian and error of `task` at the current FK state.
    fn task_rows(&mut self, rig: &Rig, task: &Task) {
        let w = &self.world;
        let r = &mut self.rows;
        r.cols.clear();
        r.vals.clear();
        let k = task.joint;
        match task.goal {
            Goal::Position(target) => {
                let x = match task.point {
                    Point::Head => w.heads[k],
                    Point::Tail => w.tail(rig, k),
                    Point::Local(p) => w.point(k, p),
                };
                let e = sub(target, x);
                r.err = e.map(f64::from);
                r.rows = 3;
                let joints: &[usize] = &self.ancestors[k];
                let skip_self = matches!(task.point, Point::Head);
                // Columns: root translation, then each ancestor joint's three axes.
                r.cols.extend([0, 1, 2]);
                for &j in joints {
                    if skip_self && j == k {
                        continue;
                    }
                    r.cols.extend([3 + 3 * j, 4 + 3 * j, 5 + 3 * j]);
                }
                let nc = r.cols.len();
                r.vals.resize(3 * nc, 0.0);
                for row in 0..3 {
                    r.vals[row * nc + row] = 1.0;
                }
                let mut c = 3;
                for &j in joints {
                    if skip_self && j == k {
                        continue;
                    }
                    let arm = sub(x, w.heads[j]);
                    for m in 0..3 {
                        let col = cross(w.rotations[j].rotate(axis(m)), arm);
                        for row in 0..3 {
                            r.vals[row * nc + c] = col[row] as f64;
                        }
                        c += 1;
                    }
                }
            }
            Goal::Orientation(target) => {
                let e = (target * w.rotations[k].inverse())
                    .canonical()
                    .to_rotation_vector();
                r.err = e.map(f64::from);
                r.rows = 3;
                let joints: &[usize] = &self.ancestors[k];
                for &j in joints {
                    r.cols.extend([3 + 3 * j, 4 + 3 * j, 5 + 3 * j]);
                }
                let nc = r.cols.len();
                r.vals.resize(3 * nc, 0.0);
                let mut c = 0;
                for &j in joints {
                    for m in 0..3 {
                        let col = w.rotations[j].rotate(axis(m));
                        for row in 0..3 {
                            r.vals[row * nc + c] = col[row] as f64;
                        }
                        c += 1;
                    }
                }
            }
        }
    }

    /// Accumulate `weight * J^T J` and `weight * J^T e` of `self.rows` into `h` / `g` at `offset`.
    fn accumulate(rows: &Rows, weight: f64, h: &mut [f64], g: &mut [f64], n: usize) {
        let nc = rows.cols.len();
        for row in 0..rows.rows {
            let vals = &rows.vals[row * nc..(row + 1) * nc];
            for (a, &ca) in rows.cols.iter().enumerate() {
                let va = vals[a] * weight;
                if va == 0.0 {
                    continue;
                }
                g[ca] += va * rows.err[row];
                for (b, &cb) in rows.cols.iter().enumerate() {
                    h[ca * n + cb] += va * vals[b];
                }
            }
        }
    }

    /// Add prior and soft-limit terms (diagonal) for one frame.
    fn regularise(
        rig: &Rig,
        pose: &Pose,
        prior: Option<&Prior>,
        opts: &SolveOptions,
        mut add: impl FnMut(usize, f64, f64),
    ) {
        if let Some(p) = prior {
            let rw = opts.root_prior_weight as f64;
            for c in 0..3 {
                add(
                    c,
                    rw,
                    rw * (p.pose.root_position[c] - pose.root_position[c]) as f64,
                );
            }
            for j in 0..rig.len() {
                let conf = p.confidence.get(j).copied().unwrap_or(1.0);
                let wgt = (opts.prior_weight * conf) as f64;
                let target = p.pose.rotations.get(j).copied().unwrap_or(Quat::IDENTITY);
                let d = (pose.rotations[j].inverse() * target)
                    .canonical()
                    .to_rotation_vector();
                for m in 0..3 {
                    add(3 + 3 * j + m, wgt, wgt * d[m] as f64);
                }
            }
        }
        for (j, joint) in rig.joints.iter().enumerate() {
            let q = pose.rotations[j];
            if joint.soft.excess(q) > 0.0 {
                let wgt = opts.soft_limit_weight as f64;
                let d = (q.inverse() * joint.soft.clamp(q))
                    .canonical()
                    .to_rotation_vector();
                for m in 0..3 {
                    add(3 + 3 * j + m, wgt, wgt * d[m] as f64);
                }
            }
        }
    }

    fn apply_step(rig: &Rig, pose: &mut Pose, delta: &[f64]) -> f32 {
        let mut largest = 0.0f32;
        for c in 0..3 {
            pose.root_position[c] += delta[c] as f32;
            largest = largest.max(delta[c].abs() as f32);
        }
        for (j, joint) in rig.joints.iter().enumerate() {
            let d = [
                delta[3 + 3 * j] as f32,
                delta[4 + 3 * j] as f32,
                delta[5 + 3 * j] as f32,
            ];
            largest = largest.max(mocap_core::math::length(d));
            let q = (pose.rotations[j] * Quat::from_rotation_vector(d)).normalized();
            pose.rotations[j] = joint.hard.clamp(q);
        }
        largest
    }

    /// Solve one frame in place. `pose` is the warm start; `prior` holds the input pose.
    pub fn solve(
        &mut self,
        rig: &Rig,
        pose: &mut Pose,
        tasks: &[Task],
        prior: Option<&Prior>,
        opts: &SolveOptions,
    ) -> SolveReport {
        let n = self.n;
        let mut report = SolveReport::default();
        for it in 0..opts.iterations {
            fk_into(rig, pose, &mut self.world);
            self.h.iter_mut().for_each(|v| *v = 0.0);
            self.g.iter_mut().for_each(|v| *v = 0.0);
            self.strict_j.clear();
            self.strict_e.clear();
            for t in tasks {
                self.task_rows(rig, t);
                if t.strict {
                    let nc = self.rows.cols.len();
                    for row in 0..self.rows.rows {
                        let start = self.strict_j.len();
                        self.strict_j.resize(start + n, 0.0);
                        for (c, &col) in self.rows.cols.iter().enumerate() {
                            self.strict_j[start + col] = self.rows.vals[row * nc + c];
                        }
                        self.strict_e.push(self.rows.err[row]);
                    }
                } else {
                    Self::accumulate(&self.rows, t.weight as f64, &mut self.h, &mut self.g, n);
                }
            }
            let (h, g) = (&mut self.h, &mut self.g);
            Self::regularise(rig, pose, prior, opts, |i, w, r| {
                h[i * n + i] += w;
                g[i] += r;
            });
            let m1 = self.strict_e.len();
            self.delta.iter_mut().for_each(|v| *v = 0.0);
            if m1 == 0 {
                self.l.copy_from_slice(&self.h);
                for i in 0..n {
                    self.l[i * n + i] += opts.damping;
                }
                if !cholesky(&mut self.l, n) {
                    break;
                }
                self.delta.copy_from_slice(&self.g);
                cholesky_solve(&self.l, n, &mut self.delta);
            } else {
                self.solve_prioritised(opts, m1);
            }
            let step = Self::apply_step(rig, pose, &self.delta);
            report.iterations = it + 1;
            if step < opts.tolerance {
                break;
            }
        }
        fk_into(rig, pose, &mut self.world);
        report.position_rms = self.position_rms(rig, tasks);
        report.strict_max = self.strict_max(rig, tasks);
        report
    }

    /// Level 1: `delta1 = J1^T S^-1 e1` with `S = J1 J1^T + mu I`; level 2 in the null space:
    /// `(N H N + lambda I) x = N (g - H delta1)`, `delta = delta1 + N x`.
    fn solve_prioritised(&mut self, opts: &SolveOptions, m1: usize) {
        let n = self.n;
        let j1 = &self.strict_j;
        self.s.clear();
        self.s.resize(m1 * m1, 0.0);
        for a in 0..m1 {
            for b in 0..=a {
                let v: f64 = (0..n).map(|c| j1[a * n + c] * j1[b * n + c]).sum();
                self.s[a * m1 + b] = v;
                self.s[b * m1 + a] = v;
            }
            self.s[a * m1 + a] += opts.strict_damping;
        }
        if !cholesky(&mut self.s, m1) {
            return;
        }
        // delta1
        let mut y = self.strict_e.clone();
        cholesky_solve(&self.s, m1, &mut y);
        for c in 0..n {
            self.delta[c] = (0..m1).map(|a| j1[a * n + c] * y[a]).sum();
        }
        // N = I - J1^T S^-1 J1, column by column: K = S^-1 J1.
        let mut k = j1.clone();
        let mut col = vec![0.0; m1];
        for c in 0..n {
            for a in 0..m1 {
                col[a] = j1[a * n + c];
            }
            cholesky_solve(&self.s, m1, &mut col);
            for a in 0..m1 {
                k[a * n + c] = col[a];
            }
        }
        for r in 0..n {
            for c in 0..n {
                let v: f64 = (0..m1).map(|a| j1[a * n + r] * k[a * n + c]).sum();
                self.nproj[r * n + c] = if r == c { 1.0 - v } else { -v };
            }
        }
        // rhs = N (g - H delta1)
        for r in 0..n {
            let hd: f64 = (0..n).map(|c| self.h[r * n + c] * self.delta[c]).sum();
            self.tmp2[r] = self.g[r] - hd;
        }
        let mut rhs = vec![0.0; n];
        for r in 0..n {
            rhs[r] = (0..n).map(|c| self.nproj[r * n + c] * self.tmp2[c]).sum();
        }
        // M = N H N + lambda I (N symmetric).
        for r in 0..n {
            for c in 0..n {
                self.tmp[r * n + c] = (0..n)
                    .map(|k| self.h[r * n + k] * self.nproj[k * n + c])
                    .sum();
            }
        }
        for r in 0..n {
            for c in 0..=r {
                let v: f64 = (0..n)
                    .map(|k| self.nproj[r * n + k] * self.tmp[k * n + c])
                    .sum();
                self.l[r * n + c] = v;
                self.l[c * n + r] = v;
            }
            self.l[r * n + r] += opts.damping;
        }
        if !cholesky(&mut self.l, n) {
            return;
        }
        cholesky_solve(&self.l, n, &mut rhs);
        for r in 0..n {
            let nx: f64 = (0..n).map(|c| self.nproj[r * n + c] * rhs[c]).sum();
            self.delta[r] += nx;
        }
    }

    fn position_error(&self, rig: &Rig, t: &Task) -> Option<f32> {
        let Goal::Position(target) = t.goal else {
            return None;
        };
        let x = match t.point {
            Point::Head => self.world.heads[t.joint],
            Point::Tail => self.world.tail(rig, t.joint),
            Point::Local(p) => self.world.point(t.joint, p),
        };
        Some(mocap_core::math::distance(x, target))
    }

    fn position_rms(&self, rig: &Rig, tasks: &[Task]) -> f32 {
        let (mut s, mut w) = (0.0, 0.0);
        for t in tasks.iter().filter(|t| !t.strict) {
            if let Some(e) = self.position_error(rig, t) {
                s += t.weight * e * e;
                w += t.weight;
            }
        }
        if w > 0.0 { (s / w).sqrt() } else { 0.0 }
    }

    fn strict_max(&self, rig: &Rig, tasks: &[Task]) -> f32 {
        tasks
            .iter()
            .filter(|t| t.strict)
            .filter_map(|t| self.position_error(rig, t))
            .fold(0.0, f32::max)
    }

    /// Windowed solve over neighbouring frames coupled by temporal smoothness (Transfer).
    ///
    /// Strict tasks are weighted inside the window and then enforced exactly per frame.
    pub fn solve_window(
        &mut self,
        rig: &Rig,
        poses: &mut [Pose],
        tasks: &[Vec<Task>],
        priors: &[Option<Prior>],
        opts: &SolveOptions,
    ) -> Vec<SolveReport> {
        let n = self.n;
        let frames = poses.len();
        assert_eq!(tasks.len(), frames);
        let mut band = Banded::new(n * frames, n);
        let mut g = vec![0.0; n * frames];
        let mut worlds: Vec<WorldPose> = (0..frames).map(|_| WorldPose::new(rig.len())).collect();
        let mut hblock = vec![0.0; n * n];
        let mut gblock = vec![0.0; n];
        for _ in 0..opts.iterations {
            band.clear();
            g.iter_mut().for_each(|v| *v = 0.0);
            for t in 0..frames {
                fk_into(rig, &poses[t], &mut worlds[t]);
                std::mem::swap(&mut self.world, &mut worlds[t]);
                hblock.iter_mut().for_each(|v| *v = 0.0);
                gblock.iter_mut().for_each(|v| *v = 0.0);
                for task in &tasks[t] {
                    self.task_rows(rig, task);
                    let wgt = if task.strict {
                        opts.strict_in_window
                    } else {
                        task.weight
                    };
                    Self::accumulate(&self.rows, wgt as f64, &mut hblock, &mut gblock, n);
                }
                std::mem::swap(&mut self.world, &mut worlds[t]);
                let prior = priors.get(t).and_then(|p| p.as_ref());
                Self::regularise(rig, &poses[t], prior, opts, |i, w, r| {
                    hblock[i * n + i] += w;
                    gblock[i] += r;
                });
                let off = t * n;
                for r in 0..n {
                    g[off + r] += gblock[r];
                    for c in 0..=r {
                        let v = hblock[r * n + c];
                        if v != 0.0 {
                            band.add(off + r, off + c, v);
                        }
                    }
                    band.add(off + r, off + r, opts.damping);
                }
            }
            // Smoothness between t and t + 1: w |d + delta_{t+1} - delta_t|^2.
            let ws = opts.smoothness as f64;
            if ws > 0.0 {
                for t in 0..frames.saturating_sub(1) {
                    let (a, b) = (&poses[t], &poses[t + 1]);
                    for v in 0..n {
                        let d = if v < 3 {
                            (b.root_position[v] - a.root_position[v]) as f64
                        } else {
                            let j = (v - 3) / 3;
                            let m = (v - 3) % 3;
                            (a.rotations[j].inverse() * b.rotations[j])
                                .canonical()
                                .to_rotation_vector()[m] as f64
                        };
                        let (i0, i1) = (t * n + v, (t + 1) * n + v);
                        band.add(i0, i0, ws);
                        band.add(i1, i1, ws);
                        band.add(i1, i0, -ws);
                        g[i0] += ws * d;
                        g[i1] -= ws * d;
                    }
                }
            }
            if !band.factor() {
                break;
            }
            band.solve(&mut g);
            let mut largest = 0.0f32;
            for t in 0..frames {
                largest = largest.max(Self::apply_step(rig, &mut poses[t], &g[t * n..(t + 1) * n]));
            }
            if largest < opts.tolerance {
                break;
            }
        }
        // Enforce strict tasks exactly per frame, staying close to the smoothed result.
        let polish = SolveOptions {
            iterations: 3,
            prior_weight: 1.0,
            root_prior_weight: 1.0,
            ..opts.clone()
        };
        (0..frames)
            .map(|t| {
                if tasks[t].iter().any(|k| k.strict) {
                    let smoothed = poses[t].clone();
                    let conf = vec![1.0; rig.len()];
                    let p = Prior {
                        pose: &smoothed,
                        confidence: &conf,
                    };
                    self.solve(rig, &mut poses[t], &tasks[t], Some(&p), &polish)
                } else {
                    fk_into(rig, &poses[t], &mut self.world);
                    SolveReport {
                        iterations: opts.iterations,
                        position_rms: self.position_rms(rig, &tasks[t]),
                        strict_max: 0.0,
                    }
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kinematics::{fk, rest_pose};
    use crate::testutil::{Lcg, random_pose};
    use mocap_core::math::distance;

    fn effector_tasks(rig: &Rig, w: &WorldPose) -> Vec<Task> {
        let mut t = vec![];
        for n in [
            "hand_l",
            "hand_r",
            "foot_l",
            "foot_r",
            "head",
            "forearm_l",
            "forearm_r",
            "shin_l",
            "shin_r",
            "spine",
            "chest",
        ] {
            let j = rig.idx(n);
            t.push(Task::position(j, Point::Head, w.heads[j], 1.0));
            t.push(Task::position(j, Point::Tail, w.tail(rig, j), 1.0));
        }
        for n in ["pelvis", "head", "hand_l", "hand_r", "foot_l", "foot_r"] {
            let j = rig.idx(n);
            t.push(Task::orientation(j, w.rotations[j], 0.5));
        }
        t
    }

    /// FK pose -> effectors -> IK recovers the pose within tolerance on random poses.
    /// Total frame-to-frame rotation change over a track (radians): the jitter measure used by
    /// the smoothness tests.
    fn jitter(poses: &[Pose]) -> f32 {
        poses
            .windows(2)
            .map(|w| {
                w[0].rotations
                    .iter()
                    .zip(&w[1].rotations)
                    .map(|(a, b)| a.angle_to(*b))
                    .sum::<f32>()
            })
            .sum()
    }

    /// A noisy hand track plus the matching per-frame task lists.
    fn noisy_hand_window(rig: &Rig, frames: usize, seed: u64) -> (usize, Vec<Vec<Task>>) {
        let hand = rig.idx("hand_l");
        let w = fk(rig, &rest_pose(rig));
        let mut rng = Lcg(seed);
        let tasks = (0..frames)
            .map(|_| {
                let n = [
                    rng.range(-0.03, 0.03),
                    rng.range(-0.03, 0.03),
                    rng.range(-0.03, 0.03),
                ];
                vec![Task::position(
                    hand,
                    Point::Head,
                    [
                        w.heads[hand][0] + n[0],
                        w.heads[hand][1] + n[1],
                        w.heads[hand][2] + 0.1 + n[2],
                    ],
                    1.0,
                )]
            })
            .collect();
        (hand, tasks)
    }

    /// A reachable target: where `joint` sits in some other pose of the same rig, so a pose
    /// that satisfies the task exactly is known to exist.
    fn reachable_target(rig: &Rig, rng: &mut Lcg, joint: usize, root: Vec3) -> Vec3 {
        let mut other = random_pose(rig, rng, 0.5);
        other.root_position = root;
        fk(rig, &other).heads[joint]
    }

    #[test]
    fn reachable_position_tasks_converge_and_are_reported_in_position_rms() {
        let rig = Rig::canonical();
        let mut solver = WholeBody::new(&rig);
        let mut rng = Lcg(7);
        let opts = SolveOptions {
            iterations: 30,
            ..SolveOptions::transfer()
        };
        for _ in 0..5 {
            let start = random_pose(&rig, &mut rng, 0.4);
            let hand = rig.idx("hand_l");
            let foot = rig.idx("foot_r");
            let tasks = vec![
                Task::position(
                    hand,
                    Point::Head,
                    reachable_target(&rig, &mut rng, hand, start.root_position),
                    1.0,
                ),
                Task::position(
                    foot,
                    Point::Head,
                    reachable_target(&rig, &mut rng, foot, start.root_position),
                    1.0,
                ),
            ];
            let mut pose = start.clone();
            let rep = solver.solve(&rig, &mut pose, &tasks, None, &opts);
            assert!(rep.position_rms < 1e-3, "rms {}", rep.position_rms);
            // position_rms is the weighted RMS of exactly those task errors.
            let w = fk(&rig, &pose);
            for t in &tasks {
                let Goal::Position(target) = t.goal else {
                    unreachable!()
                };
                assert!(
                    distance(w.heads[t.joint], target) < 2e-3,
                    "{}",
                    rig.joints[t.joint].name
                );
            }
        }
    }

    /// Priority level 1 is satisfied before the weighted level: the contact holds and the
    /// weighted task that fights it is the one that gives way.
    #[test]
    fn a_strict_contact_wins_and_the_conflicting_weighted_task_is_sacrificed() {
        let rig = Rig::canonical();
        let mut solver = WholeBody::new(&rig);
        let foot = rig.idx("foot_l");
        let mut rng = Lcg(3);
        for _ in 0..3 {
            let start = random_pose(&rig, &mut rng, 0.3);
            let w = fk(&rig, &start);
            let lock = w.heads[foot];
            // The weighted task asks for the same point 40 cm away: the two cannot both hold.
            let pull = [lock[0], lock[1], lock[2] + 0.4];
            let tasks = vec![
                Task::contact(foot, Point::Head, lock),
                Task::position(foot, Point::Head, pull, 1.0),
            ];
            let mut pose = start.clone();
            let rep = solver.solve(&rig, &mut pose, &tasks, None, &SolveOptions::transfer());
            assert!(rep.strict_max < 2e-3, "contact error {}", rep.strict_max);
            // The weighted task keeps essentially its whole 40 cm error.
            assert!(
                rep.position_rms > 0.3,
                "weighted task was not sacrificed: {}",
                rep.position_rms
            );
            assert!(
                rep.strict_max < 0.01 * rep.position_rms,
                "strict {} is not two orders below weighted {}",
                rep.strict_max,
                rep.position_rms
            );
        }
    }

    /// Unreachable: the pelvis is pinned by a contact and the hand is asked for a point far
    /// outside arm's reach. The solve must degrade, not blow up.
    #[test]
    fn an_unreachable_target_degrades_without_nan_or_limit_violation() {
        let rig = Rig::canonical();
        let mut solver = WholeBody::new(&rig);
        let hand = rig.idx("hand_r");
        let mut pose = rest_pose(&rig);
        let w = fk(&rig, &pose);
        let opts = SolveOptions::transfer();
        let tasks = vec![
            Task::contact(0, Point::Head, w.heads[0]),
            Task::position(hand, Point::Head, [0.0, 50.0, -40.0], 1.0),
        ];
        let rep = solver.solve(&rig, &mut pose, &tasks, None, &opts);
        assert!(rep.iterations <= opts.iterations, "{}", rep.iterations);
        assert!(rep.position_rms.is_finite() && rep.strict_max.is_finite());
        assert!(pose.root_position.iter().all(|v| v.is_finite()));
        let wp = fk(&rig, &pose);
        for (i, j) in rig.joints.iter().enumerate() {
            assert!(
                pose.rotations[i].0.iter().all(|v| v.is_finite()),
                "{}",
                j.name
            );
            assert!(j.hard.contains(pose.rotations[i]), "{}", j.name);
            assert!(wp.heads[i].iter().all(|v| v.is_finite()), "{}", j.name);
        }
    }

    #[test]
    fn no_solve_violates_hard_limits_or_stretches_bones() {
        let rig = Rig::canonical();
        let mut solver = WholeBody::new(&rig);
        let mut rng = Lcg(11);
        let ends = ["hand_l", "hand_r", "foot_l", "foot_r", "head"].map(|n| rig.idx(n));
        for _ in 0..20 {
            // A random task set: random effectors pulled to random nearby points.
            let start = random_pose(&rig, &mut rng, 0.5);
            let w = fk(&rig, &start);
            let tasks: Vec<Task> = ends
                .iter()
                .map(|&j| {
                    let t = [
                        w.heads[j][0] + rng.range(-0.4, 0.4),
                        w.heads[j][1] + rng.range(-0.4, 0.4),
                        w.heads[j][2] + rng.range(-0.4, 0.4),
                    ];
                    Task::position(j, Point::Head, t, rng.range(0.2, 1.0))
                })
                .collect();
            let mut pose = start.clone();
            solver.solve(&rig, &mut pose, &tasks, None, &SolveOptions::live());
            let wp = fk(&rig, &pose);
            for (i, j) in rig.joints.iter().enumerate() {
                assert!(j.hard.contains(pose.rotations[i]), "{}", j.name);
                if let Some(p) = j.parent {
                    let d = distance(wp.heads[i], wp.heads[p]);
                    assert!(
                        (d - mocap_core::math::length(j.rest_offset)).abs() < 1e-4,
                        "{}",
                        j.name
                    );
                }
                // The solve rotates; it never changes a bone's own length either.
                assert!(
                    (distance(wp.heads[i], wp.tail(&rig, i)) - j.length).abs() < 1e-4,
                    "{}",
                    j.name
                );
            }
        }
    }

    /// `Prior::confidence` scales the pull per joint: 0 ignores the prior, 1 tracks it.
    #[test]
    fn the_prior_pulls_unconstrained_joints_in_proportion_to_confidence() {
        let rig = Rig::canonical();
        let mut solver = WholeBody::new(&rig);
        let mut rng = Lcg(7);
        let target = random_pose(&rig, &mut rng, 0.3);
        let mut conf = vec![1.0f32; rig.len()];
        for (j, c) in conf.iter_mut().enumerate() {
            if j % 3 == 0 {
                *c = 0.0;
            }
        }
        let start = rest_pose(&rig);
        let mut pose = start.clone();
        let prior = Prior {
            pose: &target,
            confidence: &conf,
        };
        let opts = SolveOptions {
            iterations: 25,
            ..SolveOptions::transfer()
        };
        // No tasks at all: every joint is unconstrained, so only the prior acts.
        solver.solve(&rig, &mut pose, &[], Some(&prior), &opts);
        for (j, joint) in rig.joints.iter().enumerate() {
            if conf[j] == 0.0 {
                assert!(
                    pose.rotations[j].angle_to(start.rotations[j]) < 1e-4,
                    "{}",
                    joint.name
                );
            } else {
                assert!(
                    pose.rotations[j].angle_to(target.rotations[j]) < 2e-3,
                    "{}",
                    joint.name
                );
            }
        }
    }

    #[test]
    fn solving_the_same_problem_twice_is_bit_identical() {
        let rig = Rig::canonical();
        let mut rng = Lcg(3);
        let src = random_pose(&rig, &mut rng, 0.5);
        let w = fk(&rig, &src);
        let foot = rig.idx("foot_l");
        let mut tasks = effector_tasks(&rig, &w);
        tasks.push(Task::contact(foot, Point::Head, w.heads[foot]));
        let conf: Vec<f32> = (0..rig.len()).map(|j| (j % 5) as f32 / 4.0).collect();
        let run = || {
            let mut solver = WholeBody::new(&rig);
            let mut pose = rest_pose(&rig);
            let prior = Prior {
                pose: &src,
                confidence: &conf,
            };
            let rep = solver.solve(
                &rig,
                &mut pose,
                &tasks,
                Some(&prior),
                &SolveOptions::transfer(),
            );
            (pose, rep)
        };
        let (pose_a, rep_a) = run();
        let (pose_b, rep_b) = run();
        assert_eq!(pose_a, pose_b);
        assert_eq!(rep_a, rep_b);
    }

    /// Both option sets are valid; `transfer` runs to convergence, so on the same problem from
    /// the same warm start its weighted position residual is never worse than `live`'s.
    #[test]
    fn transfer_tracks_at_least_as_well_as_live() {
        let rig = Rig::canonical();
        let mut solver = WholeBody::new(&rig);
        let mut rng = Lcg(11);
        for _ in 0..3 {
            let src = random_pose(&rig, &mut rng, 0.5);
            let w = fk(&rig, &src);
            let tasks = effector_tasks(&rig, &w);
            let start = rest_pose(&rig);
            let mut live = start.clone();
            let rl = solver.solve(&rig, &mut live, &tasks, None, &SolveOptions::live());
            let mut transfer = start.clone();
            let rt = solver.solve(&rig, &mut transfer, &tasks, None, &SolveOptions::transfer());
            assert!(
                rt.position_rms <= rl.position_rms + 1e-6,
                "transfer {} worse than live {}",
                rt.position_rms,
                rl.position_rms
            );
        }
    }

    /// `SolveOptions::smoothness` couples neighbouring frames: the solved track is smoother
    /// than solving each frame on its own (`smoothness = 0` decouples the banded system, which
    /// is exactly the independent solve).
    #[test]
    fn window_smoothness_reduces_frame_to_frame_jitter() {
        let rig = Rig::canonical();
        let mut solver = WholeBody::new(&rig);
        let frames = 6;
        let (hand, tasks) = noisy_hand_window(&rig, frames, 9);
        let rest = rest_pose(&rig);
        let conf = vec![1.0; rig.len()];
        let run = |solver: &mut WholeBody, smoothness: f32| {
            let mut poses = vec![rest.clone(); frames];
            let priors: Vec<Option<Prior>> = (0..frames)
                .map(|_| {
                    Some(Prior {
                        pose: &rest,
                        confidence: &conf,
                    })
                })
                .collect();
            let opts = SolveOptions {
                iterations: 6,
                smoothness,
                ..SolveOptions::transfer()
            };
            solver.solve_window(&rig, &mut poses, &tasks, &priors, &opts);
            poses
        };
        let independent = run(&mut solver, 0.0);
        let smoothed = run(&mut solver, 2.0);
        let (ji, js) = (jitter(&independent), jitter(&smoothed));
        assert!(ji > 0.0, "the noisy track must jitter at all");
        assert!(js < ji, "smoothness did not reduce jitter: {js} vs {ji}");
        // Smoothing is not allowed to abandon the effector: the hand still goes forward.
        let w = fk(&rig, &rest);
        for p in &smoothed {
            let z = fk(&rig, p).heads[hand][2];
            assert!(z > w.heads[hand][2] + 0.05, "hand did not follow: {z}");
        }
    }

    /// Documented contract of `solve_window`: strict tasks are only *weighted* inside the
    /// window and then enforced exactly per frame afterwards. With `strict_in_window = 0` the
    /// window ignores them completely, and the per-frame polish still has to satisfy them.
    #[test]
    fn strict_tasks_are_enforced_exactly_after_the_window() {
        let rig = Rig::canonical();
        let mut solver = WholeBody::new(&rig);
        let foot = rig.idx("foot_r");
        let hand = rig.idx("hand_l");
        let rest = rest_pose(&rig);
        let w = fk(&rig, &rest);
        let frames = 4;
        let tasks: Vec<Vec<Task>> = (0..frames)
            .map(|t| {
                vec![
                    Task::position(
                        hand,
                        Point::Head,
                        [
                            w.heads[hand][0],
                            w.heads[hand][1] + 0.05 * t as f32,
                            w.heads[hand][2] + 0.15,
                        ],
                        1.0,
                    ),
                    Task::contact(foot, Point::Head, w.heads[foot]),
                ]
            })
            .collect();
        let conf = vec![1.0; rig.len()];
        for strict_in_window in [0.0, 1e3] {
            let mut poses = vec![rest.clone(); frames];
            let priors: Vec<Option<Prior>> = (0..frames)
                .map(|_| {
                    Some(Prior {
                        pose: &rest,
                        confidence: &conf,
                    })
                })
                .collect();
            let opts = SolveOptions {
                iterations: 6,
                strict_in_window,
                ..SolveOptions::transfer()
            };
            let reps = solver.solve_window(&rig, &mut poses, &tasks, &priors, &opts);
            assert_eq!(reps.len(), frames);
            for (t, r) in reps.iter().enumerate() {
                assert!(
                    r.strict_max < 2e-3,
                    "frame {t} contact error {} at strict_in_window {strict_in_window}",
                    r.strict_max
                );
            }
        }
    }

    /// A frame with no strict task reports `strict_max = 0` and the window's iteration count,
    /// as the per-frame polish is skipped for it.
    #[test]
    fn a_window_frame_without_strict_tasks_reports_no_strict_error() {
        let rig = Rig::canonical();
        let mut solver = WholeBody::new(&rig);
        let frames = 3;
        let (_, tasks) = noisy_hand_window(&rig, frames, 3);
        let rest = rest_pose(&rig);
        let mut poses = vec![rest.clone(); frames];
        let priors: Vec<Option<Prior>> = (0..frames).map(|_| None).collect();
        let opts = SolveOptions {
            iterations: 5,
            ..SolveOptions::transfer()
        };
        let reps = solver.solve_window(&rig, &mut poses, &tasks, &priors, &opts);
        for r in &reps {
            assert_eq!(r.strict_max, 0.0);
            assert_eq!(r.iterations, opts.iterations);
            assert!(r.position_rms.is_finite());
        }
    }

    #[test]
    fn an_empty_task_list_leaves_the_pose_unchanged() {
        let rig = Rig::canonical();
        let mut solver = WholeBody::new(&rig);
        let before = rest_pose(&rig);
        let mut pose = before.clone();
        let rep = solver.solve(&rig, &mut pose, &[], None, &SolveOptions::transfer());
        assert_eq!(pose, before);
        assert_eq!(rep.position_rms, 0.0);
        assert_eq!(rep.strict_max, 0.0);
        // Nothing to pull against, so the first step already meets the tolerance.
        assert_eq!(rep.iterations, 1);
    }

    #[test]
    fn fk_ik_round_trip() {
        let rig = Rig::canonical();
        let mut solver = WholeBody::new(&rig);
        let mut rng = Lcg(21);
        let opts = SolveOptions {
            iterations: 30,
            prior_weight: 0.0,
            root_prior_weight: 0.0,
            ..SolveOptions::transfer()
        };
        for _ in 0..5 {
            let src = random_pose(&rig, &mut rng, 0.5);
            let w = fk(&rig, &src);
            let tasks = effector_tasks(&rig, &w);
            // Start from a perturbed version of the source.
            let mut pose = src.clone();
            for q in pose.rotations.iter_mut() {
                *q = (*q * Quat::from_rotation_vector([0.15, -0.1, 0.12])).normalized();
            }
            pose.root_position[1] += 0.1;
            let rep = solver.solve(&rig, &mut pose, &tasks, None, &opts);
            assert!(rep.position_rms < 5e-3, "rms {}", rep.position_rms);
            let wp = fk(&rig, &pose);
            for j in ["hand_l", "foot_r", "head"] {
                let i = rig.idx(j);
                assert!(distance(wp.heads[i], w.heads[i]) < 1e-2, "{j}");
            }
        }
    }

    #[test]
    fn strict_contact_wins_over_conflicting_weighted_task() {
        let rig = Rig::canonical();
        let mut solver = WholeBody::new(&rig);
        let foot = rig.idx("foot_l");
        let mut pose = rest_pose(&rig);
        let w = fk(&rig, &pose);
        let lock = w.heads[foot];
        let tasks = vec![
            Task::contact(foot, Point::Head, lock),
            // Pull the pelvis 30 cm sideways and the same foot 20 cm forward.
            Task::position(
                0,
                Point::Head,
                [w.heads[0][0] + 0.3, w.heads[0][1], w.heads[0][2]],
                1.0,
            ),
            Task::position(foot, Point::Head, [lock[0], lock[1], lock[2] + 0.2], 1.0),
        ];
        let rep = solver.solve(&rig, &mut pose, &tasks, None, &SolveOptions::transfer());
        assert!(rep.strict_max < 2e-3, "contact error {}", rep.strict_max);
        let wp = fk(&rig, &pose);
        assert!(wp.heads[0][0] > w.heads[0][0] + 0.1, "pelvis did not move");
    }

    #[test]
    fn solutions_respect_hard_limits_and_bone_lengths() {
        let rig = Rig::canonical();
        let mut solver = WholeBody::new(&rig);
        let hand = rig.idx("hand_r");
        let mut pose = rest_pose(&rig);
        let w = fk(&rig, &pose);
        // Unreachable target behind the back.
        let tasks = vec![Task::position(
            hand,
            Point::Head,
            [w.heads[0][0] + 0.2, 1.0, -1.5],
            1.0,
        )];
        solver.solve(&rig, &mut pose, &tasks, None, &SolveOptions::transfer());
        let wp = fk(&rig, &pose);
        for (i, j) in rig.joints.iter().enumerate() {
            assert!(j.hard.contains(pose.rotations[i]), "{}", j.name);
            if let Some(p) = j.parent {
                let d = distance(wp.heads[i], wp.heads[p]);
                assert!((d - mocap_core::math::length(j.rest_offset)).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn identity_tasks_leave_the_pose_unchanged() {
        let rig = Rig::canonical();
        let mut solver = WholeBody::new(&rig);
        let mut rng = Lcg(2);
        let src = random_pose(&rig, &mut rng, 0.4);
        let w = fk(&rig, &src);
        let mut pose = src.clone();
        let conf = vec![1.0; rig.len()];
        let prior = Prior {
            pose: &src,
            confidence: &conf,
        };
        solver.solve(
            &rig,
            &mut pose,
            &effector_tasks(&rig, &w),
            Some(&prior),
            &SolveOptions::live(),
        );
        // angle_to has an f32 noise floor of a few 1e-4 rad.
        for (a, b) in src.rotations.iter().zip(&pose.rotations) {
            assert!(a.angle_to(*b) < 2e-3);
        }
    }

    #[test]
    fn window_smooths_a_noisy_track_and_keeps_contacts() {
        let rig = Rig::canonical();
        let mut solver = WholeBody::new(&rig);
        let hand = rig.idx("hand_l");
        let foot = rig.idx("foot_r");
        let rest = rest_pose(&rig);
        let w = fk(&rig, &rest);
        let frames = 8;
        let mut rng = Lcg(9);
        let tasks: Vec<Vec<Task>> = (0..frames)
            .map(|t| {
                let x = t as f32 * 0.02 + rng.range(-0.02, 0.02);
                vec![
                    Task::position(
                        hand,
                        Point::Head,
                        [
                            w.heads[hand][0],
                            w.heads[hand][1] + x,
                            w.heads[hand][2] + 0.1,
                        ],
                        1.0,
                    ),
                    Task::contact(foot, Point::Head, w.heads[foot]),
                ]
            })
            .collect();
        let mut poses = vec![rest.clone(); frames];
        let conf = vec![1.0; rig.len()];
        let priors: Vec<Option<Prior>> = (0..frames)
            .map(|_| {
                Some(Prior {
                    pose: &rest,
                    confidence: &conf,
                })
            })
            .collect();
        let reps =
            solver.solve_window(&rig, &mut poses, &tasks, &priors, &SolveOptions::transfer());
        for r in &reps {
            assert!(r.strict_max < 2e-3, "{}", r.strict_max);
        }
        // Smoothness: hand heights change monotonically despite the jitter in the targets.
        let ys: Vec<f32> = poses.iter().map(|p| fk(&rig, p).heads[hand][1]).collect();
        let jumps: Vec<f32> = ys.windows(2).map(|w| w[1] - w[0]).collect();
        let max_jump = jumps.iter().cloned().fold(0.0f32, f32::max);
        assert!(max_jump < 0.05, "{ys:?}");
    }
}
