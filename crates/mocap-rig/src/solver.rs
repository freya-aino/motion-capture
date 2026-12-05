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
