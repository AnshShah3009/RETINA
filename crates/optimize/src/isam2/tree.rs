//! The factorised normal equations of [`Isam2Solver`](super::Isam2Solver), kept so that
//! a change touches only a part of them.
//!
//! Variables are eliminated one after another. Each leaves a [`Node`]: how it follows from
//! the variables it is connected to, and what it says about them (its Schur complement).
//! The first of these to be eliminated is its parent. When a factor changes, only its
//! variables and their ancestors have to be eliminated again; the subtrees below hand in
//! the Schur complements they had. This is the Bayes tree of iSAM2 (Kaess et al., IJRR
//! 2012) with one variable per clique.

use crate::factor_graph::Key;
use nalgebra::{DMatrix, DVector};
use std::collections::{BTreeSet, HashMap};

/// Share of the diagonal of `H` that is added to it, the later ones when rounding makes
/// the first fail. It decides where the solution lies along directions that no factor
/// determines, such as the origin of a chain without a prior.
///
/// The first is a compromise. The shares of a long chain add up, and at 1e-10 they hide a
/// prior that is 10000 times weaker than each step. At 1e-12 the rounding errors, 1e-16,
/// move a chain without a prior so far in each iteration that it never converges.
const DAMPING: [f64; 3] = [1e-11, 1e-8, 1e-4];

/// A factor's part of `H` and `b` in `H δ = b`, for its variables in order.
pub struct Linear {
    /// The variables and how many rows each has.
    pub keys: Vec<(Key, usize)>,
    pub h: DMatrix<f64>,
    pub b: DVector<f64>,
}

struct Node {
    children: Vec<Key>,
    parent: Option<Key>,
    /// The variables it is connected to and that are eliminated later.
    separator: Vec<(Key, usize)>,
    /// `L`, `W` and `y` of `L' δ = y - W δ_separator`.
    l: DMatrix<f64>,
    w: DMatrix<f64>,
    y: DVector<f64>,
    /// What it adds to `H` (lower triangle) and `b` of its separator.
    schur: (DMatrix<f64>, DVector<f64>),
}

#[derive(Default)]
pub struct EliminationTree {
    nodes: HashMap<Key, Node>,
}

impl EliminationTree {
    pub fn contains(&self, key: &Key) -> bool {
        self.nodes.contains_key(key)
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn clear(&mut self) {
        self.nodes.clear();
    }

    /// Eliminates again whatever a change at the variables `seeds` spoils, and returns it
    /// in order of elimination. `seeds` must hold all variables of all changed factors, with
    /// their dimensions. Those in `last` go to the end, where the next change is cheap.
    ///
    /// The tree is empty after an error.
    pub fn eliminate(
        &mut self,
        seeds: &[(Key, usize)],
        last: &BTreeSet<Key>,
        factors_of: &HashMap<Key, Vec<usize>>,
        linear: &[Option<Linear>],
    ) -> Result<Vec<Key>, String> {
        let (affected, orphans) = self.detach(seeds);
        let index = |key: &Key| affected.binary_search_by_key(key, |a| a.0).ok();
        // A factor that also has a variable outside belongs to that one, which stays.
        let factors: BTreeSet<usize> = affected
            .iter()
            .flat_map(|(k, _)| factors_of.get(k).into_iter().flatten().copied())
            .filter(|&f| {
                let keys = linear[f].as_ref().map(|l| &l.keys);
                keys.is_some_and(|keys| keys.iter().all(|(k, _)| index(k).is_some()))
            })
            .collect();
        let cliques = factors
            .iter()
            .filter_map(|&f| linear[f].as_ref().map(|l| &l.keys))
            .chain(orphans.iter().map(|k| &self.nodes[k].separator))
            .map(|keys| keys.iter().filter_map(|(k, _)| index(k)).collect());
        let is_last: Vec<bool> = affected.iter().map(|(k, _)| last.contains(k)).collect();
        let order = order(cliques.collect(), &is_last);
        let mut position = vec![0; order.len()];
        for (p, (i, _)) in order.iter().enumerate() {
            position[*i] = p;
        }
        // Of some connected variables, the one that is eliminated first.
        let first = |keys: &[(Key, usize)]| {
            let known = keys.iter().filter_map(|(k, _)| index(k));
            known.min_by_key(|&i| position[i])
        };

        let mut factors_at = vec![Vec::new(); affected.len()];
        for f in factors {
            if let Some(i) = linear[f].as_ref().and_then(|l| first(&l.keys)) {
                factors_at[i].push(f);
            }
        }
        let mut children_at = vec![Vec::new(); affected.len()];
        for orphan in orphans {
            if let Some(i) = first(&self.nodes[&orphan].separator) {
                children_at[i].push(orphan);
                let node = self.nodes.get_mut(&orphan).expect("an orphan is a node");
                node.parent = Some(affected[i].0);
            }
        }

        let mut done = Vec::with_capacity(order.len());
        for (i, separator) in order {
            let (key, dim) = affected[i];
            let mut variables = vec![(key, dim)];
            variables.extend(separator.into_iter().map(|s| affected[s]));
            let mut front = Front::new(&variables);
            for &f in &factors_at[i] {
                if let Some(l) = &linear[f] {
                    front.add(&l.keys, &l.h, &l.b);
                }
            }
            for child in &children_at[i] {
                let child = &self.nodes[child];
                front.add(&child.separator, &child.schur.0, &child.schur.1);
            }
            let scale = diagonal(key, dim, factors_of, linear);
            let Some((l, w, y, schur)) = front.eliminate(&scale) else {
                self.clear();
                return Err("Cholesky decomposition failed".to_string());
            };
            let separator = variables.split_off(1);
            let parent = first(&separator);
            if let Some(parent) = parent {
                children_at[parent].push(key);
            }
            let node = Node {
                children: std::mem::take(&mut children_at[i]),
                parent: parent.map(|p| affected[p].0),
                separator,
                l,
                w,
                y,
                schur,
            };
            self.nodes.insert(key, node);
            done.push(key);
        }
        Ok(done)
    }

    /// Takes the seeds and their ancestors out of the tree. Returns them sorted, and the
    /// roots of the subtrees that are left without a parent.
    fn detach(&mut self, seeds: &[(Key, usize)]) -> (Vec<(Key, usize)>, Vec<Key>) {
        let mut affected: HashMap<Key, usize> = HashMap::new();
        for &(key, dim) in seeds {
            affected.insert(key, dim);
            let mut next = self.nodes.get(&key).and_then(|n| n.parent);
            // The ancestors of any key in `affected` are in it too.
            while let Some(key) = next.filter(|k| !affected.contains_key(k)) {
                let node = &self.nodes[&key];
                affected.insert(key, node.l.nrows());
                next = node.parent;
            }
        }
        let mut affected: Vec<_> = affected.into_iter().collect();
        affected.sort_unstable_by_key(|a| a.0);
        let mut orphans = Vec::new();
        for (key, _) in &affected {
            if let Some(node) = self.nodes.remove(key) {
                orphans.extend(node.children);
            }
        }
        orphans.retain(|k| self.nodes.contains_key(k));
        orphans.sort_unstable();
        (affected, orphans)
    }

    /// Solves for `delta` from the last variable to the first, and returns the variables
    /// where it changed by more than `tolerance`. Below `done`, the variables that were
    /// just eliminated, it only follows such changes.
    pub fn solve(
        &self,
        done: &[Key],
        delta: &mut HashMap<Key, DVector<f64>>,
        tolerance: f64,
    ) -> Vec<Key> {
        let done: BTreeSet<Key> = done.iter().copied().collect();
        let roots = done.iter().filter(|k| self.nodes[k].parent.is_none());
        let mut open: Vec<Key> = roots.copied().collect();
        let mut changed = BTreeSet::new();
        while let Some(key) = open.pop() {
            let node = &self.nodes[&key];
            if !done.contains(&key) && !node.separator.iter().any(|(k, _)| changed.contains(k)) {
                continue;
            }
            let mut solution = node.y.clone();
            let mut column = 0;
            for (k, dim) in &node.separator {
                solution.gemv(-1.0, &node.w.columns(column, *dim), &delta[k], 1.0);
                column += dim;
            }
            node.l.tr_solve_lower_triangular_mut(&mut solution);
            let old = delta.get(&key).filter(|old| old.len() == solution.len());
            if old.is_none_or(|old| (old - &solution).amax() > tolerance) {
                delta.insert(key, solution);
                changed.insert(key);
            }
            open.extend(&node.children);
        }
        changed.into_iter().collect()
    }
}

/// Diagonal of the whole `H` for one variable, before any elimination.
fn diagonal(
    key: Key,
    dim: usize,
    factors_of: &HashMap<Key, Vec<usize>>,
    linear: &[Option<Linear>],
) -> DVector<f64> {
    let mut out = DVector::zeros(dim);
    for &f in factors_of.get(&key).into_iter().flatten() {
        let Some(l) = &linear[f] else { continue };
        let mut row = 0;
        for &(k, dim) in &l.keys {
            if k == key {
                for i in 0..dim {
                    out[i] += l.h[(row + i, row + i)];
                }
            }
            row += dim;
        }
    }
    out
}

/// An order of elimination with little fill: always the variable with the fewest
/// neighbours, but those that are `last` after all others. With each comes the set of
/// neighbours it has at that point. `cliques` are the variables that depend on each other.
fn order(cliques: Vec<Vec<usize>>, last: &[bool]) -> Vec<(usize, BTreeSet<usize>)> {
    let mut neighbours = vec![BTreeSet::new(); last.len()];
    for clique in &cliques {
        for &i in clique {
            neighbours[i].extend(clique.iter().copied().filter(|&j| j != i));
        }
    }
    let entry = |i: usize, set: &BTreeSet<usize>| (last[i], set.len(), i);
    let sets = neighbours.iter().enumerate();
    let mut queue: BTreeSet<_> = sets.map(|(i, set)| entry(i, set)).collect();
    let mut out = Vec::with_capacity(last.len());
    while let Some((_, _, i)) = queue.pop_first() {
        let separator = std::mem::take(&mut neighbours[i]);
        for &j in &separator {
            queue.remove(&entry(j, &neighbours[j]));
            neighbours[j].remove(&i);
            neighbours[j].extend(separator.iter().copied().filter(|&k| k != j));
            queue.insert(entry(j, &neighbours[j]));
        }
        out.push((i, separator));
    }
    out
}

/// `H` and `b` of one variable and its separator, from everything that is eliminated in
/// this step. Only the lower triangle of `H` is used.
struct Front {
    rows: HashMap<Key, usize>,
    dim: usize,
    h: DMatrix<f64>,
    b: DVector<f64>,
}

/// `L`, `W`, `y` and the Schur complement of a [`Node`].
type Eliminated = (
    DMatrix<f64>,
    DMatrix<f64>,
    DVector<f64>,
    (DMatrix<f64>, DVector<f64>),
);

impl Front {
    /// The first variable is the one to eliminate.
    fn new(variables: &[(Key, usize)]) -> Self {
        let mut size = 0;
        let mut rows = HashMap::with_capacity(variables.len());
        for &(key, dim) in variables {
            rows.insert(key, size);
            size += dim;
        }
        Self {
            rows,
            dim: variables[0].1,
            h: DMatrix::zeros(size, size),
            b: DVector::zeros(size),
        }
    }

    /// Adds a symmetric matrix, of which it reads the lower triangle, and its right side.
    fn add(&mut self, keys: &[(Key, usize)], h: &DMatrix<f64>, b: &DVector<f64>) {
        let rows: Vec<usize> = keys
            .iter()
            .flat_map(|(k, dim)| (0..*dim).map(|i| self.rows[k] + i))
            .collect();
        for (c, &col) in rows.iter().enumerate() {
            self.b[col] += b[c];
            for (r, &row) in rows.iter().enumerate().skip(c) {
                // A factor that names a variable twice has both halves on the diagonal.
                let both = if r != c && row == col { 2.0 } else { 1.0 };
                self.h[(row.max(col), row.min(col))] += both * h[(r, c)];
            }
        }
    }

    /// `None` when `H` is not finite or not positive definite even with damping.
    fn eliminate(self, scale: &DVector<f64>) -> Option<Eliminated> {
        let (d, rest) = (self.dim, self.b.len() - self.dim);
        let l = DAMPING.iter().find_map(|damping| {
            let mut own = self.h.view((0, 0), (d, d)).into_owned();
            for i in 0..d {
                // A variable without any factor stays where it is.
                own[(i, i)] += if scale[i] > 0.0 {
                    damping * scale[i]
                } else {
                    1.0
                };
            }
            let l = own.cholesky()?.unpack();
            l.iter().all(|v| v.is_finite()).then_some(l)
        })?;
        let mut w = self.h.view((d, 0), (rest, d)).transpose();
        let mut y = self.b.rows(0, d).into_owned();
        if !(l.solve_lower_triangular_mut(&mut w) && l.solve_lower_triangular_mut(&mut y)) {
            return None;
        }
        if !y.iter().chain(w.iter()).all(|v| v.is_finite()) {
            return None;
        }
        let mut h = self.h.view((d, d), (rest, rest)).into_owned();
        let mut b = self.b.rows(d, rest).into_owned();
        h.gemm_tr(-1.0, &w, &w, 1.0);
        b.gemv_tr(-1.0, &w, &y, 1.0);
        Some((l, w, y, (h, b)))
    }
}
