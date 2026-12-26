//! Minimum cut of a pixel grid with 8-neighbour links.
//!
//! The maximum flow is found by the augmenting-path algorithm of Boykov and
//! Kolmogorov, "An Experimental Comparison of Min-Cut/Max-Flow Algorithms for
//! Energy Minimization in Vision" (2004): a search tree grows from each
//! terminal, a path is saturated where the trees meet, and what the
//! saturation cuts off is adopted by another parent or set free.

use std::collections::VecDeque;

/// Links of a pixel, by [`STEPS`].
pub(crate) type Links = [f32; 8];

/// `(dx, dy)` of the neighbours. The opposite of `STEPS[d]` is
/// `STEPS[opposite(d)]`.
pub(crate) const STEPS: [(isize, isize); 8] = [
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
];

fn opposite(direction: usize) -> usize {
    direction ^ 4
}

/// The pixels on the source side of the minimum cut, row-major.
///
/// `links[i][d]` is the cost of separating pixel `i` from its neighbour in
/// direction `d`; it has to equal the link back, and to be 0 where the
/// neighbour lies outside the image. A positive `terminals[i]` is the cost of
/// putting the pixel on the sink side, a negative one minus the cost of
/// putting it on the source side. Among equal cuts, the one with the smallest
/// source side is taken.
pub(crate) fn source_side(width: usize, links: &[Links], terminals: &[f32]) -> Vec<bool> {
    let mut search = Search::new(width, links, terminals);
    while let Some((node, direction)) = search.grow() {
        search.augment(node, direction);
        search.adopt();
    }
    let stride = width + 2;
    search
        .nodes
        .chunks(stride)
        .skip(1)
        .take(links.len() / width.max(1))
        .flat_map(|row| &row[1..=width])
        .map(|node| node.parent != Parent::None && !node.sink)
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Parent {
    /// In no tree.
    None,
    /// Cut off from its tree, to be adopted.
    Orphan,
    Terminal,
    /// The neighbour in this direction.
    Step(u8),
}

#[derive(Clone, Copy)]
struct Node {
    /// What is left of the link to the terminal: to the source if positive,
    /// to the sink if negative.
    terminal: f32,
    parent: Parent,
    /// Which tree the node is in, if it has a parent.
    sink: bool,
    queued: bool,
    /// Links up to the terminal, valid at the time `stamp`.
    distance: u32,
    stamp: u32,
}

/// The grid with a frame of unconnected nodes, so that every step from a
/// pixel leads to a node.
struct Search {
    steps: [isize; 8],
    /// `residual[v][d]` is what can still flow from `v` in direction `d`.
    residual: Vec<Links>,
    nodes: Vec<Node>,
    active: VecDeque<usize>,
    orphans: VecDeque<usize>,
    time: u32,
}

impl Search {
    fn new(width: usize, links: &[Links], terminals: &[f32]) -> Self {
        let stride = width + 2;
        let height = links.len() / width.max(1);
        let free = Node {
            terminal: 0.0,
            parent: Parent::None,
            sink: false,
            queued: false,
            distance: 0,
            stamp: 0,
        };
        let mut search = Search {
            steps: STEPS.map(|(dx, dy)| dy * stride as isize + dx),
            residual: vec![[0.0; 8]; stride * (height + 2)],
            nodes: vec![free; stride * (height + 2)],
            active: VecDeque::new(),
            orphans: VecDeque::new(),
            time: 0,
        };
        for (i, (link, &terminal)) in links.iter().zip(terminals).enumerate() {
            let v = (i / width + 1) * stride + i % width + 1;
            search.residual[v] = *link;
            // More than the links can carry decides nothing, and would only
            // swallow small flows in rounding.
            let bound = link.iter().sum::<f32>() + 1.0;
            let terminal = terminal.clamp(-bound, bound);
            if terminal != 0.0 {
                let node = &mut search.nodes[v];
                node.terminal = terminal;
                node.parent = Parent::Terminal;
                node.sink = terminal < 0.0;
                node.distance = 1;
                search.activate(v);
            }
        }
        search
    }

    fn step(&self, v: usize, direction: usize) -> usize {
        v.wrapping_add_signed(self.steps[direction])
    }

    fn activate(&mut self, v: usize) {
        if !self.nodes[v].queued {
            self.nodes[v].queued = true;
            self.active.push_back(v);
        }
    }

    /// What can flow between `v` and its neighbour `u` in `direction`, away
    /// from the terminal of the tree `v` is in.
    fn outward(&self, v: usize, u: usize, direction: usize) -> f32 {
        if self.nodes[v].sink {
            self.residual[u][opposite(direction)]
        } else {
            self.residual[v][direction]
        }
    }

    /// Grow the trees until they touch: the node of the source tree and the
    /// direction of its neighbour in the sink tree.
    fn grow(&mut self) -> Option<(usize, usize)> {
        while let Some(&v) = self.active.front() {
            let node = self.nodes[v];
            if node.parent != Parent::None {
                for direction in 0..8 {
                    let u = self.step(v, direction);
                    if self.outward(v, u, direction) <= 0.0 {
                        continue;
                    }
                    let other = self.nodes[u];
                    if other.parent != Parent::None && other.sink != node.sink {
                        return Some(if node.sink {
                            (u, opposite(direction))
                        } else {
                            (v, direction)
                        });
                    }
                    let free = other.parent == Parent::None;
                    // A shorter way to the terminal is taken as well.
                    if free || (other.stamp <= node.stamp && other.distance > node.distance + 1) {
                        let other = &mut self.nodes[u];
                        other.parent = Parent::Step(opposite(direction) as u8);
                        other.sink = node.sink;
                        other.stamp = node.stamp;
                        other.distance = node.distance + 1;
                    }
                    if free {
                        self.activate(u);
                    }
                }
            }
            self.active.pop_front();
            self.nodes[v].queued = false;
        }
        None
    }

    /// Send as much as possible along the path through the link from `node`
    /// in `direction`.
    fn augment(&mut self, node: usize, direction: usize) {
        let ends = [node, self.step(node, direction)];
        let mut flow = self.residual[node][direction];
        for mut v in ends {
            while let Parent::Step(up) = self.nodes[v].parent {
                let u = self.step(v, up as usize);
                flow = flow.min(self.inward(v, u, up as usize));
                v = u;
            }
            flow = flow.min(self.nodes[v].terminal.abs());
        }
        self.residual[node][direction] -= flow;
        self.residual[ends[1]][opposite(direction)] += flow;
        for mut v in ends {
            while let Parent::Step(up) = self.nodes[v].parent {
                let (up, sink) = (up as usize, self.nodes[v].sink);
                let u = self.step(v, up);
                let sign = if sink { -1.0 } else { 1.0 };
                self.residual[v][up] += sign * flow;
                self.residual[u][opposite(up)] -= sign * flow;
                if self.inward(v, u, up) <= 0.0 {
                    self.orphan(v);
                }
                v = u;
            }
            let terminal = &mut self.nodes[v].terminal;
            *terminal -= flow.copysign(*terminal);
            if *terminal == 0.0 {
                self.orphan(v);
            }
        }
    }

    /// What can flow between `v` and its neighbour `u` in `direction`,
    /// towards `v` in the source tree and away from it in the sink tree.
    fn inward(&self, v: usize, u: usize, direction: usize) -> f32 {
        if self.nodes[v].sink {
            self.residual[v][direction]
        } else {
            self.residual[u][opposite(direction)]
        }
    }

    fn orphan(&mut self, v: usize) {
        self.nodes[v].parent = Parent::Orphan;
        self.orphans.push_back(v);
    }

    /// Find new parents for the orphans, or set them free.
    fn adopt(&mut self) {
        self.time += 1;
        while let Some(v) = self.orphans.pop_front() {
            let sink = self.nodes[v].sink;
            let mut best: Option<(u32, usize)> = None;
            for direction in 0..8 {
                let u = self.step(v, direction);
                if self.nodes[u].sink == sink
                    && self.inward(v, u, direction) > 0.0
                    && let Some(distance) = self.distance(u)
                    && best.is_none_or(|(least, _)| distance < least)
                {
                    best = Some((distance, direction));
                }
            }
            if let Some((distance, direction)) = best {
                let node = &mut self.nodes[v];
                node.parent = Parent::Step(direction as u8);
                node.stamp = self.time;
                node.distance = distance + 1;
                continue;
            }
            for direction in 0..8 {
                let u = self.step(v, direction);
                let other = self.nodes[u];
                if other.sink != sink || other.parent == Parent::None {
                    continue;
                }
                if self.inward(v, u, direction) > 0.0 {
                    self.activate(u);
                }
                if other.parent == Parent::Step(opposite(direction) as u8) {
                    self.orphan(u);
                }
            }
            self.nodes[v].parent = Parent::None;
            self.nodes[v].stamp = 0;
        }
    }

    /// Links from `u` up to the terminal, or `None` if it hangs on an orphan
    /// or is in no tree. The nodes on the way remember the answer.
    fn distance(&mut self, u: usize) -> Option<u32> {
        let mut links = 0;
        let mut v = u;
        let total = loop {
            let node = &mut self.nodes[v];
            if node.stamp == self.time && node.parent != Parent::None {
                if node.parent == Parent::Orphan {
                    return None;
                }
                break links + node.distance;
            }
            match node.parent {
                Parent::Terminal => {
                    node.stamp = self.time;
                    node.distance = 1;
                    break links + 1;
                }
                Parent::Step(up) => {
                    links += 1;
                    v = self.step(v, up as usize);
                }
                Parent::Orphan | Parent::None => return None,
            }
        };
        let (mut v, mut left) = (u, total);
        while self.nodes[v].stamp != self.time {
            self.nodes[v].stamp = self.time;
            self.nodes[v].distance = left;
            left -= 1;
            let Parent::Step(up) = self.nodes[v].parent else {
                break;
            };
            v = self.step(v, up as usize);
        }
        Some(total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random(state: &mut u32, below: u32) -> u32 {
        *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (*state >> 8) % below
    }

    /// Whole-numbered costs, so that sums are exact and ties occur.
    fn random_grid(width: usize, height: usize, state: &mut u32) -> (Vec<Links>, Vec<f32>) {
        let mut links = vec![[0.0; 8]; width * height];
        for v in 0..links.len() {
            for (d, (dx, dy)) in STEPS.into_iter().enumerate().take(4) {
                let x = (v % width).wrapping_add_signed(dx);
                let y = (v / width).wrapping_add_signed(dy);
                if x < width && y < height {
                    let cost = random(state, 8) as f32;
                    links[v][d] = cost;
                    links[y * width + x][opposite(d)] = cost;
                }
            }
        }
        let terminals = (0..links.len())
            .map(|_| random(state, 41) as f32 - 20.0)
            .collect();
        (links, terminals)
    }

    fn cost(width: usize, links: &[Links], terminals: &[f32], source: &[bool]) -> f32 {
        let mut total = 0.0;
        for v in 0..links.len() {
            if source[v] != (terminals[v] > 0.0) {
                total += terminals[v].abs();
            }
            for (d, (dx, dy)) in STEPS.into_iter().enumerate().take(4) {
                if links[v][d] > 0.0 {
                    let u = v.wrapping_add_signed(dy * width as isize + dx);
                    if source[v] != source[u] {
                        total += links[v][d];
                    }
                }
            }
        }
        total
    }

    /// Against every one of the cuts.
    #[test]
    fn no_cut_of_a_small_grid_is_cheaper() {
        let mut state = 1;
        for round in 0..150 {
            let (width, height) = [(4, 3), (3, 4), (12, 1), (1, 12), (6, 2)][round % 5];
            let (links, terminals) = random_grid(width, height, &mut state);
            let least = (0u32..1 << 12)
                .map(|cut| {
                    let source: Vec<bool> = (0..12).map(|v| cut >> v & 1 == 1).collect();
                    cost(width, &links, &terminals, &source)
                })
                .fold(f32::INFINITY, f32::min);
            let source = source_side(width, &links, &terminals);
            assert_eq!(cost(width, &links, &terminals, &source), least);
        }
    }

    /// On a larger grid, against the maximum flow of a plain
    /// breadth-first-search implementation (Edmonds and Karp).
    #[test]
    fn the_cut_of_a_larger_grid_equals_the_maximum_flow() {
        let mut state = 7;
        for (width, height) in [(17, 13), (30, 5), (9, 24)] {
            let (links, terminals) = random_grid(width, height, &mut state);
            let source = source_side(width, &links, &terminals);
            let flow = plain_maximum_flow(width, &links, &terminals);
            assert_eq!(cost(width, &links, &terminals, &source), flow);
        }
    }

    fn plain_maximum_flow(width: usize, links: &[Links], terminals: &[f32]) -> f32 {
        let (mut residual, mut terminals) = (links.to_vec(), terminals.to_vec());
        let mut total = 0.0;
        loop {
            // The direction each node was reached in; 8 from the source.
            let mut from = vec![usize::MAX; links.len()];
            let mut queue: VecDeque<usize> =
                (0..links.len()).filter(|&v| terminals[v] > 0.0).collect();
            queue.iter().for_each(|&v| from[v] = 8);
            let step = |v: usize, d: usize| {
                v.wrapping_add_signed(STEPS[d].1 * width as isize + STEPS[d].0)
            };
            let mut end = None;
            while let Some(v) = queue.pop_front() {
                if terminals[v] < 0.0 {
                    end = Some(v);
                    break;
                }
                for d in 0..8 {
                    if residual[v][d] > 0.0 && from[step(v, d)] == usize::MAX {
                        from[step(v, d)] = d;
                        queue.push_back(step(v, d));
                    }
                }
            }
            let Some(end) = end else { return total };
            let mut path = Vec::new();
            let mut v = end;
            while from[v] != 8 {
                let d = from[v];
                v = step(v, opposite(d));
                path.push((v, d));
            }
            let flow = path
                .iter()
                .map(|&(v, d)| residual[v][d])
                .fold(terminals[v].min(-terminals[end]), f32::min);
            for (v, d) in path {
                residual[v][d] -= flow;
                residual[step(v, d)][opposite(d)] += flow;
            }
            terminals[v] -= flow;
            terminals[end] += flow;
            total += flow;
        }
    }
}
