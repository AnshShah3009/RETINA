//! Which image shows which pixel of the panorama.

use std::collections::VecDeque;

use super::SeamFinder;
use super::projection::{Rect, Warped};

/// Marks a pixel that no image covers.
pub(super) const NOBODY: u16 = u16::MAX;

/// The cost of a seam where the images do not differ, in grey levels: seams
/// are short in flat areas.
const LENGTH_COST: f32 = 1.0;

/// The cost of taking a pixel from the border of an image, in grey levels:
/// lenses are darker, softer and less exact there.
const BORDER_COST: f32 = 0.2;

/// Capacities are whole numbers, so that the search for a cut ends.
const UNITS: f32 = 16.0;

/// A choice of one image for every pixel of `rect`.
#[derive(Debug)]
pub(super) struct Labels {
    pub rect: Rect,
    /// Size of the images that the seams were found in, relative to the full
    /// ones.
    pub scale: f64,
    /// Indices into the list of images, or [`NOBODY`].
    pub labels: Vec<u16>,
}

/// Assigns every pixel that an image covers to one of the images.
pub(super) fn find_seams(images: &[Warped], scale: f64, finder: SeamFinder) -> Labels {
    let rect = images
        .iter()
        .map(|image| image.rect)
        .reduce(|a, b| a.union(&b))
        .unwrap_or(Rect {
            x: 0,
            y: 0,
            w: 0,
            h: 0,
        });
    let size = rect.w * rect.h;
    let mut composite = Composite {
        labels: vec![NOBODY; size],
        rgb: vec![[0.0; 3]; size],
        inside: vec![0.0; size],
        rect,
    };
    // The image with the largest overlap comes next: its seam has the most to
    // go by. The first one is the one that overlaps the others most.
    let mut left: Vec<usize> = (0..images.len()).collect();
    let shared = |i: usize| -> usize {
        let others = images.iter().map(|o| images[i].rect.intersection(&o.rect));
        others.map(|r| r.w * r.h).sum()
    };
    while !left.is_empty() {
        let first = left.len() == images.len();
        let score = |&i: &usize| {
            if first {
                shared(i)
            } else {
                composite.overlap(&images[i])
            }
        };
        let scores: Vec<usize> = left.iter().map(score).collect();
        // Ties keep the first.
        let best = (0..left.len()).rev().max_by_key(|&at| scores[at]);
        let index = left.remove(best.unwrap_or(0));
        composite.add(index as u16, &images[index], finder);
    }
    Labels {
        rect,
        scale,
        labels: composite.labels,
    }
}

/// The panorama as far as it is put together.
struct Composite {
    rect: Rect,
    labels: Vec<u16>,
    rgb: Vec<[f32; 3]>,
    inside: Vec<f32>,
}

impl Composite {
    /// Index of the first pixel of row `row` of `image`.
    fn offset(&self, image: &Warped, row: usize) -> usize {
        let y = (image.rect.y - self.rect.y) as usize + row;
        y * self.rect.w + (image.rect.x - self.rect.x) as usize
    }

    fn overlap(&self, image: &Warped) -> usize {
        (0..image.rect.h)
            .map(|row| {
                let mine = &self.labels[self.offset(image, row)..][..image.rect.w];
                let its = &image.inside[row * image.rect.w..][..image.rect.w];
                let both = mine.iter().zip(its);
                both.filter(|(l, i)| **l != NOBODY && **i > 0.0).count()
            })
            .sum()
    }

    fn add(&mut self, index: u16, image: &Warped, finder: SeamFinder) {
        let Rect { w, h, .. } = image.rect;
        let pixels = image.rgb.as_chunks::<3>().0;
        let takes: Vec<bool> = match finder {
            SeamFinder::Voronoi => (0..w * h)
                .map(|i| image.inside[i] > self.inside[self.offset(image, i / w) + i % w])
                .collect(),
            SeamFinder::GraphCut => self.cut(image),
        };
        for row in 0..h {
            let start = self.offset(image, row);
            for x in 0..w {
                let (from, to) = (row * w + x, start + x);
                if takes[from] {
                    self.labels[to] = index;
                    self.rgb[to] = pixels[from];
                    self.inside[to] = image.inside[from];
                }
            }
        }
    }

    /// Where the new image replaces or extends the composite: on its side of
    /// the seam with the smallest sum of differences.
    fn cut(&self, image: &Warped) -> Vec<bool> {
        let Rect { w, h, .. } = image.rect;
        let pixels = image.rgb.as_chunks::<3>().0;
        let new = |i: usize| image.inside[i] > 0.0;
        // The composite in the frame of the image.
        let place = |i: usize| self.offset(image, i / w) + i % w;
        let old = |i: usize| self.labels[place(i)] != NOBODY;
        let difference: Vec<f32> = (0..w * h)
            .map(|i| {
                if !(new(i) && old(i)) {
                    return 0.0;
                }
                let (a, b) = (pixels[i], self.rgb[place(i)]);
                (0..3).map(|c| (a[c] - b[c]).powi(2)).sum::<f32>().sqrt()
            })
            .collect();
        let units = |cost: f32| (cost * UNITS).round() as i32;

        let mut graph = GridCut::new(w, h);
        for i in 0..w * h {
            if !(new(i) && old(i)) {
                continue;
            }
            let mut pull = units(BORDER_COST * (1.0 - image.inside[i]))
                - units(BORDER_COST * (1.0 - self.inside[place(i)]));
            let next = [(i % w + 1 < w, i + 1, 0), (i / w + 1 < h, i + w, 2)];
            for (exists, j, direction) in next {
                if exists && new(j) && old(j) {
                    let cost = units(difference[i] + difference[j] + LENGTH_COST);
                    graph.connect(i, direction, cost);
                }
            }
            // A pixel next to one that only one of them covers is tied to it.
            // The composite goes on beyond the rectangle of the image.
            let cost = units(2.0 * difference[i] + LENGTH_COST);
            let at = place(i);
            let (x, y) = (at % self.rect.w, at / self.rect.w);
            let around = [
                (i % w + 1 < w, 1, x + 1 < self.rect.w, 1),
                (i % w > 0, -1, x > 0, -1),
                (
                    i / w + 1 < h,
                    w as isize,
                    y + 1 < self.rect.h,
                    self.rect.w as isize,
                ),
                (i / w > 0, -(w as isize), y > 0, -(self.rect.w as isize)),
            ];
            for (in_image, step, in_composite, stride) in around {
                let new = in_image && new(i.wrapping_add_signed(step));
                let old = in_composite && self.labels[at.wrapping_add_signed(stride)] != NOBODY;
                match (new, old) {
                    (true, false) => pull -= cost,
                    (false, true) => pull += cost,
                    _ => {}
                }
            }
            graph.pull(i, pull);
        }
        graph.solve();
        (0..w * h)
            .map(|i| new(i) && (!old(i) || graph.is_sink(i)))
            .collect()
    }
}

/// The minimum cut of a grid with four neighbours, by the algorithm of Boykov
/// and Kolmogorov ("An experimental comparison of min-cut/max-flow algorithms
/// for energy minimization in vision", 2004): two trees grow from the source
/// and the sink, and are repaired after each path found instead of rebuilt.
struct GridCut {
    w: usize,
    h: usize,
    /// What each edge can still carry: right, left, down, up.
    capacity: Vec<[i32; 4]>,
    /// What can still come from the source, or go to the sink if negative.
    terminal: Vec<i32>,
    /// Direction of the parent in the tree, or one of the marks below.
    parent: Vec<u8>,
    in_sink_tree: Vec<bool>,
    /// Distance to the terminal, valid for the round in `stamp`.
    distance: Vec<u32>,
    stamp: Vec<u32>,
    round: u32,
    active: VecDeque<u32>,
    is_active: Vec<bool>,
    orphans: VecDeque<u32>,
}

/// Parent marks beyond the four directions.
const TERMINAL: u8 = 4;
const FREE: u8 = 5;
const ORPHAN: u8 = 6;

impl GridCut {
    fn new(w: usize, h: usize) -> Self {
        let n = w * h;
        Self {
            w,
            h,
            capacity: vec![[0; 4]; n],
            terminal: vec![0; n],
            parent: vec![FREE; n],
            in_sink_tree: vec![false; n],
            distance: vec![0; n],
            stamp: vec![0; n],
            round: 0,
            active: VecDeque::new(),
            is_active: vec![false; n],
            orphans: VecDeque::new(),
        }
    }

    /// The neighbour in a direction. `None` at the border.
    fn neighbor(&self, i: usize, direction: usize) -> Option<usize> {
        match direction {
            0 => (i % self.w + 1 < self.w).then(|| i + 1),
            1 => (!i.is_multiple_of(self.w)).then(|| i - 1),
            2 => (i + self.w < self.w * self.h).then(|| i + self.w),
            _ => i.checked_sub(self.w),
        }
    }

    /// Lets a cut between a node and its neighbour cost `capacity`.
    fn connect(&mut self, i: usize, direction: usize, capacity: i32) {
        if let Some(j) = self.neighbor(i, direction) {
            self.capacity[i][direction] = capacity;
            self.capacity[j][direction ^ 1] = capacity;
        }
    }

    /// Charges `cost` if the node ends on the side of the sink, or the negative
    /// of it if on that of the source.
    fn pull(&mut self, i: usize, cost: i32) {
        self.terminal[i] = cost;
    }

    /// Whether the node is on the side of the sink after [`GridCut::solve`].
    fn is_sink(&self, i: usize) -> bool {
        self.parent[i] != FREE && self.in_sink_tree[i]
    }

    fn activate(&mut self, i: usize) {
        if !std::mem::replace(&mut self.is_active[i], true) {
            self.active.push_back(i as u32);
        }
    }

    /// What can flow along a tree edge from the parent `i` to a node `j` next
    /// to it, or from `j` to the parent in the tree of the sink.
    fn tree_capacity(&self, i: usize, direction: usize, j: usize, sink: bool) -> i32 {
        if sink {
            self.capacity[j][direction ^ 1]
        } else {
            self.capacity[i][direction]
        }
    }

    fn solve(&mut self) {
        for i in 0..self.terminal.len() {
            if self.terminal[i] != 0 {
                self.parent[i] = TERMINAL;
                self.in_sink_tree[i] = self.terminal[i] < 0;
                self.distance[i] = 1;
                self.activate(i);
            }
        }
        while let Some(&i) = self.active.front() {
            let i = i as usize;
            let meeting = if self.parent[i] == FREE {
                None
            } else {
                self.grow(i)
            };
            let Some((source, sink, direction)) = meeting else {
                self.active.pop_front();
                self.is_active[i] = false;
                continue;
            };
            self.round += 1;
            self.augment(source, sink, direction);
            while let Some(orphan) = self.orphans.pop_front() {
                self.adopt(orphan as usize);
            }
        }
    }

    /// Adds the free neighbours of a node to its tree. Returns the edge to the
    /// other tree if there is one, from the source to the sink.
    fn grow(&mut self, i: usize) -> Option<(usize, usize, usize)> {
        let sink = self.in_sink_tree[i];
        for direction in 0..4 {
            let Some(j) = self.neighbor(i, direction) else {
                continue;
            };
            if self.tree_capacity(i, direction, j, sink) == 0 {
                continue;
            }
            if self.parent[j] == FREE {
                self.parent[j] = (direction ^ 1) as u8;
                self.in_sink_tree[j] = sink;
                self.stamp[j] = self.stamp[i];
                self.distance[j] = self.distance[i] + 1;
                self.activate(j);
            } else if self.in_sink_tree[j] != sink {
                return Some(if sink {
                    (j, i, direction ^ 1)
                } else {
                    (i, j, direction)
                });
            } else if self.stamp[j] <= self.stamp[i] && self.distance[j] > self.distance[i] + 1 {
                // A shorter way to the terminal.
                self.parent[j] = (direction ^ 1) as u8;
                self.stamp[j] = self.stamp[i];
                self.distance[j] = self.distance[i] + 1;
            }
        }
        None
    }

    /// The parent of a node and the direction to it. `None` at a terminal.
    fn up(&self, i: usize) -> Option<(usize, usize)> {
        let direction = usize::from(self.parent[i]);
        let parent = (direction < 4).then(|| self.neighbor(i, direction))??;
        Some((parent, direction))
    }

    /// Sends as much as possible along the path over an edge between the trees.
    fn augment(&mut self, source: usize, sink: usize, direction: usize) {
        let mut flow = self.capacity[source][direction];
        for (start, is_sink) in [(source, false), (sink, true)] {
            let mut at = start;
            while let Some((parent, direction)) = self.up(at) {
                flow = flow.min(self.tree_capacity(parent, direction ^ 1, at, is_sink));
                at = parent;
            }
            flow = flow.min(self.terminal[at].abs());
        }

        self.capacity[source][direction] -= flow;
        self.capacity[sink][direction ^ 1] += flow;
        for (start, is_sink) in [(source, false), (sink, true)] {
            let mut at = start;
            while let Some((parent, direction)) = self.up(at) {
                let down = direction ^ 1;
                // Along the flow, and against it.
                let (along, against) = if is_sink {
                    ((at, direction), (parent, down))
                } else {
                    ((parent, down), (at, direction))
                };
                self.capacity[along.0][along.1] -= flow;
                self.capacity[against.0][against.1] += flow;
                if self.capacity[along.0][along.1] == 0 {
                    self.make_orphan(at);
                }
                at = parent;
            }
            self.terminal[at] += if is_sink { flow } else { -flow };
            if self.terminal[at] == 0 {
                self.make_orphan(at);
            }
        }
    }

    fn make_orphan(&mut self, i: usize) {
        self.parent[i] = ORPHAN;
        self.orphans.push_back(i as u32);
    }

    /// The length of the way from a node to its terminal, or `None` if it ends
    /// at an orphan.
    fn way(&self, start: usize) -> Option<u32> {
        let (mut at, mut steps) = (start, 0);
        loop {
            if self.stamp[at] == self.round {
                return Some(steps + self.distance[at]);
            }
            steps += 1;
            if self.parent[at] == TERMINAL {
                return Some(steps);
            }
            at = self.up(at)?.0;
        }
    }

    /// Finds a new parent for an orphan, or cuts it off its tree.
    fn adopt(&mut self, i: usize) {
        let sink = self.in_sink_tree[i];
        let mut best: Option<(u32, usize)> = None;
        for direction in 0..4 {
            let Some(j) = self.neighbor(i, direction) else {
                continue;
            };
            let in_tree = self.parent[j] != FREE && self.in_sink_tree[j] == sink;
            if !in_tree || self.tree_capacity(j, direction ^ 1, i, sink) == 0 {
                continue;
            }
            let Some(length) = self.way(j) else { continue };
            if best.is_none_or(|(b, _)| length < b) {
                best = Some((length, direction));
            }
            // Remember the way for the next orphan.
            let (mut at, mut rest) = (j, length);
            while self.stamp[at] != self.round {
                self.stamp[at] = self.round;
                self.distance[at] = rest;
                rest -= 1;
                match self.up(at) {
                    Some((parent, _)) => at = parent,
                    None => break,
                }
            }
        }
        if let Some((length, direction)) = best {
            self.parent[i] = direction as u8;
            self.stamp[i] = self.round;
            self.distance[i] = length + 1;
            return;
        }
        self.parent[i] = FREE;
        for direction in 0..4 {
            let Some(j) = self.neighbor(i, direction) else {
                continue;
            };
            if self.parent[j] == FREE || self.in_sink_tree[j] != sink {
                continue;
            }
            if self.tree_capacity(j, direction ^ 1, i, sink) > 0 {
                self.activate(j);
            }
            if self.up(j).is_some_and(|(parent, _)| parent == i) {
                self.make_orphan(j);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small generator of numbers that look random.
    fn random(state: &mut u64, below: u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 33) % below
    }

    #[test]
    fn cuts_are_as_cheap_as_the_best_of_all_labelings() {
        let mut state = 1;
        for (w, h) in [(4, 3), (3, 4), (2, 6), (12, 1), (4, 3), (4, 3), (3, 4)].repeat(30) {
            let n = w * h;
            let mut graph = GridCut::new(w, h);
            let mut edges = Vec::new();
            for i in 0..n {
                for direction in [0, 2] {
                    if let Some(j) = graph.neighbor(i, direction) {
                        let cost = random(&mut state, 8) as i32;
                        graph.connect(i, direction, cost);
                        edges.push((i, j, cost));
                    }
                }
                graph.pull(i, random(&mut state, 21) as i32 - 10);
            }
            let terminal = graph.terminal.clone();
            let cost = |sink: &dyn Fn(usize) -> bool| -> i32 {
                let nodes = (0..n).map(|i| if sink(i) { terminal[i] } else { 0 });
                let cut = edges.iter().filter(|(i, j, _)| sink(*i) != sink(*j));
                nodes.sum::<i32>() + cut.map(|(_, _, c)| c).sum::<i32>()
            };
            let best = (0..1u32 << n)
                .map(|bits| cost(&|i| bits >> i & 1 == 1))
                .min();
            graph.solve();
            assert_eq!(Some(cost(&|i| graph.is_sink(i))), best);
        }
    }

    #[test]
    fn a_large_cut_costs_as_much_as_the_flow_through_it() {
        // No cut is cheaper than any flow, so that equal ones are optimal.
        let mut state = 5;
        for (w, h, pulls) in [(60, 40, 1), (37, 51, 6), (1, 500, 3), (80, 80, 40)] {
            let n = w * h;
            let mut graph = GridCut::new(w, h);
            for i in 0..n {
                graph.connect(i, 0, random(&mut state, 50) as i32);
                graph.connect(i, 2, random(&mut state, 50) as i32);
                // Only some of the pixels are drawn to one side.
                if random(&mut state, pulls) == 0 {
                    graph.pull(i, random(&mut state, 401) as i32 - 200);
                }
            }
            let (capacity, terminal) = (graph.capacity.clone(), graph.terminal.clone());
            graph.solve();
            let mut cost = 0;
            for i in 0..n {
                cost += if graph.is_sink(i) == (terminal[i] > 0) {
                    terminal[i].abs()
                } else {
                    0
                };
                for (direction, capacity) in capacity[i].iter().enumerate() {
                    if let Some(j) = graph.neighbor(i, direction)
                        && !graph.is_sink(i)
                        && graph.is_sink(j)
                    {
                        cost += capacity;
                    }
                }
            }
            let out = |terminal: &[i32]| terminal.iter().map(|t| (*t).max(0)).sum::<i32>();
            assert_eq!(cost, out(&terminal) - out(&graph.terminal), "{w} x {h}");
        }
    }

    fn warped(rect: Rect, color: impl Fn(i64, i64) -> f32) -> Warped {
        let mut rgb = Vec::new();
        for y in rect.y..rect.bottom() {
            for x in rect.x..rect.right() {
                rgb.extend([color(x, y); 3]);
            }
        }
        let inside = (0..rect.w * rect.h)
            .map(|i| {
                let (x, y) = (i % rect.w, i / rect.w);
                let near = |v: usize, n: usize| (v + 1).min(n - v) as f32 * 2.0 / (n + 1) as f32;
                near(x, rect.w).min(near(y, rect.h))
            })
            .collect();
        Warped { rect, rgb, inside }
    }

    /// Two images that share the columns 20 to 59. Something stands in the way
    /// in one of them, except for a gap in column 30 to 32.
    fn pair() -> [Warped; 2] {
        let rect = |x| Rect {
            x,
            y: -5,
            w: 60,
            h: 40,
        };
        let moved = |x: i64| if (30..33).contains(&x) { 100.0 } else { 180.0 };
        [
            warped(rect(0), |_, _| 100.0),
            warped(rect(20), move |x, _| moved(x)),
        ]
    }

    #[test]
    fn the_graph_cut_goes_through_the_gap() {
        let images = pair();
        let seams = find_seams(&images, 1.0, SeamFinder::GraphCut);
        assert_eq!((seams.rect.x, seams.rect.w, seams.rect.h), (0, 80, 40));
        for (i, &label) in seams.labels.iter().enumerate() {
            match i % 80 {
                x if x <= 30 => assert_eq!(label, 0, "column {x}"),
                x if x >= 32 => assert_eq!(label, 1, "column {x}"),
                _ => assert!(label < 2),
            }
        }
    }

    #[test]
    fn the_voronoi_seam_is_in_the_middle() {
        let seams = find_seams(&pair(), 1.0, SeamFinder::Voronoi);
        let row = &seams.labels[20 * 80..21 * 80];
        assert!(row[..39].iter().all(|&l| l == 0) && row[41..].iter().all(|&l| l == 1));
    }

    #[test]
    fn every_covered_pixel_gets_an_image_that_covers_it() {
        let mut images = pair().to_vec();
        images[0].inside[..600].fill(0.0);
        // A third one inside of the others.
        let third = Rect {
            x: 25,
            y: 5,
            w: 20,
            h: 10,
        };
        images.push(warped(third, |x, _| x as f32));
        for finder in [SeamFinder::GraphCut, SeamFinder::Voronoi] {
            let seams = find_seams(&images, 1.0, finder);
            for (i, &label) in seams.labels.iter().enumerate() {
                let (x, y) = ((i % 80) as i64, (i / 80) as i64 - 5);
                let covers = |image: &Warped| {
                    let r = image.rect;
                    let here = (r.x..r.right()).contains(&x) && (r.y..r.bottom()).contains(&y);
                    here && image.inside[(y - r.y) as usize * r.w + (x - r.x) as usize] > 0.0
                };
                match images.get(usize::from(label)) {
                    Some(image) => assert!(covers(image)),
                    None => assert!(!images.iter().any(covers)),
                }
            }
        }
    }
}
