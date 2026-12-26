use cv_core::Rect;

/// OpenCV's `groupRectangles`: replace each cluster of similar rectangles by
/// its average, and drop clusters of `threshold` or fewer.
///
/// Two rectangles are similar when each pair of matching edges is at most
/// `eps * (min width + min height) / 2` apart; clusters are the connected
/// groups of similar rectangles. A cluster that lies inside a much better
/// supported one (within `eps` of its size) is dropped as well. The averages
/// are rounded to whole pixels and come in the order of each cluster's first
/// member, with the number of members. With `threshold` 0 the input is
/// returned as it is, every rectangle with 1.
///
/// ```
/// use cv_core::Rect;
/// use cv_objdetect::haar_cascade::group_rectangles;
///
/// let hits = [
///     Rect::new(10.0, 10.0, 20.0, 20.0),
///     Rect::new(12.0, 10.0, 20.0, 20.0),
///     Rect::new(90.0, 90.0, 20.0, 20.0),
/// ];
/// let groups = group_rectangles(&hits, 1, 0.2);
/// assert_eq!(groups.len(), 1);
/// assert_eq!((groups[0].0.x, groups[0].1), (11.0, 2));
/// ```
pub fn group_rectangles(rects: &[Rect], threshold: usize, eps: f32) -> Vec<(Rect, usize)> {
    if threshold == 0 {
        return rects.iter().map(|&r| (r, 1)).collect();
    }
    let labels = cluster(rects, eps);
    let count = labels.iter().max().map_or(0, |l| l + 1);
    let mut sums = vec![([0.0f64; 4], 0usize); count];
    for (r, &label) in rects.iter().zip(&labels) {
        let (sum, members) = &mut sums[label];
        for (total, v) in sum.iter_mut().zip([r.x, r.y, r.w, r.h]) {
            *total += f64::from(v);
        }
        *members += 1;
    }
    let groups: Vec<(Rect, usize)> = sums
        .into_iter()
        .filter(|&(_, members)| members > threshold)
        .map(|(sum, members)| {
            let [x, y, w, h] = sum.map(|v| (v / members as f64).round_ties_even() as f32);
            (Rect::new(x, y, w, h), members)
        })
        .collect();

    let inside = |(a, na): &(Rect, usize), (b, nb): &(Rect, usize)| {
        let (dx, dy) = ((b.w * eps).round_ties_even(), (b.h * eps).round_ties_even());
        a.x >= b.x - dx
            && a.y >= b.y - dy
            && a.x + a.w <= b.x + b.w + dx
            && a.y + a.h <= b.y + b.h + dy
            && (*nb > 3.max(*na) || *na < 3)
    };
    groups
        .iter()
        .enumerate()
        .filter(|&(i, a)| {
            !groups
                .iter()
                .enumerate()
                .any(|(j, b)| i != j && inside(a, b))
        })
        .map(|(_, &group)| group)
        .collect()
}

/// The cluster of each rectangle, numbered by first member.
fn cluster(rects: &[Rect], eps: f32) -> Vec<usize> {
    let similar = |a: &Rect, b: &Rect| {
        let delta = eps * (a.w.min(b.w) + a.h.min(b.h)) * 0.5;
        (a.x - b.x).abs() <= delta
            && (a.y - b.y).abs() <= delta
            && (a.x + a.w - b.x - b.w).abs() <= delta
            && (a.y + a.h - b.y - b.h).abs() <= delta
    };
    // Union-find; only rectangles whose left edges are close are compared.
    let mut root: Vec<usize> = (0..rects.len()).collect();
    fn find(root: &mut [usize], mut i: usize) -> usize {
        while root[i] != i {
            root[i] = root[root[i]];
            i = root[i];
        }
        i
    }
    let mut by_x: Vec<usize> = (0..rects.len()).collect();
    by_x.sort_by(|&a, &b| rects[a].x.total_cmp(&rects[b].x));
    for (k, &i) in by_x.iter().enumerate() {
        let a = &rects[i];
        let reach = eps * (a.w + a.h) * 0.5;
        for &j in by_x[k + 1..]
            .iter()
            .take_while(|&&j| rects[j].x - a.x <= reach)
        {
            if similar(a, &rects[j]) {
                let (p, q) = (find(&mut root, i), find(&mut root, j));
                root[p] = q;
            }
        }
    }
    let mut label = vec![usize::MAX; rects.len()];
    let mut next = 0;
    (0..rects.len())
        .map(|i| {
            let r = find(&mut root, i);
            if label[r] == usize::MAX {
                label[r] = next;
                next += 1;
            }
            label[r]
        })
        .collect()
}
