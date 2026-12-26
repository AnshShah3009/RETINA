//! Optimal bipartite matching (the linear assignment problem)
//!
//! Given a matrix of costs, find the pairs of rows and columns with the lowest
//! total cost such that each row and each column is used at most once.

/// Solves the assignment problem for a square or rectangular cost matrix.
///
/// Returns `min(rows, columns)` pairs `(row, column)` in row order. The costs
/// may have any scale and sign.
///
/// A cost that is not finite forbids its pair: such a pair is never returned,
/// and rows (or columns, if there are fewer of them) that cannot be served
/// without one are left out. So is an entry that a row is too short to have;
/// the first row says how many columns there are.
///
/// This is the shortest augmenting path method of Jonker and Volgenant in the
/// rectangular form of Crouse ("On implementing 2D rectangular assignment
/// algorithms", 2016), which SciPy's `linear_sum_assignment` uses as well. With
/// `n` the smaller side and `m` the larger it takes at most `n^2 m` steps.
///
/// # Example
///
/// ```
/// use cv_features::hungarian_matching;
///
/// // Row 0 leaves column 0 to row 1, for which it matters more.
/// let cost = [vec![1.0, 2.0, 9.0], vec![1.0, 5.0, 9.0]];
/// assert_eq!(hungarian_matching(&cost), [(0, 1), (1, 0)]);
/// ```
pub fn hungarian_matching(cost_matrix: &[Vec<f64>]) -> Vec<(usize, usize)> {
    let rows = cost_matrix.len();
    let columns = cost_matrix.first().map_or(0, Vec::len);
    let cost = |row: usize, column: usize| {
        let value = cost_matrix[row].get(column).copied();
        value.filter(|c| c.is_finite()).unwrap_or(f64::INFINITY)
    };
    if columns < rows {
        let transposed = (0..columns * rows).map(|i| cost(i % rows, i / rows));
        let mut pairs: Vec<(usize, usize)> = assign_rows(&transposed.collect::<Vec<_>>(), rows)
            .into_iter()
            .map(|(column, row)| (row, column))
            .collect();
        pairs.sort_unstable();
        pairs
    } else {
        let flat: Vec<f64> = (0..rows)
            .flat_map(|r| (0..columns).map(move |c| cost(r, c)))
            .collect();
        assign_rows(&flat, columns)
    }
}

/// The assignment for a row-major matrix with no more rows than `columns`;
/// infinite costs are forbidden pairs.
///
/// Rows are added one after the other. Each looks for the cheapest path of
/// alternating free and assigned pairs to a free column, by Dijkstra's method
/// on the reduced costs `cost - row_price - column_price`, which stay >= 0.
fn assign_rows(cost: &[f64], columns: usize) -> Vec<(usize, usize)> {
    if columns == 0 {
        return Vec::new();
    }
    let rows = cost.len() / columns;
    let mut row_price = vec![0.0; rows];
    let mut column_price = vec![0.0; columns];
    let mut column_of: Vec<Option<usize>> = vec![None; rows];
    let mut row_of: Vec<Option<usize>> = vec![None; columns];

    // Per column, the length of the shortest path to it and the row before it.
    let mut length = vec![0.0; columns];
    let mut previous = vec![0usize; columns];
    let mut open: Vec<usize> = Vec::with_capacity(columns);
    let mut closed: Vec<usize> = Vec::with_capacity(columns);

    for start in 0..rows {
        length.fill(f64::INFINITY);
        open.clear();
        open.extend((0..columns).rev());
        closed.clear();

        let mut row = start;
        let mut shortest = 0.0;
        let end = loop {
            let costs = &cost[row * columns..][..columns];
            let base = shortest - row_price[row];
            let mut nearest = None;
            shortest = f64::INFINITY;
            for (at, &column) in open.iter().enumerate() {
                let through = base + costs[column] - column_price[column];
                if through < length[column] {
                    length[column] = through;
                    previous[column] = row;
                }
                // Of equally near columns a free one ends the search.
                let l = length[column];
                if l < shortest || (l == shortest && l.is_finite() && row_of[column].is_none()) {
                    shortest = l;
                    nearest = Some(at);
                }
            }
            let Some(at) = nearest else { break None };
            let column = open.swap_remove(at);
            match row_of[column] {
                None => break Some(column),
                Some(next) => row = next,
            }
            closed.push(column);
        };
        // Every path meets a forbidden pair. This row stays without a column.
        let Some(end) = end else { continue };

        row_price[start] += shortest;
        for &column in &closed {
            let slack = shortest - length[column];
            column_price[column] -= slack;
            if let Some(row) = row_of[column] {
                row_price[row] += slack;
            }
        }

        let mut column = end;
        loop {
            let row = previous[column];
            row_of[column] = Some(row);
            let Some(freed) = column_of[row].replace(column) else {
                break;
            };
            column = freed;
        }
    }

    (0..rows)
        .filter_map(|row| Some((row, column_of[row]?)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn total(cost: &[Vec<f64>], pairs: &[(usize, usize)]) -> f64 {
        pairs.iter().map(|&(r, c)| cost[r][c]).sum()
    }

    /// The lowest cost of giving each row from `row` on its own column, by
    /// trying all of them.
    fn cheapest(cost: &[Vec<f64>], row: usize, used: &mut Vec<bool>) -> f64 {
        if row == cost.len() {
            return 0.0;
        }
        let mut best = f64::INFINITY;
        for column in 0..used.len() {
            if !used[column] {
                used[column] = true;
                best = best.min(cost[row][column] + cheapest(cost, row + 1, used));
                used[column] = false;
            }
        }
        best
    }

    fn transpose(cost: &[Vec<f64>]) -> Vec<Vec<f64>> {
        (0..cost[0].len())
            .map(|c| cost.iter().map(|row| row[c]).collect())
            .collect()
    }

    #[test]
    fn test_hungarian_simple() {
        let cost = vec![
            vec![4.0, 1.0, 3.0],
            vec![2.0, 0.0, 5.0],
            vec![3.0, 2.0, 2.0],
        ];
        let matches = hungarian_matching(&cost);
        assert_eq!(matches.len(), 3);
        // Min cost should be 5.0 (1.0 + 2.0 + 2.0)
        assert_eq!(total(&cost, &matches), 5.0);
    }

    /// Everything below 1e-9 used to count as zero, so for small costs the
    /// first free column was taken whatever it cost.
    #[test]
    fn small_costs_are_not_all_the_same() {
        let cost = [vec![2e-10, 1e-10], vec![1e-10, 2e-10]];
        assert_eq!(hungarian_matching(&cost), [(0, 1), (1, 0)]);
    }

    #[test]
    fn the_total_is_the_lowest_of_all_assignments() {
        let mut state = 3u64;
        let mut next = move || {
            state = (state * 1_103_515_245 + 12_345) & 0x7fff_ffff;
            state >> 16
        };
        for (rows, columns) in [(1, 1), (1, 6), (3, 3), (4, 7), (6, 6)] {
            for scale in [1e-200, 1e-9, 1.0, 1e12] {
                // Few distinct values, some negative, give many ties.
                for values in [5, 30_000] {
                    let mut entry = || (next() % values) as f64 - values as f64 / 3.0;
                    let cost: Vec<Vec<f64>> = (0..rows)
                        .map(|_| (0..columns).map(|_| entry() * scale).collect())
                        .collect();
                    let expect = cheapest(&cost, 0, &mut vec![false; columns]);
                    for cost in [cost.clone(), transpose(&cost)] {
                        let pairs = hungarian_matching(&cost);
                        assert_eq!(pairs.len(), rows);
                        assert!(pairs.windows(2).all(|p| p[0].0 < p[1].0), "row order");
                        let mut used: Vec<usize> = pairs.iter().map(|p| p.1).collect();
                        used.sort_unstable();
                        used.dedup();
                        assert_eq!(used.len(), rows, "a column was used twice");
                        let got = total(&cost, &pairs);
                        let size = values as f64 * scale;
                        assert!((got - expect).abs() < 1e-12 * size, "{got} for {expect}");
                    }
                }
            }
        }
    }

    #[test]
    fn costs_that_are_not_finite_forbid_their_pairs() {
        let x = f64::INFINITY;
        // The cheap pair (0, 0) must go to row 1, which has nothing else.
        let cost = [vec![1.0, 7.0], vec![3.0, x]];
        assert_eq!(hungarian_matching(&cost), [(0, 1), (1, 0)]);
        // Rows 0 and 1 can only have column 0, so one stays without.
        let cost = [vec![1.0, f64::NAN, x], vec![2.0, x, x], vec![1.0, 5.0, x]];
        for cost in [cost.to_vec(), transpose(&cost)] {
            let pairs = hungarian_matching(&cost);
            assert_eq!(pairs.len(), 2, "{pairs:?}");
            assert!(pairs.iter().all(|&(r, c)| cost[r][c].is_finite()));
        }
        assert!(hungarian_matching(&[vec![x]]).is_empty());
        assert!(hungarian_matching(&[]).is_empty());
        assert!(hungarian_matching(&[vec![], vec![]]).is_empty());
        // A short row, as if padded with forbidden pairs.
        let ragged = [vec![1.0, 2.0], vec![3.0]];
        assert_eq!(hungarian_matching(&ragged), [(0, 1), (1, 0)]);
    }
}
