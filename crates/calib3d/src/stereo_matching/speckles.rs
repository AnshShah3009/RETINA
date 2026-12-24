use super::DisparityMap;

/// Removes small islands from a disparity map, `cv2.filterSpeckles`.
///
/// Neighbours whose disparities differ by at most `max_step` belong to one
/// island. An island of at most `max_size` pixels becomes NaN.
///
/// ```
/// use cv_calib3d::{DisparityMap, filter_speckles};
///
/// let mut map = DisparityMap::new(8, 1, 0, 64);
/// map.data = vec![5.0, 5.2, 5.1, 40.0, 40.0, 5.0, 5.3, 5.0];
/// filter_speckles(&mut map, 2, 1.0);
/// assert!(map.data[3].is_nan() && map.data[4].is_nan());
/// assert_eq!(map.data[2], 5.1);
/// ```
pub fn filter_speckles(map: &mut DisparityMap, max_size: usize, max_step: f32) {
    let (width, height) = (map.width as usize, map.height as usize);
    if max_size == 0 {
        return;
    }
    // Every pixel points to an earlier one of its island, the first to itself.
    let mut parent: Vec<u32> = (0..map.data.len() as u32).collect();
    let mut size = vec![1u32; map.data.len()];
    // False for NaN.
    let joined = |a: f32, b: f32| (a - b).abs() <= max_step;
    for y in 0..height {
        let row = y * width;
        for i in row..row + width {
            let d = map.data[i];
            let mut own = i as u32;
            if i > row && joined(d, map.data[i - 1]) {
                own = root(&mut parent, i as u32 - 1);
                parent[i] = own;
                size[own as usize] += 1;
            }
            if y > 0 && joined(d, map.data[i - width]) {
                let above = root(&mut parent, (i - width) as u32);
                if above != own {
                    let (first, last) = (above.min(own), above.max(own));
                    parent[last as usize] = first;
                    size[first as usize] += size[last as usize];
                }
            }
        }
    }
    for i in 0..map.data.len() {
        // A parent comes before its children, so it already points to the root.
        parent[i] = parent[parent[i] as usize];
        if size[parent[i] as usize] as usize <= max_size {
            map.data[i] = f32::NAN;
        }
    }
}

fn root(parent: &mut [u32], mut i: u32) -> u32 {
    while parent[i as usize] != i {
        parent[i as usize] = parent[parent[i as usize] as usize];
        i = parent[i as usize];
    }
    i
}
