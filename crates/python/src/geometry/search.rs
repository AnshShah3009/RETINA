//! `KDTree`: nearest neighbours in any number of dimensions.

use nalgebra::Point3;
use numpy::{PyArray1, PyArray2};
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::errors::Error;
use crate::helpers::{
    Input, array1, array2, has_dtype, index_array, positive, read, require, run, value_error,
};

/// A search tree over points.
///
/// Args:
///     points: (N, 3) float32, or (N, D) float64 for any number of dimensions. Not empty.
///         float32 points in 3-D use a faster tree.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import geometry
///     >>> tree = geometry.KDTree(np.array([[0, 0, 0], [1, 0, 0], [5, 0, 0]], np.float32))
///     >>> indices, distances = tree.query(np.array([[0.9, 0, 0]], np.float32), k=2)
///     >>> indices
///     array([[1, 0]])
#[pyclass(module = "cv_native.geometry", frozen)]
pub struct KDTree {
    tree: Tree,
    len: usize,
    dim: usize,
}

enum Tree {
    Points(cv_3d::KDTree<usize>),
    Any {
        tree: cv_math::spatial::KDTree,
        points: Vec<f64>,
    },
}

impl KDTree {
    /// Read query points in the dtype and dimension of the tree, as float64.
    fn read_queries(&self, obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        let shape = format!("(M, {})", self.dim);
        let data: Vec<f64> = match &self.tree {
            Tree::Points(_) => {
                let input = read::<f32>("points", obj, &shape)?;
                input.data.into_iter().map(f64::from).collect()
            }
            Tree::Any { .. } => read::<f64>("points", obj, &shape)?.data,
        };
        all_finite(&data, self.dim)?;
        Ok(data)
    }

    /// The nearest `k` points to `q`, closest first, with Euclidean distances.
    fn nearest(&self, q: &[f64], k: usize) -> Vec<(usize, f64)> {
        match &self.tree {
            Tree::Points(tree) => euclidean(tree.k_nearest_neighbors(&point3(q), k)),
            Tree::Any { tree, .. } => tree.query(q, k),
        }
    }

    fn within(&self, q: &[f64], radius: f64) -> Vec<(usize, f64)> {
        let mut found = match &self.tree {
            Tree::Points(tree) => euclidean(tree.search_radius(&point3(q), radius as f32)),
            Tree::Any { tree, points } => tree
                .query_ball(q, radius)
                .into_iter()
                .map(|i| {
                    let p = &points[i * self.dim..(i + 1) * self.dim];
                    let squared: f64 = p.iter().zip(q).map(|(a, b)| (a - b) * (a - b)).sum();
                    (i, squared.sqrt())
                })
                .collect(),
        };
        found.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        found
    }
}

fn point3(q: &[f64]) -> Point3<f32> {
    Point3::new(q[0] as f32, q[1] as f32, q[2] as f32)
}

/// The 3-D tree reports squared distances.
fn euclidean(found: Vec<(Point3<f32>, usize, f32)>) -> Vec<(usize, f64)> {
    found
        .into_iter()
        .map(|(_, i, squared)| (i, f64::from(squared).sqrt()))
        .collect()
}

fn all_finite<T: Copy + Into<f64>>(data: &[T], dim: usize) -> PyResult<()> {
    match data.iter().position(|&v| !Into::<f64>::into(v).is_finite()) {
        Some(i) => Err(value_error(
            "points",
            format!("expected finite coordinates, but row {} is not", i / dim),
        )),
        None => Ok(()),
    }
}

fn checked<T: numpy::Element + Copy + Into<f64>>(
    obj: &Bound<'_, PyAny>,
    shape: &str,
) -> PyResult<Input<T>> {
    let input = read::<T>("points", obj, shape)?;
    if input.data.is_empty() {
        return Err(value_error("points", "expected at least 1 point"));
    }
    all_finite(&input.data, input.shape[1])?;
    Ok(input)
}

#[pymethods]
impl KDTree {
    #[new]
    fn new(py: Python<'_>, points: &Bound<'_, PyAny>) -> PyResult<Self> {
        if has_dtype::<f32>(points) {
            let input = checked::<f32>(points, "(N, 3)")?;
            let tree = run(py, "KDTree", || {
                let mut items: Vec<(Point3<f32>, usize)> = input
                    .data
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .enumerate()
                    .map(|(i, &p)| (Point3::from(p), i))
                    .collect();
                Ok(Tree::Points(cv_3d::KDTree::build(&mut items)))
            })?;
            return Ok(Self {
                tree,
                len: input.shape[0],
                dim: 3,
            });
        }
        let input = checked::<f64>(points, "(N, D)")?;
        let (len, dim) = (input.shape[0], input.shape[1]);
        let tree = run(py, "KDTree", || {
            let rows: Vec<Vec<f64>> = input.data.chunks_exact(dim).map(<[f64]>::to_vec).collect();
            let tree = cv_math::spatial::KDTree::new(&rows).map_err(Error::Value)?;
            Ok(Tree::Any {
                tree,
                points: input.data,
            })
        })?;
        Ok(Self { tree, len, dim })
    }

    /// Find the k nearest points to each query point.
    ///
    /// Args:
    ///     points: (M, D), dtype and D of the tree.
    ///     k: number of neighbours, at most the number of points in the tree.
    ///
    /// Returns:
    ///     (indices, distances): (M, k) int64 and (M, k) float64, closest first. The distances
    ///     are Euclidean, not squared.
    #[pyo3(signature = (points, k=1))]
    #[allow(clippy::type_complexity)]
    fn query<'py>(
        &self,
        py: Python<'py>,
        points: &Bound<'py, PyAny>,
        k: usize,
    ) -> PyResult<(Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<f64>>)> {
        let queries = self.read_queries(points)?;
        let (len, dim) = (self.len, self.dim);
        require(
            "k",
            k,
            (1..=len).contains(&k),
            &format!("1 to {len}, the number of points in the tree"),
        )?;
        let (indices, distances) = run(py, "KDTree.query", || {
            Ok(queries
                .par_chunks_exact(dim)
                .flat_map_iter(|q| self.nearest(q, k))
                .map(|(i, d)| (i as i64, d))
                .unzip())
        })?;
        Ok((array2(py, indices, k)?, array2(py, distances, k)?))
    }

    /// Find all points within a radius of each query point.
    ///
    /// Args:
    ///     points: (M, D), dtype and D of the tree.
    ///     radius: search radius, in the units of the points.
    ///
    /// Returns:
    ///     (indices, distances, offsets): (K,) int64 and (K,) float64 with the neighbours of all
    ///     queries one after the other, closest first, and (M + 1,) int64. The neighbours of query i
    ///     are indices[offsets[i]:offsets[i + 1]].
    #[allow(clippy::type_complexity)]
    fn query_radius<'py>(
        &self,
        py: Python<'py>,
        points: &Bound<'py, PyAny>,
        radius: f64,
    ) -> PyResult<(
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<i64>>,
    )> {
        let queries = self.read_queries(points)?;
        positive("radius", radius)?;
        let found: Vec<Vec<(usize, f64)>> = run(py, "KDTree.query_radius", || {
            Ok(queries
                .par_chunks_exact(self.dim)
                .map(|q| self.within(q, radius))
                .collect())
        })?;
        let offsets = std::iter::once(0).chain(found.iter().scan(0, |end, f| {
            *end += f.len();
            Some(*end)
        }));
        let offsets = index_array(py, offsets);
        let (indices, distances): (Vec<usize>, Vec<f64>) = found.into_iter().flatten().unzip();
        Ok((index_array(py, indices), array1(py, distances), offsets))
    }

    fn __len__(&self) -> usize {
        self.len
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<KDTree>()
}
