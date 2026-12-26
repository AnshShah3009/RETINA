//! Named N-dimensional tensors: what a network takes in and gives back.
//!
//! [`cv_core::Tensor`] is channels x height x width and holds one element type
//! per call. A network needs more: a batch axis, any rank, integer tensors, and
//! a name that says which input or output a tensor belongs to.

use cv_core::{Error, Result};

/// Element type of a network tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ElementType {
    F32,
    F64,
    I64,
    I32,
    I8,
    U8,
    Bool,
}

impl std::fmt::Display for ElementType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::I64 => "i64",
            Self::I32 => "i32",
            Self::I8 => "i8",
            Self::U8 => "u8",
            Self::Bool => "bool",
        })
    }
}

/// The values of a [`NamedTensor`], row-major, in one of the supported types.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum TensorData {
    F32(Vec<f32>),
    F64(Vec<f64>),
    I64(Vec<i64>),
    I32(Vec<i32>),
    I8(Vec<i8>),
    U8(Vec<u8>),
    Bool(Vec<bool>),
}

/// Run `$body` with `$v` bound to the `Vec` inside a [`TensorData`], whatever
/// its element type.
macro_rules! with_data {
    ($data:expr, $v:ident => $body:expr) => {
        match $data {
            $crate::tensor::TensorData::F32($v) => $body,
            $crate::tensor::TensorData::F64($v) => $body,
            $crate::tensor::TensorData::I64($v) => $body,
            $crate::tensor::TensorData::I32($v) => $body,
            $crate::tensor::TensorData::I8($v) => $body,
            $crate::tensor::TensorData::U8($v) => $body,
            $crate::tensor::TensorData::Bool($v) => $body,
        }
    };
}

pub(crate) use with_data;

impl TensorData {
    /// Number of values.
    pub fn len(&self) -> usize {
        with_data!(self, v => v.len())
    }

    /// True when there are no values.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The type of the values.
    pub fn element_type(&self) -> ElementType {
        match self {
            Self::F32(_) => ElementType::F32,
            Self::F64(_) => ElementType::F64,
            Self::I64(_) => ElementType::I64,
            Self::I32(_) => ElementType::I32,
            Self::I8(_) => ElementType::I8,
            Self::U8(_) => ElementType::U8,
            Self::Bool(_) => ElementType::Bool,
        }
    }
}

mod sealed {
    pub trait Sealed {}
}

/// A Rust type that a network tensor can hold.
pub trait Element: sealed::Sealed + Copy {
    #[doc(hidden)]
    fn slice(data: &TensorData) -> Option<&[Self]>;
}

macro_rules! element {
    ($($t:ty => $variant:ident),*) => {$(
        impl sealed::Sealed for $t {}
        impl Element for $t {
            fn slice(data: &TensorData) -> Option<&[Self]> {
                match data {
                    TensorData::$variant(v) => Some(v),
                    _ => None,
                }
            }
        }
        impl From<Vec<$t>> for TensorData {
            fn from(v: Vec<$t>) -> Self {
                TensorData::$variant(v)
            }
        }
    )*};
}
element!(f32 => F32, f64 => F64, i64 => I64, i32 => I32, i8 => I8, u8 => U8, bool => Bool);

/// A tensor with a name, a shape of any rank, and row-major values.
///
/// ```
/// use cv_dnn::NamedTensor;
///
/// let sizes = NamedTensor::new("sizes", [1, 2], vec![640i64, 480])?;
/// assert_eq!(sizes.shape(), [1, 2]);
/// assert_eq!(sizes.as_slice::<i64>(), Some(&[640, 480][..]));
/// assert_eq!(sizes.as_slice::<f32>(), None); // it holds integers
///
/// // The number of values has to fit the shape.
/// assert!(NamedTensor::new("sizes", [3], vec![0.0f32; 4]).is_err());
/// # Ok::<(), cv_dnn::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct NamedTensor {
    name: String,
    shape: Vec<usize>,
    data: TensorData,
}

impl NamedTensor {
    /// Build a tensor. A rank-0 shape (`[]`) is a scalar with one value.
    ///
    /// # Errors
    ///
    /// `DimensionMismatch` when the number of values is not the product of `shape`.
    pub fn new(
        name: impl Into<String>,
        shape: impl Into<Vec<usize>>,
        data: impl Into<TensorData>,
    ) -> Result<Self> {
        let (name, shape, data) = (name.into(), shape.into(), data.into());
        let expected = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
        if expected != Some(data.len()) {
            return Err(Error::DimensionMismatch(format!(
                "tensor {name:?} has {} values, which does not fit shape {shape:?}",
                data.len()
            )));
        }
        Ok(Self { name, shape, data })
    }

    /// The same tensor under another name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Name of the network input or output. Empty when it was never named.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Size along each axis, outermost first.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The type of the values.
    pub fn element_type(&self) -> ElementType {
        self.data.element_type()
    }

    /// The values, or `None` when the tensor holds another type than `T`.
    pub fn as_slice<T: Element>(&self) -> Option<&[T]> {
        T::slice(&self.data)
    }

    /// The values with their type.
    pub fn data(&self) -> &TensorData {
        &self.data
    }

    /// Take the values out without copying them.
    pub fn into_data(self) -> TensorData {
        self.data
    }
}

/// What a network says about one of its inputs or outputs.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct TensorSpec {
    /// The name in the model file.
    pub name: String,
    /// Type of the values.
    pub element_type: ElementType,
    /// Size along each axis, or `None` where the model leaves it free.
    pub shape: Vec<Option<usize>>,
}

impl TensorSpec {
    /// Describe an input or output. Engines outside this crate need it to
    /// implement [`crate::features::Network`].
    pub fn new(
        name: impl Into<String>,
        element_type: ElementType,
        shape: impl Into<Vec<Option<usize>>>,
    ) -> Self {
        Self {
            name: name.into(),
            element_type,
            shape: shape.into(),
        }
    }

    /// The shape, when every axis has a fixed size.
    pub fn fixed_shape(&self) -> Option<Vec<usize>> {
        self.shape.iter().copied().collect()
    }

    /// Whether a tensor of this shape fits.
    pub(crate) fn accepts(&self, shape: &[usize]) -> bool {
        self.shape.len() == shape.len()
            && self
                .shape
                .iter()
                .zip(shape)
                .all(|(want, got)| want.is_none_or(|w| w == *got))
    }
}

impl std::fmt::Display for TensorSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}: {} [", self.name, self.element_type)?;
        for (i, d) in self.shape.iter().enumerate() {
            let comma = if i == 0 { "" } else { ", " };
            match d {
                Some(d) => write!(f, "{comma}{d}")?,
                None => write!(f, "{comma}?")?,
            }
        }
        f.write_str("]")
    }
}
