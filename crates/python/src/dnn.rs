//! `cv_native.dnn`: ONNX networks (cv-dnn).

use std::path::PathBuf;

use cv_dnn::{
    BlobParams, DnnNet, ElementType, LoadOptions, NamedTensor, PlaneOrder, ResizeMode, TensorData,
    TensorSpec,
};
use image::DynamicImage;
use numpy::{PyArray2, PyArray4, PyArrayDescr, PyArrayMethods, PyUntypedArray};
use numpy::{PyUntypedArrayMethods, dtype};
use pyo3::exceptions::{PyNotImplementedError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use crate::functions;
use crate::helpers::{
    Gray, Input, array_nd, array1, choice, fits_in_memory, points2, read, read_rgb, rows, run,
    size as checked_size, value_error,
};

/// Run `$body` with `$T` standing for the Rust type of an [`ElementType`].
macro_rules! with_type {
    ($element:expr, $T:ident => $body:expr) => {
        match $element {
            ElementType::F32 => with_type!(@ $T, f32, $body),
            ElementType::F64 => with_type!(@ $T, f64, $body),
            ElementType::I64 => with_type!(@ $T, i64, $body),
            ElementType::I32 => with_type!(@ $T, i32, $body),
            ElementType::I8 => with_type!(@ $T, i8, $body),
            ElementType::U8 => with_type!(@ $T, u8, $body),
            ElementType::Bool => with_type!(@ $T, bool, $body),
            other => Err(PyNotImplementedError::new_err(format!(
                "NumPy arrays of {other} are not supported"
            ))),
        }
    };
    (@ $T:ident, $type:ty, $body:expr) => {{
        type $T = $type;
        $body
    }};
}

/// An input or output of a network: `name`, `dtype` and `shape`.
#[pyclass(module = "cv_native.dnn", frozen)]
#[derive(Clone)]
pub struct TensorInfo(TensorSpec);

#[pymethods]
impl TensorInfo {
    /// The name in the model.
    #[getter]
    fn name(&self) -> &str {
        &self.0.name
    }

    /// The type of the values, a numpy.dtype.
    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDescr>> {
        with_type!(self.0.element_type, T => Ok(dtype::<T>(py)))
    }

    /// The size along each axis, with None where any size will do.
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
        pyo3::types::PyTuple::new(py, &self.0.shape)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let (name, shape) = (&self.0.name, show_shape(&self.0));
        Ok(format!(
            "TensorInfo('{name}', {}, {shape})",
            self.dtype(py)?
        ))
    }
}

/// The shape of an input as [`read`] checks it and shows it: `(?, 3, 224, 224)`.
fn show_shape(spec: &TensorSpec) -> String {
    let dims: Vec<String> = spec
        .shape
        .iter()
        .map(|d| d.map_or("?".into(), |d| d.to_string()))
        .collect();
    match &dims[..] {
        [one] => format!("({one},)"),
        _ => format!("({})", dims.join(", ")),
    }
}

/// A neural network from an ONNX file, `cv2.dnn.readNetFromONNX`. It runs on the CPU.
///
/// Args:
///     model: the path of the file, or its content as bytes. A model whose weights are in
///         files of their own needs the path.
///     input_shapes: a dict that fixes the shape of inputs that the model leaves open, such as
///         ``{"images": (1, 3, 640, 640)}``. Such a network can run faster, and some models only
///         load with it: those with an axis that has neither a size nor a name.
///     threads: run on this many threads that belong to the network. By default it shares those
///         of the rest of the package. The outputs do not depend on it.
///
/// Raises:
///     OSError: there is no such file.
///     RuntimeError: the file is not an ONNX model, or has operators that are not supported.
///
/// A network can be used from several Python threads at once.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import dnn
///     >>> model = bytes.fromhex(  # y = x + x
///     ...     "08073a370a0e0a01780a017812017922034164641201675a100a0178120b0a"
///     ...     "09080112050a0312014e62100a0179120b0a09080112050a0312014e4202100d"
///     ... )
///     >>> net = dnn.Net(model, input_shapes={"x": (3,)})
///     >>> net.inputs
///     [TensorInfo('x', float32, (3,))]
///     >>> net.run(np.array([1, 2, 3], np.float32))
///     {'y': array([2., 4., 6.], dtype=float32)}
#[pyclass(module = "cv_native.dnn", frozen)]
pub struct Net {
    inner: DnnNet,
}

#[pymethods]
impl Net {
    #[new]
    #[pyo3(signature = (model, *, input_shapes=None, threads=None))]
    fn new(
        py: Python<'_>,
        model: &Bound<'_, PyAny>,
        input_shapes: Option<&Bound<'_, PyDict>>,
        threads: Option<usize>,
    ) -> PyResult<Self> {
        let mut options = LoadOptions::new();
        for (name, shape) in input_shapes.into_iter().flatten() {
            options =
                options.input_shape(name.extract::<String>()?, shape.extract::<Vec<usize>>()?);
        }
        match threads {
            Some(0) => return Err(value_error("threads", "expected at least 1, got 0")),
            Some(n) => options = options.threads(n),
            None => {}
        }
        let inner = if let Ok(bytes) = model.cast::<PyBytes>() {
            let bytes = bytes.as_bytes();
            run(py, "Net", || Ok(DnnNet::from_bytes(bytes, &options)?))
        } else {
            let path: PathBuf = model.extract().map_err(|_| {
                PyTypeError::new_err("model: expected a path, or the content of a file as bytes")
            })?;
            crate::io::read_path(py, "Net", &path, |path| {
                Ok(DnnNet::load_with(path, &options)?)
            })
        }?;
        Ok(Self { inner })
    }

    /// The inputs in the order of the model, a list of TensorInfo.
    #[getter]
    fn inputs(&self) -> Vec<TensorInfo> {
        self.inner
            .inputs()
            .iter()
            .cloned()
            .map(TensorInfo)
            .collect()
    }

    /// The outputs in the order of the model, a list of TensorInfo.
    #[getter]
    fn outputs(&self) -> Vec<TensorInfo> {
        self.inner
            .outputs()
            .iter()
            .cloned()
            .map(TensorInfo)
            .collect()
    }

    /// Run the network.
    ///
    /// Args:
    ///     inputs: a dict from the name of every input to an array of its dtype and shape. The
    ///         array alone is enough for a network with one input.
    ///
    /// Returns:
    ///     A dict from the name of every output to its array, in the order of `outputs`.
    fn run<'py>(
        &self,
        py: Python<'py>,
        inputs: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let specs = self.inner.inputs();
        let tensors = match (inputs.cast::<PyDict>(), specs) {
            (Ok(given), _) => given
                .iter()
                .map(|(name, array)| {
                    let name: String = name.extract()?;
                    let spec = specs.iter().find(|spec| spec.name == name);
                    read_tensor(spec.ok_or_else(|| unknown_input(&name, specs))?, &array)
                })
                .collect::<PyResult<Vec<_>>>()?,
            (Err(_), [only]) => vec![read_tensor(only, inputs)?],
            (Err(_), _) => {
                return Err(PyTypeError::new_err(format!(
                    "inputs: expected a dict with an array for each of {}",
                    names(specs)
                )));
            }
        };
        let outputs = run(py, "Net.run", || Ok(self.inner.run(&tensors)?))?;
        let result = PyDict::new(py);
        for output in outputs {
            let (name, shape) = (output.name().to_owned(), output.shape().to_vec());
            result.set_item(name, write_tensor(py, output.into_data(), &shape)?)?;
        }
        Ok(result)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let show = |infos: Vec<TensorInfo>| -> PyResult<String> {
            let infos: PyResult<Vec<String>> = infos.iter().map(|i| i.__repr__(py)).collect();
            Ok(infos?.join(", "))
        };
        Ok(format!(
            "Net(inputs=[{}], outputs=[{}])",
            show(self.inputs())?,
            show(self.outputs())?
        ))
    }
}

fn names(specs: &[TensorSpec]) -> String {
    let names: Vec<String> = specs.iter().map(|s| format!("'{}'", s.name)).collect();
    names.join(", ")
}

fn unknown_input(name: &str, specs: &[TensorSpec]) -> PyErr {
    value_error(
        "inputs",
        format!(
            "there is no input '{name}', the network has {}",
            names(specs)
        ),
    )
}

fn read_tensor(spec: &TensorSpec, array: &Bound<'_, PyAny>) -> PyResult<NamedTensor> {
    let argument = format!("inputs['{}']", spec.name);
    with_type!(spec.element_type, T => {
        let Input { data, shape } = read::<T>(&argument, array, &show_shape(spec))?;
        NamedTensor::new(spec.name.as_str(), shape, data).map_err(|e| value_error(&argument, e))
    })
}

/// Hand the values over to NumPy.
fn write_tensor<'py>(
    py: Python<'py>,
    data: TensorData,
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    Ok(match data {
        TensorData::F32(v) => array_nd(py, v, shape)?.into_any(),
        TensorData::F64(v) => array_nd(py, v, shape)?.into_any(),
        TensorData::I64(v) => array_nd(py, v, shape)?.into_any(),
        TensorData::I32(v) => array_nd(py, v, shape)?.into_any(),
        TensorData::I8(v) => array_nd(py, v, shape)?.into_any(),
        TensorData::U8(v) => array_nd(py, v, shape)?.into_any(),
        TensorData::Bool(v) => array_nd(py, v, shape)?.into_any(),
        other => {
            return Err(PyNotImplementedError::new_err(format!(
                "NumPy arrays of {} are not supported",
                other.element_type()
            )));
        }
    })
}

// ── Images to inputs ─────────────────────────────────────────────────────────

const ORDERS: &[(&str, PlaneOrder)] = &[
    ("rgb", PlaneOrder::Rgb),
    ("bgr", PlaneOrder::Bgr),
    ("gray", PlaneOrder::Gray),
];

fn resize_mode(resize: &str, fill: [u8; 3]) -> PyResult<ResizeMode> {
    let modes = [
        ("stretch", ResizeMode::Stretch),
        ("crop", ResizeMode::CenterCrop),
        ("letterbox", ResizeMode::Letterbox { fill }),
    ];
    choice("resize", resize, &modes)
}

/// Turn images into the input of a network, `cv2.dnn.blobFromImages`. The result is the same as
/// OpenCV's to the bit.
///
/// Args:
///     images: an image, or a sequence of them: (H, W, 3) uint8 RGB or (H, W) uint8.
///     scale: every value is ``(pixel - mean) * scale / std``.
///     size: (width, height) of the result. None keeps the size, which all images must share.
///     mean: three numbers, one per plane of the result, for pixels from 0 to 255. For "gray" the
///         first one counts, here and in `std` and `fill`.
///     std: one number per plane, for scaled pixels.
///     order: "rgb", "bgr" or "gray": the planes of the result.
///     resize: "stretch" ignores the aspect ratio, "crop" scales until the size is covered and
///         cuts out the center, "letterbox" scales until the image fits and fills the border.
///     fill: the pixel value of that border, one per plane.
///
/// Returns:
///     (N, C, height, width) float32, with C 3 or 1.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import dnn
///     >>> image = np.full((480, 640, 3), (255, 0, 51), np.uint8)
///     >>> blob = dnn.blob_from_images(image, 1 / 255, size=(224, 224))
///     >>> blob.shape
///     (1, 3, 224, 224)
///     >>> blob[0, :, 0, 0].round(3).tolist()
///     [1.0, 0.0, 0.20000000298023224]
#[pyfunction]
#[pyo3(signature = (images, scale=1.0, size=None, mean=[0.0; 3], std=[1.0; 3], order="rgb",
                    resize="stretch", fill=[0; 3]),
       text_signature = "(images, scale=1.0, size=None, mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0), \
                         order='rgb', resize='stretch', fill=(0, 0, 0))")]
#[allow(clippy::too_many_arguments)]
fn blob_from_images<'py>(
    py: Python<'py>,
    images: &Bound<'py, PyAny>,
    scale: f64,
    size: Option<(u32, u32)>,
    mean: [f64; 3],
    std: [f64; 3],
    order: &str,
    resize: &str,
    fill: [u8; 3],
) -> PyResult<Bound<'py, PyArray4<f32>>> {
    let params = BlobParams {
        size: size.map(|s| checked_size("size", s)).transpose()?,
        order: choice("order", order, ORDERS)?,
        resize: resize_mode(resize, fill)?,
        mean,
        scale,
        std,
    };
    let is_image = |a: &Bound<'_, PyUntypedArray>| a.ndim() < 4;
    let images = if images.cast::<PyUntypedArray>().is_ok_and(is_image) {
        vec![read_image("images", images)?]
    } else {
        let images = images.try_iter()?.enumerate();
        images
            .map(|(i, image)| read_image(&format!("images[{i}]"), &image?))
            .collect::<PyResult<Vec<_>>>()?
    };
    if images.is_empty() {
        return Err(value_error("images", "expected at least one image"));
    }
    if let Some((width, height)) = params.size {
        // An image is resized to 8-bit colors, and its planes are float32.
        let pixels = width as usize * height as usize;
        let planes = images.len().saturating_mul(3 * size_of::<f32>());
        fits_in_memory("size", pixels, planes.saturating_add(3))?;
    }
    let blob = run(py, "blob_from_images", || {
        Ok(cv_dnn::blob_from_images(&images, &params)?)
    })?;
    let &[n, c, h, w] = blob.shape() else {
        return Err(value_error("images", "expected images"));
    };
    match blob.into_data() {
        TensorData::F32(data) => array1(py, data).reshape([n, c, h, w]),
        other => Err(value_error(
            "images",
            format!("a blob of {}", other.element_type()),
        )),
    }
}

fn read_image(name: &str, image: &Bound<'_, PyAny>) -> PyResult<DynamicImage> {
    let gray = image.cast::<PyUntypedArray>().is_ok_and(|a| a.ndim() == 2);
    Ok(if gray {
        Gray::read(name, image)?.image.into()
    } else {
        read_rgb(name, image)?.into()
    })
}

/// Bring points of a network's input back to the image, such as the corners of detected boxes.
///
/// Args:
///     points: (N, 2) float64 (x, y) in the blob. For boxes (x1, y1, x2, y2) give
///         ``boxes.reshape(-1, 2)``.
///     image_size: (width, height) of the image.
///     size: (width, height) of the blob, as for `blob_from_images`.
///     resize: as for `blob_from_images`.
///
/// Returns:
///     (N, 2) float64 in the image, where 0 is the left or upper edge of the first pixel. Points
///     on the border of a letterbox are outside of the image.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import dnn
///     >>> center = np.array([[320.0, 320.0]])
///     >>> dnn.blob_to_image(center, (1280, 720), (640, 640), resize="letterbox")
///     array([[640., 360.]])
#[pyfunction]
#[pyo3(signature = (points, image_size, size, resize="stretch"))]
fn blob_to_image<'py>(
    py: Python<'py>,
    points: &Bound<'py, PyAny>,
    image_size: (u32, u32),
    size: (u32, u32),
    resize: &str,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let points = points2("points", points)?;
    let (width, height) = checked_size("image_size", image_size)?;
    let params = BlobParams {
        size: Some(checked_size("size", size)?),
        resize: resize_mode(resize, [0; 3])?,
        ..BlobParams::default()
    };
    let placement = params
        .placement(width, height)
        .map_err(crate::errors::Error::from)?;
    let back = points.into_iter().map(|[x, y]| placement.to_image(x, y));
    rows(py, back.map(<[f64; 2]>::from))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Net>()?;
    m.add_class::<TensorInfo>()?;
    functions!(m, blob_from_images, blob_to_image);
    Ok(())
}
