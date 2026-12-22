//! What runs a network, and the options that choose it.

mod tract;

pub(crate) use self::tract::TractBackend;

use std::path::Path;

/// Where a model comes from.
#[derive(Clone, Copy)]
pub(crate) enum ModelSource<'a> {
    File(&'a Path),
    Bytes(&'a [u8]),
}

/// How to load a model. The default is what [`crate::DnnNet::load`] does.
///
/// ```
/// use cv_dnn::LoadOptions;
///
/// // A model exported with a free batch size, pinned to batches of 8.
/// let options = LoadOptions::new().input_shape("images", [8, 3, 640, 640]);
/// # let _ = options;
/// ```
#[derive(Debug, Clone, Default)]
pub struct LoadOptions {
    pub(crate) input_shapes: Vec<(String, Vec<usize>)>,
    pub(crate) threads: Option<usize>,
}

impl LoadOptions {
    /// The defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// Fix the shape of one input.
    ///
    /// Models exported with free dimensions run without this, but a fixed shape
    /// lets the engine plan ahead, and some models only load with one.
    pub fn input_shape(mut self, input: impl Into<String>, shape: impl Into<Vec<usize>>) -> Self {
        self.input_shapes.push((input.into(), shape.into()));
        self
    }

    /// Run the network on `threads` threads of its own.
    ///
    /// Without this it uses the rayon pool that [`crate::DnnNet::run`] is
    /// called from, so `ResourceGroup::run(|| net.run(..))` keeps it on the
    /// threads of that group. The outputs do not depend on the thread count.
    /// Zero counts as one.
    pub fn threads(mut self, threads: usize) -> Self {
        self.threads = Some(threads.max(1));
        self
    }
}
