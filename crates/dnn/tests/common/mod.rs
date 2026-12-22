pub mod networks;
pub mod onnx;

/// Write a model to cargo's scratch folder for this crate's tests.
#[allow(dead_code)]
pub fn model_file(name: &str, model: &[u8]) -> std::path::PathBuf {
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::write(&path, model).expect("write the model");
    path
}
