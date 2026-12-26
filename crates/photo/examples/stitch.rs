//! Stitches photos: `stitch [--scans] [--plane | --cylinder] output.jpg input...`

use cv_photo::{Error, Projection, Result, Stitcher};
use std::time::Instant;

fn main() -> Result<()> {
    let mut stitcher = Stitcher::new();
    let mut files = Vec::new();
    for argument in std::env::args().skip(1) {
        match argument.as_str() {
            "--scans" => stitcher = Stitcher::scans(),
            "--plane" => stitcher.projection = Projection::Plane,
            "--cylinder" => stitcher.projection = Projection::Cylindrical,
            _ => files.push(argument),
        }
    }
    let Some((output, inputs)) = files.split_first() else {
        return Err(Error::InvalidInput("expected an output and inputs".into()));
    };
    let failed = |e: image::ImageError| Error::InvalidInput(e.to_string());
    let images = inputs
        .iter()
        .map(|file| Ok(image::open(file).map_err(failed)?.to_rgb8()))
        .collect::<Result<Vec<_>>>()?;

    let start = Instant::now();
    let alignment = stitcher.align(&images)?;
    println!("aligned in {:.2?}", start.elapsed());
    for camera in &alignment.cameras {
        let (k, r) = (&camera.intrinsics, &camera.rotation);
        let file = &inputs[camera.image];
        println!(
            "{file}: focal length {:.3}, {:.8?}",
            k[(0, 0)],
            r.as_slice()
        );
    }
    println!("rms error {:.3} pixels", alignment.rms_error);

    let start = Instant::now();
    let panorama = stitcher.compose(&images, &alignment)?;
    println!(
        "{:?} pixels in {:.2?}",
        panorama.image.dimensions(),
        start.elapsed()
    );
    for camera in &alignment.cameras {
        let place = panorama.locate(camera.image, [0.0, 0.0]);
        println!("{} starts at {place:.2?}", inputs[camera.image]);
    }
    panorama.image.save(output).map_err(failed)
}
