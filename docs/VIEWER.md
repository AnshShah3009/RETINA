# The viewer

```sh
cargo run -p cv-viewer --example demo                     # a striped cube
cargo run -p cv-viewer --example demo -- --image a.png    # a photograph, brightness as depth
```

The window draws point clouds with `wgpu`. Drag to orbit, scroll to move closer or away.
Each point is a disc with a fixed radius in pixels. Points in front hide the points
behind them. There are no meshes, lines or labels yet; see [GAPS.md](../GAPS.md).

## In your own eframe application

`NativeViewer::new` and `PointCloudRenderer::new` work in a window without a depth buffer,
which is eframe's default. The points of the cloud drawn last then lie on top. For a depth
buffer, ask eframe for one and pass its format on:

```rust,ignore
let options = eframe::NativeOptions { depth_buffer: 32, ..Default::default() };
let depth = egui_wgpu::depth_format_from_bits(options.depth_buffer, options.stencil_buffer);
eframe::run_native("title", options, Box::new(move |cc| {
    Ok(Box::new(NativeViewer::with_depth_format(cc, depth)))
}))
```

The two formats must agree, or `wgpu` stops the program at the first frame.

## Looking at what is drawn

A test can write the frame it renders, without a window. Look at the picture before you
reason about matrices: five defects of the renderer passed every test that only checked
numbers.

```sh
PC_IMAGE=a.png PC_DUMP=/tmp/f.rgb cargo test -p cv-viewer --lib the_pipeline_actually
python3 -c "from PIL import Image; Image.frombytes('RGB',(320,240),open('/tmp/f.rgb','rb').read()).save('/tmp/f.png')"
```

Without `PC_IMAGE` it draws the cube. `PC_CAP` limits the number of points and
`PC_NOCOLOR` paints them grey. The defects found so far are in [bug-log.md](bug-log.md).
