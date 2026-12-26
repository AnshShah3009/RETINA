//! What a `UnifiedBuffer` holds on the host and on the device after uploads,
//! downloads and writes on either side.

mod noop_gpu;

use cv_hal::gpu_kernels::buffer_utils::read_buffer;
use cv_runtime::{SubmissionIndex, UnifiedBuffer};
use noop_gpu::NoopGpu;

/// The first `len` elements on the device.
fn on_device(gpu: &NoopGpu, buffer: &UnifiedBuffer<u8>, len: usize) -> Vec<u8> {
    pollster::block_on(read_buffer(
        gpu.context.device.clone(),
        &gpu.context.queue,
        buffer.device_buffer().unwrap(),
        0,
        len,
    ))
    .unwrap()
}

/// Stands for a kernel that overwrites the buffer.
fn kernel_writes(gpu: &NoopGpu, buffer: &mut UnifiedBuffer<u8>, data: &[u8]) {
    let queue = &gpu.context.queue;
    queue.write_buffer(buffer.device_buffer().unwrap(), 0, data);
    buffer.mark_device_write(SubmissionIndex(1));
}

#[test]
fn a_host_write_after_device_writes_is_uploaded() {
    let gpu = noop_gpu::register();
    let mut buffer = UnifiedBuffer::with_data(vec![1u8; 4]);
    buffer.sync_to_device(gpu.id).unwrap();
    for value in [2, 3, 4] {
        kernel_writes(&gpu, &mut buffer, &[value; 4]);
    }

    buffer.host_view_mut().fill(9);
    buffer.mark_host_dirty();
    assert!(!buffer.device_data_valid());
    buffer.sync_to_device(gpu.id).unwrap();
    assert_eq!(on_device(&gpu, &buffer, 4), [9; 4]);
}

#[test]
fn a_device_write_after_host_writes_is_downloaded() {
    let gpu = noop_gpu::register();
    let mut buffer = UnifiedBuffer::with_data(vec![1u8; 4]);
    buffer.sync_to_device(gpu.id).unwrap();
    for _ in 0..3 {
        buffer.mark_host_dirty();
    }
    // The kernel overwrites everything, so the host's writes need no upload.
    kernel_writes(&gpu, &mut buffer, &[5; 4]);
    assert!(!buffer.host_data_valid());
    buffer.sync_to_host_blocking().unwrap();
    assert_eq!(*buffer.host_view(), [5; 4]);
}

#[test]
fn uploading_a_slice_keeps_the_device_result_around_it() {
    let gpu = noop_gpu::register();
    let mut buffer = UnifiedBuffer::with_data((0u8..16).collect::<Vec<_>>());
    buffer.sync_to_device(gpu.id).unwrap();
    let result: Vec<u8> = (100..116).collect();
    kernel_writes(&gpu, &mut buffer, &result);

    // Neither end of the slice is on a 4-byte boundary.
    let slice = buffer.create_slice(5, 6).unwrap();
    buffer.host_view_mut()[5..11].fill(7);
    buffer.sync_slice_to_device(gpu.id, slice).unwrap();

    let expected = [
        100, 101, 102, 103, 104, 7, 7, 7, 7, 7, 7, 111, 112, 113, 114, 115,
    ];
    assert_eq!(on_device(&gpu, &buffer, 16), expected);
    buffer.sync_to_host_blocking().unwrap();
    assert_eq!(*buffer.host_view(), expected);
}

#[test]
fn uploading_a_slice_does_not_hide_other_host_writes() {
    let gpu = noop_gpu::register();
    let mut buffer = UnifiedBuffer::with_data(vec![1u8; 8]);
    buffer.sync_to_device(gpu.id).unwrap();
    buffer.host_view_mut().fill(9);
    buffer.mark_host_dirty();

    let slice = buffer.create_slice(0, 4).unwrap();
    buffer.sync_slice_to_device(gpu.id, slice).unwrap();
    assert_eq!(on_device(&gpu, &buffer, 8), [9, 9, 9, 9, 1, 1, 1, 1]);
    buffer.sync_to_device(gpu.id).unwrap();
    assert_eq!(on_device(&gpu, &buffer, 8), [9; 8]);
}

/// wgpu writes whole 4-byte words only.
#[test]
fn sizes_and_offsets_need_not_be_multiples_of_four() {
    let gpu = noop_gpu::register();
    let image: Vec<u8> = (1..=25).collect();
    let mut buffer = UnifiedBuffer::with_data(image.clone());
    buffer.sync_to_device(gpu.id).unwrap();
    assert_eq!(on_device(&gpu, &buffer, 25), image);

    // Smaller than one word.
    let mut small = UnifiedBuffer::with_data(vec![1u8, 2, 3]);
    small.sync_to_device(gpu.id).unwrap();
    assert_eq!(on_device(&gpu, &small, 3), [1, 2, 3]);

    // The last element shares its word with bytes past the end of the buffer.
    for (offset, size) in [(1, 6), (23, 2), (24, 1), (3, 0)] {
        let slice = buffer.create_slice(offset, size).unwrap();
        buffer.host_view_mut()[offset..offset + size].fill(200);
        buffer.sync_slice_to_device(gpu.id, slice).unwrap();
        let host = buffer.host_view().clone();
        assert_eq!(on_device(&gpu, &buffer, 25), host, "slice {offset}+{size}");
    }
}

#[test]
fn a_device_result_survives_the_move_to_another_device() {
    let first = noop_gpu::register();
    let second = noop_gpu::register();
    assert_ne!(first.id, second.id);
    let mut buffer = UnifiedBuffer::with_data(vec![1u8; 4]);
    buffer.sync_to_device(first.id).unwrap();
    kernel_writes(&first, &mut buffer, &[5; 4]);

    buffer.sync_to_device(second.id).unwrap();
    assert_eq!(on_device(&second, &buffer, 4), [5; 4]);
}

/// The CPU is not a device to upload to. Asking for it must not cost the copy
/// that the GPU has.
#[test]
fn a_failed_move_keeps_the_device_copy() {
    let gpu = noop_gpu::register();
    let cpu = cv_runtime::registry().unwrap().default_cpu().id();
    let mut buffer = UnifiedBuffer::with_data(vec![1u8; 4]);
    buffer.sync_to_device(gpu.id).unwrap();
    kernel_writes(&gpu, &mut buffer, &[5; 4]);

    assert!(buffer.sync_to_device(cpu).is_err());
    assert_eq!(buffer.device_id(), Some(gpu.id));
    buffer.sync_to_device(gpu.id).unwrap();
    assert_eq!(on_device(&gpu, &buffer, 4), [5; 4]);
}

/// Uploading a slice to another device moves the buffer there. The slice comes
/// from the host, the rest from the device that has the current data.
#[test]
fn a_slice_uploaded_to_another_device_is_not_lost() {
    let first = noop_gpu::register();
    let second = noop_gpu::register();
    let mut buffer = UnifiedBuffer::with_data(vec![1u8; 8]);
    buffer.sync_to_device(first.id).unwrap();
    kernel_writes(&first, &mut buffer, &[5; 8]);
    buffer.host_view_mut()[2..4].copy_from_slice(&[9, 9]);

    let slice = buffer.create_slice(2, 2).unwrap();
    buffer.sync_slice_to_device(second.id, slice).unwrap();
    assert_eq!(on_device(&second, &buffer, 8), [5, 5, 9, 9, 5, 5, 5, 5]);
}

#[test]
fn an_empty_buffer_goes_to_the_device_and_back() {
    let gpu = noop_gpu::register();
    let mut buffer: UnifiedBuffer<u8> = UnifiedBuffer::new(0);
    buffer.sync_to_device(gpu.id).unwrap();
    let slice = buffer.create_slice(0, 0).unwrap();
    buffer.sync_slice_to_device(gpu.id, slice).unwrap();
    buffer.mark_device_write(SubmissionIndex(1));
    buffer.sync_slice_to_device(gpu.id, slice).unwrap();
    buffer.sync_to_host_blocking().unwrap();
    assert!(buffer.host_view().is_empty());

    buffer.mark_device_write(SubmissionIndex(2));
    pollster::block_on(buffer.sync_to_host()).unwrap();
    assert!(buffer.host_data_valid());
}

/// `host_view_mut` hands out the `Vec`, so its length can change.
#[test]
fn a_host_vector_of_another_length_is_an_error() {
    let gpu = noop_gpu::register();
    let mut buffer = UnifiedBuffer::with_data(vec![1u8; 4]);
    buffer.sync_to_device(gpu.id).unwrap();
    let slice = buffer.create_slice(0, 4).unwrap();
    for length in [2, 1000] {
        buffer.host_view_mut().resize(length, 0);
        buffer.mark_host_dirty();
        assert!(buffer.sync_to_device(gpu.id).is_err());
        assert!(buffer.sync_slice_to_device(gpu.id, slice).is_err());
    }
}

#[test]
fn a_dropped_buffer_gives_back_its_device_memory() {
    let gpu = noop_gpu::register();
    let live = || {
        let report = gpu.instance.generate_report().unwrap();
        report.hub_report().buffers.num_allocated
    };
    let before = live();
    for _ in 0..16 {
        let mut buffer: UnifiedBuffer<u8> = UnifiedBuffer::new(4096);
        buffer.sync_to_device(gpu.id).unwrap();
        assert!(live() > before);
    }
    assert_eq!(live(), before);
}
