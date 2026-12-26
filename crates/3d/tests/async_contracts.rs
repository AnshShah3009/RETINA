//! The async wrappers report failures and keep the order of their input.

use cv_3d::async_ops::{batch_icp_async, integrate_depth_async, parallel_map};
use nalgebra::{Matrix4, Point3, Vector3};
use std::time::Duration;

/// The error was thrown away and the unchanged volume returned as `Ok`.
#[tokio::test]
async fn a_depth_image_that_is_too_short_is_an_error() {
    let integrate = |pixels: usize, voxels: usize| {
        integrate_depth_async(
            vec![1.0; pixels],
            4,
            4,
            Matrix4::identity(),
            [2.0, 2.0, 2.0, 2.0],
            vec![1.0; voxels],
            vec![0.0; voxels],
            0.1,
            0.3,
        )
    };
    assert!(integrate(16, 27).await.is_ok());
    assert!(integrate(15, 27).await.is_err());
    assert!(integrate(16, 28).await.is_err());
}

#[tokio::test]
async fn results_come_in_the_order_of_the_items() {
    let slow_first = |i: u64| async move {
        tokio::time::sleep(Duration::from_millis(5 * (8 - i))).await;
        i
    };
    let items: Vec<u64> = (0..8).collect();
    for limit in [0, 1, 4, 100] {
        assert_eq!(parallel_map(items.clone(), limit, slow_first).await, items);
    }
}

#[tokio::test]
async fn lists_of_different_length_are_an_error() {
    let cloud = vec![Point3::<f32>::origin(); 10];
    let normals = vec![Vector3::z(); 10];
    let short = batch_icp_async(
        vec![cloud.clone(); 2],
        vec![cloud; 2],
        vec![normals],
        1.0,
        5,
    );
    assert!(short.await.is_err());
}
