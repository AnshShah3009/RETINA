//! LAS classes and return numbers that do not fit the old point formats, the
//! overlap class 12, and headers that promise more than the file holds.
#![cfg(feature = "las")]

use cv_io::{LasData, filter_by_classification, point_cloud_to_las, read_las, write_las};
use nalgebra::Point3;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};

struct TempFile(PathBuf);

impl TempFile {
    fn new(name: &str) -> Self {
        let name = format!("cv_io_las_{}_{name}", std::process::id());
        Self(std::env::temp_dir().join(name))
    }

    fn with(name: &str, bytes: &[u8]) -> Self {
        let file = Self::new(name);
        std::fs::write(&file.0, bytes).unwrap();
        file
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// A LAS 1.2 header (227 bytes) for point format 0, as in the specification.
fn header(points: u32, record_length: u16) -> Vec<u8> {
    let mut h = b"LASF".to_vec();
    h.extend([0; 20]); // source id, encoding, GUID
    h.extend([1, 2]);
    h.extend([0; 64]); // system and software
    h.extend([1, 0]); // day
    h.extend(2020u16.to_le_bytes());
    h.extend(227u16.to_le_bytes());
    h.extend(227u32.to_le_bytes()); // offset to the points
    h.extend(0u32.to_le_bytes());
    h.push(0);
    h.extend(record_length.to_le_bytes());
    h.extend(points.to_le_bytes());
    h.extend([0; 20]); // points by return
    for v in [
        0.001, 0.001, 0.001, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0f64,
    ] {
        h.extend(v.to_le_bytes());
    }
    assert_eq!(h.len(), 227);
    h
}

fn record(x: i32, class: u8) -> [u8; 20] {
    let mut r = [0; 20];
    r[..4].copy_from_slice(&x.to_le_bytes());
    r[14] = 0b001_001; // return 1 of 1
    r[15] = class;
    r
}

fn cloud(classes: &[u8]) -> LasData {
    let points = (0..classes.len()).map(|i| Point3::new(i as f32, 0.0, 0.0));
    let mut data = point_cloud_to_las(&cv_core::PointCloud::new(points.collect()));
    data.classifications = Some(classes.to_vec());
    data
}

fn round_trip(data: &LasData, name: &str) -> LasData {
    let file = TempFile::new(name);
    write_las(&file.0, data).unwrap_or_else(|e| panic!("{name}: {e}"));
    let back = read_las(&file.0).unwrap_or_else(|e| panic!("{name}: {e}"));
    assert_eq!(back.points, data.points, "{name}");
    back
}

/// The point data format of a written file, from byte 104 of its header.
fn point_format(data: &LasData, name: &str) -> u8 {
    let file = TempFile::new(name);
    write_las(&file.0, data).unwrap();
    std::fs::read(&file.0).unwrap()[104]
}

/// Class 12 marks overlap points in LAS 1.1 to 1.3. Class 28 has the same low
/// four bits; the flag bits above the class must not matter either.
#[test]
fn the_overlap_class_is_read() {
    let mut bytes = header(5, 20);
    for (i, class) in [2, 12, 12, 28, 12 | 0x80].into_iter().enumerate() {
        bytes.extend(record(500 * i as i32, class));
    }
    let file = TempFile::with("overlap.las", &bytes);
    let data = read_las(&file.0).unwrap();
    assert_eq!(data.classifications, Some(vec![2, 12, 12, 28, 12]));
    assert_eq!(filter_by_classification(&data, 12).num_points, 3);
}

/// Point format 6 has an overlap flag and calls class 12 reserved, but writers
/// converted from the old formats still store it. Every class is read as it is
/// recorded, whether the flag is set or not, as laspy and PDAL do: airborne
/// surveys set the flag on many points of class 1, which must stay 1.
#[test]
fn the_extended_formats_give_the_recorded_class() {
    let classes = [12, 12, 1, 1, 2, 28, 64];
    let overlap = [false, true, true, false, true, true, true];
    let mut data = cloud(&classes);
    data.number_of_returns = Some(vec![8; classes.len()]); // needs format 6
    let file = TempFile::new("reserved.las");
    write_las(&file.0, &data).unwrap();
    let mut bytes = std::fs::read(&file.0).unwrap();
    let points = u32::from_le_bytes(bytes[96..100].try_into().unwrap()) as usize;
    for (i, (class, overlap)) in classes.into_iter().zip(overlap).enumerate() {
        let record = points + 30 * i;
        bytes[record + 15] = u8::from(overlap) << 3;
        bytes[record + 16] = class;
    }
    std::fs::write(&file.0, bytes).unwrap();
    let back = read_las(&file.0).unwrap();
    assert_eq!(back.classifications, Some(classes.to_vec()));
}

/// `las::Point` cannot hold class 12, so its record is checked byte by byte: the
/// flag in bit 3 of byte 15, and the class in byte 16.
#[test]
fn class_12_is_recorded_beside_an_extended_class() {
    let mut data = cloud(&[12, 64, 1]);
    data.intensities = Some(vec![1.0; 3]);
    data.return_numbers = Some(vec![2; 3]);
    data.number_of_returns = Some(vec![9; 3]);
    data.gps_times = Some(vec![0.5, 1.5, 2.5]);
    let file = TempFile::new("beside.las");
    write_las(&file.0, &data).unwrap();
    let bytes = std::fs::read(&file.0).unwrap();
    // LAS 1.4: number of points at 247, points by return from 255 on.
    let count = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
    assert_eq!([count(247), count(255), count(263)], [3, 0, 3]);
    let points = u32::from_le_bytes(bytes[96..100].try_into().unwrap()) as usize;
    let flags = [0, 1, 2].map(|i| [bytes[points + 30 * i + 15], bytes[points + 30 * i + 16]]);
    assert_eq!(flags, [[8, 12], [0, 64], [0, 1]]);

    let back = read_las(&file.0).unwrap();
    assert_eq!(back.points, data.points);
    assert_eq!(back.classifications, data.classifications);
    assert_eq!(back.intensities, data.intensities);
    assert_eq!(back.return_numbers, data.return_numbers);
    assert_eq!(back.number_of_returns, data.number_of_returns);
    assert_eq!(back.gps_times, data.gps_times);
}

#[test]
fn every_class_survives_a_round_trip() {
    // 0..=31 fit the five bits of the old formats.
    let old: Vec<u8> = (0..=31).collect();
    assert_eq!(
        round_trip(&cloud(&old), "old.las").classifications,
        Some(old.clone())
    );
    assert_eq!(point_format(&cloud(&old), "old_format.las"), 0);

    let all: Vec<u8> = (0..=255).collect();
    for name in ["all.las", "all.laz"] {
        let mut data = cloud(&all);
        assert_eq!(round_trip(&data, name).classifications, Some(all.clone()));
        data.colors = Some(vec![Point3::new(1.0, 0.0, 0.2); all.len()]);
        data.gps_times = Some((0..all.len()).map(|i| i as f64 + 0.5).collect());
        let back = round_trip(&data, name);
        assert_eq!(back.classifications, Some(all.clone()));
        assert_eq!(back.colors, data.colors);
        assert_eq!(back.gps_times, data.gps_times);
    }
    assert_eq!(point_format(&cloud(&all), "all_format.las"), 6);
}

#[test]
fn up_to_fifteen_returns_survive_a_round_trip() {
    let mut data = cloud(&[1, 1, 1]);
    data.return_numbers = Some(vec![9, 1, 15]);
    data.number_of_returns = Some(vec![9, 1, 15]);
    let back = round_trip(&data, "returns.las");
    assert_eq!(back.return_numbers, data.return_numbers);
    assert_eq!(back.number_of_returns, data.number_of_returns);
}

/// No LAS format holds a return number above 15. That is known before the file
/// is created, so none may be left behind.
#[test]
fn a_return_number_above_fifteen_leaves_no_file() {
    let file = TempFile::new("sixteen.las");
    let mut data = cloud(&[1, 1]);
    data.number_of_returns = Some(vec![1, 16]);
    assert!(write_las(&file.0, &data).is_err());
    assert!(!file.0.exists());
}

/// Held by the tests that measure memory or need much of it, because
/// `cargo test` runs all tests of this file in one process.
fn memory_to_itself() -> MutexGuard<'static, ()> {
    static MEMORY: Mutex<()> = Mutex::new(());
    MEMORY.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Peak resident memory of this process in bytes.
#[cfg(target_os = "linux")]
fn peak_memory() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find(|l| l.starts_with("VmHWM:")).unwrap();
    1024 * line
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse::<u64>()
        .unwrap()
}

/// The size of a batch followed from the header alone: 16384 records of 65535
/// bytes were zeroed (1 GiB) before the first read found the file to be empty,
/// and a million of them would have been 64 GiB.
#[test]
#[cfg(target_os = "linux")]
fn a_header_without_points_costs_no_memory() {
    let _alone = memory_to_itself();
    let before = peak_memory();
    let file = TempFile::with("hostile.las", &header(1 << 14, 65535));
    assert!(read_las(&file.0).is_err());
    let grown = peak_memory() - before;
    assert!(grown < 100 << 20, "the reader touched {grown} bytes");
}

/// LAS 1.4 may continue after the points with an "extended record" that states
/// its own length in eight bytes.
#[test]
#[cfg(target_os = "linux")]
fn an_extended_record_longer_than_the_file_costs_no_memory() {
    let _alone = memory_to_itself();
    let file = TempFile::new("evlr.las");
    write_las(&file.0, &cloud(&[1])).unwrap();
    let mut bytes = std::fs::read(&file.0).unwrap();
    let start = bytes.len() as u64;
    bytes[235..243].copy_from_slice(&start.to_le_bytes());
    bytes[243..247].copy_from_slice(&1u32.to_le_bytes());
    bytes.extend([0; 60]);
    let length = start as usize + 20;
    let empty = TempFile::with("evlr_empty.las", &bytes);
    assert_eq!(read_las(&empty.0).unwrap().num_points, 1);

    bytes[length..length + 8].copy_from_slice(&(1u64 << 30).to_le_bytes());
    let hostile = TempFile::with("evlr_hostile.las", &bytes);
    let before = peak_memory();
    assert!(read_las(&hostile.0).is_err());
    let grown = peak_memory() - before;
    assert!(grown < 100 << 20, "the reader touched {grown} bytes");
}

/// Truncated files are refused, whatever the header adds up to.
#[test]
fn a_count_that_overflows_is_an_error() {
    let file = TempFile::new("count.las");
    write_las(&file.0, &cloud(&[1])).unwrap();
    let mut bytes = std::fs::read(&file.0).unwrap();
    bytes[107..111].copy_from_slice(&0u32.to_le_bytes());
    bytes[247..255].copy_from_slice(&u64::MAX.to_le_bytes());
    let hostile = TempFile::with("count_hostile.las", &bytes);
    assert!(read_las(&hostile.0).is_err());
}

/// Records with extra bytes are read in batches that depend on their size.
#[test]
fn long_records_are_read_completely() {
    let _alone = memory_to_itself();
    let n = 20_000; // 80 MB, more than one batch
    let mut bytes = header(n, 4000);
    for i in 0..n {
        bytes.extend(record(i as i32, 2));
        bytes.resize(bytes.len() + 3980, 0);
    }
    let file = TempFile::with("long.las", &bytes);
    let data = read_las(&file.0).unwrap();
    assert_eq!(data.num_points, n as usize);
    for (i, p) in data.points.iter().enumerate() {
        assert_eq!(p.x, (i as f64 * 0.001) as f32);
    }
}
