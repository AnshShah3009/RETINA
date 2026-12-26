//! Thousands of damaged dataset files: every reader must return, with a value
//! or an error, and never panic. The damage is random with a fixed seed.

use cv_core::Result;
use cv_io::datasets::{colmap, euroc, kalibr, kitti, tum};
use std::path::{Path, PathBuf};

const ROUNDS: usize = 1500;

/// Tokens that parsers trip over.
const TOKENS: [&str; 14] = [
    "nan",
    "-inf",
    "1e999",
    "-1",
    "0",
    "18446744073709551615",
    "[",
    "]",
    ":",
    "- ",
    "\n",
    "#",
    "\"",
    "\u{e9}",
];

/// The generator SplitMix64, since the crate does not depend on `rand`.
struct Rng(u64);

impl Rng {
    /// A number below `n`.
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % n as u64) as usize
    }
}

/// One to three changes: a byte, a cut, a lost piece, a repeated piece, a token.
fn damage(original: &[u8], rng: &mut Rng) -> Vec<u8> {
    let mut bytes = original.to_vec();
    for _ in 0..1 + rng.below(3) {
        if bytes.is_empty() {
            break;
        }
        let at = rng.below(bytes.len());
        let end = (at + 1 + rng.below(39)).min(bytes.len());
        match rng.below(5) {
            0 => bytes[at] = rng.below(256) as u8,
            1 => bytes.truncate(at),
            2 => drop(bytes.drain(at..end)),
            3 => {
                let piece = bytes[at..end].to_vec();
                bytes.splice(at..at, piece);
            }
            _ => {
                let token = TOKENS[rng.below(TOKENS.len())];
                bytes.splice(at..at, token.bytes());
            }
        }
    }
    bytes
}

/// Damage `original` many times. Some of the files must still be readable and
/// some not, or the damage does not test much.
fn attack(name: &str, original: &[u8], read: impl Fn(&Path) -> Result<()>) {
    let path: PathBuf =
        std::env::temp_dir().join(format!("retina_mutation_{}_{name}", std::process::id()));
    std::fs::write(&path, original).unwrap();
    read(&path).expect(name);
    let mut rng = Rng(7);
    let mut accepted = 0;
    for _ in 0..ROUNDS {
        std::fs::write(&path, damage(original, &mut rng)).unwrap();
        accepted += usize::from(read(&path).is_ok());
    }
    std::fs::remove_file(&path).unwrap();
    assert!((1..ROUNDS).contains(&accepted), "{name}: {accepted}");
}

fn fixture(name: &str) -> Vec<u8> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/colmap_rig");
    std::fs::read(dir.join(name)).unwrap()
}

#[test]
fn colmap_rigs_and_frames() {
    // Whatever is accepted must also survive being written.
    let out = std::env::temp_dir().join(format!("retina_mutation_out_{}", std::process::id()));
    let rigs = |rigs: Vec<colmap::Rig>| {
        // A rig without sensors can be read, but COLMAP itself cannot use it.
        if rigs.iter().all(|r| !r.sensors.is_empty()) {
            colmap::write_rigs_binary(&out, &rigs).unwrap();
            assert_eq!(colmap::read_rigs_binary(&out).unwrap().len(), rigs.len());
        }
        Ok(())
    };
    attack("rigs.bin", &fixture("rigs.bin"), |p| {
        rigs(colmap::read_rigs_binary(p)?)
    });
    attack("rigs.txt", &fixture("rigs.txt"), |p| {
        rigs(colmap::read_rigs_text(p)?)
    });
    let frames = |frames: Vec<colmap::Frame>| {
        colmap::write_frames_text(&out, &frames).unwrap();
        assert_eq!(colmap::read_frames_text(&out).unwrap().len(), frames.len());
        Ok(())
    };
    attack("frames.bin", &fixture("frames.bin"), |p| {
        frames(colmap::read_frames_binary(p)?)
    });
    attack("frames.txt", &fixture("frames.txt"), |p| {
        frames(colmap::read_frames_text(p)?)
    });
    std::fs::remove_file(&out).unwrap();
}

#[test]
fn kitti_files() {
    let camera = "S_00: 1.392e+03 5.12e+02\nK_00: 984 0 690 0 980 233 0 0 1\n\
                  D_00: -0.37 0.2 0.001 0.002 -0.07\nR_00: 1 0 0 0 1 0 0 0 1\nT_00: 0 0 0\n\
                  S_rect_00: 1242 375\nR_rect_00: 1 0 0 0 1 0 0 0 1\n\
                  P_rect_00: 721 0 609 0 0 721 172 0 0 0 1 0\n";
    attack("cam_to_cam", camera.as_bytes(), |p| {
        kitti::read_raw_cameras(p).map(drop)
    });
    let p = "700 0 600 0 0 700 180 0 0 0 1 0\n";
    let calibration = format!("P0: {p}P1: {p}P2: {p}P3: {p}Tr: 0 -1 0 0 0 0 -1 0 1 0 0 0\n");
    attack("calib", calibration.as_bytes(), |p| {
        let c = kitti::read_calibration(p)?;
        assert!(c.baseline(0, 1).is_finite() && c.intrinsics(3, 1, 1).fx > 0.0);
        Ok(())
    });
    let record = "49.0 8.4 112.5 0.02 -0.01 1.25 3 1 3 0.1 0.2 0.5 -0.3 9.8 0.4 -0.2 9.7 \
                  0.01 0.02 0.03 0.04 0.05 0.06 0.05 0.03 4 10 4 4 0\n";
    attack("oxts", record.repeat(3).as_bytes(), |p| {
        for pose in kitti::oxts_poses(&kitti::read_oxts_file(p)?) {
            assert!(pose.translation.iter().all(|v| v.is_finite()));
        }
        Ok(())
    });
    attack(
        "timestamps",
        b"2011-09-26 13:02:25.594360375\n2011-09-26 13:02:25.694364421\n",
        |p| kitti::read_timestamps(p).map(drop),
    );
}

#[test]
fn visual_inertial_files() {
    let sensor = "comment: \"a: b\" # c\nT_BS:\n  cols: 4\n  rows: 4\n\
                  \x20 data: [0.0, -1.0, 0.0, 0.05,\n    1.0, 0.0, 0.0, 0.1,\n\
                  \x20   0.0, 0.0, 1.0, 0.2,\n    0.0, 0.0, 0.0, 1.0]\n\
                  rate_hz: 20\nresolution: [752, 480]\ncamera_model: pinhole\n\
                  intrinsics: [458.6, 457.2, 367.2, 248.3]\n\
                  distortion_model: radial-tangential\n\
                  distortion_coefficients: [-0.28, 0.07, 0.0002, 0.00002]\n";
    attack("sensor.yaml", sensor.as_bytes(), |p| {
        euroc::read_camera_sensor(p).map(drop)
    });
    let camera = "  camera_model: pinhole\n  distortion_coeffs: [0.1, 0.2, 0.3, 0.4]\n\
                  \x20 distortion_model: equidistant\n  intrinsics: [190, 191, 254, 256]\n\
                  \x20 resolution: [512, 512]\n";
    let rows = "  - [1.0, 0.0, 0.0, -0.1]\n  - [0.0, 1.0, 0.0, 0.0]\n\
                \x20 - [0.0, 0.0, 1.0, 0.0]\n  - [0.0, 0.0, 0.0, 1.0]\n";
    let chain = format!("cam0:\n{camera}cam1:\n{camera}  T_cn_cnm1:\n{rows}");
    attack("camchain.yaml", chain.as_bytes(), |p| {
        kalibr::read_camera_chain(p).map(drop)
    });
    attack(
        "imu.csv",
        b"#t\n1403636579758555392,-0.1,0.1,0,8,0,-2.5\n",
        |p| euroc::read_imu(p).map(drop),
    );
    attack(
        "mocap.csv",
        b"#t\n1520530308199447626,1,2,3,0.7,0,0,0.7\n",
        |p| euroc::read_trajectory(p).map(drop),
    );
    attack(
        "times.txt",
        b"00000 1446201403.18 0.186\n00001 1446201403.2\n",
        |p| tum::read_exposures(p).map(drop),
    );
}
