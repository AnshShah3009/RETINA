//! Listing cameras without opening them.

use crate::Result;
use std::path::PathBuf;

/// A camera that [`open_camera`](crate::open_camera) can be asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct CameraInfo {
    /// Device number: `2` for `/dev/video2`. OpenCV's `VideoCapture(index)`
    /// takes the same number.
    pub index: u32,
    /// Device node to pass to [`open_camera`](crate::open_camera). The number
    /// in it can change when cameras are plugged in a different order.
    pub path: PathBuf,
    /// Name the driver reports, for example `Integrated Camera`.
    pub name: String,
    /// Link under `/dev/v4l/by-path` that keeps pointing at the camera in this
    /// socket, whatever its number, when udev made one.
    pub stable_path: Option<PathBuf>,
    /// Whether udev recorded that the node captures video. `false` means that
    /// it left no such record and the node was listed because it is the first
    /// one of its device; a hardware codec can look like that too.
    pub capture_confirmed: bool,
}

/// List the cameras of this machine in the order of their numbers, without
/// opening any: no camera is switched on, and one that is in use is listed too.
///
/// Reads what the kernel and udev publish under `/sys/class/video4linux` and
/// `/run/udev/data`. A device usually has more than one node, and only those
/// that deliver pictures are returned. OpenCV 5.1 has
/// `cv::videoio_registry::enumerateDevices`, which opens every node to ask the
/// driver and so leaves out the ones the user may not open.
///
/// A machine without cameras gives an empty list.
///
/// # Errors
///
/// [`VideoError::Backend`](crate::VideoError::Backend) on anything but Linux, and
/// [`VideoError::Io`](crate::VideoError::Io) when the device list exists but
/// cannot be read.
///
/// # Examples
///
/// ```
/// # #[cfg(target_os = "linux")]
/// for camera in cv_videoio::list_cameras()? {
///     println!("{} {}", camera.path.display(), camera.name);
/// }
/// # Ok::<(), cv_videoio::VideoError>(())
/// ```
pub fn list_cameras() -> Result<Vec<CameraInfo>> {
    #[cfg(target_os = "linux")]
    {
        linux::cameras_under("/sys/class/video4linux".as_ref(), "/run/udev/data".as_ref())
    }
    #[cfg(not(target_os = "linux"))]
    {
        Err(crate::VideoError::Backend(
            "Listing cameras is only supported on Linux".to_string(),
        ))
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use super::CameraInfo;
    use crate::{Result, VideoError};
    use std::fs;
    use std::io::ErrorKind;
    use std::path::{Path, PathBuf};

    /// What udev's database says about a node.
    #[derive(Default)]
    struct UdevRecord {
        /// `None` without a record. Otherwise the text between the colons of
        /// `ID_V4L_CAPABILITIES=:capture:`, empty when udev knows of none.
        capabilities: Option<String>,
        stable_path: Option<PathBuf>,
    }

    fn udev_record(udev: &Path, device_number: &str) -> UdevRecord {
        let mut record = UdevRecord::default();
        let Ok(text) = fs::read_to_string(udev.join(format!("c{device_number}"))) else {
            return record;
        };
        for line in text.lines() {
            if let Some(caps) = line.strip_prefix("E:ID_V4L_CAPABILITIES=") {
                record.capabilities = Some(caps.trim_matches(':').to_string());
            } else if let Some(link) = line.strip_prefix("S:")
                && link.starts_with("v4l/by-path/")
            {
                let link = Path::new("/dev").join(link);
                // udev may make several; keep the same one on every call.
                if record.stable_path.as_ref().is_none_or(|p| link < *p) {
                    record.stable_path = Some(link);
                }
            }
        }
        record
    }

    pub(super) fn cameras_under(sysfs: &Path, udev: &Path) -> Result<Vec<CameraInfo>> {
        let entries = match fs::read_dir(sysfs) {
            Ok(entries) => entries,
            // No video device was ever registered.
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(VideoError::Io(e)),
        };
        let mut cameras = Vec::new();
        for entry in entries {
            let entry = entry.map_err(VideoError::Io)?;
            let file_name = entry.file_name();
            // Radios, teletext and sub-devices share the directory.
            let Some(index) = file_name
                .to_str()
                .and_then(|n| n.strip_prefix("video"))
                .and_then(|n| n.parse::<u32>().ok())
            else {
                continue;
            };
            let read = |attribute: &str| {
                fs::read_to_string(entry.path().join(attribute)).map(|s| s.trim().to_string())
            };
            // A node that vanishes while it is read was unplugged.
            let (Ok(name), Ok(number)) = (read("name"), read("dev")) else {
                continue;
            };
            let record = udev_record(udev, &number);
            let capabilities = record.capabilities.as_deref().unwrap_or("");
            let capture_confirmed = capabilities.split(':').any(|c| c == "capture");
            // udev does not name multi-planar capture, and a system without
            // udev names nothing. The first node of a device is then the best
            // guess: UVC cameras put their metadata node second.
            let first_node = read("index").is_ok_and(|i| i == "0");
            if capture_confirmed || (capabilities.is_empty() && first_node) {
                cameras.push(CameraInfo {
                    index,
                    path: PathBuf::from(format!("/dev/video{index}")),
                    name,
                    stable_path: record.stable_path,
                    capture_confirmed,
                });
            }
        }
        cameras.sort_by_key(|c| c.index);
        Ok(cameras)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        struct Machine(tempfile::TempDir);

        impl Machine {
            fn new() -> Self {
                let dir = tempfile::tempdir().unwrap();
                fs::create_dir_all(dir.path().join("sys")).unwrap();
                fs::create_dir_all(dir.path().join("udev")).unwrap();
                Self(dir)
            }

            fn node(&self, node: &str, name: &str, index: &str, minor: u32, udev: Option<&str>) {
                let dir = self.0.path().join("sys").join(node);
                fs::create_dir_all(&dir).unwrap();
                fs::write(dir.join("name"), format!("{name}\n")).unwrap();
                fs::write(dir.join("index"), format!("{index}\n")).unwrap();
                fs::write(dir.join("dev"), format!("81:{minor}\n")).unwrap();
                if let Some(text) = udev {
                    let file = self.0.path().join("udev").join(format!("c81:{minor}"));
                    fs::write(file, text).unwrap();
                }
            }

            fn list(&self) -> Vec<CameraInfo> {
                cameras_under(&self.0.path().join("sys"), &self.0.path().join("udev")).unwrap()
            }
        }

        /// The records are those of a laptop with a colour and an infrared
        /// camera, each with a picture node and a metadata node.
        #[test]
        fn only_nodes_that_capture_are_listed_in_numeric_order() {
            let m = Machine::new();
            m.node(
                "video10",
                "Webcam: IR camera",
                "0",
                2,
                Some("E:ID_V4L_CAPABILITIES=:capture:\n"),
            );
            m.node(
                "video2",
                "Webcam",
                "0",
                0,
                Some(
                    "S:v4l/by-id/usb-Webcam-video-index0\n\
                     S:v4l/by-path/pci-0000:65:00.4-usbv2-0:1:1.0-video-index0\n\
                     S:v4l/by-path/pci-0000:65:00.4-usb-0:1:1.0-video-index0\n\
                     E:ID_V4L_PRODUCT=Webcam\nE:ID_V4L_CAPABILITIES=:capture:\n",
                ),
            );
            m.node(
                "video3",
                "Webcam",
                "1",
                1,
                Some("E:ID_V4L_CAPABILITIES=:\n"),
            );
            m.node(
                "video4",
                "Loopback",
                "0",
                4,
                Some("E:ID_V4L_CAPABILITIES=:video_output:\n"),
            );
            m.node("radio0", "Tuner", "0", 5, None);

            let cameras = m.list();
            assert_eq!(cameras.iter().map(|c| c.index).collect::<Vec<_>>(), [2, 10]);
            assert_eq!(cameras[0].name, "Webcam");
            assert_eq!(cameras[0].path, Path::new("/dev/video2"));
            assert_eq!(
                cameras[0].stable_path.as_deref(),
                Some(Path::new(
                    "/dev/v4l/by-path/pci-0000:65:00.4-usb-0:1:1.0-video-index0"
                ))
            );
            assert_eq!(cameras[1].stable_path, None);
            assert!(cameras.iter().all(|c| c.capture_confirmed));
        }

        #[test]
        fn without_udev_the_first_node_of_a_device_is_listed_as_a_guess() {
            let m = Machine::new();
            m.node("video0", "Webcam", "0", 0, None);
            m.node("video1", "Webcam", "1", 1, None);
            let cameras = m.list();
            assert_eq!(cameras.len(), 1);
            assert_eq!(cameras[0].index, 0);
            assert!(!cameras[0].capture_confirmed);
        }

        #[test]
        fn a_machine_without_cameras_gives_an_empty_list() {
            let m = Machine::new();
            assert_eq!(m.list(), []);
            let missing = m.0.path().join("missing");
            assert_eq!(cameras_under(&missing, &missing).unwrap(), []);
        }
    }
}
