//! Finds neural processing units without any vendor library.

use std::path::{Path, PathBuf};

/// An NPU that the operating system has a driver for.
///
/// Its presence does not mean that a network can run on it: that also takes the
/// vendor's user-space libraries. Loading a network with [`super::Device::Npu`]
/// and [`super::Fallback::Deny`] is the only real test.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct NpuDevice {
    /// The device file, such as `/dev/accel/accel0`.
    pub node: PathBuf,
    /// PCI vendor, `0x1022` for AMD and `0x8086` for Intel.
    pub vendor: u16,
    /// PCI device.
    pub device: u16,
    /// Name of the kernel driver, `amdxdna` or `intel_vpu` for example.
    pub driver: String,
}

impl std::fmt::Display for NpuDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} (PCI {:04x}:{:04x}, driver {})",
            self.node.display(),
            self.vendor,
            self.device,
            self.driver
        )
    }
}

/// The NPUs of this machine: the PCI devices in Linux's compute accelerator
/// class. Always empty on other systems.
///
/// ```
/// for npu in cv_dnn::npu_devices() {
///     println!("{npu}");
/// }
/// ```
pub fn npu_devices() -> Vec<NpuDevice> {
    devices_in(Path::new("/sys/class/accel"))
}

fn devices_in(class: &Path) -> Vec<NpuDevice> {
    let Ok(entries) = std::fs::read_dir(class) else {
        return Vec::new();
    };
    let mut found: Vec<_> = entries
        .flatten()
        .filter_map(|entry| {
            let pci = entry.path().join("device");
            let id = |file: &str| {
                let text = std::fs::read_to_string(pci.join(file)).ok()?;
                u16::from_str_radix(text.trim().trim_start_matches("0x"), 16).ok()
            };
            let driver = std::fs::read_to_string(pci.join("uevent")).unwrap_or_default();
            let driver = driver.lines().find_map(|l| l.strip_prefix("DRIVER="));
            Some(NpuDevice {
                node: Path::new("/dev/accel").join(entry.file_name()),
                vendor: id("vendor")?,
                device: id("device")?,
                driver: driver.unwrap_or("unknown").to_owned(),
            })
        })
        .collect();
    found.sort_by(|a, b| a.node.cmp(&b.node));
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_what_the_kernel_reports() {
        let class = std::env::temp_dir().join(format!("cv-dnn-accel-{}", std::process::id()));
        let pci = class.join("accel0/device");
        std::fs::create_dir_all(&pci).unwrap();
        std::fs::create_dir_all(class.join("accel1")).unwrap(); // no PCI device behind it
        std::fs::write(pci.join("vendor"), "0x1022\n").unwrap();
        std::fs::write(pci.join("device"), "0x17f0\n").unwrap();
        std::fs::write(pci.join("uevent"), "DRIVER=amdxdna\nPCI_ID=1022:17F0\n").unwrap();
        let found = devices_in(&class);
        std::fs::remove_dir_all(&class).unwrap();

        assert_eq!(found.len(), 1);
        assert_eq!(
            found[0].to_string(),
            "/dev/accel/accel0 (PCI 1022:17f0, driver amdxdna)"
        );
        assert!(
            devices_in(&class).is_empty(),
            "a missing class is not an error"
        );
    }
}
