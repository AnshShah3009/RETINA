use super::{LoadCoordinator, process};
use cv_hal::DeviceId;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::time::{Duration, SystemTime};

pub struct FileCoordinator {
    dir: PathBuf,
}

impl FileCoordinator {
    pub fn new(dir: PathBuf) -> Self {
        let _ = fs::create_dir_all(&dir);
        Self { dir }
    }

    fn get_pid_file(&self) -> PathBuf {
        self.dir.join(format!("{}.load", std::process::id()))
    }
}

impl LoadCoordinator for FileCoordinator {
    fn update_load(&self, device_load: &HashMap<DeviceId, usize>) -> std::io::Result<()> {
        let path = self.get_pid_file();
        let mut content = String::new();

        for (dev_id, load) in device_load {
            content.push_str(&format!("{}:{}\n", dev_id.0, load));
        }

        let tmp_path = path.with_extension("tmp");
        {
            let mut file = File::create(&tmp_path)?;
            file.write_all(content.as_bytes())?;
            file.sync_all()?;
        }
        fs::rename(tmp_path, path)?;

        Ok(())
    }

    fn get_global_load(&self) -> std::io::Result<HashMap<DeviceId, usize>> {
        let mut aggregate = HashMap::new();
        let now = SystemTime::now();
        let stale_timeout = Duration::from_secs(30);

        if !self.dir.exists() {
            return Ok(aggregate);
        }

        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            let path = entry.path();

            if path.extension().and_then(|s| s.to_str()) == Some("load") {
                if let Ok(metadata) = entry.metadata()
                    && let Ok(modified) = metadata.modified()
                    && now.duration_since(modified).unwrap_or(Duration::ZERO) > stale_timeout
                    && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
                    && let Ok(pid) = stem.parse::<u32>()
                    && !process::is_running(pid, 0)
                {
                    let _ = fs::remove_file(&path);
                    continue;
                }

                if let Ok(mut file) = File::open(&path) {
                    let mut content = String::new();
                    if file.read_to_string(&mut content).is_ok() {
                        for line in content.lines() {
                            if line.is_empty() {
                                continue;
                            }
                            let parts: Vec<&str> = line.split(':').collect();
                            if parts.len() != 2 {
                                #[cfg(feature = "tracing")]
                                tracing::warn!(
                                    "Malformed load entry in {}: expected 'device_id:load', got '{}'",
                                    path.display(),
                                    line
                                );
                                continue;
                            }

                            if let (Ok(dev_id), Ok(load)) =
                                (parts[0].parse::<u32>(), parts[1].parse::<usize>())
                            {
                                let entry = aggregate.entry(DeviceId(dev_id)).or_insert(0);
                                *entry += load;
                            }
                        }
                    }
                }
            }
        }

        Ok(aggregate)
    }

    fn cleanup(&self) {
        let _ = fs::remove_file(self.get_pid_file());
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    /// A child that has ended stays in `/proc` until its parent waits for it.
    #[test]
    fn the_load_of_an_ended_child_is_dropped_before_the_wait() {
        let dir = std::env::temp_dir().join(format!("cv_dist_file_{}", std::process::id()));
        let coordinator = FileCoordinator::new(dir.clone());
        let mut child = std::process::Command::new("true").spawn().unwrap();
        let start = std::time::Instant::now();
        while process::is_running(child.id(), 0) {
            assert!(start.elapsed() < Duration::from_secs(10));
            std::thread::sleep(Duration::from_millis(1));
        }
        for (pid, load) in [(child.id(), 5), (std::process::id(), 3)] {
            let path = dir.join(format!("{pid}.load"));
            fs::write(&path, format!("1:{load}\n")).unwrap();
            let long_ago = SystemTime::now() - Duration::from_secs(60);
            let file = File::options().write(true).open(&path).unwrap();
            file.set_modified(long_ago).unwrap();
        }
        let load = coordinator.get_global_load();
        fs::remove_dir_all(&dir).unwrap();
        child.wait().unwrap();
        assert_eq!(load.unwrap(), HashMap::from([(DeviceId(1), 3)]));
    }
}
