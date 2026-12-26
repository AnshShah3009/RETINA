//! What a process leaves behind in the shared region when it ends.
#![cfg(target_os = "linux")]

use cv_distributed::{SHM_TOTAL_SIZE, ShmCoordinator};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const DEVICE: u8 = 3;
const NAME: &str = "CV_TEST_REGION";

/// Removes the region file, which a failed test would leave behind.
struct Region(String);

impl Region {
    fn new(tag: &str) -> Self {
        Self(format!("cv_dist_end_{}_{tag}", std::process::id()))
    }

    fn path(&self) -> PathBuf {
        PathBuf::from("/dev/shm").join(&self.0)
    }

    fn attach(&self) -> ShmCoordinator {
        ShmCoordinator::new(&self.0, SHM_TOTAL_SIZE).unwrap()
    }

    /// Run the test `name` of this binary in a process of its own, where
    /// [`in_child`] returns the coordinator.
    fn spawn(&self, name: &str) -> Child {
        Command::new(std::env::current_exe().unwrap())
            .args([name, "--exact"])
            .env(NAME, &self.0)
            .stdout(Stdio::null())
            .spawn()
            .unwrap()
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(self.path());
    }
}

/// In a process started by [`Region::spawn`]: a coordinator that is never
/// dropped, like the one in the scheduler's static, holding 900 of 1000 MB.
fn in_child() -> Option<&'static ShmCoordinator> {
    let name = std::env::var(NAME).ok()?;
    let coordinator = Box::leak(Box::new(
        ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap(),
    ));
    coordinator.start_heartbeat_thread(Duration::from_secs(1));
    coordinator.init_device(DEVICE, 1000).unwrap();
    coordinator.reserve_device(DEVICE, 900, 0).unwrap();
    Some(coordinator)
}

fn kill_self() -> ! {
    // SAFETY: no preconditions; the signal ends the process before it returns.
    unsafe { libc::kill(libc::getpid(), libc::SIGKILL) };
    unreachable!()
}

#[test]
fn a_clean_exit_gives_everything_back() {
    if in_child().is_some() {
        return;
    }
    let name = "a_clean_exit_gives_everything_back";
    let alone = Region::new("clean");
    assert!(alone.spawn(name).wait().unwrap().success());
    assert!(!alone.path().exists(), "the region outlived its last user");

    let shared = Region::new("shared");
    let ours = shared.attach();
    assert!(shared.spawn(name).wait().unwrap().success());
    assert_eq!(ours.device_memory_usage(), [(DEVICE, 0, 1000)]);
    assert_eq!(ours.active_slot_count(), 1);
}

/// More processes than the region has slots, several at a time.
#[test]
fn many_short_processes_can_share_a_region() {
    let test = "many_short_processes_can_share_a_region";
    if let Ok(name) = std::env::var(NAME) {
        let coordinator = Box::leak(Box::new(
            ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap(),
        ));
        coordinator.init_device(DEVICE, 80).unwrap();
        coordinator.reserve_device(DEVICE, 10, 0).unwrap();
        return;
    }
    let region = Region::new("many");
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                for _ in 0..20 {
                    assert!(region.spawn(test).wait().unwrap().success());
                }
            });
        }
    });
    assert!(!region.path().exists());
}

#[test]
fn a_region_left_by_killed_processes_starts_afresh() {
    if in_child().is_some() {
        kill_self();
    }
    let region = Region::new("killed");
    let mut child = region.spawn("a_region_left_by_killed_processes_starts_afresh");
    assert!(!child.wait().unwrap().success());
    assert!(region.path().exists(), "premise: nobody has cleaned up");

    // At once, not after the 5 s in which its heartbeat would go stale.
    let ours = region.attach();
    assert_eq!(ours.active_slot_count(), 1);
    ours.init_device(DEVICE, 2000).unwrap();
    ours.reserve_device(DEVICE, 1900, 0).unwrap();
    drop(ours);
    assert!(!region.path().exists());
}

/// A killed child stays in `/proc` until its parent waits for it.
#[test]
fn a_killed_child_that_nobody_waited_for_is_reaped() {
    if in_child().is_some() {
        kill_self();
    }
    let region = Region::new("zombie");
    let ours = region.attach();
    ours.start_heartbeat_thread(Duration::from_millis(200));
    let mut child = region.spawn("a_killed_child_that_nobody_waited_for_is_reaped");

    let start = Instant::now();
    while ours.device_memory_usage() != [(DEVICE, 900, 1000)] {
        assert!(start.elapsed() < Duration::from_secs(30));
        std::thread::sleep(Duration::from_millis(5));
    }
    // Its heartbeat has to go stale first, which takes 5 s.
    ours.wait_for_device_memory(DEVICE, 1000, Duration::from_secs(30))
        .unwrap();
    assert!(PathBuf::from(format!("/proc/{}", child.id())).exists());
    child.wait().unwrap();
}

/// A forked child has copies of its parent's coordinators, but not the slot.
#[test]
fn a_forked_child_does_not_release_what_its_parent_holds() {
    let region = Region::new("fork");
    let ours = region.attach();
    ours.start_heartbeat_thread(Duration::from_millis(50));
    ours.init_device(DEVICE, 1000).unwrap();
    ours.reserve_device(DEVICE, 900, 0).unwrap();

    // SAFETY: the child only drops the coordinator and leaves with `_exit`.
    let child = unsafe { libc::fork() };
    assert!(child >= 0);
    if child == 0 {
        drop(ours);
        // SAFETY: ends the process without running any handler.
        unsafe { libc::_exit(0) };
    }
    let start = Instant::now();
    let mut status = 0;
    // SAFETY: waits for our own child and writes to a local variable.
    while unsafe { libc::waitpid(child, &mut status, libc::WNOHANG) } == 0 {
        if start.elapsed() > Duration::from_secs(10) {
            // SAFETY: as above.
            unsafe { libc::kill(child, libc::SIGKILL) };
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(libc::WIFEXITED(status), "the child hung in drop");
    assert_eq!(ours.device_memory_usage(), [(DEVICE, 900, 1000)]);
    assert_eq!(ours.active_slot_count(), 1);
    assert!(region.path().exists());
}

/// A forked child can attach on its own. Its slot is not one of the parent's,
/// even if it has the index of a slot the parent held at the time of the fork.
#[test]
fn a_forked_child_releases_the_slot_it_takes_itself() {
    let region = Region::new("fork_attach");
    // Fork in a process that runs only this test: another thread could hold a
    // lock that the child needs.
    if std::env::var(NAME).is_err() {
        let name = "a_forked_child_releases_the_slot_it_takes_itself";
        assert!(region.spawn(name).wait().unwrap().success());
        return;
    }
    let path = region.path();
    let ours = region.attach();

    // SAFETY: no other thread holds a lock here (see above); the child uses only
    // the region and leaves with `_exit`.
    let child = unsafe { libc::fork() };
    assert!(child >= 0);
    if child == 0 {
        // Wait until the parent has left.
        let start = Instant::now();
        while path.exists() && start.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(1));
        }
        let status = match ShmCoordinator::new(&region.0, SHM_TOTAL_SIZE) {
            Ok(own) => {
                drop(own);
                i32::from(path.exists())
            }
            Err(_) => 2,
        };
        // SAFETY: ends the process without running any handler.
        unsafe { libc::_exit(status) };
    }
    drop(ours);
    let mut status = 0;
    // SAFETY: waits for our own child and writes to a local variable.
    assert_eq!(unsafe { libc::waitpid(child, &mut status, 0) }, child);
    assert!(libc::WIFEXITED(status));
    assert_eq!(libc::WEXITSTATUS(status), 0, "1: the region is still there");
}
