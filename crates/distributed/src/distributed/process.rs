//! Whether the process that owns a slot or a load file still runs.

/// Whether process `pid` runs.
///
/// `start_time` is what [`start_time`] returned in the process that is meant:
/// PIDs are given out again, and another process that has the PID now does not
/// count. 0 stands for an unknown start time, which is not compared.
///
/// `pid` has to come from this PID namespace (see [`pid_namespace`]).
pub(super) fn is_running(pid: u32, start_time: u64) -> bool {
    if !exists(pid) {
        return false;
    }
    #[cfg(target_os = "linux")]
    if let Some(stat) = Stat::read(pid) {
        return !stat.has_ended && (start_time == 0 || start_time == stat.start_time);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = start_time;
    true
}

/// When this process started, in clock ticks since boot; 0 if unknown.
pub(super) fn start_time() -> u64 {
    #[cfg(target_os = "linux")]
    if let Some(stat) = Stat::read(std::process::id()) {
        return stat.start_time;
    }
    0
}

/// A number for the PID namespace of this process; 0 if unknown. Containers
/// that share `/dev/shm` have one each, and a PID of one namespace says
/// nothing in another.
pub(super) fn pid_namespace() -> u32 {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::MetadataExt;
        std::fs::metadata("/proc/self/ns/pid").map_or(0, |namespace| namespace.ino() as u32)
    }
    #[cfg(not(target_os = "linux"))]
    0
}

/// Whether there is a process `pid`, ended or not.
#[cfg(unix)]
fn exists(pid: u32) -> bool {
    // A PID read from shared memory can be anything. `kill` takes 0 and
    // negative numbers for process groups.
    let Ok(pid @ 1..) = libc::pid_t::try_from(pid) else {
        return false;
    };
    // SAFETY: signal 0 is not delivered, only the target is checked.
    let found = unsafe { libc::kill(pid, 0) } == 0;
    // EPERM: it exists and belongs to another user.
    found || std::io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH)
}

#[cfg(not(unix))]
fn exists(pid: u32) -> bool {
    pid != 0
}

/// What `/proc/<pid>/stat` says about a process.
#[cfg(target_os = "linux")]
struct Stat {
    /// The process has ended, but its parent has not waited for it.
    has_ended: bool,
    start_time: u64,
}

#[cfg(target_os = "linux")]
impl Stat {
    /// `None` if `/proc` does not show the process, or is not the one of this
    /// PID namespace.
    fn read(pid: u32) -> Option<Self> {
        let own = std::fs::read_link("/proc/self").ok()?;
        if own.to_str()?.parse() != Ok(std::process::id()) {
            return None;
        }
        Self::parse(&std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?)
    }

    fn parse(stat: &str) -> Option<Self> {
        // The second field is the name in parentheses, which can contain
        // spaces and parentheses. The numbers are those of proc_pid_stat(5).
        let (_, rest) = stat.rsplit_once(')')?;
        let fields: Vec<&str> = rest.split_ascii_whitespace().collect();
        let field = |number: usize| fields.get(number - 3).copied();
        // A process whose first thread has ended, but not the others, is
        // shown as a zombie as well.
        let threads: u32 = field(20)?.parse().ok()?;
        Some(Self {
            has_ended: matches!(field(3)?, "Z" | "X" | "x") && threads <= 1,
            start_time: field(22)?.parse().ok()?,
        })
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn only_a_running_process_with_the_same_start_time_counts() {
        let own = std::process::id();
        let started = start_time();
        assert_ne!(started, 0);
        assert!(is_running(own, started));
        assert!(is_running(own, 0));
        assert!(!is_running(own, started + 1));
        // PID 1 belongs to another user, who does not let us signal it.
        assert!(is_running(1, 0));
        for never_a_pid in [0, i32::MAX as u32, u32::MAX] {
            assert!(!is_running(never_a_pid, 0), "{never_a_pid}");
        }
    }

    #[test]
    fn a_child_has_ended_before_its_parent_waits() {
        let mut child = std::process::Command::new("true").spawn().unwrap();
        let start = Instant::now();
        while is_running(child.id(), 0) {
            assert!(start.elapsed() < Duration::from_secs(10));
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(std::path::Path::new(&format!("/proc/{}", child.id())).exists());
        child.wait().unwrap();
    }

    #[test]
    fn stat_is_parsed_after_the_name() {
        let line = |state: &str, threads: u32| {
            format!(
                "42 (a) b (c) {state} 1 42 42 0 -1 4194560 10 0 0 0 1 2 0 0 20 0 {threads} 0 98765 0 0"
            )
        };
        let stat = Stat::parse(&line("S", 1)).unwrap();
        assert_eq!((stat.has_ended, stat.start_time), (false, 98765));
        assert!(Stat::parse(&line("Z", 1)).unwrap().has_ended);
        // Its first thread has ended, two others run.
        assert!(!Stat::parse(&line("Z", 3)).unwrap().has_ended);
        assert!(Stat::parse("42 (a) S 1").is_none());
    }
}
