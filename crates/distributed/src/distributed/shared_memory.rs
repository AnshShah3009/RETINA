use super::{LoadCoordinator, process};
use cv_hal::DeviceId;
use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

// --- Layout constants ---

const MAX_SLOTS: usize = 128;
const MAX_DEVICES: usize = 16;

/// Total shared memory size: header + device states + process slots.
/// 64 + 16*128 + 128*256 = 34880 -> round up to 40960 (40 KB).
pub const SHM_TOTAL_SIZE: usize = 40960;

const HEADER_SIZE: usize = 64;
const DEVICE_STATE_SIZE: usize = 128;
const PROCESS_SLOT_SIZE: usize = 256;

const DEVICE_REGION_OFFSET: usize = HEADER_SIZE; // 64
const SLOT_REGION_OFFSET: usize = DEVICE_REGION_OFFSET + MAX_DEVICES * DEVICE_STATE_SIZE; // 2112

const SHM_MAGIC: u32 = 0x52455449; // "RETI"
/// Bumped to 4 when `ProcessSlot` gained its per-device `load_count` array,
/// to 5 when it gained `owner_token`, and to 6 when it gained `start_time` and
/// `pid_namespace`: the slot layout changed, so a region written by an older
/// process must be re-initialized instead of being reinterpreted.
const SHM_VERSION: u32 = 6;

// --- Slot states ---

const SLOT_EMPTY: u32 = 0;
const SLOT_ACQUIRING: u32 = 1;
const SLOT_ACTIVE: u32 = 2;
const SLOT_RELEASING: u32 = 3;

/// Heartbeat staleness threshold (5 seconds in nanoseconds).
const STALE_THRESHOLD_NS: u64 = 5_000_000_000;

/// Longest single wait on the epoch. The kernel refuses a timeout whose seconds
/// do not fit its signed type, and the caller of a wait checks its own deadline.
const LONGEST_WAIT: Duration = Duration::from_secs(3600);

// --- Shared memory structures ---

/// Cache-line aligned header (64 bytes).
///
/// # Safety
///
/// An instance of this type is *reinterpreted directly* over a shared, cross-process
/// `mmap` region by casting a raw pointer (see the `*_ptr` helpers on `ShmCoordinator`).
/// The contract that makes those casts sound:
///
/// * Every field that may be read or written concurrently — by another thread *or*
///   another process — MUST be an `Atomic*`. It must never be accessed as plain data
///   or through a `&mut` reference, which would be a data race.
/// * `_pad` is written exactly once during initialization, before the header is
///   published, and MUST never be mutated afterwards.
#[repr(C, align(64))]
struct ShmHeaderV3 {
    magic: AtomicU32,
    version: AtomicU32,
    num_slots: AtomicU32,
    num_devices: AtomicU32,
    epoch: AtomicU32,
    _pad: [u8; 44],
}

/// Per-device state (128 bytes, cache-line aligned).
///
/// # Safety
///
/// See [`ShmHeaderV3`]: this type is reinterpreted over a shared `mmap` region, so
/// every field touched concurrently (across threads or processes) MUST be an `Atomic*`,
/// and `_pad` is written once before publication and never mutated afterwards.
#[repr(C, align(64))]
struct DeviceState {
    device_id: AtomicU32,
    total_memory_mb: AtomicU32,
    used_memory_mb: AtomicU32,
    owner_mask: AtomicU64,
    affinity_group: AtomicU32,
    _pad: [u8; 100],
}

/// Per-process slot (256 bytes, cache-line aligned).
///
/// # Safety
///
/// See [`ShmHeaderV3`]: this type is reinterpreted over a shared `mmap` region, so
/// every field touched concurrently (across threads or processes) MUST be an `Atomic*`.
#[repr(C, align(64))]
struct ProcessSlot {
    state: AtomicU32,
    pid: AtomicU32,
    generation: AtomicU64,
    heartbeat_ns: AtomicU64,
    /// See [`process::start_time`]: tells the owner from a later process with
    /// the same PID.
    start_time: AtomicU64,
    device_mask: AtomicU64,
    /// Random per-process token of the owner (see [`process_token`]). A slot
    /// is ours only if both `pid` and `owner_token` match: the PID alone is
    /// not unique across PID namespaces sharing `/dev/shm` (every container
    /// has a PID 1) or over time (PID reuse).
    owner_token: AtomicU64,
    memory_budget_mb: [AtomicU32; MAX_DEVICES],
    compute_budget_pct: [AtomicU32; MAX_DEVICES],
    affinity_group: AtomicU32,
    /// Per-device load published by this process via
    /// [`LoadCoordinator::update_load`]. Kept separate from
    /// `compute_budget_pct` (which `reserve_device` owns) so that publishing a
    /// load cannot overwrite a compute budget and vice versa.
    load_count: [AtomicU32; MAX_DEVICES],
    /// See [`process::pid_namespace`]: where `pid` and `start_time` mean anything.
    pid_namespace: AtomicU32,
}

// Compile-time size checks
const _: () = assert!(std::mem::size_of::<ShmHeaderV3>() == HEADER_SIZE);
const _: () = assert!(std::mem::size_of::<DeviceState>() == DEVICE_STATE_SIZE);
const _: () = assert!(std::mem::size_of::<ProcessSlot>() == PROCESS_SLOT_SIZE);

// Compile-time alignment checks for the region casts in the `*_ptr` helpers: the
// mapped base address is 64-byte aligned (page-aligned), so every region offset and
// per-element stride must also be a multiple of 64 for the casts to satisfy the
// `align(64)` of the target types.
const _: () = assert!(DEVICE_REGION_OFFSET.is_multiple_of(64));
const _: () = assert!(SLOT_REGION_OFFSET.is_multiple_of(64));
const _: () = assert!(DEVICE_STATE_SIZE.is_multiple_of(64));
const _: () = assert!(PROCESS_SLOT_SIZE.is_multiple_of(64));

/// A shared-memory mapping, accessed only through a base pointer that
/// carries write provenance.
///
/// # Safety invariants
///
/// * `base` is taken from [`memmap2::MmapMut::as_mut_ptr`] exactly once, at
///   construction, and every pointer into the region is derived from it. The
///   old helpers derived them from `as_ptr()` - a shared `&[u8]` borrow - and
///   then wrote through the resulting atomics, which is undefined behaviour
///   under Stacked Borrows (the shared borrow grants no write permission for
///   the non-`UnsafeCell` bytes it covers), atomic or not.
/// * After construction the bytes are never accessed through the `MmapMut`'s
///   `Deref`/`DerefMut` again; `_mmap` only keeps the mapping alive. Moving
///   the `MmapMut` does not move the mapped pages, so `base` stays valid for
///   `len` bytes as long as `self` lives.
/// * All concurrent access goes through the `Atomic*` fields of the
///   `repr(C)` views ([`ShmHeaderV3`], [`DeviceState`], [`ProcessSlot`]). The
///   only non-atomic access is [`ShmMap::zero`], done while initializing under
///   the region lock, before the header is published.
/// * `base` is page-aligned (checked to be 64-byte aligned in `new`), and
///   every view offset is a multiple of 64 (const-asserted above), so the
///   `align(64)` views are aligned.
struct ShmMap {
    _mmap: memmap2::MmapMut,
    base: std::ptr::NonNull<u8>,
    len: usize,
}

// SAFETY: `ShmMap` is a handle to a process-shared mapping whose contents are
// only accessed through atomics (see the invariants above); the mapping itself
// (`MmapMut`) is `Send + Sync`. `NonNull` is what suppresses the auto traits.
unsafe impl Send for ShmMap {}
unsafe impl Sync for ShmMap {}

impl ShmMap {
    /// Map the region file.
    fn open(file: &std::fs::File) -> io::Result<Self> {
        // SAFETY: the file is a regular file that nobody shortens; every
        // process touches the mapping through atomics only (see above).
        Self::new(unsafe { memmap2::MmapOptions::new().map_mut(file)? })
    }

    fn new(mut mmap: memmap2::MmapMut) -> io::Result<Self> {
        let len = mmap.len();
        if len < SHM_TOTAL_SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Shared memory too small: {} < {}", len, SHM_TOTAL_SIZE),
            ));
        }
        let base = std::ptr::NonNull::new(mmap.as_mut_ptr())
            .ok_or_else(|| io::Error::other("Shared memory mapped at null"))?;
        if !(base.as_ptr() as usize).is_multiple_of(64) {
            return Err(io::Error::other(
                "Shared memory base is not 64-byte aligned",
            ));
        }
        Ok(Self {
            _mmap: mmap,
            base,
            len,
        })
    }

    /// Zero the whole region.
    ///
    /// # Safety
    ///
    /// Only while initializing: the caller holds the region lock and the
    /// header has not been published, so no one else accesses the bytes.
    unsafe fn zero(&self) {
        unsafe {
            std::ptr::write_bytes(self.base.as_ptr(), 0, self.len);
        }
    }

    /// A shared view of the `T` at `offset`.
    ///
    /// # Safety
    ///
    /// `T` must be one of the `repr(C)` layouts above (atomics plus padding
    /// that is never mutated after publication), `offset + size_of::<T>()`
    /// must be within `len`, and `offset` must be a multiple of 64.
    unsafe fn view<T>(&self, offset: usize) -> &T {
        unsafe {
            debug_assert!(offset + std::mem::size_of::<T>() <= self.len);
            debug_assert_eq!(offset % std::mem::align_of::<T>(), 0);
            &*(self.base.as_ptr().add(offset) as *const T)
        }
    }
}

/// `counter -= amount`, saturating at 0 instead of wrapping.
///
/// A device's `used_memory_mb` can drift below a slot's budget (e.g. a region
/// re-initialized under a live process); a wrapping subtraction then leaves it
/// near `u32::MAX` and the device looks full forever.
fn saturating_sub_atomic(counter: &AtomicU32, amount: u32) {
    let mut current = counter.load(Ordering::Acquire);
    loop {
        match counter.compare_exchange_weak(
            current,
            current.saturating_sub(amount),
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return,
            Err(actual) => current = actual,
        }
    }
}

/// Cross-process coordinator using POSIX shared memory.
///
/// Provides device reservation with memory budget enforcement, affinity group
/// scheduling, and automatic stale-process reaping via background heartbeats.
///
/// `Send`/`Sync` are derived automatically: every field is already thread-safe
/// (`ShmMap` is `Send + Sync` by its documented invariants, `File` is too, and
/// the remaining fields are `usize`,
/// `u32`, `PathBuf`, `Arc<AtomicU32>` and a `Mutex<Option<JoinHandle<()>>>`).
pub struct ShmCoordinator {
    mmap: ShmMap,
    /// The open region file. Kept for the `flock` that `Drop` takes and for
    /// the heartbeat thread's mapping (re-opening the path could reach a
    /// different, newer region).
    file: std::fs::File,
    slot_index: usize,
    /// See [`HeldSlot::generation`].
    generation: u64,
    /// `None` only while dropping.
    held: Option<Arc<HeldSlot>>,
    pid: u32,
    path: PathBuf,
    heartbeat_stop: Arc<AtomicU32>,
    heartbeat_thread: std::sync::Mutex<Option<std::thread::JoinHandle<()>>>,
}

/// A random, non-zero 64-bit token identifying this process for slot
/// ownership, fixed for the process lifetime.
///
/// Seeded from `RandomState` (OS randomness) mixed with the PID and clocks.
fn process_token() -> u64 {
    static TOKEN: OnceLock<u64> = OnceLock::new();
    *TOKEN.get_or_init(|| {
        use std::hash::{BuildHasher, Hasher};
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u32(std::process::id());
        h.write_u64(ShmCoordinator::monotonic_ns());
        h.write_u64(ShmCoordinator::current_timestamp_ms());
        h.finish().max(1)
    })
}

/// A slot that this process has taken.
///
/// `acquire_slot` shares a single slot between all coordinators of the same PID,
/// so dropping one of them must not release VRAM the others still hold. Each has
/// an `Arc` of the slot, and the one with the last `Arc` releases it.
struct HeldSlot {
    index: usize,
    /// [`ProcessSlot::generation`] when it was taken. The same process may lose
    /// a slot and take it again, and then holds it through another `HeldSlot`.
    generation: u64,
    path: PathBuf,
    /// The region file and the process that took the slot, for the exit handler.
    #[cfg_attr(not(unix), allow(dead_code))]
    file: std::fs::File,
    #[cfg_attr(not(unix), allow(dead_code))]
    pid: u32,
}

/// The slots of this process, by region file and slot index. After a fork, those
/// of the parent are in here too, until the child takes the same slot.
type HeldSlots = Mutex<HashMap<(PathBuf, usize), Weak<HeldSlot>>>;

fn held_slots() -> &'static HeldSlots {
    static HELD: OnceLock<HeldSlots> = OnceLock::new();
    HELD.get_or_init(|| Mutex::new(HashMap::new()))
}

/// How long the exit of the process may take to release its slots.
#[cfg(unix)]
const EXIT_PATIENCE: Duration = Duration::from_secs(2);

/// Have the slots that are still held released when the process exits.
///
/// A coordinator in a static, like the one of the scheduler, is never dropped.
/// Without this every such process looked like a crashed one when it ended, and
/// kept its slot and its reservations until somebody reaped it.
fn release_held_slots_at_exit() {
    #[cfg(unix)]
    {
        static REGISTERED: std::sync::Once = std::sync::Once::new();
        REGISTERED.call_once(|| {
            // SAFETY: the handler is a function that lives as long as the
            // program and does not unwind.
            if unsafe { libc::atexit(release_slots_at_exit) } != 0 {
                tracing::warn!("cannot register an exit handler for the shared memory region");
            }
        });
    }
}

/// Gives up when something does not end in time: whoever attaches next reaps
/// what is left, as this process does not run any more then.
#[cfg(unix)]
extern "C" fn release_slots_at_exit() {
    let deadline = Instant::now() + EXIT_PATIENCE;
    let retry = |attempt: &mut dyn FnMut() -> bool| {
        while !attempt() {
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        true
    };
    // In a forked child, a thread that is gone may have held this mutex.
    let mut held = HashMap::new();
    if !retry(&mut || match held_slots().try_lock() {
        Ok(mut slots) => {
            held = std::mem::take(&mut *slots);
            true
        }
        Err(_) => false,
    }) {
        return;
    }
    for held in held.into_values().filter_map(|slot| slot.upgrade()) {
        // A forked child shares the open file with its parent, so it would give
        // back the lock that the parent may have now.
        if held.pid != std::process::id() {
            continue;
        }
        let HeldSlot {
            index,
            generation,
            path,
            file,
            ..
        } = &*held;
        let Ok(mmap) = ShmMap::open(file) else {
            continue;
        };
        let mut lock = None;
        if retry(&mut || {
            lock = RegionLock::try_acquire(file).ok();
            lock.is_some()
        }) {
            ShmCoordinator::release_slot(&mmap, *index, *generation);
            ShmCoordinator::unlink_if_unused(&mmap, file, path);
        }
    }
}

/// Exclusive advisory `flock` on the region file, released on drop.
///
/// Serializes every change to whether the region file is live: initialization
/// and taking a slot in `new`, releasing the slot and unlinking in `Drop` and at
/// the exit of the process.
///
/// `flock` does not exclude two threads that use the same open file, as the
/// heartbeat thread and its coordinator do, so a mutex does that.
struct RegionLock<'a> {
    #[cfg_attr(not(unix), allow(dead_code))]
    file: &'a std::fs::File,
    _process: std::sync::MutexGuard<'static, ()>,
}

static REGION_MUTEX: Mutex<()> = Mutex::new(());

impl<'a> RegionLock<'a> {
    fn acquire(file: &'a std::fs::File) -> io::Result<Self> {
        let _process = REGION_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(unix)]
        Self::flock(file, libc::LOCK_EX)?;
        Ok(Self { file, _process })
    }

    /// Like [`Self::acquire`], but fails while somebody else has the lock.
    #[cfg(unix)]
    fn try_acquire(file: &'a std::fs::File) -> io::Result<Self> {
        let _process = REGION_MUTEX
            .try_lock()
            .map_err(|_| io::Error::from(io::ErrorKind::WouldBlock))?;
        Self::flock(file, libc::LOCK_EX | libc::LOCK_NB)?;
        Ok(Self { file, _process })
    }

    #[cfg(unix)]
    fn flock(file: &std::fs::File, operation: libc::c_int) -> io::Result<()> {
        use std::os::fd::AsRawFd;
        // SAFETY: `flock` on a valid, open file descriptor we own.
        if unsafe { libc::flock(file.as_raw_fd(), operation) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
}

impl Drop for RegionLock<'_> {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            // SAFETY: as in `acquire`.
            unsafe { libc::flock(self.file.as_raw_fd(), libc::LOCK_UN) };
        }
    }
}

/// Whether `path` still names the file `file` has open (same device and
/// inode). `false` once the path has been unlinked or replaced.
fn path_names_file(file: &std::fs::File, path: &Path) -> io::Result<bool> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let open = file.metadata()?;
        match std::fs::metadata(path) {
            Ok(on_disk) => Ok(on_disk.dev() == open.dev() && on_disk.ino() == open.ino()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(e),
        }
    }
    #[cfg(not(unix))]
    {
        let _ = (file, path);
        Ok(true)
    }
}

/// How often `new` re-opens the region file after finding that the file it
/// opened was unlinked (by the last detaching process) before it got the lock.
const MAX_ATTACH_ATTEMPTS: usize = 64;

impl ShmCoordinator {
    /// Create or attach to a shared memory region.
    ///
    /// The first process initializes the header and device states; subsequent
    /// processes validate the magic/version and claim a free slot.
    pub fn new(name: &str, size: usize) -> io::Result<Self> {
        let size = size.max(SHM_TOTAL_SIZE);
        let path = Self::get_shm_path(name);

        for _ in 0..MAX_ATTACH_ATTEMPTS {
            if let Some(coord) = Self::try_attach(&path, size)? {
                return Ok(coord);
            }
        }
        Err(io::Error::other(format!(
            "Shared memory region {} kept being unlinked while attaching",
            path.display()
        )))
    }

    /// One attach attempt. `Ok(None)` means the opened file was unlinked by a
    /// detaching process before we got the lock: the caller re-opens the path.
    fn try_attach(path: &Path, size: usize) -> io::Result<Option<Self>> {
        // Open (or create) WITHOUT truncating: another process may already
        // hold a live mapping of this region. Initialization is serialized
        // with an advisory flock so concurrent starters re-validate the
        // header under the lock instead of truncating each other's region.
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;

        #[cfg(test)]
        test_hooks::run_after_open();

        // Block until any concurrent initializer or detacher releases the lock.
        let lock = RegionLock::acquire(&file)?;

        // Between our `open` and the lock, the last attached process may have
        // released its slot and unlinked the file. Attaching to that
        // orphaned inode would leave us on a region nobody else can find
        // while the next starter creates a fresh one at the same path - two
        // regions handing out the same VRAM. Re-open instead.
        if !path_names_file(&file, path)? {
            return Ok(None);
        }

        let too_small = file.metadata()?.len() < SHM_TOTAL_SIZE as u64;
        if too_small {
            file.set_len(size as u64)?;
        }

        let mmap = ShmMap::open(&file)?;

        let needs_init = too_small || {
            let hdr = Self::header_ptr(&mmap);
            hdr.magic.load(Ordering::Relaxed) != SHM_MAGIC
                || hdr.version.load(Ordering::Relaxed) != SHM_VERSION
        };

        if needs_init {
            // Zero and publish the header WHILE STILL HOLDING the init lock, so
            // a concurrent starter cannot observe magic == 0 and re-initialize
            // the region underneath us.
            // SAFETY: we hold the region lock and the header is unpublished.
            unsafe { mmap.zero() };
            let header = Self::header_ptr(&mmap);
            header.magic.store(SHM_MAGIC, Ordering::Release);
            header.version.store(SHM_VERSION, Ordering::Release);
            header.num_slots.store(MAX_SLOTS as u32, Ordering::Release);
            header
                .num_devices
                .store(MAX_DEVICES as u32, Ordering::Release);
            header.epoch.store(0, Ordering::Release);
        } else if !Self::reap_all_ended(&mmap) {
            // What is left belongs to nobody, for example the size of a device
            // that the last user, which has crashed, had set.
            Self::reset_devices(&mmap);
        }

        let pid = std::process::id();
        let held_file = file.try_clone()?;
        let (slot_index, is_shared) = Self::acquire_slot(&mmap, pid, process_token())?;
        let generation = Self::slot_ptr(&mmap, slot_index)
            .map_or(0, |slot| slot.generation.load(Ordering::Relaxed));

        // BEFORE releasing the lock: `Drop` gives up its share and releases the
        // slot under the same lock, so it can never release the slot that we
        // have just joined.
        let held = {
            let mut slots = held_slots().lock().unwrap_or_else(|e| e.into_inner());
            slots.retain(|_, slot| slot.strong_count() > 0);
            let known = slots.entry((path.to_path_buf(), slot_index)).or_default();
            // An entry for a slot that was free is that of a region that used to
            // have this path, of a slot that was lost, or of the parent process.
            match known.upgrade().filter(|_| is_shared) {
                Some(held) => held,
                None => {
                    let held = Arc::new(HeldSlot {
                        index: slot_index,
                        generation,
                        path: path.to_path_buf(),
                        file: held_file,
                        pid,
                    });
                    *known = Arc::downgrade(&held);
                    held
                }
            }
        };
        drop(lock);
        release_held_slots_at_exit();

        Ok(Some(Self {
            mmap,
            file,
            slot_index,
            generation,
            held: Some(held),
            pid,
            path: path.to_path_buf(),
            heartbeat_stop: Arc::new(AtomicU32::new(0)),
            heartbeat_thread: std::sync::Mutex::new(None),
        }))
    }

    /// Free the slots of processes that have ended and return whether any slot
    /// is still in use.
    ///
    /// The caller holds the region lock.
    fn reap_all_ended(mmap: &ShmMap) -> bool {
        let namespace = process::pid_namespace();
        let mut in_use = false;
        for i in 0..MAX_SLOTS {
            let Some(slot) = Self::slot_ptr(mmap, i) else {
                continue;
            };
            // Slots are only taken under the region lock, so whoever was
            // taking this one has ended half-way.
            let _ = slot.state.compare_exchange(
                SLOT_ACQUIRING,
                SLOT_EMPTY,
                Ordering::AcqRel,
                Ordering::Relaxed,
            );
            if Self::owner_has_ended(slot, namespace) {
                Self::free_slot(mmap, i);
            }
            in_use |= slot.state.load(Ordering::Acquire) == SLOT_ACTIVE;
        }
        in_use
    }

    /// Forget the devices of a region that nobody uses, and the slots that
    /// somebody ended in the middle of releasing.
    ///
    /// The caller holds the region lock.
    fn reset_devices(mmap: &ShmMap) {
        for dev in (0..MAX_DEVICES).filter_map(|i| Self::device_ptr(mmap, i)) {
            dev.total_memory_mb.store(0, Ordering::Release);
            dev.used_memory_mb.store(0, Ordering::Release);
            dev.owner_mask.store(0, Ordering::Release);
        }
        for slot in (0..MAX_SLOTS).filter_map(|i| Self::slot_ptr(mmap, i)) {
            slot.state.store(SLOT_EMPTY, Ordering::Release);
        }
    }

    /// Release the slot of this process and everything reserved through it.
    /// Does nothing if the slot is not, or no longer, the one that was taken
    /// with `generation`, or in a child that was forked from its owner.
    fn release_slot(mmap: &ShmMap, i: usize, generation: u64) {
        if Self::slot_ptr(mmap, i).is_some_and(|slot| {
            Self::is_own_slot(slot) && slot.generation.load(Ordering::Relaxed) == generation
        }) {
            Self::free_slot(mmap, i);
        }
    }

    /// Whether this process holds `slot`.
    ///
    /// That takes both PID and token: a slot with our PID but another token
    /// belongs to a process in another PID namespace, or to a dead process whose
    /// PID we inherited. A forked child has the token of its parent.
    fn is_own_slot(slot: &ProcessSlot) -> bool {
        slot.state.load(Ordering::Acquire) == SLOT_ACTIVE
            && slot.pid.load(Ordering::Relaxed) == std::process::id()
            && slot.owner_token.load(Ordering::Relaxed) == process_token()
    }

    /// Remove the region file if no process uses the region any more.
    ///
    /// The caller holds the region lock, which `new` holds while it validates
    /// the file and takes a slot. Without it a starter could open the path, we
    /// unlink, and the starter would attach to the orphaned inode while the
    /// next one created a fresh region.
    fn unlink_if_unused(mmap: &ShmMap, file: &std::fs::File, path: &Path) {
        if !Self::reap_all_ended(mmap) && path_names_file(file, path).unwrap_or(false) {
            let _ = std::fs::remove_file(path);
        }
    }

    // --- Pointer helpers ---

    /// Views into the region, all derived from [`ShmMap`]'s write-provenance
    /// base pointer (see its safety invariants).
    fn header_ptr(mmap: &ShmMap) -> &ShmHeaderV3 {
        // SAFETY: offset 0, HEADER_SIZE <= SHM_TOTAL_SIZE <= len (checked in
        // `ShmMap::new`).
        unsafe { mmap.view(0) }
    }

    fn device_ptr(mmap: &ShmMap, idx: usize) -> Option<&DeviceState> {
        if idx >= MAX_DEVICES {
            return None;
        }
        let offset = DEVICE_REGION_OFFSET + idx * DEVICE_STATE_SIZE;
        if offset + DEVICE_STATE_SIZE > mmap.len {
            return None;
        }
        // SAFETY: in bounds (checked above), 64-aligned (const asserts).
        Some(unsafe { mmap.view(offset) })
    }

    fn slot_ptr(mmap: &ShmMap, idx: usize) -> Option<&ProcessSlot> {
        if idx >= MAX_SLOTS {
            return None;
        }
        let offset = SLOT_REGION_OFFSET + idx * PROCESS_SLOT_SIZE;
        if offset + PROCESS_SLOT_SIZE > mmap.len {
            return None;
        }
        // SAFETY: in bounds (checked above), 64-aligned (const asserts).
        Some(unsafe { mmap.view(offset) })
    }

    fn my_slot(&self) -> &ProcessSlot {
        Self::slot_ptr(&self.mmap, self.slot_index).expect("own slot index must be valid")
    }

    /// The slot to write to. An error if it was released, or was taken from this
    /// process because it looked ended to another container.
    ///
    /// A forked child that goes on with the coordinator of its parent uses the
    /// slot of the parent, so the PID is not compared.
    fn held_slot(&self) -> io::Result<&ProcessSlot> {
        let slot = self.my_slot();
        if slot.state.load(Ordering::Acquire) == SLOT_ACTIVE
            && slot.owner_token.load(Ordering::Relaxed) == process_token()
            && slot.generation.load(Ordering::Relaxed) == self.generation
        {
            return Ok(slot);
        }
        Err(io::Error::other(
            "This process has lost its slot in the shared memory region",
        ))
    }

    /// Owner bit for `slot_index` in the 64-bit `owner_mask`.
    ///
    /// There are `MAX_SLOTS` (128) slots but only 64 mask bits, so slots >= 64
    /// have no representable bit. Return 0 for them instead of shifting a `u64`
    /// by >= 64, which panics in debug and aliases (i & 63) in release.
    #[inline]
    fn slot_bit(slot_index: usize) -> u64 {
        if slot_index < 64 {
            1u64 << slot_index
        } else {
            0
        }
    }

    fn bump_epoch(&self) {
        Self::bump_epoch_in(&self.mmap);
    }

    fn bump_epoch_in(mmap: &ShmMap) {
        let header = Self::header_ptr(mmap);
        header.epoch.fetch_add(1, Ordering::Release);
        Self::wake_all_on_address(&header.epoch);
    }

    #[cfg(target_os = "linux")]
    fn wake_all_on_address(addr: &AtomicU32) {
        // Wake ALL waiters: FUTEX_WAKE with val=1 wakes exactly one waiter and
        // the kernel does not cascade. With N processes contending for VRAM on
        // the same device, wake-one leaves N-1 waiters sleeping until timeout.
        // Each waiter looks at the device again and goes back to sleep if it is
        // still too full.
        unsafe {
            libc::syscall(
                libc::SYS_futex,
                addr as *const AtomicU32 as *mut libc::c_int,
                libc::FUTEX_WAKE,
                i32::MAX, // Wake all waiters
                std::ptr::null::<libc::timespec>(),
                std::ptr::null::<libc::c_int>(),
                0,
            );
        }
    }

    #[cfg(not(target_os = "linux"))]
    fn wake_all_on_address(addr: &AtomicU32) {
        atomic_wait::wake_all(addr);
    }

    // --- Slot acquisition (lock-free CAS state machine) ---

    /// Return the index of the slot and whether this process had it already.
    ///
    /// The caller holds the region lock.
    fn acquire_slot(mmap: &ShmMap, pid: u32, token: u64) -> io::Result<(usize, bool)> {
        let now_ns = ShmCoordinator::monotonic_ns();

        // First pass: share the slot another coordinator of THIS process
        // already holds.
        for i in 0..MAX_SLOTS {
            let slot =
                Self::slot_ptr(mmap, i).ok_or_else(|| io::Error::other("Invalid slot offset"))?;
            if Self::is_own_slot(slot) {
                // Refresh heartbeat
                slot.heartbeat_ns.store(now_ns, Ordering::Release);
                return Ok((i, true));
            }
        }

        // Second pass: CAS on an EMPTY slot
        for i in 0..MAX_SLOTS {
            let slot =
                Self::slot_ptr(mmap, i).ok_or_else(|| io::Error::other("Invalid slot offset"))?;

            if slot
                .state
                .compare_exchange(
                    SLOT_EMPTY,
                    SLOT_ACQUIRING,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                // We won the slot. Initialize it.
                let r#gen = slot.generation.load(Ordering::Relaxed);
                slot.generation
                    .store(r#gen.wrapping_add(1), Ordering::Relaxed);
                slot.pid.store(pid, Ordering::Relaxed);
                slot.owner_token.store(token, Ordering::Relaxed);
                slot.heartbeat_ns.store(now_ns, Ordering::Relaxed);
                slot.start_time
                    .store(process::start_time(), Ordering::Relaxed);
                slot.pid_namespace
                    .store(process::pid_namespace(), Ordering::Relaxed);
                slot.device_mask.store(0, Ordering::Relaxed);
                for j in 0..MAX_DEVICES {
                    slot.memory_budget_mb[j].store(0, Ordering::Relaxed);
                    slot.compute_budget_pct[j].store(0, Ordering::Relaxed);
                    slot.load_count[j].store(0, Ordering::Relaxed);
                }
                slot.affinity_group.store(0, Ordering::Relaxed);

                // Transition to ACTIVE
                slot.state.store(SLOT_ACTIVE, Ordering::Release);
                return Ok((i, false));
            }
        }

        Err(io::Error::other(
            "No available slots in shared memory coordinator",
        ))
    }

    // --- Device reservation (CAS loop, strict no-overcommit) ---

    /// Reserve memory on a device for this process.
    ///
    /// Uses a CAS loop on `DeviceState.used_memory_mb` for strict enforcement.
    /// Returns `Ok(())` if the reservation succeeds, `Err` if over budget.
    pub fn reserve_device(
        &self,
        device_idx: u8,
        memory_mb: u32,
        compute_pct: u32,
    ) -> io::Result<()> {
        let idx = device_idx as usize;
        let dev = Self::device_ptr(&self.mmap, idx).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Invalid device index: {}", device_idx),
            )
        })?;

        let slot = self.held_slot()?;

        let total = dev.total_memory_mb.load(Ordering::Acquire);
        if total == 0 {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("Device {} not initialized (total_memory_mb=0)", device_idx),
            ));
        }

        // CAS loop for memory reservation
        loop {
            let current = dev.used_memory_mb.load(Ordering::Acquire);
            // `current + memory_mb` must not be computed in `u32`: a caller
            // passing a size near `u32::MAX` used to overflow (panicking in
            // debug, wrapping in release and letting the reservation through).
            let requested = match current.checked_add(memory_mb) {
                Some(sum) => sum,
                None => {
                    return Err(io::Error::new(
                        io::ErrorKind::OutOfMemory,
                        format!(
                            "Device {} over budget: used={}MB + requested={}MB overflows",
                            device_idx, current, memory_mb
                        ),
                    ));
                }
            };
            if requested > total {
                return Err(io::Error::new(
                    io::ErrorKind::OutOfMemory,
                    format!(
                        "Device {} over budget: used={}MB + requested={}MB > total={}MB",
                        device_idx, current, memory_mb, total
                    ),
                ));
            }
            if dev
                .used_memory_mb
                .compare_exchange(current, requested, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                break;
            }
            // CAS failed, another process won — retry
        }

        // Set owner_mask bit for our slot
        let bit = Self::slot_bit(self.slot_index);
        dev.owner_mask.fetch_or(bit, Ordering::AcqRel);

        // Accumulate our slot's per-device budget
        slot.memory_budget_mb[idx].fetch_add(memory_mb, Ordering::AcqRel);
        slot.compute_budget_pct[idx].fetch_add(compute_pct, Ordering::AcqRel);
        slot.device_mask.fetch_or(1u64 << idx, Ordering::AcqRel);

        self.bump_epoch();
        Ok(())
    }

    /// Release `memory_mb` of the reservation held by this process and keep the
    /// rest. Releases at most what the process holds.
    pub fn release_device_memory(&self, device_idx: u8, memory_mb: u32) -> io::Result<()> {
        let idx = device_idx as usize;
        let dev = Self::device_ptr(&self.mmap, idx).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Invalid device index: {}", device_idx),
            )
        })?;

        // Take the amount out of our slot first, so that two releases racing
        // for the same megabytes cannot both subtract them from the device.
        let slot = self.held_slot()?;
        let budget = &slot.memory_budget_mb[idx];
        let mut held = budget.load(Ordering::Acquire);
        let released = loop {
            let released = held.min(memory_mb);
            match budget.compare_exchange_weak(
                held,
                held - released,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break released,
                Err(actual) => held = actual,
            }
        };

        saturating_sub_atomic(&dev.used_memory_mb, released);

        if released > 0 && released == held {
            // Nothing is left: this process no longer owns part of the device.
            let bit = Self::slot_bit(self.slot_index);
            dev.owner_mask.fetch_and(!bit, Ordering::AcqRel);
            slot.compute_budget_pct[idx].store(0, Ordering::Release);
            slot.device_mask.fetch_and(!(1u64 << idx), Ordering::AcqRel);
            // Unless another thread has reserved again in the meantime.
            if budget.load(Ordering::Acquire) > 0 {
                dev.owner_mask.fetch_or(bit, Ordering::AcqRel);
                slot.device_mask.fetch_or(1u64 << idx, Ordering::AcqRel);
            }
        }

        self.bump_epoch();
        Ok(())
    }

    /// Release a device reservation held by this process: all of it, whoever
    /// in the process reserved it.
    pub fn release_device(&self, device_idx: u8) -> io::Result<()> {
        let idx = device_idx as usize;
        let dev = Self::device_ptr(&self.mmap, idx).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Invalid device index: {}", device_idx),
            )
        })?;

        let slot = self.held_slot()?;
        // Atomically swap out the budget to avoid a TOCTOU race:
        // if another thread in the same process calls reserve_device() between
        // the load and store(0), the newly-added budget would be silently lost.
        let budget = slot.memory_budget_mb[idx].swap(0, Ordering::AcqRel);

        // Subtract our budget from the device's used total
        // (saturating to guard against wrapping arithmetic if budget accounting
        // has already drifted due to a prior race)
        if budget > 0 {
            saturating_sub_atomic(&dev.used_memory_mb, budget);
        }

        // Clear owner bit
        let bit = Self::slot_bit(self.slot_index);
        dev.owner_mask.fetch_and(!bit, Ordering::AcqRel);

        // Clear slot's per-device fields (memory_budget_mb already zeroed via swap above)
        slot.compute_budget_pct[idx].store(0, Ordering::Release);
        slot.device_mask.fetch_and(!(1u64 << idx), Ordering::AcqRel);

        self.bump_epoch();
        Ok(())
    }

    // --- Affinity groups ---

    /// Join an affinity group. Processes in the same group prefer co-placement on the same device.
    pub fn join_group(&self, group_id: u32) -> io::Result<()> {
        let slot = self.held_slot()?;
        slot.affinity_group.store(group_id, Ordering::Release);
        self.bump_epoch();
        Ok(())
    }

    /// Leave the current affinity group (set to 0 = ungrouped).
    pub fn leave_group(&self) -> io::Result<()> {
        self.join_group(0)
    }

    // --- Queries ---

    /// Query devices with at least `min_memory_mb` free. Returns `(device_idx, free_mb)`.
    pub fn available_devices(&self, min_memory_mb: u32) -> Vec<(u8, u32)> {
        let mut result = Vec::new();
        for i in 0..MAX_DEVICES {
            let Some(dev) = Self::device_ptr(&self.mmap, i) else {
                continue;
            };
            let total = dev.total_memory_mb.load(Ordering::Acquire);
            if total == 0 {
                continue;
            }
            let used = dev.used_memory_mb.load(Ordering::Acquire);
            let free = total.saturating_sub(used);
            if free >= min_memory_mb {
                result.push((i as u8, free));
            }
        }
        result
    }

    /// Find the best device considering affinity group peers.
    ///
    /// If peers in the same group already hold a device with enough free memory,
    /// returns that device. Otherwise returns the device with the most free memory.
    pub fn best_device_for_group(&self, needed_mb: u32) -> Option<u8> {
        let my_group = self.my_slot().affinity_group.load(Ordering::Acquire);

        // If we're in a group, check where peers are
        if my_group != 0 {
            let mut peer_device_counts: HashMap<u8, u32> = HashMap::new();
            for i in 0..MAX_SLOTS {
                if i == self.slot_index {
                    continue;
                }
                let Some(slot) = Self::slot_ptr(&self.mmap, i) else {
                    continue;
                };
                if slot.state.load(Ordering::Acquire) != SLOT_ACTIVE {
                    continue;
                }
                if slot.affinity_group.load(Ordering::Acquire) == my_group {
                    let mask = slot.device_mask.load(Ordering::Acquire);
                    for d in 0..MAX_DEVICES {
                        if mask & (1u64 << d) != 0 {
                            *peer_device_counts.entry(d as u8).or_insert(0) += 1;
                        }
                    }
                }
            }

            // Pick the peer device with the most peers, if it has enough free
            // memory; of several, the one with the lowest index.
            let mut candidates: Vec<_> = peer_device_counts.into_iter().collect();
            candidates.sort_by_key(|&(device, peers)| (std::cmp::Reverse(peers), device));
            for (dev_idx, _) in candidates {
                if let Some(dev) = Self::device_ptr(&self.mmap, dev_idx as usize) {
                    let total = dev.total_memory_mb.load(Ordering::Acquire);
                    let used = dev.used_memory_mb.load(Ordering::Acquire);
                    if total.saturating_sub(used) >= needed_mb {
                        return Some(dev_idx);
                    }
                }
            }
        }

        // Fallback: device with the most free memory
        let available = self.available_devices(needed_mb);
        available
            .into_iter()
            .max_by_key(|(_, free)| *free)
            .map(|(idx, _)| idx)
    }

    /// Get per-device memory usage: `(device_idx, used_mb, total_mb)`.
    pub fn device_memory_usage(&self) -> Vec<(u8, u32, u32)> {
        let mut result = Vec::new();
        for i in 0..MAX_DEVICES {
            let Some(dev) = Self::device_ptr(&self.mmap, i) else {
                continue;
            };
            let total = dev.total_memory_mb.load(Ordering::Acquire);
            if total == 0 {
                continue;
            }
            let used = dev.used_memory_mb.load(Ordering::Acquire);
            result.push((i as u8, used, total));
        }
        result
    }

    /// Initialize a device's total memory. Called once by the first process that knows
    /// the hardware's VRAM size. Uses CAS so only one writer wins.
    pub fn init_device(&self, device_idx: u8, total_memory_mb: u32) -> io::Result<()> {
        let dev = Self::device_ptr(&self.mmap, device_idx as usize).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Invalid device index: {}", device_idx),
            )
        })?;
        // CAS: only set if currently 0
        let _ = dev.total_memory_mb.compare_exchange(
            0,
            total_memory_mb,
            Ordering::AcqRel,
            Ordering::Relaxed,
        );
        dev.device_id.store(device_idx as u32, Ordering::Release);
        self.bump_epoch();
        Ok(())
    }

    // --- Wait for VRAM ---

    /// Block until `device_idx` has at least `needed_mb` free, or `timeout` expires.
    ///
    /// Watches the shared-memory epoch counter using futex-like wait
    /// so it wakes up instantly as soon as any process releases memory, with 0% CPU overhead.
    ///
    /// Returns `Ok(())` when memory is available, or `Err(TimedOut)` on timeout.
    /// A device smaller than `needed_mb` is `Err(OutOfMemory)` at once, as no
    /// release can help.
    pub fn wait_for_device_memory(
        &self,
        device_idx: u8,
        needed_mb: u32,
        timeout: Duration,
    ) -> io::Result<()> {
        let idx = device_idx as usize;
        let dev = Self::device_ptr(&self.mmap, idx).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Invalid device index: {}", device_idx),
            )
        })?;

        let header = Self::header_ptr(&self.mmap);
        let start = Instant::now();

        loop {
            // Read before the device, so that a change after our look at it
            // ends the wait at once.
            let last_epoch = header.epoch.load(Ordering::Acquire);
            let used = dev.used_memory_mb.load(Ordering::Acquire);
            let total = dev.total_memory_mb.load(Ordering::Acquire);
            if total > 0 && total.saturating_sub(used) >= needed_mb {
                return Ok(());
            }
            if total > 0 && needed_mb > total {
                return Err(io::Error::new(
                    io::ErrorKind::OutOfMemory,
                    format!("Device {device_idx} has {total}MB, {needed_mb}MB can never be free"),
                ));
            }

            let elapsed = start.elapsed();
            if elapsed >= timeout {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    format!(
                        "Timed out waiting for {}MB on device {} (used={}/{}MB, waited {:?})",
                        needed_mb, device_idx, used, total, timeout
                    ),
                ));
            }

            let wait = (timeout - elapsed).min(LONGEST_WAIT);
            Self::wait_on_address(&header.epoch, last_epoch, Some(wait));
        }
    }

    #[cfg(target_os = "linux")]
    fn wait_on_address(addr: &AtomicU32, expected: u32, timeout: Option<Duration>) {
        use std::ptr;
        let ts = timeout.map(|d| libc::timespec {
            tv_sec: d.as_secs() as libc::time_t,
            tv_nsec: d.subsec_nanos() as libc::c_long,
        });
        let ts_ptr = ts.as_ref().map(|t| t as *const _).unwrap_or(ptr::null());

        // FUTEX_WAIT blocks if *addr == expected.
        // We do NOT use FUTEX_PRIVATE_FLAG because this is shared memory across processes.
        unsafe {
            libc::syscall(
                libc::SYS_futex,
                addr as *const AtomicU32 as *mut libc::c_int,
                libc::FUTEX_WAIT,
                expected as libc::c_int,
                ts_ptr,
                ptr::null::<libc::c_int>(),
                0,
            );
        }
    }

    #[cfg(not(target_os = "linux"))]
    fn wait_on_address(addr: &AtomicU32, expected: u32, timeout: Option<Duration>) {
        // atomic_wait has no timeout; poll so wait_for_device_memory can expire on macOS/BSD.
        let deadline = timeout.map(|d| Instant::now() + d);
        loop {
            if addr.load(Ordering::Acquire) != expected {
                return;
            }
            match deadline {
                None => {
                    atomic_wait::wait(addr, expected);
                    return;
                }
                Some(dl) => {
                    let now = Instant::now();
                    if now >= dl {
                        return;
                    }
                    std::thread::sleep((dl - now).min(Duration::from_millis(5)));
                }
            }
        }
    }

    // --- Heartbeat & reaping ---

    /// Send heartbeat. Overwrites `heartbeat_ns` with the current monotonic timestamp.
    pub fn send_heartbeat(&self) -> io::Result<()> {
        let slot = self.held_slot()?;
        slot.heartbeat_ns
            .store(ShmCoordinator::monotonic_ns(), Ordering::Release);
        Ok(())
    }

    /// Scan all slots and reap stale entries (heartbeat > 5s and process ended).
    /// A process of another container cannot be looked up; it counts as ended
    /// when its heartbeat is stale.
    /// Releases their device reservations atomically.
    pub fn reap_dead(&self) {
        Self::reap_stale(&self.mmap, &self.file, self.slot_index);
    }

    /// Free the slots, except `own`, that are stale (no heartbeat, or one older
    /// than `STALE_THRESHOLD_NS`) and whose processes have ended. Shared by
    /// [`reap_dead`] and the heartbeat thread so the two cannot drift apart again
    /// (the thread's copy also wrapped `used_memory_mb`).
    ///
    /// [`reap_dead`]: Self::reap_dead
    fn reap_stale(mmap: &ShmMap, file: &std::fs::File, own: usize) {
        let namespace = process::pid_namespace();
        // The heartbeat first: it costs nothing, the rest is system calls.
        let can_go = |i: usize| {
            i != own
                && Self::slot_ptr(mmap, i).is_some_and(|slot| {
                    Self::is_stale(slot) && Self::owner_has_ended(slot, namespace)
                })
        };
        if !(0..MAX_SLOTS).any(can_go) {
            return;
        }
        // Under the lock, so that nobody frees such a slot and takes it again
        // between our look at its owner and our freeing it.
        let Ok(_lock) = RegionLock::acquire(file) else {
            return;
        };
        for i in (0..MAX_SLOTS).filter(|&i| can_go(i)) {
            Self::free_slot(mmap, i);
        }
    }

    /// Whether `slot` has no heartbeat, or one older than `STALE_THRESHOLD_NS`.
    fn is_stale(slot: &ProcessSlot) -> bool {
        // The clock after the heartbeat: one that comes in between would be
        // later than `now`, and the slot of a running process look stale.
        let hb = slot.heartbeat_ns.load(Ordering::Acquire);
        let now = Self::monotonic_ns();
        let is_fresh = hb > 0 && now >= hb && (now - hb) < STALE_THRESHOLD_NS;
        !is_fresh
    }

    /// Whether `slot` is ACTIVE and its process does not run any more.
    /// `namespace` is the [`process::pid_namespace`] of this process.
    fn owner_has_ended(slot: &ProcessSlot, namespace: u32) -> bool {
        if slot.state.load(Ordering::Acquire) != SLOT_ACTIVE {
            return false;
        }
        if slot.pid_namespace.load(Ordering::Relaxed) != namespace {
            return Self::is_stale(slot);
        }
        !process::is_running(
            slot.pid.load(Ordering::Relaxed),
            slot.start_time.load(Ordering::Relaxed),
        )
    }

    /// Release the device reservations of slot `i`, clear it and mark it EMPTY,
    /// unless it is not ACTIVE. If several try, one succeeds.
    fn free_slot(mmap: &ShmMap, i: usize) {
        let Some(slot) = Self::slot_ptr(mmap, i) else {
            return;
        };

        // CAS ACTIVE -> RELEASING (single winner)
        if slot
            .state
            .compare_exchange(
                SLOT_ACTIVE,
                SLOT_RELEASING,
                Ordering::AcqRel,
                Ordering::Relaxed,
            )
            .is_err()
        {
            return;
        }

        // Release all device reservations for this slot. Saturating, like
        // `release_device`: a wrapping `fetch_sub` on drifted accounting left
        // `used_memory_mb` near u32::MAX and the device full forever.
        for d in 0..MAX_DEVICES {
            let budget = slot.memory_budget_mb[d].swap(0, Ordering::AcqRel);
            if let Some(dev) = Self::device_ptr(mmap, d) {
                saturating_sub_atomic(&dev.used_memory_mb, budget);
                dev.owner_mask
                    .fetch_and(!Self::slot_bit(i), Ordering::AcqRel);
            }
            slot.compute_budget_pct[d].store(0, Ordering::Release);
            slot.load_count[d].store(0, Ordering::Release);
        }

        // Zero the slot
        slot.pid.store(0, Ordering::Relaxed);
        slot.owner_token.store(0, Ordering::Relaxed);
        slot.device_mask.store(0, Ordering::Relaxed);
        slot.heartbeat_ns.store(0, Ordering::Relaxed);
        slot.start_time.store(0, Ordering::Relaxed);
        slot.pid_namespace.store(0, Ordering::Relaxed);
        slot.affinity_group.store(0, Ordering::Relaxed);

        // RELEASING -> EMPTY, and wake waiters blocked on VRAM availability.
        slot.state.store(SLOT_EMPTY, Ordering::Release);
        Self::bump_epoch_in(mmap);
    }

    /// Start a background thread that sends heartbeats every `interval` and reaps dead slots.
    ///
    /// The thread is joined on `stop_heartbeat()` or `Drop` — no leaked threads.
    /// Calling this a second time stops the previous thread first.
    pub fn start_heartbeat_thread(&self, interval: Duration) {
        // Stop any existing thread first
        self.stop_heartbeat();
        // Reset the shared stop flag BEFORE spawning: the old thread has been
        // joined, so no one else observes this transition, and the new thread
        // must not see a stale stop==1 on its first loop check.
        self.heartbeat_stop.store(0, Ordering::Release);
        let stop = self.heartbeat_stop.clone();
        // The thread maps its own view of OUR region file (a clone of the fd,
        // not a re-open of the path, which could reach a newer region).
        let file = self.file.try_clone().ok();
        let slot_index = self.slot_index;

        let thread_handle = std::thread::Builder::new()
            .name("shm-heartbeat".into())
            .spawn(move || {
                // Map our own region file (read-write) for heartbeat writes.
                let Some(file) = file else {
                    return;
                };
                let Ok(mmap) = ShmMap::open(&file) else {
                    return;
                };

                while stop.load(Ordering::Relaxed) == 0 {
                    // Wait out the interval, or until `stop_heartbeat` unparks
                    // us. A park can also end early for no reason.
                    let waiting = Instant::now();
                    while stop.load(Ordering::Acquire) == 0 {
                        let left = interval.saturating_sub(waiting.elapsed());
                        if left.is_zero() {
                            break;
                        }
                        std::thread::park_timeout(left);
                    }

                    if stop.load(Ordering::Relaxed) != 0 {
                        break;
                    }

                    // Send heartbeat for our slot
                    if let Some(slot) = Self::slot_ptr(&mmap, slot_index) {
                        // Only write if slot still belongs to us
                        if Self::is_own_slot(slot) {
                            slot.heartbeat_ns
                                .store(ShmCoordinator::monotonic_ns(), Ordering::Release);
                        }
                    }

                    Self::reap_stale(&mmap, &file, slot_index);
                }
            })
            .expect("failed to spawn heartbeat thread");

        // Store handle so Drop can join it
        if let Ok(mut guard) = self.heartbeat_thread.lock() {
            *guard = Some(thread_handle);
        }
    }

    /// Signal the heartbeat thread to stop and wait for it to finish.
    ///
    /// Blocks until the thread exits. Safe to call multiple times.
    pub fn stop_heartbeat(&self) {
        self.heartbeat_stop.store(1, Ordering::Release);
        if let Ok(mut guard) = self.heartbeat_thread.lock()
            && let Some(handle) = guard.take()
        {
            // It may be waiting for its next beat.
            handle.thread().unpark();
            let _ = handle.join();
        }
    }

    // --- Platform helpers ---

    fn get_shm_path(name: &str) -> PathBuf {
        #[cfg(target_os = "linux")]
        {
            PathBuf::from(format!("/dev/shm/{}", name))
        }
        #[cfg(not(target_os = "linux"))]
        {
            std::env::temp_dir().join(format!("cv_runtime_{}", name))
        }
    }

    fn current_timestamp_ms() -> u64 {
        use std::time::{SystemTime, UNIX_EPOCH};
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64
    }

    fn monotonic_ns() -> u64 {
        #[cfg(target_os = "linux")]
        {
            let mut ts = libc::timespec {
                tv_sec: 0,
                tv_nsec: 0,
            };
            // SAFETY: CLOCK_MONOTONIC is always available on Linux.
            unsafe {
                libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts);
            }
            ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
        }
        #[cfg(not(target_os = "linux"))]
        {
            // Fallback: use Instant elapsed from a fixed point
            use std::sync::OnceLock;
            static EPOCH: OnceLock<Instant> = OnceLock::new();
            let epoch = EPOCH.get_or_init(Instant::now);
            epoch.elapsed().as_nanos() as u64
        }
    }

    /// Return the number of active process slots.
    pub fn active_slot_count(&self) -> usize {
        let mut count = 0;
        for i in 0..MAX_SLOTS {
            if let Some(slot) = Self::slot_ptr(&self.mmap, i)
                && slot.state.load(Ordering::Acquire) == SLOT_ACTIVE
            {
                count += 1;
            }
        }
        count
    }
}

// --- LoadCoordinator trait implementation ---

impl LoadCoordinator for ShmCoordinator {
    fn update_load(&self, device_load: &HashMap<DeviceId, usize>) -> io::Result<()> {
        let slot = self.held_slot()?;

        // Publish the caller's map verbatim, device by device. The previous
        // implementation collapsed it to a single total, stored that total in
        // `compute_budget_pct[0]` (a field `reserve_device` also owns) and
        // reported the whole sum against `DeviceId(0)` - so a load published
        // for devices 3 and 5 came back as `{0: 9}`, inventing a device 0
        // entry and losing the real per-device breakdown that
        // `FileCoordinator` (the other `LoadCoordinator`) preserves.
        //
        // Devices absent from the map are cleared, so a process that becomes
        // idle stops contributing the load it reported earlier. An empty map
        // is a valid publish ("no load anywhere") and must not be ignored.
        //
        // The slot has one cell per device, so a device id at or past
        // `MAX_DEVICES` has nowhere to go. Rejecting the map (like every other
        // entry point, which returns `InvalidInput` for such an id) is the only
        // honest answer: storing nothing and returning `Ok(())` made the load
        // disappear from `get_global_load` while the caller believed it had
        // published it. Validate before writing anything, so a rejected publish
        // leaves the previously published map intact.
        if let Some(bad) = device_load
            .keys()
            .map(|d| d.0)
            .find(|&id| id as usize >= MAX_DEVICES)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "Device {} cannot be published: the shared-memory slot tracks \
                     devices 0..{} only",
                    bad,
                    MAX_DEVICES - 1
                ),
            ));
        }

        for d in 0..MAX_DEVICES {
            let count = device_load
                .get(&DeviceId(d as u32))
                .copied()
                .unwrap_or(0)
                .min(u32::MAX as usize) as u32;
            slot.load_count[d].store(count, Ordering::Release);
        }

        self.send_heartbeat()?;
        Ok(())
    }

    fn get_global_load(&self) -> io::Result<HashMap<DeviceId, usize>> {
        let mut aggregate = HashMap::new();
        let now = ShmCoordinator::monotonic_ns();

        for i in 0..MAX_SLOTS {
            let Some(slot) = Self::slot_ptr(&self.mmap, i) else {
                continue;
            };

            if slot.state.load(Ordering::Acquire) != SLOT_ACTIVE {
                continue;
            }

            let pid = slot.pid.load(Ordering::Relaxed);
            if pid == 0 {
                continue;
            }

            // Check staleness
            let hb = slot.heartbeat_ns.load(Ordering::Acquire);
            if hb != 0
                && now > hb
                && (now - hb) > STALE_THRESHOLD_NS * 6 // 30s equivalent
                && Self::owner_has_ended(slot, process::pid_namespace())
            {
                continue;
            }

            // Sum every process's published per-device load. This is the same
            // reduction `FileCoordinator::get_global_load` performs over its
            // per-process files.
            for d in 0..MAX_DEVICES {
                let count = slot.load_count[d].load(Ordering::Acquire) as usize;
                if count > 0 {
                    *aggregate.entry(DeviceId(d as u32)).or_insert(0) += count;
                }
            }
        }

        Ok(aggregate)
    }

    fn cleanup(&self) {
        // Not without the lock if it can be had: a process that attaches may
        // find the region unused in the middle of this and start it afresh.
        let _lock = RegionLock::acquire(&self.file);
        Self::release_slot(&self.mmap, self.slot_index, self.generation);
    }

    fn register(&self) -> io::Result<()> {
        self.send_heartbeat()
    }

    fn heartbeat(&self) -> io::Result<()> {
        self.send_heartbeat()
    }

    fn reserve_device(&self, device_idx: u8, memory_mb: u32, compute_pct: u32) -> io::Result<()> {
        ShmCoordinator::reserve_device(self, device_idx, memory_mb, compute_pct)
    }

    fn release_device(&self, device_idx: u8) -> io::Result<()> {
        ShmCoordinator::release_device(self, device_idx)
    }

    fn release_device_memory(&self, device_idx: u8, memory_mb: u32) -> io::Result<()> {
        ShmCoordinator::release_device_memory(self, device_idx, memory_mb)
    }

    fn join_group(&self, group_id: u32) -> io::Result<()> {
        ShmCoordinator::join_group(self, group_id)
    }

    fn device_memory_usage(&self) -> Vec<(u8, u32, u32)> {
        ShmCoordinator::device_memory_usage(self)
    }

    fn best_device_for_group(&self, needed_mb: u32) -> Option<u8> {
        ShmCoordinator::best_device_for_group(self, needed_mb)
    }

    fn init_device(&self, device_idx: u8, total_memory_mb: u32) -> io::Result<()> {
        ShmCoordinator::init_device(self, device_idx, total_memory_mb)
    }

    fn wait_for_device_memory(
        &self,
        device_idx: u8,
        needed_mb: u32,
        timeout: std::time::Duration,
    ) -> io::Result<()> {
        ShmCoordinator::wait_for_device_memory(self, device_idx, needed_mb, timeout)
    }
}

impl Drop for ShmCoordinator {
    fn drop(&mut self) {
        // A forked child has a copy of the coordinator, but neither the slot
        // nor the heartbeat thread, which it would wait for in vain.
        if self.pid != std::process::id() {
            return;
        }
        self.stop_heartbeat();

        let lock = RegionLock::acquire(&self.file);
        // Only the last coordinator sharing this slot may release reservations
        // and mark the slot EMPTY.
        if self.held.take().and_then(Arc::into_inner).is_some() {
            Self::release_slot(&self.mmap, self.slot_index, self.generation);
        }

        // If locking fails, leave the file in place: a stale file is
        // re-validated by the next starter, an unlinked live one is not.
        if lock.is_ok() {
            Self::unlink_if_unused(&self.mmap, &self.file, &self.path);
        }
    }
}

/// Deterministic interleaving hooks for the attach/detach race tests.
#[cfg(test)]
mod test_hooks {
    use std::cell::RefCell;

    type Hook = Box<dyn FnOnce()>;

    thread_local! {
        static AFTER_OPEN: RefCell<Option<Hook>> = const { RefCell::new(None) };
    }

    /// Run `f` once, inside the next `ShmCoordinator::new` on this thread,
    /// after it has opened the region file but before it takes the flock.
    pub(super) fn set_after_open(f: impl FnOnce() + 'static) {
        AFTER_OPEN.with(|h| *h.borrow_mut() = Some(Box::new(f)));
    }

    pub(super) fn run_after_open() {
        if let Some(f) = AFTER_OPEN.with(|h| h.borrow_mut().take()) {
            f();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_name(suffix: &str) -> String {
        format!("test_shm_v2_{}_{}", std::process::id(), suffix)
    }

    /// Plant a dead slot holding a 512 MB budget on device 0 while the device
    /// only accounts 100 MB (accounting drift), as a reaper would find it.
    fn plant_dead_slot_with_drift(coord: &ShmCoordinator) -> usize {
        coord.init_device(0, 4096).unwrap();
        let idx = (coord.slot_index + 1) % MAX_SLOTS;
        let slot = ShmCoordinator::slot_ptr(&coord.mmap, idx).unwrap();
        slot.pid.store(u32::MAX - 1, Ordering::Release); // never a live PID
        slot.heartbeat_ns.store(0, Ordering::Release); // never heartbeated
        slot.memory_budget_mb[0].store(512, Ordering::Release);
        slot.device_mask.store(1, Ordering::Release);
        slot.state.store(SLOT_ACTIVE, Ordering::Release);
        ShmCoordinator::device_ptr(&coord.mmap, 0)
            .unwrap()
            .used_memory_mb
            .store(100, Ordering::Release);
        idx
    }

    #[test]
    fn test_reap_dead_saturates_drifted_accounting() {
        let name = unique_name("reap_saturate");
        let coord = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        let idx = plant_dead_slot_with_drift(&coord);
        coord.reap_dead();
        let slot = ShmCoordinator::slot_ptr(&coord.mmap, idx).unwrap();
        assert_eq!(slot.state.load(Ordering::Acquire), SLOT_EMPTY);
        assert_eq!(
            coord.device_memory_usage()[0].1,
            0,
            "used_memory_mb wrapped instead of saturating at 0"
        );
    }

    /// Fill slot `i` as another process would, with 100 MB on device 0.
    fn plant_slot(coord: &ShmCoordinator, i: usize, pid: u32, start_time: u64) {
        let slot = ShmCoordinator::slot_ptr(&coord.mmap, i).unwrap();
        slot.pid.store(pid, Ordering::Release);
        slot.owner_token.store(1, Ordering::Release);
        slot.start_time.store(start_time, Ordering::Release);
        slot.pid_namespace
            .store(process::pid_namespace(), Ordering::Release);
        slot.heartbeat_ns.store(1, Ordering::Release); // long ago
        slot.memory_budget_mb[0].store(100, Ordering::Release);
        slot.state.store(SLOT_ACTIVE, Ordering::Release);
        let dev = ShmCoordinator::device_ptr(&coord.mmap, 0).unwrap();
        dev.used_memory_mb.fetch_add(100, Ordering::AcqRel);
    }

    #[test]
    fn test_attach_when_ended_processes_hold_every_slot() {
        let name = unique_name("all_slots_dead");
        let first = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        first.init_device(0, 100_000).unwrap();
        for i in 0..MAX_SLOTS {
            plant_slot(&first, i, u32::MAX - 1, 1); // never a live PID
        }
        let second = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        assert_eq!(second.active_slot_count(), 1);
        // Nobody was left, so the region is as good as new.
        assert_eq!(second.device_memory_usage(), []);
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn test_reap_when_another_process_has_the_pid_now() {
        let name = unique_name("recycled_pid");
        let coord = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        coord.init_device(0, 1000).unwrap();
        // This process stands for the one that has the PID now.
        let (pid, start_time) = (std::process::id(), process::start_time());
        plant_slot(&coord, 1, pid, start_time);
        plant_slot(&coord, 2, pid, start_time - 1);
        coord.reap_dead();
        let state = |i| {
            ShmCoordinator::slot_ptr(&coord.mmap, i)
                .unwrap()
                .state
                .load(Ordering::Acquire)
        };
        assert_eq!((state(1), state(2)), (SLOT_ACTIVE, SLOT_EMPTY));
        assert_eq!(coord.device_memory_usage(), [(0, 100, 1000)]);
        ShmCoordinator::slot_ptr(&coord.mmap, 1)
            .unwrap()
            .state
            .store(SLOT_EMPTY, Ordering::Release);
    }

    /// PIDs of another container mean nothing here: only the heartbeat counts.
    #[test]
    #[cfg(target_os = "linux")]
    fn test_reap_in_another_pid_namespace() {
        let name = unique_name("namespace");
        let coord = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        coord.init_device(0, 1000).unwrap();
        for i in [1, 2] {
            plant_slot(&coord, i, if i == 1 { 1 } else { u32::MAX - 1 }, 0);
            let slot = ShmCoordinator::slot_ptr(&coord.mmap, i).unwrap();
            slot.pid_namespace.store(1, Ordering::Release);
        }
        let slot = |i| ShmCoordinator::slot_ptr(&coord.mmap, i).unwrap();
        slot(2)
            .heartbeat_ns
            .store(ShmCoordinator::monotonic_ns(), Ordering::Release);
        // Attaching looks at every slot too, more eagerly.
        drop(ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap());
        coord.reap_dead();
        assert_eq!(slot(1).state.load(Ordering::Acquire), SLOT_EMPTY);
        assert_eq!(slot(2).state.load(Ordering::Acquire), SLOT_ACTIVE);
        slot(2).state.store(SLOT_EMPTY, Ordering::Release);
    }

    /// The owner may send a heartbeat while we look, which is then newer than
    /// any clock reading from before.
    #[test]
    #[cfg(target_os = "linux")]
    fn test_a_busy_heartbeat_of_another_container_is_never_stale() {
        let name = unique_name("busy_heartbeat");
        let coord = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        plant_slot(&coord, MAX_SLOTS - 1, 1, 0);
        let slot = ShmCoordinator::slot_ptr(&coord.mmap, MAX_SLOTS - 1).unwrap();
        let beat = || {
            slot.heartbeat_ns
                .store(ShmCoordinator::monotonic_ns(), Ordering::Release)
        };
        beat();
        slot.pid_namespace.store(1, Ordering::Release);

        let stop = std::sync::atomic::AtomicBool::new(false);
        let state = std::thread::scope(|scope| {
            scope.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    beat();
                }
            });
            for _ in 0..200 {
                coord.reap_dead();
                drop(ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap());
            }
            stop.store(true, Ordering::Relaxed);
            slot.state.swap(SLOT_EMPTY, Ordering::AcqRel)
        });
        assert_eq!(state, SLOT_ACTIVE);
    }

    /// What a coordinator without a slot reserved would belong to nobody, or to
    /// whoever has the slot now.
    #[test]
    fn test_a_coordinator_that_has_lost_its_slot_writes_nothing() {
        let name = unique_name("lost_slot");
        let coord = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        coord.init_device(0, 1000).unwrap();
        coord.reserve_device(0, 50, 0).unwrap();
        coord.cleanup();
        assert!(coord.reserve_device(0, 100, 0).is_err());
        assert_eq!(coord.device_memory_usage(), [(0, 0, 1000)]);

        plant_slot(&coord, coord.slot_index, 1, 0);
        assert!(coord.reserve_device(0, 100, 0).is_err());
        assert!(coord.release_device_memory(0, 100).is_err());
        assert!(coord.release_device(0).is_err());
        assert!(coord.join_group(7).is_err());
        assert!(coord.send_heartbeat().is_err());
        assert!(
            coord
                .update_load(&HashMap::from([(DeviceId(0), 9)]))
                .is_err()
        );
        let slot = coord.my_slot();
        assert_eq!(coord.device_memory_usage(), [(0, 100, 1000)]);
        assert_eq!(slot.memory_budget_mb[0].load(Ordering::Acquire), 100);
        assert_eq!(slot.affinity_group.load(Ordering::Acquire), 0);
        assert_eq!(slot.heartbeat_ns.load(Ordering::Acquire), 1);
        assert_eq!(slot.load_count[0].load(Ordering::Acquire), 0);
        slot.state.store(SLOT_EMPTY, Ordering::Release);
    }

    /// Somebody may remove the region file while it is in use. The region that
    /// takes its place has slots of its own.
    #[test]
    #[cfg(unix)]
    fn test_slots_of_a_replaced_region_are_counted_apart() {
        let name = unique_name("replaced_region");
        let path = ShmCoordinator::get_shm_path(&name);
        let old = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        std::fs::remove_file(&path).unwrap();
        let first = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        let second = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        assert_eq!(old.slot_index, first.slot_index);
        first.init_device(0, 1000).unwrap();
        first.reserve_device(0, 900, 0).unwrap();

        drop(second);
        assert_eq!(first.device_memory_usage(), [(0, 900, 1000)]);
        assert_eq!(first.active_slot_count(), 1);
        drop(first);
        assert!(!path.exists(), "nobody released the slot");
        assert_eq!(old.active_slot_count(), 1);
    }

    /// A process that lost its slot can attach again and get the same one. That
    /// slot is not the business of the coordinators from before.
    #[test]
    fn test_a_slot_that_was_taken_again_belongs_to_the_new_coordinator() {
        let name = unique_name("taken_again");
        let old = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        old.init_device(0, 1000).unwrap();
        old.cleanup();
        let new = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        assert_eq!(new.slot_index, old.slot_index);
        new.init_device(0, 1000).unwrap();
        new.reserve_device(0, 100, 0).unwrap();

        assert!(old.release_device(0).is_err());
        old.cleanup();
        drop(old);
        assert_eq!(new.device_memory_usage(), [(0, 100, 1000)]);
        assert_eq!(new.active_slot_count(), 1);
    }

    #[test]
    fn test_devices_with_equally_many_peers_go_by_index() {
        let name = unique_name("equal_peers");
        let coord = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        for device in 0..MAX_DEVICES as u8 {
            coord.init_device(device, 1000).unwrap();
        }
        coord.join_group(7).unwrap();
        plant_slot(&coord, 1, std::process::id(), 0);
        let peer = ShmCoordinator::slot_ptr(&coord.mmap, 1).unwrap();
        peer.affinity_group.store(7, Ordering::Release);
        peer.device_mask.store(0xfffc, Ordering::Release);
        for _ in 0..8 {
            assert_eq!(coord.best_device_for_group(10), Some(2));
        }
        peer.state.store(SLOT_EMPTY, Ordering::Release);
    }

    #[test]
    fn test_waiting_for_more_than_the_device_has_fails_at_once() {
        let name = unique_name("never_fits");
        let coord = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        coord.init_device(0, 1000).unwrap();
        let start = Instant::now();
        let error = coord
            .wait_for_device_memory(0, 2000, Duration::from_secs(5))
            .unwrap_err();
        assert!(start.elapsed() < Duration::from_secs(1));
        assert_eq!(error.kind(), io::ErrorKind::OutOfMemory);
        assert!(error.to_string().contains("1000"), "{error}");
        // What fits exactly is waited for.
        coord
            .wait_for_device_memory(0, 1000, Duration::ZERO)
            .unwrap();
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn test_waiting_without_a_limit_uses_no_cpu_time() {
        fn cpu_time() -> Duration {
            let mut ts = libc::timespec {
                tv_sec: 0,
                tv_nsec: 0,
            };
            // SAFETY: writes to a local variable; the clock always exists.
            unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
            Duration::new(ts.tv_sec as u64, ts.tv_nsec as u32)
        }
        let name = unique_name("wait_forever");
        let coord = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        coord.init_device(0, 1000).unwrap();
        coord.reserve_device(0, 1000, 0).unwrap();
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| {
                let start = cpu_time();
                coord.wait_for_device_memory(0, 1, Duration::MAX).unwrap();
                cpu_time() - start
            });
            std::thread::sleep(Duration::from_millis(500));
            coord.release_device(0).unwrap();
            let spent = waiter.join().unwrap();
            assert!(spent < Duration::from_millis(100), "{spent:?} of CPU time");
        });
    }

    /// A coordinator that has lost its slot must not empty the one of whoever
    /// has it now.
    #[test]
    fn test_drop_leaves_a_slot_that_somebody_else_has_taken() {
        let name = unique_name("taken_slot");
        let coord = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        coord.init_device(0, 1000).unwrap();
        let other = ShmCoordinator::slot_ptr(&coord.mmap, 5).unwrap();
        other.state.store(SLOT_ACTIVE, Ordering::Release);
        other
            .heartbeat_ns
            .store(ShmCoordinator::monotonic_ns(), Ordering::Release);

        coord.cleanup();
        plant_slot(&coord, coord.slot_index, 1, 0);
        let slot = coord.my_slot();
        slot.heartbeat_ns
            .store(ShmCoordinator::monotonic_ns(), Ordering::Release);
        coord.cleanup();
        assert_eq!(slot.state.load(Ordering::Acquire), SLOT_ACTIVE);
        assert_eq!(coord.device_memory_usage(), [(0, 100, 1000)]);
        slot.state.store(SLOT_EMPTY, Ordering::Release);
        other.state.store(SLOT_EMPTY, Ordering::Release);
    }

    #[test]
    fn test_heartbeat_reaper_saturates_drifted_accounting() {
        let name = unique_name("hb_reap_saturate");
        let coord = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        let idx = plant_dead_slot_with_drift(&coord);
        coord.start_heartbeat_thread(Duration::from_millis(10));
        let slot = ShmCoordinator::slot_ptr(&coord.mmap, idx).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while slot.state.load(Ordering::Acquire) != SLOT_EMPTY {
            assert!(Instant::now() < deadline, "heartbeat thread never reaped");
            std::thread::sleep(Duration::from_millis(5));
        }
        coord.stop_heartbeat();
        assert_eq!(
            coord.device_memory_usage()[0].1,
            0,
            "used_memory_mb wrapped instead of saturating at 0"
        );
    }

    #[test]
    fn test_active_slot_with_our_pid_but_foreign_owner_is_not_adopted() {
        // Containers sharing /dev/shm each have a PID 1, and PIDs get
        // recycled: an ACTIVE slot whose pid equals ours can belong to a
        // different, live process. Adopting it would share (and on drop,
        // release) that process's reservations.
        let name = unique_name("foreign_same_pid");
        let x = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        x.init_device(0, 4096).unwrap();
        // Keep `x` attached (so the region survives) but out of the way.
        x.my_slot().pid.store(u32::MAX - 2, Ordering::Release);

        // A slot written by a foreign process that happens to have our PID.
        let f = (x.slot_index + 1) % MAX_SLOTS;
        let foreign = ShmCoordinator::slot_ptr(&x.mmap, f).unwrap();
        foreign.pid.store(std::process::id(), Ordering::Release);
        foreign
            .heartbeat_ns
            .store(ShmCoordinator::monotonic_ns(), Ordering::Release);
        foreign.memory_budget_mb[0].store(1024, Ordering::Release);
        foreign.state.store(SLOT_ACTIVE, Ordering::Release);
        ShmCoordinator::device_ptr(&x.mmap, 0)
            .unwrap()
            .used_memory_mb
            .store(1024, Ordering::Release);

        let y = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        assert_ne!(
            y.slot_index, f,
            "adopted a foreign process's slot by PID alone"
        );
        drop(y);
        assert_eq!(
            foreign.state.load(Ordering::Acquire),
            SLOT_ACTIVE,
            "dropping our coordinator released the foreign slot"
        );
        assert_eq!(
            x.device_memory_usage()[0].1,
            1024,
            "the foreign slot's reservation was released"
        );

        foreign.state.store(SLOT_EMPTY, Ordering::Release);
        x.my_slot().pid.store(std::process::id(), Ordering::Release);
    }

    #[test]
    fn test_drop_racing_attach_does_not_split_the_region() {
        // Interleaving: B opens the region file while A is attached; A then
        // drops (releases the last slot, unlinks) before B takes the lock. Without
        // locking in Drop and an inode re-check in `new`, B attaches to the
        // orphaned inode while C creates a fresh file at the path, and the two
        // hand out the same VRAM independently.
        let name = unique_name("drop_attach_race");
        let a = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        test_hooks::set_after_open(move || drop(a));
        let b = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        let c = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();

        assert!(
            b.path.exists(),
            "B's region file was unlinked under it (B is on an orphaned inode)"
        );
        b.init_device(0, 1024).unwrap();
        b.reserve_device(0, 1024, 0).unwrap();
        assert_eq!(
            c.device_memory_usage(),
            vec![(0, 1024, 1024)],
            "B and C are attached to different regions"
        );
        assert!(
            c.reserve_device(0, 1, 0).is_err(),
            "C over-committed a device B had filled"
        );
        drop(c);
        drop(b);
        assert!(!ShmCoordinator::get_shm_path(&name).exists());
    }

    #[test]
    fn test_shm_coordinator_basic() {
        let name = unique_name("basic");
        let coord = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();

        let mut load = HashMap::new();
        load.insert(DeviceId(1), 10);

        coord.update_load(&load).unwrap();
        let global = coord.get_global_load().unwrap();
        // Should have at least some load data
        assert!(!global.is_empty() || load.is_empty());
    }

    #[test]
    fn test_slot_acquisition_exclusive() {
        let name = unique_name("exclusive");
        let coord1 = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();

        // Verify our slot is ACTIVE
        let slot = coord1.my_slot();
        assert_eq!(slot.state.load(Ordering::Acquire), SLOT_ACTIVE);
        assert_eq!(slot.pid.load(Ordering::Relaxed), std::process::id());

        // Second coordinator with same name + PID reuses the same slot
        let coord2 = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        assert_eq!(coord1.slot_index, coord2.slot_index);

        // Verify only one slot is ACTIVE (both point to the same slot)
        assert_eq!(coord1.active_slot_count(), 1);

        // Manually simulate a second "process" by setting up a slot with a different PID
        let fake_idx = (coord1.slot_index + 1) % MAX_SLOTS;
        let fake_slot = ShmCoordinator::slot_ptr(&coord1.mmap, fake_idx).unwrap();
        // CAS EMPTY -> ACQUIRING -> ACTIVE
        assert!(
            fake_slot
                .state
                .compare_exchange(
                    SLOT_EMPTY,
                    SLOT_ACQUIRING,
                    Ordering::AcqRel,
                    Ordering::Relaxed
                )
                .is_ok()
        );
        fake_slot.pid.store(88888, Ordering::Release);
        fake_slot
            .heartbeat_ns
            .store(ShmCoordinator::monotonic_ns(), Ordering::Release);
        fake_slot.state.store(SLOT_ACTIVE, Ordering::Release);

        // Now two slots are active
        assert_eq!(coord1.active_slot_count(), 2);

        // Clean up fake slot
        fake_slot.state.store(SLOT_EMPTY, Ordering::Release);
        fake_slot.pid.store(0, Ordering::Release);

        drop(coord2);
    }

    #[test]
    fn test_device_reservation_strict() {
        let name = unique_name("reserve");
        let coord = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();

        // Initialize device 0 with 2048 MB
        coord.init_device(0, 2048).unwrap();

        // Reserve 1024 MB - should succeed
        coord.reserve_device(0, 1024, 50).unwrap();

        // Reserve another 512 MB - should succeed (total 1536)
        coord.reserve_device(0, 512, 25).unwrap();

        // Verify usage
        let usage = coord.device_memory_usage();
        assert_eq!(usage.len(), 1);
        assert_eq!(usage[0], (0, 1536, 2048));

        // Try to reserve 1024 more - should fail (1536 + 1024 > 2048)
        let res = coord.reserve_device(0, 1024, 25);
        assert!(res.is_err());
        assert_eq!(res.unwrap_err().kind(), io::ErrorKind::OutOfMemory);

        // Release device 0
        coord.release_device(0).unwrap();

        // Verify cleared (both reservations released together since per-slot)
        let usage = coord.device_memory_usage();
        assert_eq!(usage[0].1, 0); // used should be 0 now
    }

    #[test]
    fn test_partial_release_keeps_the_rest_of_the_reservation() {
        let name = unique_name("partial_release");
        let coord = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        coord.init_device(0, 2048).unwrap();
        coord.reserve_device(0, 1024, 0).unwrap();
        coord.reserve_device(0, 512, 0).unwrap();
        let held = || {
            let slot = coord.my_slot();
            (
                coord.device_memory_usage()[0].1,
                slot.memory_budget_mb[0].load(Ordering::Acquire),
                slot.device_mask.load(Ordering::Acquire) & 1,
            )
        };

        coord.release_device_memory(0, 512).unwrap();
        assert_eq!(held(), (1024, 1024, 1));

        // More than the process holds releases what it holds.
        coord.release_device_memory(0, u32::MAX).unwrap();
        assert_eq!(held(), (0, 0, 0));

        assert!(coord.release_device_memory(MAX_DEVICES as u8, 1).is_err());
    }

    #[test]
    fn test_stale_reap() {
        let name = unique_name("reap");
        let coord = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();

        // Initialize device 0
        coord.init_device(0, 4096).unwrap();

        // Simulate a dead process by manually writing a slot
        // Find an empty slot
        let fake_slot_idx = (coord.slot_index + 1) % MAX_SLOTS;
        let slot = ShmCoordinator::slot_ptr(&coord.mmap, fake_slot_idx).unwrap();

        // Set it up as if a dead process that never sent a heartbeat.
        slot.state.store(SLOT_ACTIVE, Ordering::Release);
        slot.pid.store(u32::MAX - 1, Ordering::Release); // above any OS PID limit
        slot.heartbeat_ns.store(0, Ordering::Release); // never heartbeated = stale
        slot.memory_budget_mb[0].store(512, Ordering::Release);
        slot.device_mask.store(1, Ordering::Release);

        // Add to device used memory
        let dev = ShmCoordinator::device_ptr(&coord.mmap, 0).unwrap();
        dev.used_memory_mb.fetch_add(512, Ordering::AcqRel);
        dev.owner_mask
            .fetch_or(1u64 << fake_slot_idx, Ordering::AcqRel);

        // Verify device shows 512 MB used
        let usage = coord.device_memory_usage();
        assert!(usage[0].1 >= 512);

        // Reap dead processes
        coord.reap_dead();

        // Verify slot was reaped and memory freed
        assert_eq!(slot.state.load(Ordering::Acquire), SLOT_EMPTY);
        let usage = coord.device_memory_usage();
        assert_eq!(usage[0].1, 0);
    }

    #[test]
    fn test_affinity_group_co_placement() {
        let name = unique_name("affinity");
        let coord = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();

        // Initialize two devices
        coord.init_device(0, 4096).unwrap();
        coord.init_device(1, 4096).unwrap();

        // Join group 42
        coord.join_group(42).unwrap();

        // Simulate a peer in group 42 on device 0
        let peer_idx = (coord.slot_index + 1) % MAX_SLOTS;
        let peer = ShmCoordinator::slot_ptr(&coord.mmap, peer_idx).unwrap();
        peer.state.store(SLOT_ACTIVE, Ordering::Release);
        peer.pid.store(std::process::id(), Ordering::Release); // same pid to keep alive
        peer.heartbeat_ns
            .store(ShmCoordinator::monotonic_ns(), Ordering::Release);
        peer.affinity_group.store(42, Ordering::Release);
        peer.device_mask.store(1, Ordering::Release); // device 0
        peer.memory_budget_mb[0].store(256, Ordering::Release);

        // Best device should prefer device 0 (where peer is)
        let best = coord.best_device_for_group(256);
        assert_eq!(best, Some(0));

        // Clean up fake peer
        peer.state.store(SLOT_EMPTY, Ordering::Release);
        peer.pid.store(0, Ordering::Release);
    }

    #[test]
    fn test_pid_recycling_guard() {
        let name = unique_name("pidguard");
        let coord = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();

        // Record the generation of our slot
        let slot = coord.my_slot();
        let gen1 = slot.generation.load(Ordering::Acquire);

        // Drop and re-create with same name (simulates PID reuse)
        drop(coord);

        let coord2 = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        let slot2 = coord2.my_slot();
        let gen2 = slot2.generation.load(Ordering::Acquire);

        // Generation must have incremented
        assert!(gen2 > gen1 || gen2 == 1); // either incremented or fresh init
    }

    #[test]
    fn test_available_devices_filter() {
        let name = unique_name("avail");
        let coord = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();

        coord.init_device(0, 2048).unwrap();
        coord.init_device(1, 1024).unwrap();

        // Reserve 1800 MB on device 0
        coord.reserve_device(0, 1800, 90).unwrap();

        // Query: need 500 MB minimum
        let avail = coord.available_devices(500);
        // Device 0 has 248 MB free (not enough), device 1 has 1024 MB free
        assert_eq!(avail.len(), 1);
        assert_eq!(avail[0].0, 1);

        coord.release_device(0).unwrap();
    }

    #[test]
    fn test_wait_for_device_memory_immediate() {
        // When device has enough free memory, wait returns immediately
        let name = unique_name("wait_imm");
        let coord = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        coord.init_device(0, 2048).unwrap();

        let start = Instant::now();
        coord
            .wait_for_device_memory(0, 1024, Duration::from_secs(5))
            .unwrap();
        // Should return in < 10ms (immediate)
        assert!(start.elapsed() < Duration::from_millis(100));
    }

    #[test]
    fn test_wait_for_device_memory_timeout() {
        // When device is full and nobody releases, wait should time out
        let name = unique_name("wait_to");
        let coord = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        coord.init_device(0, 1024).unwrap();
        coord.reserve_device(0, 1024, 100).unwrap(); // fill it up

        let start = Instant::now();
        let result = coord.wait_for_device_memory(0, 1, Duration::from_millis(200));
        let elapsed = start.elapsed();

        assert!(result.is_err());
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::TimedOut);
        // Should have waited roughly 200ms (not much more)
        assert!(elapsed >= Duration::from_millis(180));
        assert!(elapsed < Duration::from_millis(500));

        coord.release_device(0).unwrap();
    }

    #[test]
    fn test_wait_for_device_memory_wakes_on_release() {
        // Spawn a thread that waits for memory.
        // Main thread releases memory after a delay.
        // Waiter should wake up well before the timeout.
        let name = unique_name("wait_wake");
        let coord = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        coord.init_device(0, 1024).unwrap();
        coord.reserve_device(0, 1024, 100).unwrap(); // full

        let name2 = name.clone();
        let start = Instant::now();
        // Barrier keeps the thread's coordinator alive until main is done
        let done = std::sync::Arc::new(std::sync::Barrier::new(2));
        let done2 = done.clone();

        // Waiter thread: will block up to 5s waiting for 512 MB
        let waiter = std::thread::spawn(move || {
            let c = ShmCoordinator::new(&name2, SHM_TOTAL_SIZE).unwrap();
            let r = c.wait_for_device_memory(0, 512, Duration::from_secs(5));
            done2.wait(); // hold coordinator alive until main signals
            r
        });

        // Main: sleep 100ms, then release memory
        std::thread::sleep(Duration::from_millis(100));
        coord.release_device(0).unwrap(); // frees 1024 MB, epoch bumps

        // Signal waiter thread it can drop
        done.wait();

        let result = waiter.join().unwrap();
        let elapsed = start.elapsed();

        assert!(
            result.is_ok(),
            "Waiter should have succeeded: {:?}",
            result.err()
        );
        // Should have woken up shortly after the release (~100-200ms total),
        // not waiting the full 5s
        assert!(
            elapsed < Duration::from_secs(1),
            "Woke up too late: {:?}",
            elapsed
        );
    }

    #[test]
    fn test_drop_cleans_up_completely() {
        // Create coordinator, reserve device, start heartbeat, then drop.
        // Verify: slot freed, device budget released, shm file removed, thread joined.
        let name = unique_name("drop_clean");
        let path = {
            let coord = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
            coord.init_device(0, 2048).unwrap();
            coord.reserve_device(0, 512, 50).unwrap();
            coord.start_heartbeat_thread(Duration::from_millis(50));

            // Verify reservation is live
            let usage = coord.device_memory_usage();
            assert_eq!(usage[0].1, 512);

            let p = coord.path.clone();
            // coord drops here
            p
        };

        // After drop: shm file should be removed (we were the only process)
        assert!(
            !path.exists(),
            "SHM file should be removed after last coordinator drops"
        );
    }

    #[test]
    fn test_heartbeat_thread_joins_on_drop() {
        // Verify the heartbeat thread actually stops when coordinator is dropped,
        // not left running as a leaked thread.
        let name = unique_name("hb_join");
        let thread_count_before = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let _ = thread_count_before; // baseline

        {
            let coord = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
            coord.start_heartbeat_thread(Duration::from_millis(50));
            // Let the heartbeat run a few cycles
            std::thread::sleep(Duration::from_millis(200));
            // coord drops here — should join the thread
        }

        // Give the thread a moment to fully terminate
        std::thread::sleep(Duration::from_millis(100));

        // We can't easily count threads, but we can verify the shm file is cleaned up
        // which proves Drop ran to completion (including thread join).
        let path = ShmCoordinator::get_shm_path(&name);
        assert!(!path.exists(), "SHM file should be gone after drop");
    }

    #[test]
    fn test_stopping_the_heartbeat_does_not_wait_out_the_interval() {
        let name = unique_name("hb_stop");
        let coord = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        coord.start_heartbeat_thread(Duration::from_secs(5));
        // Let the thread reach its wait.
        std::thread::sleep(Duration::from_millis(100));

        let start = Instant::now();
        coord.stop_heartbeat();
        assert!(
            start.elapsed() < Duration::from_secs(1),
            "stop took {:?}",
            start.elapsed()
        );
    }

    #[test]
    fn test_the_heartbeat_keeps_beating() {
        let name = unique_name("hb_beats");
        let coord = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        let beat = || coord.my_slot().heartbeat_ns.load(Ordering::Acquire);
        coord.start_heartbeat_thread(Duration::from_millis(20));
        for _ in 0..3 {
            let last = beat();
            let deadline = Instant::now() + Duration::from_secs(10);
            while beat() == last {
                assert!(Instant::now() < deadline, "the heartbeat stopped");
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    }

    #[test]
    fn test_shared_slot_reservation_survives_sibling_drop() {
        // Two coordinators in the same process share one slot (same PID).
        // Dropping one must NOT release the reservation the other still holds.
        let name = unique_name("shared_slot");
        let coord1 = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        coord1.init_device(0, 2048).unwrap();
        coord1.reserve_device(0, 512, 10).unwrap();

        let coord2 = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        assert_eq!(coord1.slot_index, coord2.slot_index);

        drop(coord2);

        // coord1 still owns the reservation and its slot is still ACTIVE.
        let usage = coord1.device_memory_usage();
        assert_eq!(
            usage[0].1, 512,
            "reservation must survive while a sibling coordinator is alive"
        );
        assert_eq!(
            coord1.my_slot().state.load(Ordering::Acquire),
            SLOT_ACTIVE,
            "slot must stay ACTIVE while a sibling coordinator is alive"
        );

        // Drop the last coordinator: now everything is released.
        drop(coord1);
    }

    #[test]
    fn test_slot_bit_does_not_shift_overflow() {
        // Indices >= 64 must not panic (debug) or alias (release).
        assert_eq!(ShmCoordinator::slot_bit(0), 1);
        assert_eq!(ShmCoordinator::slot_bit(63), 1u64 << 63);
        assert_eq!(ShmCoordinator::slot_bit(64), 0);
        assert_eq!(ShmCoordinator::slot_bit(127), 0);
    }

    #[test]
    fn test_larger_requested_size_does_not_reinitialize_live_region() {
        // A caller passing a larger size must not re-zero a live region and
        // wipe the slots/budgets of the processes already using it.
        let name = unique_name("no_reinit");
        let coord1 = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        coord1.init_device(0, 4096).unwrap();
        coord1.reserve_device(0, 512, 10).unwrap();

        let coord2 = ShmCoordinator::new(&name, SHM_TOTAL_SIZE * 2).unwrap();
        assert_eq!(coord2.slot_index, coord1.slot_index);

        let usage = coord1.device_memory_usage();
        assert_eq!(
            usage[0].1, 512,
            "larger requested size must not reinitialize a live region"
        );
        assert_eq!(coord1.my_slot().state.load(Ordering::Acquire), SLOT_ACTIVE);

        drop(coord2);
        drop(coord1);
    }

    #[test]
    fn test_update_load_keeps_the_per_device_breakdown() {
        // The coordinator must publish the per-device load map it was given.
        // Previously everything was collapsed into one total and reported
        // against DeviceId(0), so devices 3 and 5 disappeared from the
        // aggregate and the entire load was attributed to device 0.
        let name = unique_name("per_device_load");
        let coord = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();

        let mut load = HashMap::new();
        load.insert(DeviceId(3), 7usize);
        load.insert(DeviceId(5), 2usize);
        coord.update_load(&load).unwrap();

        let global = coord.get_global_load().unwrap();
        assert_eq!(
            global.get(&DeviceId(3)),
            Some(&7),
            "load of device 3 lost: {global:?}"
        );
        assert_eq!(
            global.get(&DeviceId(5)),
            Some(&2),
            "load of device 5 lost: {global:?}"
        );
        assert_eq!(
            global.get(&DeviceId(0)),
            None,
            "no load was published for device 0: {global:?}"
        );
        assert_eq!(global.values().sum::<usize>(), 9);

        // Control: the well-formed single-device case still works, and a
        // later publish replaces (not accumulates) the previous map.
        let mut single = HashMap::new();
        single.insert(DeviceId(3), 1usize);
        coord.update_load(&single).unwrap();
        let global = coord.get_global_load().unwrap();
        assert_eq!(
            global.len(),
            1,
            "stale per-device load was not cleared: {global:?}"
        );
        assert_eq!(global.get(&DeviceId(3)), Some(&1));

        // Control: an idle process publishes an empty map and must not keep
        // reporting its previous load.
        coord.update_load(&HashMap::new()).unwrap();
        assert!(
            coord.get_global_load().unwrap().is_empty(),
            "empty load map must clear the published load"
        );
    }

    #[test]
    fn test_update_load_does_not_clobber_the_compute_budget() {
        // `update_load` and `reserve_device` must not share storage: they did
        // (both wrote `compute_budget_pct[0]`), so publishing a load of 9
        // replaced a compute budget of 40 with 9, and `get_global_load`
        // reported compute percentages as load.
        let name = unique_name("no_clobber");
        let coord = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        coord.init_device(0, 2048).unwrap();
        coord.reserve_device(0, 256, 40).unwrap();
        assert_eq!(
            coord.my_slot().compute_budget_pct[0].load(Ordering::Acquire),
            40
        );

        let mut load = HashMap::new();
        load.insert(DeviceId(7), 9usize);
        coord.update_load(&load).unwrap();

        assert_eq!(
            coord.my_slot().compute_budget_pct[0].load(Ordering::Acquire),
            40,
            "update_load overwrote the compute budget of device 0"
        );
        // Control: the reservation itself is untouched.
        assert_eq!(coord.device_memory_usage()[0].1, 256);
        assert_eq!(coord.get_global_load().unwrap().get(&DeviceId(7)), Some(&9));

        coord.release_device(0).unwrap();
        assert_eq!(
            coord.my_slot().compute_budget_pct[0].load(Ordering::Acquire),
            0
        );
    }

    #[test]
    fn test_release_device_clears_a_zero_memory_reservation() {
        // A reservation with `memory_mb == 0` (e.g. a caller claiming only a
        // compute share) used to make `release_device` return early, leaving
        // the slot's compute budget and its device bit set forever - every
        // other process then saw this slot as a peer on that device.
        let name = unique_name("zero_mb_release");
        let coord = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        coord.init_device(0, 2048).unwrap();

        coord.reserve_device(0, 0, 30).unwrap();
        let slot = coord.my_slot();
        assert_eq!(slot.compute_budget_pct[0].load(Ordering::Acquire), 30);
        assert_ne!(slot.device_mask.load(Ordering::Acquire) & 1, 0);

        coord.release_device(0).unwrap();

        assert_eq!(
            slot.compute_budget_pct[0].load(Ordering::Acquire),
            0,
            "compute budget survived release_device"
        );
        assert_eq!(
            slot.device_mask.load(Ordering::Acquire) & 1,
            0,
            "slot still advertises device 0 after releasing it"
        );
        let dev = ShmCoordinator::device_ptr(&coord.mmap, 0).unwrap();
        assert_eq!(
            dev.owner_mask.load(Ordering::Acquire) & ShmCoordinator::slot_bit(coord.slot_index),
            0,
            "owner bit survived release_device"
        );

        // Control: a normal reservation still releases its memory.
        coord.reserve_device(0, 512, 10).unwrap();
        assert_eq!(coord.device_memory_usage()[0].1, 512);
        coord.release_device(0).unwrap();
        assert_eq!(coord.device_memory_usage()[0].1, 0);
        assert_eq!(slot.compute_budget_pct[0].load(Ordering::Acquire), 0);
    }

    #[test]
    fn test_reserve_device_rejects_an_overflowing_request() {
        // `current + memory_mb > total` overflowed on a caller-supplied size:
        // debug builds panicked (this test would abort), release builds wrapped
        // around and let the request through, over-committing the device.
        let name = unique_name("reserve_overflow");
        let coord = ShmCoordinator::new(&name, SHM_TOTAL_SIZE).unwrap();
        coord.init_device(0, 2048).unwrap();
        coord.reserve_device(0, 1024, 0).unwrap();

        let res = coord.reserve_device(0, u32::MAX, 0);
        assert!(
            res.is_err(),
            "u32::MAX on a 2048MB device must be rejected, not overflow"
        );
        assert_eq!(res.unwrap_err().kind(), io::ErrorKind::OutOfMemory);
        assert_eq!(
            coord.device_memory_usage()[0].1,
            1024,
            "a rejected request must not change the accounting"
        );

        // Control: a request that exactly fits is still accepted.
        coord.reserve_device(0, 1024, 0).unwrap();
        assert_eq!(coord.device_memory_usage()[0].1, 2048);
        coord.release_device(0).unwrap();
        assert_eq!(coord.device_memory_usage()[0].1, 0);
    }
}
