//! Loop closing on threads of its own, while the camera is tracked.
//!
//! A job gets a copy of the map, looks for a loop at the keyframes that have not been
//! looked at, and closes the first it finds in the copy. If the map has no depth, another
//! job then adjusts all of it. The map takes the outcome of a job over a number of frames
//! later that depends only on the size of the map, not on when the job is done. So the same
//! images always give the same map, on a fast machine and a slow one. A job that is late
//! holds up the frame that needs it.

use super::{
    Before, Correction, LoopCloser, LoopClosure, Search, Settings, mostly_without_depth, refine_map,
};
use crate::tracking::Tracker;
use crate::types::WorldMap;
use nalgebra::Similarity3;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::JoinHandle;

/// Frames until it must be known whether there is a loop, and more for each keyframe
/// that is looked at.
const SEARCH_FRAMES: usize = 2;
const SEARCH_FRAMES_PER_KEYFRAME: usize = 1;
/// Frames that closing it may take on top of that, and one more for so many keyframes.
const CLOSING_FRAMES: usize = 3;
const KEYFRAMES_CLOSED_PER_FRAME: usize = 30;
/// The same for the adjustment of the whole map, which takes most of the time.
const REFINING_FRAMES: usize = 5;
const KEYFRAMES_REFINED_PER_FRAME: usize = 8;
/// Keyframes looked at in one job. More can only be waiting after a loop was closed, and
/// then they are neighbours and show the same place: some of them are enough.
const SEARCHED_KEYFRAMES: usize = 8;
enum Message {
    /// There is a loop. It is being closed.
    Found,
    Done(Box<Outcome>),
}

struct Outcome {
    search: Search,
    correction: Option<Correction>,
    /// Adjust the part of the map this keyframe is in next.
    refine: Option<usize>,
}

pub(super) struct Job {
    /// In a mutex only because a receiver cannot be shared between threads.
    messages: std::sync::Mutex<Receiver<Message>>,
    thread: JoinHandle<()>,
    /// Keyframes in the copy.
    keyframes: usize,
    /// Frames until the next message is waited for.
    frames_left: usize,
    /// [`WorldMap::unit_changes`] of the copy.
    unit_changes: u64,
    /// How far the search was when the job began: the keyframes it had looked at, and the
    /// loops that were closed.
    seen: usize,
    links: usize,
}

impl Job {
    /// The next message, as soon as it is there.
    fn wait(self) -> (Self, Message) {
        let message = {
            let messages = self.messages.lock().unwrap_or_else(|e| e.into_inner());
            messages.recv()
        };
        match message {
            Ok(message) => (self, message),
            // It ends without a last message only in a panic, which belongs here.
            Err(_) => match self.thread.join() {
                Err(panic) => std::panic::resume_unwind(panic),
                Ok(()) => unreachable!("the job ended without an outcome"),
            },
        }
    }
}

/// The keyframes from `seen` to `n` to look at, evenly spread with the last one.
fn chosen(seen: usize, n: usize) -> impl ExactSizeIterator<Item = usize> {
    let new = n.saturating_sub(seen);
    let looked_at = new.min(SEARCHED_KEYFRAMES);
    (1..looked_at + 1).map(move |i| seen + i * new / looked_at - 1)
}

/// Look for a loop and close it.
fn close(mut search: Search, settings: Settings, mut map: WorldMap, tell: &Sender<Message>) {
    let (mut correction, mut refine) = (None, None);
    let n = map.keyframes.len();
    for query in chosen(search.seen, n) {
        search.seen = query + 1;
        if let Some(found) = search.find(&settings, &map, query) {
            // If nobody listens any more, the loop closer is gone.
            if tell.send(Message::Found).is_err() {
                return;
            }
            correction = search.close(&settings, &mut map, &found, false);
            let without_depth = mostly_without_depth(&map, query);
            refine = (correction.is_some() && without_depth).then_some(query);
            break;
        }
    }
    let _ = tell.send(Message::Done(Box::new(Outcome {
        search,
        correction,
        refine,
    })));
}

/// Adjust the part of the map that `keyframe` is in.
fn refine(search: Search, settings: Settings, map: WorldMap, keyframe: usize) -> Outcome {
    let before = Before::new(&map);
    let refined = refine_map(&settings.k, &map, keyframe, settings.refine_iterations);
    let correction = refined.map(|unit| {
        let mut motions = vec![Similarity3::identity(); map.keyframes.len()];
        before.refined(&map, &mut motions, &unit);
        Correction::new(before, &map, motions, None)
    });
    Outcome {
        search,
        correction,
        refine: None,
    }
}

impl LoopCloser {
    /// Look for loops at the keyframes that are new, in the background, unless that is
    /// going on already.
    pub(crate) fn start(&mut self, tracker: &Tracker, map: &WorldMap) {
        let settings = self.settings(tracker.intrinsics);
        let n = map.keyframes.len();
        if self.search_in(map).is_none_or(|search| search.seen >= n) {
            return;
        }
        let Some(search) = self.search.take() else {
            return;
        };
        let searched = chosen(search.seen, n).len();
        let frames = SEARCH_FRAMES + SEARCH_FRAMES_PER_KEYFRAME * searched;
        self.run(map, frames, search, move |search, copy, tell| {
            close(search, settings, copy, tell);
        });
    }

    /// Start a job on a copy of the map.
    fn run(
        &mut self,
        map: &WorldMap,
        frames: usize,
        search: Search,
        work: impl FnOnce(Search, WorldMap, &Sender<Message>) + Send + 'static,
    ) {
        // Not the threads that track the camera: it would wait behind this work.
        let workers = self.workers.get_or_insert_with(|| {
            let threads = (rayon::current_num_threads() / 2).max(1);
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
            Arc::new(pool.build().expect("threads for the loop closer"))
        });
        let (workers, copy) = (Arc::clone(workers), map.copy());
        let (tell, messages) = channel();
        let (seen, links) = (search.seen, search.links.len());
        let thread = std::thread::spawn(move || workers.install(|| work(search, copy, &tell)));
        self.job = Some(Job {
            messages: messages.into(),
            thread,
            keyframes: map.keyframes.len(),
            frames_left: frames,
            unit_changes: map.unit_changes,
            seen,
            links,
        });
    }

    /// To be called before each frame. Corrects the map and the tracker if it is time for
    /// the outcome of a job and that is a loop.
    pub(crate) fn step(
        &mut self,
        tracker: &mut Tracker,
        map: &mut WorldMap,
    ) -> Option<LoopClosure> {
        let mut job = self.job.take()?;
        job.frames_left -= 1;
        if job.frames_left > 0 {
            self.job = Some(job);
            return None;
        }
        let (mut job, message) = job.wait();
        match message {
            Message::Found => {
                job.frames_left = CLOSING_FRAMES + job.keyframes / KEYFRAMES_CLOSED_PER_FRAME;
                self.job = Some(job);
                None
            }
            Message::Done(outcome) => self.take_over(&job, *outcome, tracker, map),
        }
    }

    /// Wait for the job in the background, if there is one.
    pub(crate) fn wait(
        &mut self,
        tracker: &mut Tracker,
        map: &mut WorldMap,
    ) -> Option<LoopClosure> {
        let mut closure = None;
        while let Some(job) = self.job.take() {
            let (job, message) = job.wait();
            match message {
                Message::Found => self.job = Some(job),
                // This may start another one.
                Message::Done(outcome) => {
                    closure = self.take_over(&job, *outcome, tracker, map).or(closure);
                }
            }
        }
        closure
    }

    /// Wait until every keyframe has been looked at and every loop is closed.
    pub(crate) fn finish(&mut self, tracker: &mut Tracker, map: &mut WorldMap) {
        loop {
            self.wait(tracker, map);
            self.start(tracker, map);
            if self.job.is_none() {
                return;
            }
        }
    }

    fn take_over(
        &mut self,
        job: &Job,
        mut outcome: Outcome,
        tracker: &mut Tracker,
        map: &mut WorldMap,
    ) -> Option<LoopClosure> {
        let same_map = outcome.search.knows(map);
        if job.unit_changes != map.unit_changes {
            // The correction is in the unit that the map had before. Look again.
            outcome.correction = None;
            outcome.search.seen = job.seen;
            outcome.search.links.truncate(job.links);
        }
        self.search = Some(outcome.search);
        let fits = |c: &Correction| same_map && c.known_keyframes() <= map.keyframes.len();
        let correction = outcome.correction.filter(fits)?;
        let closure = self.apply(correction, tracker, map);
        if let Some(keyframe) = outcome.refine {
            let settings = self.settings(tracker.intrinsics);
            let search = self.search.take()?;
            let frames = REFINING_FRAMES + map.keyframes.len() / KEYFRAMES_REFINED_PER_FRAME;
            self.run(map, frames, search, move |search, copy, tell| {
                let outcome = refine(search, settings, copy, keyframe);
                let _ = tell.send(Message::Done(Box::new(outcome)));
            });
        }
        closure
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_backlog_of_keyframes_is_thinned_out_up_to_the_newest() {
        let chosen = |seen, n| chosen(seen, n).collect::<Vec<_>>();
        assert!(chosen(7, 7).is_empty());
        assert_eq!(chosen(7, 8), [7]);
        assert_eq!(chosen(0, 5), [0, 1, 2, 3, 4]);
        assert_eq!(chosen(10, 26), [11, 13, 15, 17, 19, 21, 23, 25]);
        let many = chosen(100, 139);
        assert_eq!((many.len(), many[7]), (SEARCHED_KEYFRAMES, 138));
    }
}
