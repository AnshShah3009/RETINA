//! Presentation times of all frames of a video, in the order they are shown.

use std::time::Duration;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FrameIndex {
    /// Ascending, in units of `time_base` seconds.
    ticks: Vec<i64>,
    time_base: (i32, i32),
    /// The file states when a frame is decoded, not when it is shown.
    uses_decoding_times: bool,
}

/// `ticks * time_base` seconds, `None` when negative or out of range.
pub(crate) fn ticks_to_duration(ticks: i64, (num, den): (i32, i32)) -> Option<Duration> {
    if num <= 0 || den <= 0 {
        return None;
    }
    let nanos = i128::from(ticks) * i128::from(num) * 1_000_000_000 / i128::from(den);
    u64::try_from(nanos).ok().map(Duration::from_nanos)
}

/// The first tick whose [`ticks_to_duration`] is `time` or later.
pub(crate) fn duration_to_ticks(time: Duration, (num, den): (i32, i32)) -> Option<i64> {
    if num <= 0 || den <= 0 {
        return None;
    }
    let scaled = time.as_nanos() * u128::from(den.unsigned_abs());
    let ticks = scaled.div_ceil(u128::from(num.unsigned_abs()) * 1_000_000_000);
    Some(i64::try_from(ticks).unwrap_or(i64::MAX))
}

impl FrameIndex {
    /// From the `(pts, dts)` of every packet, in file order. Packets come in
    /// decoding order, which differs from the order of display with B-frames.
    ///
    /// `None` when there is no packet, no usable time base or a packet without
    /// any time, as in a raw H.264 stream.
    pub(crate) fn new(
        packets: impl Iterator<Item = (Option<i64>, Option<i64>)>,
        time_base: (i32, i32),
    ) -> Option<Self> {
        let packets: Vec<_> = packets.collect();
        // AVI stores no display time. The n-th decoding time is then the time
        // of the n-th shown frame, but only if no display time is mixed in.
        let has_pts = packets.iter().all(|(pts, _)| pts.is_some());
        let mut ticks = packets
            .iter()
            .map(|&(pts, dts)| if has_pts { pts } else { dts })
            .collect::<Option<Vec<i64>>>()?;
        ticks.sort_unstable();
        (!ticks.is_empty() && time_base.0 > 0 && time_base.1 > 0).then_some(Self {
            ticks,
            time_base,
            uses_decoding_times: !has_pts,
        })
    }

    /// Whether the times are only right as a sequence, not frame by frame.
    pub(crate) fn uses_decoding_times(&self) -> bool {
        self.uses_decoding_times
    }

    pub(crate) fn len(&self) -> usize {
        self.ticks.len()
    }

    /// Time of frame `index`, in ticks of the stream.
    pub(crate) fn ticks(&self, index: usize) -> Option<i64> {
        self.ticks.get(index).copied()
    }

    /// Time of frame `index` after the first frame.
    pub(crate) fn time(&self, index: usize) -> Option<Duration> {
        let ticks = self.ticks(index)?.checked_sub(self.ticks[0])?;
        ticks_to_duration(ticks, self.time_base)
    }

    /// Index of the first frame shown at `time` or later, or `len()`.
    pub(crate) fn at_or_after(&self, time: Duration) -> usize {
        duration_to_ticks(time, self.time_base).map_or(0, |ticks| {
            self.at_or_after_ticks(ticks.saturating_add(self.ticks[0]))
        })
    }

    /// Index of the first frame shown at `ticks` or later, or `len()`.
    pub(crate) fn at_or_after_ticks(&self, ticks: i64) -> usize {
        self.ticks.partition_point(|&t| t < ticks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packets_in_decoding_order_are_sorted_into_display_order() {
        // I P B B with a first time of 1024, as x264 writes it.
        let packets = [(1024, 0), (2560, 512), (1536, 1024), (2048, 1536)];
        let index =
            FrameIndex::new(packets.iter().map(|&(p, d)| (Some(p), Some(d))), (1, 12800)).unwrap();
        let ms: Vec<_> = (0..5)
            .map(|i| index.time(i).map(|t| t.as_millis()))
            .collect();
        assert_eq!(ms, [Some(0), Some(40), Some(80), Some(120), None]);
        assert_eq!(index.at_or_after(Duration::ZERO), 0);
        assert_eq!(index.at_or_after(Duration::from_millis(40)), 1);
        assert_eq!(index.at_or_after(Duration::from_millis(41)), 2);
        assert_eq!(index.at_or_after(Duration::from_secs(9)), 4);
    }

    #[test]
    fn a_missing_display_time_falls_back_to_decoding_times() {
        let index = FrameIndex::new(
            [(None, Some(0)), (Some(7), Some(1)), (None, Some(2))].into_iter(),
            (1, 25),
        )
        .unwrap();
        assert_eq!(index.len(), 3);
        assert_eq!(index.ticks(2), Some(2));
    }

    #[test]
    fn unusable_streams_have_no_index() {
        assert_eq!(FrameIndex::new(std::iter::empty(), (1, 25)), None);
        assert_eq!(FrameIndex::new([(None, None)].into_iter(), (1, 25)), None);
        assert_eq!(FrameIndex::new([(Some(0), None)].into_iter(), (0, 1)), None);
        assert_eq!(ticks_to_duration(-1, (1, 25)), None);
        assert_eq!(duration_to_ticks(Duration::from_secs(1), (0, 1)), None);
    }

    #[test]
    fn exact_times_survive_a_time_base_that_is_no_whole_nanosecond() {
        // Frame 1 at 30000/1001 per second.
        let index = FrameIndex::new(
            [(Some(0), None), (Some(1), None)].into_iter(),
            (1001, 30000),
        )
        .unwrap();
        let t = index.time(1).unwrap();
        assert_eq!(t.as_nanos(), 33_366_666);
        assert_eq!(index.at_or_after(t), 1);
        assert_eq!(index.at_or_after(Duration::MAX), 2);
    }
}
