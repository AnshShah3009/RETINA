//! Finding barcodes in an image and reading them.

use super::decode::Read;
use super::locate::{Level, Point, Region, cross, regions, sub};
use super::profile::{Frame, Place, edges};
use super::template::{self, Answer};
use super::{Barcode, Symbology, runs};
use cv_core::{CpuTensor, Error, Result};
use rayon::prelude::*;
use std::ops::Range;

/// A barcode found in an image.
#[derive(Debug, Clone, PartialEq)]
pub struct BarcodeDetection {
    /// Corners of the bars without the quiet zones: top-left, top-right,
    /// bottom-right and bottom-left for somebody who reads the code from left
    /// to right. Pixel centres are at integer coordinates.
    pub corners: [(f64, f64); 4],
    /// The contents.
    pub barcode: Barcode,
}

/// Finds and reads barcodes, like OpenCV's `barcode::BarcodeDetector`.
///
/// Codes may be turned by any angle, tilted, noisy and unevenly lit; every
/// readable code of the image is returned. EAN and UPC are also read when blur
/// or a coarse image has merged their bars, down to about 0.8 pixels per
/// module; Code 128 and Code 39 need bars that are still apart. Dark bars on
/// a light ground only.
///
/// ```
/// use cv_objdetect::barcode::{BarcodeDetector, BarcodeEncoder, Symbology};
///
/// let symbol = BarcodeEncoder::new(Symbology::Code128).encode("RETINA").unwrap();
/// let image = symbol.draw(2, 50, 10).unwrap();
/// let found = BarcodeDetector::new().detect_and_decode(&image).unwrap();
/// assert_eq!(found.len(), 1);
/// assert_eq!(found[0].barcode.text, "RETINA");
/// // The bars start after 10 light modules of 2 pixels.
/// let (x, y) = found[0].corners[0];
/// assert!((x - 19.5).abs() < 0.5 && (y - 19.5).abs() < 1.5);
/// ```
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct BarcodeDetector {
    /// Kinds of codes to read, all by default. Without [`Symbology::UpcA`] an
    /// UPC-A is reported as the [`Symbology::Ean13`] it also is, with a zero
    /// in front.
    pub symbologies: Vec<Symbology>,
}

impl Default for BarcodeDetector {
    fn default() -> Self {
        Self::new()
    }
}

/// Most rows of the image that are averaged for a profile.
const MOST_ROWS: usize = 24;

/// Most regions of a pyramid level that are read. A page full of labels has
/// some dozens; this bounds the time a finely striped image can take.
const MOST_REGIONS: usize = 400;

impl BarcodeDetector {
    /// A detector of all kinds of codes.
    pub fn new() -> Self {
        Self {
            symbologies: Symbology::ALL.to_vec(),
        }
    }

    /// Finds and reads the barcodes of a `(1, H, W)` image, in the order of
    /// their first corner from top to bottom.
    pub fn detect_and_decode(&self, image: &CpuTensor<u8>) -> Result<Vec<BarcodeDetection>> {
        let (width, height) = (image.shape.width, image.shape.height);
        if image.shape.channels != 1 || width == 0 || height == 0 {
            return Err(Error::InvalidInput(
                "barcode detection needs a single-channel (1, H, W) image".into(),
            ));
        }
        let data = image.as_slice()?;
        let levels = Level::pyramid(data, width, height);
        let mut found: Vec<BarcodeDetection> = Vec::new();
        // Coarse levels are fast, and what is read there need not be looked
        // at again.
        let mut unread: Vec<Candidate> = Vec::new();
        for (at, level) in levels.iter().enumerate().rev() {
            let regions: Vec<Region> = regions(level)
                .into_iter()
                .filter(|r| !is_inside(&found, level, r.center))
                .take(MOST_REGIONS)
                .collect();
            let reads: Vec<Outcome> = regions
                .par_iter()
                .map(|region| self.read(&levels[..=at], *region))
                .collect();
            for outcome in reads {
                match outcome {
                    Outcome::Read(new) => add(&mut found, new),
                    Outcome::Unread(candidate) => unread.push(candidate),
                }
            }
        }
        // The slow way for the rest, level by level. What the runs said is
        // taken if it finds nothing better and nothing against it.
        let mut doubtful: Vec<BarcodeDetection> = Vec::new();
        let mut invalid: Vec<Point> = Vec::new();
        for (at, level) in levels.iter().enumerate().rev() {
            let rest: Vec<&Candidate> = unread
                .iter()
                .filter(|c| c.level == at && !is_inside(&found, level, c.frame.center()))
                .collect();
            let answers: Vec<Blurred> = rest
                .par_iter()
                .map(|c| self.read_blurred(level, c))
                .collect();
            for answer in answers {
                match answer {
                    Blurred::Read(new) => add(&mut found, vec![new]),
                    Blurred::Invalid(center) => invalid.push(center),
                    Blurred::Doubtful(new) => doubtful.extend(new),
                }
            }
        }
        doubtful.retain(|d| !invalid.iter().any(|&p| contains(d, p)));
        add(&mut found, doubtful);
        let first = |f: &BarcodeDetection| f.corners[0];
        found.sort_by(|a, b| {
            let (a, b) = (first(a), first(b));
            a.1.total_cmp(&b.1).then(a.0.total_cmp(&b.0))
        });
        Ok(found)
    }

    /// The codes of a region of the last of the `levels`.
    fn read(&self, levels: &[Level], region: Region) -> Outcome {
        let Some((level, finer)) = levels.split_last() else {
            return Outcome::Read(Vec::new());
        };
        let Some(frame) = Frame::new(region).aligned(level) else {
            return Outcome::Read(Vec::new());
        };
        let profiles: Vec<Vec<f32>> = frame
            .bands()
            .iter()
            .map(|&(from, to)| frame.profile(level, from, to, MOST_ROWS))
            .collect();
        let mut votes: Vec<Vote> = Vec::new();
        for (band, profile) in profiles.iter().enumerate() {
            for share in SHARES {
                let edges = edges(profile, share, Place::Dark);
                let reads = runs::read(&edges, frame.samples, &self.symbologies);
                let clear = reads.iter().any(|r| r.margin >= FULL_SCORE);
                for read in reads {
                    cast(&mut votes, band, read);
                }
                if clear {
                    break;
                }
            }
        }
        let (mut doubtful, mut good): (Vec<Vote>, Vec<Vote>) = accepted(votes)
            .into_iter()
            .partition(|v| v.is_blurred() && v.has_pictures());
        doubtful.retain(|v| v.barcode.symbology != Symbology::Ean8);
        good.retain(|v| !v.is_blurred() || v.count >= LEAST_BLURRED);
        if good.is_empty() {
            return Outcome::Unread(Candidate {
                level: finer.len(),
                frame,
                doubtful: (doubtful.into_iter())
                    .map(|vote| vote.detection(&frame, level, &profiles))
                    .collect(),
                profiles,
            });
        }
        // Halving the image has mixed bars this narrow, and all profiles
        // are wrong in the same way.
        if !finer.is_empty() && good.iter().any(|v| v.module < LEAST_MODULE) {
            return self.read(finer, region.finer());
        }
        let found = good
            .into_iter()
            .map(|vote| vote.detection(&frame, level, &profiles));
        Outcome::Read(found.collect())
    }

    /// The EAN or UPC in the mean of all profiles.
    fn read_blurred(&self, level: &Level, candidate: &Candidate) -> Blurred {
        let Candidate {
            frame, profiles, ..
        } = candidate;
        let n = profiles.len() as f32;
        let mean: Vec<f32> = (0..profiles[0].len())
            .map(|u| profiles.iter().map(|p| p[u]).sum::<f32>() / n)
            .collect();
        let own = profiles.iter().map(|p| variance(p)).sum::<f32>() / n;
        let doubtful = || Blurred::Doubtful(candidate.doubtful.clone());
        if variance(&mean) < LEAST_AGREEMENT * own {
            return doubtful();
        }
        let read = match template::read(&mean, &self.symbologies) {
            Answer::Text(read) => read,
            Answer::Invalid => return Blurred::Invalid(level.to_image(frame.center())),
            Answer::Unknown => return doubtful(),
        };
        let least = match read.barcode.symbology {
            Symbology::Ean8 => LEAST_MARGIN_SHORT,
            _ => LEAST_MARGIN,
        };
        if read.margin <= least {
            return doubtful();
        }
        let vote = Vote {
            barcode: read.barcode,
            ends: [read.ends.0, read.ends.1],
            module: read.module,
            count: 1,
            score: read.margin,
            error: read.error,
            latest: (read.margin, read.error),
            // The first and the last may reach beyond the bars.
            bands: (profiles.len() / 3, profiles.len() * 2 / 3),
        };
        Blurred::Read(vote.detection(frame, level, profiles))
    }
}

/// Least share of the contrast of the single profiles that their mean has:
/// letters and textures differ from band to band, bars do not.
const LEAST_AGREEMENT: f32 = 0.4;

fn variance(values: &[f32]) -> f32 {
    let n = values.len() as f32;
    let mean = values.iter().sum::<f32>() / n;
    values.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n
}

/// A region and its brightness profiles.
struct Candidate {
    /// Index of its level.
    level: usize,
    frame: Frame,
    profiles: Vec<Vec<f32>>,
    /// EAN and UPC that its runs seem to say, though badly.
    doubtful: Vec<BarcodeDetection>,
}

/// What the pictures of the digits say of a region.
enum Blurred {
    Read(BarcodeDetection),
    /// A number with a wrong check digit, with this point in it.
    Invalid(Point),
    /// Nothing, and what the runs said.
    Doubtful(Vec<BarcodeDetection>),
}

/// What the runs of a region say.
enum Outcome {
    Read(Vec<BarcodeDetection>),
    Unread(Candidate),
}

/// Whether a point of a level is inside something found.
fn is_inside(found: &[BarcodeDetection], level: &Level, p: Point) -> bool {
    found.iter().any(|f| contains(f, level.to_image(p)))
}

/// Adds what has not been found before.
fn add(found: &mut Vec<BarcodeDetection>, new: Vec<BarcodeDetection>) {
    for new in new {
        if !found.iter().any(|old| is_same(old, &new)) {
            found.push(new);
        }
    }
}

/// Least margin of a text read by [`template`]. Stripes that are no code
/// reach 12 as an EAN-13 and 20 as an EAN-8, which fits more places.
const LEAST_MARGIN: f32 = 30.0;
const LEAST_MARGIN_SHORT: f32 = 60.0;

/// Least steps between light and dark, as shares of the contrast, with which
/// profiles are read: the first for noise, the second for blur.
const SHARES: [f32; 2] = [0.35, 0.15];

/// A text and the profiles in which it was read.
struct Vote {
    barcode: Barcode,
    /// Sum over the reads.
    ends: Point,
    /// Samples per module.
    module: f32,
    /// Bands in which it was read, and the sums of their best scores and of
    /// the errors that go with them.
    count: usize,
    score: f32,
    error: f32,
    /// Score and error in the last band.
    latest: (f32, f32),
    /// First and last band.
    bands: (usize, usize),
}

/// Least width of a module in samples in all levels but the finest.
const LEAST_MODULE: f32 = 4.0;

/// Score of a read without error whose second best text is far off.
const FULL_SCORE: f32 = 20.0;

/// Least score of a text: more than one band gives.
const LEAST_SCORE: f32 = 22.0;

/// Least mean score of its bands. A blurred code is misread in the same way
/// in many profiles, but never clearly.
const LEAST_MEAN: f32 = 4.0;

/// Mean squared error of the runs, in modules squared, from which on blur is
/// to be reckoned with. It moves the edges of all profiles alike, and a number
/// with a wrong check digit or another kind of code may then look like a valid
/// text. [`template`] knows blur and is asked first about an EAN-13 or UPC-A,
/// alone about an EAN-8, which has no other safeguard than its check digit.
const MOST_BLURRED: f32 = 0.044;

/// Fewest bands that must agree on a blurred Code 128 or Code 39.
const LEAST_BLURRED: usize = 3;

fn cast(votes: &mut Vec<Vote>, band: usize, read: Read) {
    let score = read.margin.min(FULL_SCORE);
    let ends = [read.ends.0, read.ends.1];
    let same = votes
        .iter_mut()
        .find(|v| v.barcode == read.barcode && overlap(v.mean_ends(), ends));
    match same {
        // Again with the other share of the contrast: no second witness.
        Some(vote) if vote.bands.1 == band => {
            if score > vote.latest.0 {
                vote.score += score - vote.latest.0;
                vote.error += read.error - vote.latest.1;
                vote.latest = (score, read.error);
            }
        }
        Some(vote) => {
            vote.ends = [vote.ends[0] + ends[0], vote.ends[1] + ends[1]];
            vote.count += 1;
            vote.score += score;
            vote.error += read.error;
            vote.latest = (score, read.error);
            vote.bands.1 = band;
        }
        None => votes.push(Vote {
            barcode: read.barcode,
            ends,
            module: read.module,
            count: 1,
            score,
            error: read.error,
            latest: (score, read.error),
            bands: (band, band),
        }),
    }
}

/// Whether two intervals share more than half of the shorter one.
fn overlap(a: Point, b: Point) -> bool {
    let sorted = |v: Point| (v[0].min(v[1]), v[0].max(v[1]));
    let (a, b) = (sorted(a), sorted(b));
    let common = a.1.min(b.1) - a.0.max(b.0);
    common > 0.5 * (a.1 - a.0).min(b.1 - b.0)
}

/// The texts with enough votes that no other text at the same place comes
/// near.
fn accepted(votes: Vec<Vote>) -> Vec<Vote> {
    let wins = |a: &Vote, b: &Vote| {
        let apart = a.bands.0 > b.bands.1 || b.bands.0 > a.bands.1;
        std::ptr::eq(a, b)
            || apart
            || !overlap(a.mean_ends(), b.mean_ends())
            || a.score > 2.0 * b.score
    };
    let keep: Vec<bool> = votes
        .iter()
        .map(|v| {
            v.score >= LEAST_SCORE
                && v.score >= LEAST_MEAN * v.count as f32
                && votes.iter().all(|other| wins(v, other))
        })
        .collect();
    let mut keep = keep.into_iter();
    votes
        .into_iter()
        .filter(|_| keep.next().unwrap_or(false))
        .collect()
}

impl Vote {
    /// Whether the runs are so far off that the text may be a wrong one.
    fn is_blurred(&self) -> bool {
        self.error > MOST_BLURRED * self.count as f32
    }

    /// Whether [`template`] reads this kind.
    fn has_pictures(&self) -> bool {
        !matches!(
            self.barcode.symbology,
            Symbology::Code128 | Symbology::Code39
        )
    }

    fn mean_ends(&self) -> Point {
        self.ends.map(|e| e / self.count as f64)
    }

    fn detection(self, frame: &Frame, level: &Level, profiles: &[Vec<f32>]) -> BarcodeDetection {
        let ends = self.mean_ends();
        let [a, b] = ends.map(|u| u.clamp(0.0, frame.samples as f64 - 1.0));
        // The line through the ends of the bars need not run along the
        // frame: they are measured in the first and in the last part.
        let part = (0.4 * (b - a).abs()) as usize;
        let (from, to) = (a.min(b) as usize, a.max(b) as usize + 1);
        let parts = [from..from + part + 1, to - part - 1..to];
        let limits = parts
            .clone()
            .map(|part| self.limits(frame, level, profiles, part));
        let [left, right] = parts.map(|p| (p.start + p.end - 1) as f64 / 2.0);
        let corner = |u: f64, side: usize| {
            let slope = (limits[1][side] - limits[0][side]) / (right - left).max(1.0);
            level.to_image(frame.point(u, limits[0][side] + slope * (u - left)))
        };
        let [[a, d], [b, c]] = ends.map(|u| [corner(u, 0), corner(u, 1)]);
        // From above, "down" is a quarter turn clockwise of the direction in
        // which the code runs.
        let corners = if cross(sub(b, a), sub(d, a)) > 0.0 {
            [a, b, c, d]
        } else {
            [d, c, b, a]
        };
        BarcodeDetection {
            corners: corners.map(|[x, y]| (x, y)),
            barcode: self.barcode,
        }
    }

    /// Follows the pattern in the samples `part` along the bars to both ends.
    fn limits(
        &self,
        frame: &Frame,
        level: &Level,
        profiles: &[Vec<f32>],
        part: Range<usize>,
    ) -> [f64; 2] {
        let bands = frame.bands();
        let (first, last) = self.bands;
        let mut pattern: Vec<f32> = part
            .clone()
            .map(|u| profiles[first..=last].iter().map(|p| p[u]).sum())
            .collect();
        level_out(&mut pattern);
        let middle = (part.start + part.end) as f64 / 2.0;
        // Contrast of the row at `w`, in an arbitrary unit.
        let contrast = |w: f64| -> f32 {
            let row = part.clone().map(|u| level.at(frame.point(u as f64, w)));
            row.zip(&pattern).map(|(v, p)| v * p).sum()
        };
        let follow = |from: f64, step: f64| {
            let (mut w, mut end) = (from, from);
            let mut usual = contrast(from);
            let (mut before, mut misses) = (usual, 0);
            while misses < 3 && level.contains(frame.point(middle, w + step)) {
                w += step;
                let here = contrast(w);
                let half = 0.5 * usual;
                if here > half {
                    (end, misses) = (w, 0);
                    // The light may change along the bars, but slowly: a
                    // slanted end of the bars does not.
                    usual += 0.03 * (here - usual);
                } else {
                    if misses == 0 && before > here {
                        let share = ((before - half) / (before - here)).clamp(0.0, 1.0);
                        end = w + step * (f64::from(share) - 1.0);
                    }
                    misses += 1;
                }
                before = here;
            }
            end
        };
        // The outermost bands may reach beyond the bars and are still read.
        let centers = bands[first..=last].iter().map(|b| (b.0 + b.1) / 2.0);
        let rows: Vec<(f64, f32)> = centers.map(|w| (w, contrast(w))).collect();
        let most = rows.iter().fold(0.0, |most: f32, r| most.max(r.1));
        let on_bars = |r: &&(f64, f32)| r.1 >= 0.5 * most;
        let start = |row: Option<&(f64, f32)>| row.map_or(0.0, |r| r.0);
        [
            follow(start(rows.iter().find(on_bars)), -1.0),
            follow(start(rows.iter().rev().find(on_bars)), 1.0),
        ]
    }
}

/// Subtracts the straight line that fits best.
fn level_out(values: &mut [f32]) {
    let n = values.len() as f32;
    let mean = values.iter().sum::<f32>() / n;
    let place = |i: usize| i as f32 - (n - 1.0) / 2.0;
    let (mut tv, mut tt) = (0.0, 0.0);
    for (i, v) in values.iter().enumerate() {
        tv += place(i) * v;
        tt += place(i) * place(i);
    }
    let slope = tv / tt.max(1.0);
    for (i, v) in values.iter_mut().enumerate() {
        *v -= mean + slope * place(i);
    }
}

fn contains(found: &BarcodeDetection, p: Point) -> bool {
    let c = found.corners.map(|(x, y)| [x, y]);
    (0..4).all(|i| cross(sub(c[(i + 1) % 4], c[i]), sub(p, c[i])) >= 0.0)
}

/// Whether two detections are of the same code.
fn is_same(a: &BarcodeDetection, b: &BarcodeDetection) -> bool {
    let center = |d: &BarcodeDetection| {
        let sum = d
            .corners
            .iter()
            .fold([0.0; 2], |s, c| [s[0] + c.0, s[1] + c.1]);
        sum.map(|v| v / 4.0)
    };
    contains(a, center(b)) || contains(b, center(a))
}
