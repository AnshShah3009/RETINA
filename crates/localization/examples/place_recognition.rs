//! Which images show the same place? Compares the ways of
//! [`cv_features::retrieval`] to find out on recordings of the TUM RGB-D
//! benchmark, whose ground-truth poses give the answer.
//!
//! ```text
//! cargo run --release -p cv-localization --features synthetic \
//!     --example place_recognition -- <folder with the sequences> [orb|sift|rootsift]
//! ```
//!
//! The folder has to hold `rgbd_dataset_freiburg1_desk`, `..._freiburg1_room`,
//! `..._freiburg1_xyz` and `..._freiburg3_long_office_household`. An image shows
//! the place of the query if its camera stood within 0.5 m and looked within 30
//! degrees of the same way. Vocabularies are trained on the images searched. When a
//! recording is searched for loops in itself, the images around the query do not
//! count.
//!
//! Printed are the share of queries whose first, or one of whose first five,
//! images is right, and the mean average precision, all in percent.

use cv_core::{CpuTensor, Descriptors, Pose, TensorShape};
use cv_eval::retrieval::{hit_rate_at_k, mean_average_precision};
use cv_features::orb::Orb;
use cv_features::retrieval::{
    BowDatabase, BowVector, GlobalIndex, Vlad, Vocabulary, descriptors_to_bytes, gem_pool,
    mean_pool,
};
use cv_features::sift::{Sift, to_root_sift};
use cv_hal::{compute::ComputeDevice, cpu::CpuBackend};
use cv_io::datasets::tum;
use image::GrayImage;
use rayon::prelude::*;
use std::error::Error;
use std::path::Path;
use std::time::Instant;

const FEATURES: usize = 1000;
/// Descriptors a vocabulary is trained on.
const TRAINING: usize = 60_000;
const NEAR_METRES: f64 = 0.5;
const NEAR_DEGREES: f64 = 30.0;

/// Sequence and which part of its images is used.
const SEQUENCES: [(&str, usize); 4] = [
    ("freiburg1_desk", 4),
    ("freiburg1_room", 5),
    ("freiburg1_xyz", 8),
    ("freiburg3_long_office_household", 8),
];

/// Queries, images searched, and the seconds around the query that do not count.
const CASES: [(&str, usize, usize, f64); 5] = [
    ("desk in room", 0, 1, 0.0),
    ("xyz in desk", 2, 0, 0.0),
    ("room in desk", 1, 0, 0.0),
    ("loops in room", 1, 1, 10.0),
    ("loops in fr3", 3, 3, 20.0),
];

struct Frame {
    time: f64,
    pose: Pose,
    descriptors: Vec<Vec<u8>>,
}

/// Ranks all images searched for each query, best first.
type Rankings = Vec<Vec<usize>>;

/// What is trained on the images searched.
struct Models {
    vocabularies: Vec<(&'static str, Vocabulary)>,
    vlads: Vec<(&'static str, Vlad)>,
}

struct Row {
    name: String,
    /// Hit rate at 1 and 5 and mean average precision of each case.
    quality: Vec<[f64; 3]>,
    describe_ms: f64,
    search_ms: f64,
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let folder = args.next().ok_or("give the folder with the sequences")?;
    let kind = args.next().unwrap_or_else(|| "orb".into());
    let detect: fn(&GrayImage) -> Descriptors = match kind.as_str() {
        "orb" => orb,
        "sift" => sift,
        "rootsift" => root_sift,
        other => return Err(format!("unknown features {other}").into()),
    };
    let sequences = SEQUENCES
        .iter()
        .map(|&(name, step)| {
            let folder = Path::new(&folder).join(format!("rgbd_dataset_{name}"));
            load(&folder, step, detect)
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut models: Vec<Option<Models>> = sequences.iter().map(|_| None).collect();
    let mut rows: Vec<Row> = Vec::new();
    for (case, &(name, queries, searched, gap)) in CASES.iter().enumerate() {
        let (queries, images) = (&sequences[queries], &sequences[searched]);
        if models[searched].is_none() {
            models[searched] = Some(train(images)?);
        }
        let Some(models) = &models[searched] else {
            continue;
        };
        eprintln!("{name}: {} queries, {} images", queries.len(), images.len());
        let mut method = 0;
        run_all(models, queries, images, &mut |name, rankings, times| {
            if case == 0 {
                rows.push(Row {
                    name: name.into(),
                    quality: Vec::new(),
                    describe_ms: 0.0,
                    search_ms: 0.0,
                });
            }
            let row = &mut rows[method];
            row.quality.push(judge(queries, images, gap, rankings));
            row.describe_ms += times[0] / CASES.len() as f64;
            row.search_ms += times[1] / CASES.len() as f64;
            method += 1;
        })?;
    }
    print(&kind, &rows);
    Ok(())
}

fn train(images: &[Frame]) -> cv_core::Result<Models> {
    let all: Vec<&[u8]> = images
        .iter()
        .flat_map(|f| f.descriptors.iter().map(Vec::as_slice))
        .collect();
    let step = all.len().div_ceil(TRAINING).max(1);
    let training: Vec<&[u8]> = all.into_iter().step_by(step).collect();
    let mut models = Models {
        vocabularies: Vec::new(),
        vlads: Vec::new(),
    };
    for (name, words) in [("BoW 1000", 1000), ("BoW 4000", 4000)] {
        let vocabulary = Vocabulary::train(&training, words, 10, 1);
        models.vocabularies.push((name, vocabulary));
    }
    for (name, branching, levels) in [("tree 10^4", 10, 4), ("tree 32^3", 32, 3)] {
        let vocabulary = Vocabulary::train_tree(&training, branching, levels, 10, 1);
        models.vocabularies.push((name, vocabulary));
    }
    for (name, centres) in [("VLAD 64", 64), ("VLAD 128", 128)] {
        let vlad = Vlad::train(&training, centres, 10, 1)?;
        models.vlads.push((name, vlad));
    }
    Ok(models)
}

/// Calls `report` with the name, the rankings and the milliseconds per query to
/// describe and to search, for each method.
fn run_all(
    models: &Models,
    queries: &[Frame],
    images: &[Frame],
    report: &mut dyn FnMut(&str, Rankings, [f64; 2]),
) -> Result<(), Box<dyn Error>> {
    for (name, vocabulary) in &models.vocabularies {
        let mut database = BowDatabase::new(vocabulary.clone());
        for (id, frame) in images.iter().enumerate() {
            database.add(id, &frame.descriptors);
        }
        database.build();
        let start = Instant::now();
        let vectors: Vec<BowVector> = queries
            .iter()
            .map(|f| BowVector::from_descriptors(database.vocabulary(), &f.descriptors))
            .collect();
        let describe = per_query(start, queries);
        type Search = fn(&BowDatabase, &BowVector, usize) -> Vec<(usize, f32)>;
        let ways: [(&str, Search); 2] = [
            ("query", BowDatabase::query),
            ("search", BowDatabase::search),
        ];
        for (way, search) in ways {
            let start = Instant::now();
            let found = vectors.iter().map(|v| search(&database, v, images.len()));
            let rankings = found.map(ids).collect();
            let search = per_query(start, queries);
            report(&format!("{name} {way}"), rankings, [describe, search]);
        }
    }

    for (name, vlad) in &models.vlads {
        global(name, queries, images, report, |d| vlad.describe(d))?;
    }
    global("mean", queries, images, report, mean_pool)?;
    global("GeM 3", queries, images, report, |d| gem_pool(d, 3.0))
}

fn global(
    name: &str,
    queries: &[Frame],
    images: &[Frame],
    report: &mut dyn FnMut(&str, Rankings, [f64; 2]),
    describe: impl Fn(&[Vec<u8>]) -> cv_core::Result<Vec<f32>>,
) -> Result<(), Box<dyn Error>> {
    let first = images.first().ok_or("no images")?;
    let mut index = GlobalIndex::new(describe(&first.descriptors)?.len());
    for (id, frame) in images.iter().enumerate() {
        index.add(id, &describe(&frame.descriptors)?)?;
    }
    let start = Instant::now();
    let vectors = queries
        .iter()
        .map(|f| describe(&f.descriptors))
        .collect::<Result<Vec<_>, _>>()?;
    let described = per_query(start, queries);
    let start = Instant::now();
    let rankings = vectors
        .iter()
        .map(|v| Ok(ids(index.search(v, images.len())?)))
        .collect::<cv_core::Result<Rankings>>()?;
    report(name, rankings, [described, per_query(start, queries)]);
    Ok(())
}

fn ids(found: Vec<(usize, f32)>) -> Vec<usize> {
    found.into_iter().map(|(id, _)| id).collect()
}

fn per_query(start: Instant, queries: &[Frame]) -> f64 {
    start.elapsed().as_secs_f64() * 1e3 / queries.len() as f64
}

/// Hit rate at 1 and 5 and mean average precision, over the queries that have an
/// image of their place.
fn judge(queries: &[Frame], images: &[Frame], gap: f64, rankings: Rankings) -> [f64; 3] {
    let (mut found, mut right) = (Vec::new(), Vec::new());
    for (query, mut ranking) in queries.iter().zip(rankings) {
        let counts = |&i: &usize| gap == 0.0 || (images[i].time - query.time).abs() > gap;
        let same: Vec<usize> = (0..images.len())
            .filter(counts)
            .filter(|&i| same_place(&query.pose, &images[i].pose))
            .collect();
        if !same.is_empty() {
            ranking.retain(counts);
            found.push(ranking);
            right.push(same);
        }
    }
    [
        hit_rate_at_k(&found, &right, 1),
        hit_rate_at_k(&found, &right, 5),
        mean_average_precision(&found, &right),
    ]
}

fn same_place(a: &Pose, b: &Pose) -> bool {
    (a.translation - b.translation).norm() <= NEAR_METRES
        && a.rotation.angle_to(&b.rotation).to_degrees() <= NEAR_DEGREES
}

fn print(kind: &str, rows: &[Row]) {
    println!("{kind}, percent: first right, one of five right, mean average precision");
    print!("{:<18}", "");
    for (name, ..) in CASES {
        print!("{name:<18}");
    }
    println!("{:<18}ms describe, search", "mean");
    for row in rows {
        print!("{:<18}", row.name);
        let mut mean = [0.0; 3];
        for values in &row.quality {
            for (m, v) in mean.iter_mut().zip(values) {
                *m += v / CASES.len() as f64;
            }
        }
        for values in row.quality.iter().chain([&mean]) {
            let [one, five, map] = values.map(|v| 100.0 * v);
            print!("{one:>4.1} {five:>5.1} {map:>4.1}   ");
        }
        println!("{:>6.2} {:>6.3}", row.describe_ms, row.search_ms);
    }
}

fn load(
    folder: &Path,
    step: usize,
    detect: fn(&GrayImage) -> Descriptors,
) -> Result<Vec<Frame>, Box<dyn Error>> {
    let images = tum::read_index(folder.join("rgb.txt"))?;
    let poses = tum::read_groundtruth(folder.join("groundtruth.txt"))?;
    let picked: Vec<_> = images.iter().step_by(step).collect();
    let frames = picked.into_par_iter().map(|entry| {
        let offset = |p: &&tum::TumPose| (p.timestamp - entry.timestamp).abs();
        let nearest = poses
            .iter()
            .min_by(|a, b| offset(a).total_cmp(&offset(b)))
            .filter(|p| offset(p) <= 0.02);
        let Some(nearest) = nearest else {
            return Ok(None);
        };
        let image = image::open(folder.join(&entry.filename))
            .map_err(|e| format!("{}: {e}", entry.filename))?
            .to_luma8();
        Ok(Some(Frame {
            time: entry.timestamp,
            pose: nearest.pose,
            descriptors: descriptors_to_bytes(&detect(&image)),
        }))
    });
    let frames: Result<Vec<Option<Frame>>, String> = frames.collect();
    Ok(frames?.into_iter().flatten().collect())
}

fn orb(image: &GrayImage) -> Descriptors {
    Orb::new()
        .with_n_features(FEATURES)
        .detect_and_describe(image)
        .1
}

fn sift(image: &GrayImage) -> Descriptors {
    let shape = TensorShape::new(1, image.height() as usize, image.width() as usize);
    let detector = Sift {
        n_features: FEATURES,
        ..Sift::new()
    };
    let found = CpuTensor::from_vec(image.as_raw().clone(), shape).and_then(|tensor| {
        let cpu = CpuBackend::new().ok_or_else(|| cv_core::Error::DeviceError("no CPU".into()))?;
        detector.detect_and_compute(&ComputeDevice::Cpu(&cpu), &tensor)
    });
    match found {
        Ok((_, descriptors)) => descriptors,
        Err(e) => {
            eprintln!("SIFT failed: {e}");
            Descriptors::new()
        }
    }
}

fn root_sift(image: &GrayImage) -> Descriptors {
    let mut descriptors = sift(image);
    to_root_sift(&mut descriptors);
    descriptors
}
