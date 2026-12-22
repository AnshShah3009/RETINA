//! Single-level `Orb` against `cv2.ORB_create` 4.13, keypoint for keypoint and
//! bit for bit.
//!
//! ORB is fully specified: the FAST corners, their 3x3 suppression, the Harris
//! response, the intensity-centroid angle and the steered BRIEF tests are all
//! deterministic, so on the same image and one pyramid level the two
//! implementations must agree. The reference is
//!
//! ```python
//! kw = dict(nfeatures=100000, nlevels=1, fastThreshold=20)
//! kps, desc = cv2.ORB_create(**kw).detectAndCompute(img, None)
//! ```
//!
//! OpenCV drops keypoints within `edgeThreshold = 31` pixels of the border;
//! this crate has no such parameter, so its list is cut to that area first.

#![forbid(unsafe_code)]

use cv_features::{DescriptorExtractor, KeyPoint, KeyPoints, Orb};
use image::{GrayImage, Luma};

const W: u32 = 160;
const H: u32 = 120;

/// 60 random rectangles plus noise of up to 4 grey levels, from a 31-bit LCG so
/// that the Python side can build the same image.
fn scene() -> GrayImage {
    let mut state = 7u64;
    let mut next = move |m: u64| -> u32 {
        state = (state * 1_103_515_245 + 12_345) & 0x7fff_ffff;
        ((state >> 16) % m) as u32
    };
    let mut img = GrayImage::from_pixel(W, H, Luma([128]));
    for _ in 0..60 {
        let (x, y) = (next(W as u64), next(H as u64));
        let (w, h) = (next(20) + 4, next(20) + 4);
        let v = next(256) as u8;
        for py in y..(y + h).min(H) {
            for px in x..(x + w).min(W) {
                img.put_pixel(px, py, Luma([v]));
            }
        }
    }
    for p in img.pixels_mut() {
        p[0] = (p[0] as i32 + next(9) as i32 - 4).clamp(0, 255) as u8;
    }
    let sum: u64 = img.as_raw().iter().map(|&v| v as u64).sum();
    assert_eq!(sum, 2_540_466, "not the image the reference was made from");
    img
}

/// `(x, y, Harris response, angle in degrees, descriptor)`.
type Reference = (u32, u32, f64, f64, &'static str);

/// `cv2.ORB` keypoints in raster order.
#[rustfmt::skip]
const OPENCV: &[Reference] = &[
    (125, 31, 0.0014561625430360436, 264.27191162109375, "c2b4b491ed64bc03aa5312978cae504fa713fb95b24c92c00d52deee86448155"),
    (109, 34, 0.0003286029095761478, 231.77830505371094, "0a852298d5b3906f5f055c12288836c4d92a821196b821ff2674924b178cbccc"),
    (116, 34, 0.00032019210630096495, 262.3113098144531, "20bd9098fdbdb0c79f1d7828ac9ae410cf3b8610122a72f72c1c166ad008c7cb"),
    (39, 35, 0.003127527888864279, 230.98963928222656, "2091ff6de44f7537450a7600733920128c32620870a9710b67ff500073f8c08a"),
    (71, 38, 0.0003588337276596576, 134.02069091796875, "49313c62e82c711029982e0cdf13403284547d5c80289b20cffd7440c8e3023b"),
    (89, 38, 0.00029817712493240833, 37.83361053466797, "500e5e35320a2827a40046e4e723805326766c2820d8050d84a2728024a00129"),
    (56, 39, 0.001046273042447865, 28.635841369628906, "68787d65544f55be60aca6089315013318d44468697ef12cc78b351442a946aa"),
    (62, 39, -2.7840773327625357e-05, 67.14903259277344, "7020396c0c4d410842b4a90897154010d99c48001a62db11c581013d500a5622"),
    (95, 39, 0.00024828684399835765, 191.83563232421875, "e5ed4340cd0dc6e66102a84822a0159449ce424a682bc86a34380510c3f9caac"),
    (72, 40, 0.0004456504248082638, 142.22991943359375, "29b9b863e11d71987bb9774c9fb34810945c754c9af09901c7dd21644aa24a13"),
    (89, 40, 0.00019653420895338058, 49.69755554199219, "d18e4eb5320a4e32344a52f4f723905326e67caee8d8054da0a2ea8024a02101"),
    (93, 40, 0.00029775986331515014, 181.9932861328125, "a26f404ccdf986cfd3a2a81802e856b6c9e2c2427c67cef23210053b5b5dda84"),
    (119, 41, 0.0002546044415794313, 347.1903991699219, "08bb73e95287ab50340078e21d87a0547e3913dc839a045e7c8caac0358221b9"),
    (124, 43, 0.00019092280126642436, 15.721562385559082, "5c8d0fadbc424fbda4cc9e02df6320627ce56cea5881690cf9e5af942432b561"),
    (124, 45, 0.0004751152009703219, 14.094797134399414, "168d3eed9e829fe3c48cde02756620407a762ee0488969bdf1e7af90357ab521"),
    (57, 46, 0.0009924997575581074, 337.615234375, "d4a1d5e18a0e4bd836b083d0d767c95b36d47cea3951f908ddaa6754a0f32220"),
    (60, 47, 0.0006916743004694581, 335.8511962890625, "dc4c8fe488624bba36a2c202d7f3217b71c478ea29c19928d9e2e314a0f13420"),
    (62, 47, 0.00046229534200392663, 336.1728820800781, "d44c9fec886247aab482ca0257f3215a71f468ea28c55b2ed1e6e314b0793422"),
    (123, 47, 0.00026801013154909015, 25.306047439575195, "100d5e85d69bb6630ca05e8769e932407aef1b6144b905bc72e78f0135fab980"),
    (88, 50, 0.0004535674524959177, 103.0911636352539, "ec687b6020ea4310e08ea5181397013800b4441a0926f008c1a82010e0814623"),
    (119, 50, 0.00035105214919894934, 67.49871826171875, "835f7385728eeef72cc05ae6bd0eb1e076bd17efe19835ee242dae802db4a3fd"),
    (84, 51, 0.0004617644299287349, 118.64642333984375, "5a1a96b622281a30a88c02e5efab03daa675ed030445836cd2e36a93a4a52f0b"),
    (107, 53, 0.0002654499257914722, 102.0185317993164, "22a93098fda194c79f1df83bac886600c99b8311162b02d73f549efbd50c978e"),
    (117, 53, 0.00037051941035315394, 81.2400131225586, "094963e57486efb67c404602b99f3160767c13ccc19835ed65ac8a0027b87178"),
    (31, 54, 0.0015944293700158596, 157.42678833007812, "90345af3f2ed7ec53d0671397fdf2c18bfbb06902abe186bb7df1223e1d0e69b"),
    (46, 58, 0.001040058326907456, 124.4756851196289, "2e39f84b6ed1b15acadd7dab38ddf728ce399753c632a2f04759abab570b77f3"),
    (58, 58, 0.0013100460637360811, 332.1195983886719, "239934dbddd5d0af4f5dbc12881e36e4c99a9b18da2a7bf52f5c967f970cf4ee"),
    (72, 58, 0.00045287993270903826, 281.69586181640625, "5ecf0ea6bba21ee6ac948aa3edaf23d2e6f7ede34c8909acf2e10f932677ad4a"),
    (63, 59, 0.0011947983875870705, 305.5799560546875, "2c60f170ed7951c87bbeb5088add4dbf99d8c61a0a76eab0dbd9553fc2fd46a2"),
    (72, 60, 0.00029533859924413264, 284.7906188964844, "5ecf0ea6baa23ee6ac848aa7edeaa342e677cde76c890ceefae5af932477ad4b"),
    (108, 60, 0.0008074112120084465, 69.46653747558594, "52b298b08be93042bf3720bd8ca640daa79beb10164fd2539c965a7fa8440f57"),
    (122, 61, 0.001350685372017324, 99.15332794189453, "74616846cf5f47e871a4a50a43411f1478cc40ea4ce3fd0873ed053d633b56c6"),
    (57, 62, 0.0034604959655553102, 16.132474899291992, "b28d12985fd99067df2cb02b2e982600a8ab82016e2b02df3b14103b510cdc8e"),
    (108, 62, 0.0017754470463842154, 59.52214431762695, "d6389eb08ba4384abef782b50ca6425aa797e995164f824198325aeb88442f57"),
    (35, 63, 0.0009857359109446406, 154.900146484375, "51856bc59426ef3774cb5a42512190607ae617aab1b8656e252ea680adf2f020"),
    (37, 63, 0.0006603977526538074, 146.6356201171875, "1381c78592262a337e415ac6d12694e476cf369d919825ec2c2eaec0ade2b134"),
    (43, 63, 0.004227849654853344, 126.5999755859375, "18be58bb72ab32d23e2d78f0af1ba010bf1b861136b808ffecd73ae3f4820f83"),
    (52, 63, 0.009686224162578583, 114.29316711425781, "19516fab30967a1024405bc4bd0fbaf076b99dfddf98355de2e9aac03e872951"),
    (83, 63, 0.0005509256734512746, 296.5606384277344, "24a5b968fc6b47eb52b22d0852f16934995a223a327bab1e798e057dd06bc6a2"),
    (90, 63, 0.0014216839335858822, 238.41305541992188, "5c1097f7896e5191b693a310de77487a8157781a11c59b02c9ff47568a63a532"),
    (35, 65, 0.0011761859059333801, 158.59368896484375, "d5056b479606efb570ea5a42512191617ec614eaf1b8ed6e242ee7802df2f028"),
    (49, 65, 0.020247455686330795, 119.14863586425781, "718967cf1586cb315d01ff02f326b46458a61ce89ba975eda1fe8a50378a712c"),
    (63, 65, 0.0007582046091556549, 280.8526611328125, "59507d65205e493965e8e6405317947410947c2ac9b5750ee3ef21146ba24038"),
    (91, 65, 0.0020424071699380875, 241.023681640625, "5cb09df18b64319abab38310ddf7486ab15d79301341bb00c9e7477e8040a532"),
    (108, 65, 0.005240839906036854, 24.870685577392578, "5a808ebc09c01c8ea9178295ad870a5be497fd854e499361d3f1da9b0004af5a"),
    (122, 65, 0.0013491801219061017, 139.937255859375, "a9e64823140bcaa856a4a199c300d800198c406f68f44d1eec8fa57565aa5280"),
    (46, 66, 0.009336925111711025, 112.99961853027344, "208461cd35cfe32b5721ee02f231247459a21a281bb871bf6fbe9050d38a50ea"),
    (84, 66, 0.0021232222206890583, 296.3683166503906, "7434f975db6f574b52a7ae3a5277411a19fe623038f6e10e7d871533e169c6a2"),
    (94, 66, 0.0004399173194542527, 229.14175415039062, "d678bff088c41900aaf683099697415ba1f57d53094fba40d980cf3b80612773"),
    (96, 66, -0.0008834211621433496, 224.1444091796875, "d238bfb608c01302a9c48209b7be435ba0f7fdd3484bb2a8d1f0ce3b8061377b"),
    (61, 67, 0.0011233523255214095, 104.49275207519531, "fd7060452e5b4b1041eab6ac131cd7bf1ae4d46eadf6e588c2d9e1b56fbf5a65"),
    (101, 67, 0.009274418465793133, 253.7249755859375, "db40a6d40b56b840e592c693488a36cfe0e5fb8564c7b7c01362da0327043906"),
    (101, 69, 0.008689532987773418, 271.75543212890625, "cf22e5574b302802af5343d289e6dccf2705fb8ca6548fe0067ada80a6d52984"),
    (60, 70, 0.0027459831908345222, 123.54576110839844, "6432fd406c2bd9184abcb1ee9208d53bcf9567319c67ef504c0961fcd5a956a1"),
    (84, 70, 0.0028577561024576426, 299.0550842285156, "c068fa75f4ca65057b9566909387d25832fc685872fca540eff71441e090e7ea"),
    (121, 70, 0.00011586591426748782, 254.70602416992188, "fce9f8f28fcd56fed233a0087ff9481381f375526a679a31fbcb657fe2f1ce0a"),
    (57, 71, 0.00259041297249496, 128.95480346679688, "a53ac921ea29a8180af231ed950fd11b0fcd67be8176cf104c8967fcdde94391"),
    (78, 71, 0.0003121942572761327, 292.17120361328125, "0b7961cd6d99ecdc4f7070ccab88f7ad8a68324fc77477f10658522c5e9d51fc"),
    (53, 72, 0.0005987374461255968, 135.8798828125, "d578e9a1c62aeb9872f252d6d110d1787bcc34ff8b54fd12dc8fefe4adf153a0"),
    (83, 73, 0.0006014914251863956, 300.2885437011719, "49eb3bf1e2843df5ab9c7420bc93c273a63d7748d258a2e1fff976ea0290a7e9"),
    (120, 74, 2.51079436566215e-05, 257.7173156738281, "7d78bb4e0c5f57f8c2e4ac0a73d5fb3258f0716ac963fa39738f653d71bb767a"),
    (78, 75, 0.0003365431912243366, 287.890869140625, "6bdd714cec3ddff7c94abc6e3e38b4a68ee3576fc12b60ff367d24ba5ffecbbd"),
    (122, 75, 2.999048592755571e-05, 254.20472717285156, "71dd7f4c0c4f57fec2e6ec0833d5a33048f4786a492bf23d71a9653c7138767a"),
    (60, 76, 0.004546740557998419, 197.0751190185547, "544c9ebc0476790271c6ce12ffa3235b65e5288a2dd5b36ad3a7da01a0f12d48"),
    (72, 78, 0.00622002687305212, 243.45974731445312, "4bb6a39ddb90a80f3ec14ef4ace6d6e6276ff89d97d8a7c30c369e8a8e44a97d"),
    (74, 79, 0.006823516916483641, 264.4544677734375, "499fe31f30902917764d5ee4b9a792e4476ebd8d9398e7276e7fbec00e84bdfd"),
    (80, 79, 0.0011689928360283375, 300.1484680175781, "3a9d734cbbd357ff8d4cbcab6a3fa654eef3cf6079ab20ff73ff049b73dee47f"),
    (33, 80, 0.0005918983952142298, 300.1319885253906, "a3cf655d7d9fceb75d42b04e2a08b5b5caa25e6fedae75ff375a8412579cd06c"),
    (76, 80, 0.008287182077765465, 279.2284851074219, "099fa25f359679b777495e64f9b3b2e4542eb48ccf9837bf6effb6c03e84f87f"),
    (35, 81, 0.0010125590488314629, 300.96771240234375, "b3f57149f59f4fff7d24bc0c2a199435188a4668fba871df2fd804725b88c2ec"),
    (48, 81, 0.0007081958465278149, 253.8928680419922, "40649abe18e119ccaa8da809f7fe6958d9f9cd910a43ca38f1d5bfb99052278b"),
    (80, 81, 0.0012495354749262333, 304.7156677246094, "3a9f6eee3fd357f7854dfca76a6fa6447fb28fa86cab21bffaffb09377cee47b"),
    (125, 81, 0.0006427004118449986, 279.8100891113281, "185a7ae706823b702c0057e27d3fa0e07675bf6bc1b105ecf0e92a0227a3212b"),
    (37, 82, 0.0012079601874575019, 299.3268127441406, "b0a57861b5ef5b7f7b693d081e934e34b08e44385a3af0d7fbdc0476ea82c2aa"),
    (54, 82, 0.00047895373427309096, 224.71075439453125, "a8e8e87bbcd9579e177f3439b30d531889dadd5e6a6c6b33efdf35f9d699567a"),
    (74, 82, 0.010307014919817448, 259.95611572265625, "43bb039a7080a947be4d58e5ac82a2d4e62b0e84131882758434bac81804abdd"),
    (85, 83, 3.4877950383815914e-05, 330.5288391113281, "a3eb6458bd9dcee5cf78bcce28ccf6a5cc6adedcd76be6fd2e5885fb5f9cdadd"),
    (64, 84, 0.0027989193331450224, 202.50390625, "2db93169fd9d539f4f393c68b6f5c8a4971a565893387bb5efdd257eda0ac5bb"),
    (66, 84, 0.0036583964247256517, 200.8695526123047, "28b931e9fdcd93df4e793c68b695e0a4991ac650132a7a956dd5257eda0a47bb"),
    (54, 86, 0.0016786581836640835, 240.2264862060547, "7c062eea9d3753d8d5feb70d52693b5bd9c4cf7ea867399edbdbe155f3ff7462"),
];

fn orb() -> Orb {
    Orb::new()
        .with_n_levels(1)
        .with_n_features(100_000)
        .with_fast_threshold(20)
}

/// Detections OpenCV's `edgeThreshold = 31` keeps, in the detector's order.
fn detect_inside(img: &GrayImage) -> Vec<KeyPoint> {
    orb()
        .detect(img)
        .keypoints
        .into_iter()
        .filter(|k| k.x >= 31.0 && k.y >= 31.0 && k.x < (W - 31) as f64 && k.y < (H - 31) as f64)
        .collect()
}

fn raster(mut kps: Vec<KeyPoint>) -> Vec<KeyPoint> {
    kps.sort_by_key(|k| (k.y as u32, k.x as u32));
    kps
}

fn positions(kps: &[KeyPoint]) -> Vec<(u32, u32)> {
    kps.iter().map(|k| (k.x as u32, k.y as u32)).collect()
}

/// ORB keeps the FAST corners that survive OpenCV's 3x3 suppression.
#[test]
fn single_level_corners_are_opencvs() {
    let found = raster(detect_inside(&scene()));
    let expect: Vec<(u32, u32)> = OPENCV.iter().map(|r| (r.0, r.1)).collect();
    assert_eq!(positions(&found), expect);
}

/// The response is OpenCV's Harris measure, on OpenCV's scale.
#[test]
fn harris_responses_are_opencvs() {
    let found = raster(detect_inside(&scene()));
    assert_eq!(found.len(), OPENCV.len());
    for (k, r) in found.iter().zip(OPENCV) {
        assert!(
            (k.response - r.2).abs() < 1e-8,
            "Harris response at ({}, {}): {} against {}",
            r.0,
            r.1,
            k.response,
            r.2
        );
    }
}

/// The intensity centroid is taken over OpenCV's circular patch. OpenCV's
/// `fastAtan2` is accurate to about 0.01 degrees.
#[test]
fn orientations_are_opencvs() {
    let mut kps = KeyPoints {
        keypoints: OPENCV
            .iter()
            .map(|r| KeyPoint::new(r.0 as f64, r.1 as f64))
            .collect(),
    };
    orb().compute_orientations(&scene(), &mut kps);
    for (k, r) in kps.iter().zip(OPENCV) {
        let diff = (k.angle - r.3 + 180.0).rem_euclid(360.0) - 180.0;
        assert!(
            diff.abs() < 0.02,
            "angle at ({}, {}): {} against {}",
            r.0,
            r.1,
            k.angle.rem_euclid(360.0),
            r.3
        );
    }
}

/// Given OpenCV's keypoints and angles, all 256 bits of every descriptor match.
#[test]
fn descriptors_are_opencvs_bit_for_bit() {
    let kps = KeyPoints {
        keypoints: OPENCV
            .iter()
            .map(|r| {
                KeyPoint::new(r.0 as f64, r.1 as f64)
                    .with_size(31.0)
                    .with_angle(r.3)
            })
            .collect(),
    };
    let descriptors = orb().extract(&scene(), &kps);
    assert_eq!(descriptors.len(), OPENCV.len());
    for (d, r) in descriptors.iter().zip(OPENCV) {
        let hex: String = d.data.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, r.4, "descriptor at ({}, {})", r.0, r.1);
    }
}
