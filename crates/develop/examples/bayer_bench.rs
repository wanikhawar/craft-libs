//! Compares the Bayer demosaic methods on synthetic scenes and, optionally, on raw files, and prints markdown tables:
//!
//! ```text
//! cargo run --release -p craft-develop --example bayer_bench [-- <raw file>...]
//! ```
//!
//! Every picture goes through `develop_balanced` and is scored white-balanced, linear, with a peak of 1. Scores skip
//! the outer [`BORDER`] pixels.
//!
//! AHD, the default, is the method to compare against. To add a method, add it to [`METHODS`]. The numbers do not replace
//! looking at 1:1 crops of real photographs.
//!
//! - **Synthetic scenes** are drawn here: each pixel is the mean of 4 × 4 points of its area, then blurred by
//!   [1 2 1] / 4 each way, standing for a lens and microlenses.
//! - **Noise** is Gaussian, added to the sensor's values (1 = white) with variance `a · signal + b`: a shot-noise and a
//!   read-noise term. Low: `a` = 2·10⁻⁵, `b` = 10⁻⁷ (about 50 000 electrons to white). High: `a` = 1.25·10⁻³,
//!   `b` = 1.5·10⁻⁵ (about 800 electrons to white, 3 electrons of read noise). The generator has a fixed seed.
//! - **Raw files** have no full-colour truth, so one is made at a quarter of the size: every colour is averaged with
//!   the same tent, 4 photosites in radius and centred on the same point, so the three colours line up; the result is
//!   mosaiced again with the camera's pattern. Scored linear and sRGB-encoded (as seen on a display). The limits: the
//!   truth is a small picture, sharper or softer than a camera's own, and keeps a little of the raw's own noise.
//!   Pixels near clipped samples are left out.

use std::error::Error;
use std::hint::black_box;
use std::time::Instant;

use craft_develop::raster::Rgb32f;
use craft_develop::sensor::demosaic::mosaic_from_rgb;
use craft_develop::sensor::{self, Method, RawDevelopExt, demosaic, highlight};
use craft_raw::{BlackLevel, Cfa, Orientation, RawData, RawFormat, RawImage, Rect};

const METHODS: [Method; 4] = [Method::Bilinear, Method::Malvar, Method::Ppg, Method::Ahd];
/// Daylight-like as-shot multipliers.
const DAYLIGHT: [f32; 3] = [2.5, 1.0, 1.6];
const CLIP: f32 = 0.99;
const BORDER: usize = 16;
const W: usize = 512;
const H: usize = 384;

#[derive(Clone, Copy)]
struct Noise {
    a: f32,
    b: f32,
}

const LOW: Noise = Noise { a: 2e-5, b: 1e-7 };
const HIGH: Noise = Noise { a: 1.25e-3, b: 1.5e-5 };

/// A small fixed-seed generator (xorshift64).
struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Standard normal (Box–Muller).
    fn normal(&mut self) -> f32 {
        let r = (-2.0 * (1.0 - self.uniform()).max(1e-7).ln()).sqrt();
        r * (std::f32::consts::TAU * self.uniform()).cos()
    }
}

/// A float raw sampling the white-balanced `truth` through `cfa`, divided by `wb` as a sensor records it, with
/// `noise`, and clipped at white.
fn raw_of(truth: &Rgb32f, cfa: &Cfa, wb: [f32; 3], noise: Option<Noise>) -> RawImage {
    let (w, h) = (truth.width, truth.height);
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let data = (0..w * h)
        .map(|i| {
            let c = cfa.color_at(i % w, i / w) as usize;
            let v = truth.data[i][c] / wb[c];
            let v = noise.map_or(v, |n| v + (n.a * v.max(0.0) + n.b).sqrt() * rng.normal());
            v.min(1.0)
        })
        .collect();
    RawImage {
        format: RawFormat::Dng,
        width: w,
        height: h,
        cpp: 1,
        data: RawData::F32(data),
        cfa: Some(cfa.clone()),
        bits: 16,
        black: BlackLevel::uniform(0.0),
        white: vec![1.0],
        active_area: Rect::new(0, 0, w, h),
        crop: Rect::new(0, 0, w, h),
        orientation: Orientation::Normal,
        color: Default::default(),
        wb_multipliers: None,
        linearized: true,
        pixel_aspect: 1.0,
        lens_metadata: Default::default(),
        opcodes: Default::default(),
        linearization_table: None,
        camera: Default::default(),
        cinema: Default::default(),
        level_sources: Default::default(),
        notices: Default::default(),
    }
}

fn balance(mut img: Rgb32f, wb: [f32; 3]) -> Rgb32f {
    for p in &mut img.data {
        for c in 0..3 {
            p[c] *= wb[c];
        }
    }
    img
}

/// The white-balanced picture `method` makes of `raw`.
fn develop(raw: &RawImage, method: Method, wb: [f32; 3]) -> Result<Rgb32f, Box<dyn Error>> {
    Ok(balance(raw.develop_balanced(method, wb)?, wb))
}

/// The picture of `scene` (white-balanced, at sub-pixel positions) as the lens model above gives it.
fn photograph(scene: impl Fn(f32, f32) -> [f32; 3]) -> Rgb32f {
    let area = Rgb32f::from_fn(W, H, |x, y| {
        let mut sum = [0f32; 3];
        for k in 0..16 {
            let p = scene(x as f32 + ((k % 4) as f32 + 0.5) / 4.0, y as f32 + ((k / 4) as f32 + 0.5) / 4.0);
            sum = std::array::from_fn(|c| sum[c] + p[c] / 16.0);
        }
        sum
    });
    let blur = |v: &Rgb32f, dx: isize, dy: isize| {
        Rgb32f::from_fn(W, H, |x, y| {
            let at =
                |k: isize| v.get((x as isize + k * dx).clamp(0, W as isize - 1) as usize, (y as isize + k * dy).clamp(0, H as isize - 1) as usize);
            let (a, b, c) = (at(-1), at(0), at(1));
            std::array::from_fn(|i| (a[i] + 2.0 * b[i] + c[i]) * 0.25)
        })
    };
    blur(&blur(&area, 1, 0), 0, 1)
}

/// A zone plate reaching the sampling limit at its corners, with bar patterns of periods 3 to 8 pixels.
fn chart() -> Rgb32f {
    photograph(|x, y| {
        let v = if y > H as f32 - 96.0 {
            let period = 3.0 + (x / 86.0).floor();
            let along = if y > H as f32 - 48.0 { x + y } else { x };
            if (along / period).fract() < 0.5 { 0.75 } else { 0.08 }
        } else {
            let (dx, dy) = (x - W as f32 / 2.0, y - (H as f32 - 96.0) / 2.0);
            let edge = (W as f32 / 2.0).hypot((H as f32 - 96.0) / 2.0);
            0.45 + 0.35 * (std::f32::consts::PI * (dx * dx + dy * dy) / (2.0 * edge)).cos()
        };
        [v; 3]
    })
}

/// Straight neutral edges at eight slopes, one per cell.
fn edges() -> Rgb32f {
    photograph(|x, y| {
        let cell = (x / 128.0) as usize + 4 * (y / 192.0) as usize;
        let angle = [3.0f32, 10.0, 22.0, 40.0, 50.0, 68.0, 80.0, 87.0][cell.min(7)].to_radians();
        let across = ((x % 128.0) - 64.0) * angle.cos() + ((y % 192.0) - 96.0) * angle.sin();
        [if across.rem_euclid(48.0) < 24.0 { 0.7 } else { 0.1 }; 3]
    })
}

/// Fine luminance texture (periods 3 to 12 pixels) under a slowly varying tint.
fn texture() -> Rgb32f {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let waves: [[f32; 3]; 12] = std::array::from_fn(|_| {
        let (angle, period) = (rng.uniform() * std::f32::consts::TAU, 3.0 + 9.0 * rng.uniform());
        let k = std::f32::consts::TAU / period;
        [k * angle.cos(), k * angle.sin(), rng.uniform() * std::f32::consts::TAU]
    });
    photograph(move |x, y| {
        let t: f32 = waves.iter().map(|w| (w[0] * x + w[1] * y + w[2]).sin()).sum();
        let v = (0.4 + 0.09 * t).clamp(0.02, 0.9);
        let tint = [0.6 + 0.4 * (x / 70.0).sin().abs(), 0.6 + 0.3 * (y / 90.0).cos().abs(), 0.4 + 0.5 * ((x + y) / 110.0).sin().abs()];
        [v * tint[0], v * tint[1], v * tint[2]]
    })
}

/// Patches of unrelated colours, 6 pixels wide and set on a slant: the case the colour channels share the least.
fn patches() -> Rgb32f {
    let mut rng = Rng(0xd1b5_4a32_d192_ed03);
    let colours: Vec<[f32; 3]> = (0..1024).map(|_| std::array::from_fn(|_| 0.08 + 0.7 * rng.uniform())).collect();
    photograph(move |x, y| {
        let (u, v) = (((x + 0.3 * y) / 6.0) as usize, ((y + 100.0 - 0.15 * x) / 6.0) as usize);
        colours[(u * 31 + v * 17) % colours.len()]
    })
}

/// A dark neutral ground with neutral points of 1 to 3 pixels and discs, bright enough to clip.
fn lights() -> Rgb32f {
    let spots: Vec<(f32, f32, f32, f32)> = (0..48)
        .map(|i| {
            let (col, row) = ((i % 8) as f32, (i / 8) as f32);
            let size = [1.0f32, 2.0, 3.0, 8.0, 14.0, 22.0][i / 8];
            let level = [2.0f32, 4.0, 8.0][i % 3];
            (30.0 + col * 61.3, 28.0 + row * 62.7, size, level)
        })
        .collect();
    photograph(move |x, y| {
        let lit = spots.iter().find(|&&(px, py, s, _)| (x - px - s / 2.0).hypot(y - py - s / 2.0) <= s * 0.6);
        [lit.map_or(0.04, |s| s.3); 3]
    })
}

#[derive(Default, Clone, Copy)]
struct Score {
    cpsnr: f64,
    luma: f64,
    chroma: f64,
}

/// CPSNR, luma PSNR and the RMSE of R − G and B − G over the pixels `keep` marks.
fn score(out: &Rgb32f, truth: &Rgb32f, keep: &[bool]) -> Score {
    let (mut all, mut luma, mut chroma, mut n) = (0f64, 0f64, 0f64, 0f64);
    for y in BORDER..truth.height - BORDER {
        for x in BORDER..truth.width - BORDER {
            let i = y * truth.width + x;
            if !keep[i] {
                continue;
            }
            let e: [f64; 3] = std::array::from_fn(|c| f64::from(out.data[i][c] - truth.data[i][c]));
            all += e.iter().map(|v| v * v).sum::<f64>() / 3.0;
            luma += (0.2126 * e[0] + 0.7152 * e[1] + 0.0722 * e[2]).powi(2);
            chroma += ((e[0] - e[1]).powi(2) + (e[2] - e[1]).powi(2)) / 2.0;
            n += 1.0;
        }
    }
    let db = |se: f64| -10.0 * (se / n).log10();
    Score { cpsnr: db(all), luma: db(luma), chroma: (chroma / n).sqrt() }
}

/// Standard deviation of the error around its mean, per channel, pooled.
fn residual(out: &Rgb32f, truth: &Rgb32f) -> f64 {
    let (mut sum, mut square, mut n) = ([0f64; 3], [0f64; 3], 0f64);
    for y in BORDER..truth.height - BORDER {
        for x in BORDER..truth.width - BORDER {
            let i = y * truth.width + x;
            for c in 0..3 {
                let e = f64::from(out.data[i][c] - truth.data[i][c]);
                sum[c] += e;
                square[c] += e * e;
            }
            n += 1.0;
        }
    }
    ((0..3).map(|c| square[c] / n - (sum[c] / n).powi(2)).sum::<f64>() / 3.0).max(0.0).sqrt()
}

fn header(columns: &str) {
    println!("\n| method | {columns} |");
    println!("|---|{}", "---|".repeat(columns.split('|').count()));
}

fn detail(rggb: &Cfa) -> Result<(), Box<dyn Error>> {
    let scenes = [("chart", chart(), true), ("edges", edges(), true), ("texture", texture(), false), ("patches", patches(), false)];
    for (noise, label) in [(None, "clean"), (Some(LOW), "low noise"), (Some(HIGH), "high noise")] {
        for (name, truth, neutral) in &scenes {
            println!("\n### {name}, {label}");
            header(if *neutral { "CPSNR dB | luma PSNR dB | chroma RMSE" } else { "CPSNR dB | luma PSNR dB" });
            let raw = raw_of(truth, rggb, DAYLIGHT, noise);
            let keep = vec![true; truth.data.len()];
            for m in METHODS {
                let s = score(&develop(&raw, m, DAYLIGHT)?, truth, &keep);
                let chroma = if *neutral { format!(" {:.5} |", s.chroma) } else { String::new() };
                println!("| {m:?} | {:.2} | {:.2} |{chroma}", s.cpsnr, s.luma);
            }
        }
    }
    Ok(())
}

fn flat(rggb: &Cfa) -> Result<(), Box<dyn Error>> {
    let truth = Rgb32f::filled(W, H, [0.18; 3]);
    println!("\n### flat grey patch (0.18): standard deviation of the error");
    header("low noise | high noise");
    for m in METHODS {
        let low = residual(&develop(&raw_of(&truth, rggb, DAYLIGHT, Some(LOW)), m, DAYLIGHT)?, &truth);
        let high = residual(&develop(&raw_of(&truth, rggb, DAYLIGHT, Some(HIGH)), m, DAYLIGHT)?, &truth);
        println!("| {m:?} | {low:.5} | {high:.5} |");
    }
    Ok(())
}

/// Spread (largest minus smallest channel, over their mean) of the unclipped pixels around clipped areas: those
/// within `reach` pixels of a clipped one. Returns the mean, the 99th percentile and the largest.
fn ring_spread(out: &Rgb32f, truth: &Rgb32f, reach: usize) -> (f32, f32, f32) {
    let (w, h) = (truth.width, truth.height);
    let clipped: Vec<bool> = truth.data.iter().map(|p| p[1] >= CLIP).collect();
    let near = |x: usize, y: usize| {
        (y.saturating_sub(reach)..=(y + reach).min(h - 1)).any(|yy| (x.saturating_sub(reach)..=(x + reach).min(w - 1)).any(|xx| clipped[yy * w + xx]))
    };
    let mut spread = Vec::new();
    for y in BORDER..h - BORDER {
        for x in BORDER..w - BORDER {
            // well below the clip, so that nothing clipped there
            if truth.get(x, y)[1] < 0.9 && near(x, y) {
                let p = out.get(x, y);
                let mean = (p[0] + p[1] + p[2]) / 3.0;
                spread.push((p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2])) / mean.abs().max(0.01));
            }
        }
    }
    spread.sort_by(f32::total_cmp);
    let n = spread.len().max(1);
    let at = |i: usize| spread.get(i).copied().unwrap_or(0.0);
    (spread.iter().sum::<f32>() / n as f32, at(n * 99 / 100), at(n - 1))
}

fn rims(rggb: &Cfa) -> Result<(), Box<dyn Error>> {
    let truth = lights();
    for (noise, label) in [(None, "clean"), (Some(LOW), "low noise")] {
        println!("\n### clipped lights, {label}: colour spread around them (after highlight reconstruction)");
        header("within 3 px: mean | p99 | worst | within 12 px: mean | p99 | worst");
        let raw = raw_of(&truth, rggb, DAYLIGHT, noise);
        for m in METHODS {
            let (mut img, mask) = raw.develop_balanced_masked(m, DAYLIGHT, CLIP)?;
            if let Some(mask) = mask {
                highlight::reconstruct_masked(&mut img, DAYLIGHT, CLIP, [1.0; 3], &mask);
            }
            let out = balance(img, DAYLIGHT);
            let (a, b) = (ring_spread(&out, &truth, 3), ring_spread(&out, &truth, 12));
            println!("| {m:?} | {:.4} | {:.3} | {:.3} | {:.4} | {:.3} | {:.3} |", a.0, a.1, a.2, b.0, b.1, b.2);
        }
    }
    Ok(())
}

/// The quarter-size full-colour truth made from a raw file.
struct Truth {
    /// White-balanced.
    picture: Rgb32f,
    /// The camera's pattern.
    cfa: Cfa,
    /// The camera's white balance, relative to green.
    wb: [f32; 3],
    /// The pixels to score.
    keep: Vec<bool>,
}

fn raw_truth(path: &str) -> Result<Truth, Box<dyn Error>> {
    let raw = craft_raw::decode(&std::fs::read(path)?)?;
    let n = raw.normalized()?;
    let cfa = n.cfa.clone().filter(|c| n.cpp == 1 && c.is_bayer()).ok_or("not a Bayer mosaic")?;
    let crop = raw.develop_crop(n.width, n.height);
    let wb = raw.wb_multipliers.map_or(DAYLIGHT, |m| [m[0] / m[1], 1.0, m[2] / m[1]]);
    // blocks of 4 x 4 photosites, without the outermost, whose tents reach outside the crop
    let (w, h) = ((crop.width / 4).saturating_sub(2), (crop.height / 4).saturating_sub(2));
    if w <= 4 * BORDER || h <= 4 * BORDER {
        return Err("too small".into());
    }
    let mut clipped = vec![false; w * h];
    let mut truth = Rgb32f::new(w, h);
    for (i, p) in truth.data.iter_mut().enumerate() {
        let mut sum = [0f32; 3];
        let mut count = [0f32; 3];
        // the tent is centred between the block's middle photosites and reaches 8 of them each way
        let tent = |k: usize| 1.0 - (k as f32 - 3.5).abs() / 4.0;
        for k in 0..64 {
            let (kx, ky) = (k % 8, k / 8);
            let (x, y) = (crop.x + 4 * (i % w) + 2 + kx, crop.y + 4 * (i / w) + 2 + ky);
            let (c, v) = (cfa.color_at(x, y) as usize, n.data[y * n.width + x]);
            let t = tent(kx) * tent(ky);
            sum[c] += t * v;
            count[c] += t;
            clipped[i] |= v >= 0.98;
        }
        *p = std::array::from_fn(|c| sum[c] / count[c].max(1e-6) * wb[c]);
    }
    let keep = (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            (y.saturating_sub(6)..=(y + 6).min(h - 1)).all(|yy| !clipped[yy * w + x.saturating_sub(6)..=yy * w + (x + 6).min(w - 1)].contains(&true))
        })
        .collect();
    Ok(Truth { picture: truth, cfa: cfa.shifted(crop.x, crop.y), wb, keep })
}

fn from_raw(path: &str) -> Result<(), Box<dyn Error>> {
    let Truth { picture: truth, cfa, wb, keep } = raw_truth(path)?;
    let kept = keep.iter().filter(|&&k| k).count() as f64 / keep.len() as f64;
    let name = std::path::Path::new(path).file_name().map_or_else(|| path.into(), |f| f.to_string_lossy().into_owned());
    println!("\n### {name}: {} × {} truth, {:.1} % scored", truth.width, truth.height, kept * 100.0);
    let raws = [None, Some(LOW), Some(HIGH)].map(|noise| raw_of(&truth, &cfa, wb, noise));
    let shown = encoded(&truth);
    let (mut linear, mut display) = (Vec::new(), Vec::new());
    for m in METHODS {
        let (mut a, mut b) = (format!("| {m:?} |"), format!("| {m:?} |"));
        for raw in &raws {
            let out = develop(raw, m, wb)?;
            for (row, s) in [(&mut a, score(&out, &truth, &keep)), (&mut b, score(&encoded(&out), &shown, &keep))] {
                *row += &format!(" {:.2} | {:.2} | {:.5} |", s.cpsnr, s.luma, s.chroma);
            }
        }
        linear.push(a);
        display.push(b);
    }
    for (label, rows) in [("linear", linear), ("sRGB-encoded", display)] {
        println!("\n{label}:");
        header("clean CPSNR | luma | chroma RMSE | low CPSNR | luma | chroma RMSE | high CPSNR | luma | chroma RMSE");
        rows.iter().for_each(|r| println!("{r}"));
    }
    Ok(())
}

/// `img` with the sRGB transfer curve, limited to 0..=1.
fn encoded(img: &Rgb32f) -> Rgb32f {
    let curve = |v: f32| {
        let v = v.clamp(0.0, 1.0);
        if v <= 0.003_130_8 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }
    };
    Rgb32f::from_fn(img.width, img.height, |x, y| img.get(x, y).map(curve))
}

fn threads() -> usize {
    #[cfg(not(target_arch = "wasm32"))]
    {
        rayon::current_num_threads()
    }
    #[cfg(target_arch = "wasm32")]
    {
        1
    }
}

fn timing(rggb: &Cfa) {
    let (w, h) = (6000, 4000);
    let img = Rgb32f::from_fn(w, h, |x, y| {
        let v = 0.4 + 0.3 * (x as f32 * 0.21).sin() * (y as f32 * 0.17).cos();
        [v * 0.5, v, v * 0.7]
    });
    let n: sensor::Normalized = mosaic_from_rgb(&img, rggb);
    drop(img);
    println!("\n### demosaic of 24 MP (6000 × 4000), median of 3, {} threads", threads());
    header("ms | MP/s");
    for m in METHODS {
        let mut ms: [f64; 3] = std::array::from_fn(|_| {
            let start = Instant::now();
            black_box(demosaic(black_box(&n), m));
            start.elapsed().as_secs_f64() * 1e3
        });
        ms.sort_by(f64::total_cmp);
        println!("| {m:?} | {:.0} | {:.0} |", ms[1], 24_000.0 / ms[1]);
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let rggb = Cfa::bayer("RGGB").ok_or("no RGGB pattern")?;
    println!("## Synthetic scenes");
    detail(&rggb)?;
    flat(&rggb)?;
    rims(&rggb)?;
    let mut raws = std::env::args().skip(1).peekable();
    if raws.peek().is_some() {
        println!("\n## Raw files");
        for path in raws {
            from_raw(&path)?;
        }
    }
    println!("\n## Speed");
    timing(&rggb);
    Ok(())
}
