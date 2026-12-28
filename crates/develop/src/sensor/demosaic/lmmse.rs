//! Directional linear minimum mean square-error demosaicing (L. Zhang, X. Wu, "Color demosaicking via directional
//! linear minimum mean square-error estimation", IEEE Trans. Image Processing 14(12), 2005), implemented from the
//! paper:
//!
//! 1. Along every row, and separately along every column, form the green-minus-colour difference at each pixel: the
//!    colour the pixel lacks (green, or the line's red or blue) is interpolated with the 5-tap filter
//!    [−¼ ½ ½ ½ −¼] and subtracted.
//! 2. At each red and blue site, in each direction, take a Gaussian low pass of the differences (σ = 2, radius 4) as
//!    the signal estimate. Over a window of radius 4, its mean `m` and variance `p` and the mean square `r` of what
//!    the low pass removed give the linear minimum mean square-error estimate `m + p/(p+r)·(difference − m)`, with
//!    error variance `p·r/(p+r)`.
//! 3. Fuse the two directions, each weighted by the other's error variance; green is the sample plus that.
//! 4. Red at blue sites and blue at red sites from the colour differences of the four diagonal neighbours, then both
//!    at green sites from those of the four direct neighbours.
//!
//! Work is done in overlapping tiles (bounded memory, rayon-parallel), one band of tiles at a time written straight
//! into the output. Every sum is taken directly over its own taps (no running sums), so a pixel's value does not
//! depend on where its tile starts. Its green reads the mosaic 10 pixels to each side along its row and column: the
//! window (4) of low-passed differences (4) of the 5-tap filter (2). A red or blue value at a green site reads the
//! diagonal estimates of its neighbours, which read the greens up to 2 pixels away, so `MARGIN` is 12.
//!
//! Interpolation reads a copy of the mosaic with NaN replaced by zero and magnitudes limited to [`LIMIT`], so that no
//! bad sample spreads and nothing overflows; each pixel keeps its own sample exactly as the mosaic holds it.
//!
//! Long filters ring beside clipped samples and leave coloured rims, so developing a raw takes AHD's pixels instead
//! within `MARGIN` of a sample clipped before white balance ([`ClipGuard`]). [`super::demosaic`] alone cannot: it
//! is not told the clip level of the mosaic it is given.

use super::super::{Normalized, Rect, Rgb32f};
use super::{Method, Mosaic};
use crate::raster::par_rows;

const TILE: usize = 128;
const RADIUS: usize = 4;
/// Standard deviation of the Gaussian low pass, in pixels.
const SIGMA: f32 = 2.0;
const MARGIN: usize = 2 * RADIUS + 4;
/// Largest sample magnitude interpolation sees: the sums of up to four differences of it stay inside `f32`.
const LIMIT: f32 = 1e36;
/// Sum of the two directions' error variances below which they count alike.
const NO_ERROR: f64 = 1e-12;

/// Sensor level (1 = white) from which a sample counts as clipped for [`ClipGuard`].
const CLIPPED: f32 = 0.99;

/// The pixels of a picture by [`Method::Lmmse`] that lie within its footprint of a clipped sample.
pub(crate) struct ClipGuard {
    near: Vec<bool>,
}

impl ClipGuard {
    /// Of the mosaic `n` as the sensor recorded it, before white balance. `None` when `method` does not demosaic it
    /// by [`Method::Lmmse`] or nothing in it is clipped.
    pub(crate) fn new(n: &Normalized, method: Method) -> Option<Self> {
        let (w, h) = (n.width, n.height);
        let cfa = n.cfa.as_ref().filter(|c| n.cpp == 1 && c.is_bayer())?;
        let clipped = |v: &f32| *v >= CLIPPED;
        if super::mosaic_method(cfa, w, h, method) != Method::Lmmse || n.data.len() != w.checked_mul(h)? || !n.data.iter().any(clipped) {
            return None;
        }
        // along the rows, then along the columns: whether any sample within `MARGIN` is marked
        let mut rows = vec![false; w * h];
        par_rows(&mut rows, w, |y, row| {
            let samples = &n.data[y * w..(y + 1) * w];
            for (x, near) in row.iter_mut().enumerate() {
                *near = samples[x.saturating_sub(MARGIN)..=(x + MARGIN).min(w - 1)].iter().any(clipped);
            }
        });
        let mut near = vec![false; w * h];
        par_rows(&mut near, w, |y, row| {
            for yy in y.saturating_sub(MARGIN)..=(y + MARGIN).min(h - 1) {
                row.iter_mut().zip(&rows[yy * w..(yy + 1) * w]).for_each(|(o, &r)| *o |= r);
            }
        });
        Some(Self { near })
    }

    /// Replace the marked pixels of `out`, demosaiced from `n` (white-balanced or not), with AHD's, computed only for
    /// the tiles that hold one.
    pub(crate) fn apply(&self, n: &Normalized, out: &mut Rgb32f) {
        let (w, h) = (out.width, out.height);
        if (w, h) != (n.width, n.height) || self.near.len() != out.data.len() {
            return;
        }
        for y0 in (0..h).step_by(TILE) {
            for x0 in (0..w).step_by(TILE) {
                let r = Rect::new(x0, y0, TILE.min(w - x0), TILE.min(h - y0));
                let marked = |y: usize| &self.near[y * w + r.x..y * w + r.x + r.width];
                if !(r.y..r.y + r.height).any(|y| marked(y).contains(&true)) {
                    continue;
                }
                let Some(ahd) = super::ahd_window(n, r) else { return };
                for (row, y) in ahd.data.chunks_exact(r.width).zip(r.y..) {
                    let out = &mut out.data[y * w + r.x..y * w + r.x + r.width];
                    out.iter_mut().zip(row).zip(marked(y)).filter(|(_, m)| **m).for_each(|((o, a), _)| *o = *a);
                }
            }
        }
    }
}

pub(crate) fn lmmse(m: &Mosaic) -> Rgb32f {
    let (w, h) = (m.w, m.h);
    let mut out = Rgb32f::new(w, h);
    let taps = gaussian();
    // one row of tiles per task, its tiles in parallel too, written straight into the picture
    let process_band = |ty: usize, band: &mut [[f32; 3]]| {
        let (y0, th) = (ty * TILE, band.len() / w.max(1));
        let one = |tx: usize| {
            let (x0, tw) = (tx * TILE, TILE.min(w - tx * TILE));
            (x0, tw, tile(m, &taps, x0, y0, tw, th))
        };
        #[cfg(not(target_arch = "wasm32"))]
        let tiles: Vec<(usize, usize, Vec<[f32; 3]>)> = {
            use rayon::prelude::*;
            (0..w.div_ceil(TILE)).into_par_iter().map(one).collect()
        };
        #[cfg(target_arch = "wasm32")]
        let tiles: Vec<(usize, usize, Vec<[f32; 3]>)> = (0..w.div_ceil(TILE)).map(one).collect();
        for (x0, tw, px) in tiles {
            for (row, src) in band.chunks_exact_mut(w).zip(px.chunks_exact(tw)) {
                row[x0..x0 + tw].copy_from_slice(src);
            }
        }
    };
    crate::raster::par_rows(&mut out.data, (w * TILE).max(1), process_band);
    out
}

/// The normalised Gaussian low-pass weights, from the centre outwards (the centre's is what the others leave of 1).
fn gaussian() -> [f32; RADIUS + 1] {
    let mut taps: [f32; RADIUS + 1] = std::array::from_fn(|k| (-((k * k) as f32) / (2.0 * SIGMA * SIGMA)).exp());
    let sum = taps[0] + 2.0 * taps.iter().skip(1).sum::<f32>();
    for t in &mut taps {
        *t /= sum;
    }
    taps
}

/// A tile's buffer: `bw × bh` pixels, the tile with [`MARGIN`] around it.
#[derive(Clone, Copy)]
struct Buffer {
    bw: usize,
    bh: usize,
}

impl Buffer {
    /// Flat indices of the pixels `dx` or more from the left and right edges and `dy` or more from the top and
    /// bottom, row by row.
    fn inner(self, dx: usize, dy: usize) -> impl Iterator<Item = usize> {
        let Self { bw, bh } = self;
        (dy..bh - dy).flat_map(move |y| y * bw + dx..y * bw + bw - dx)
    }
}

/// The estimate of green minus colour at `i` along one direction (`step` apart) and its error variance, from the
/// differences `d` and their low pass `s`.
#[inline]
fn estimate(d: &[f32], s: &[f32], i: usize, step: usize) -> (f64, f64) {
    const N: usize = 2 * RADIUS + 1;
    let first = i - RADIUS * step;
    let window: [(f64, f64); N] = std::array::from_fn(|k| (f64::from(d[first + k * step]), f64::from(s[first + k * step])));
    let mean = window.iter().map(|&(_, s)| s).sum::<f64>() / N as f64;
    let p = window.iter().map(|&(_, s)| (s - mean) * (s - mean)).sum::<f64>() / N as f64;
    let r = window.iter().map(|&(d, s)| (d - s) * (d - s)).sum::<f64>() / N as f64;
    let gain = if p + r > 0.0 { p / (p + r) } else { 0.0 };
    (mean + gain * (f64::from(d[i]) - mean), gain * r)
}

fn tile(m: &Mosaic, taps: &[f32; RADIUS + 1], x0: usize, y0: usize, tw: usize, th: usize) -> Vec<[f32; 3]> {
    let buf = Buffer { bw: tw + 2 * MARGIN, bh: th + 2 * MARGIN };
    let (bw, n) = (buf.bw, buf.bw * buf.bh);
    let (ox, oy) = (x0 as isize - MARGIN as isize, y0 as isize - MARGIN as isize);
    let mut mos = vec![0f32; n];
    let mut col = vec![0u8; n];
    for (i, (v, c)) in mos.iter_mut().zip(&mut col).enumerate() {
        let (x, y) = (ox + (i % bw) as isize, oy + (i / bw) as isize);
        let s = m.get(x, y);
        *v = if s.is_nan() { 0.0 } else { s.clamp(-LIMIT, LIMIT) };
        *c = m.color(x, y);
    }
    // 1. and the low pass of 2.: the differences along rows (step 1) and columns (step `bw`)
    let differences = |step: usize, dx: usize, dy: usize| {
        let mut d = vec![0f32; n];
        for i in buf.inner(dx, dy) {
            let across = (mos[i - step] + mos[i + step]) * 0.5 + (mos[i] * 0.5 - (mos[i - 2 * step] + mos[i + 2 * step]) * 0.25);
            d[i] = if col[i] == 1 { mos[i] - across } else { across - mos[i] };
        }
        d
    };
    let low_pass = |d: &[f32], step: usize, dx: usize, dy: usize| {
        let mut s = vec![0f32; n];
        for i in buf.inner(dx, dy) {
            // as the centre plus weighted steps away from it: a constant comes out exactly
            let mut sum = d[i];
            for (k, &t) in taps.iter().enumerate().skip(1) {
                sum += t * ((d[i - k * step] - d[i]) + (d[i + k * step] - d[i]));
            }
            s[i] = sum;
        }
        s
    };
    // green is needed 2 pixels around the tile; each stage reads further along its own direction
    let green_at = MARGIN - 2;
    let dh = differences(1, green_at - 2 * RADIUS, green_at);
    let sh = low_pass(&dh, 1, green_at - RADIUS, green_at);
    let dv = differences(bw, green_at, green_at - 2 * RADIUS);
    let sv = low_pass(&dv, bw, green_at, green_at - RADIUS);
    // 2. and 3.: green
    let mut green = vec![0f32; n];
    for i in buf.inner(green_at, green_at) {
        if col[i] == 1 {
            green[i] = mos[i];
            continue;
        }
        let (xh, eh) = estimate(&dh, &sh, i, 1);
        let (xv, ev) = estimate(&dv, &sv, i, bw);
        let wh = if eh + ev > NO_ERROR { ev / (eh + ev) } else { 0.5 };
        green[i] = mos[i] + (wh * xh + (1.0 - wh) * xv) as f32;
    }
    // 4. red at blue sites and blue at red sites
    let mut opposite = vec![0f32; n];
    for i in buf.inner(MARGIN - 1, MARGIN - 1) {
        if col[i] != 1 {
            let d = |j: usize| green[j] - mos[j];
            opposite[i] = green[i] - (d(i - bw - 1) + d(i - bw + 1) + d(i + bw - 1) + d(i + bw + 1)) * 0.25;
        }
    }
    let mut out = Vec::with_capacity(tw * th);
    for (k, i) in buf.inner(MARGIN, MARGIN).enumerate() {
        let own = col[i];
        // the sample as the mosaic holds it, not the limited copy
        let sample = m.data[(y0 + k / tw) * m.w + x0 + k % tw];
        let mut p = [0.0, green[i], 0.0];
        if own == 1 {
            p[1] = sample;
            // the colour `c` at a neighbouring red or blue site: its sample or the diagonal estimate
            let at = |j: usize, c: u8| if col[j] == c { mos[j] } else { opposite[j] };
            for c in [0u8, 2] {
                let d = |j: usize| green[j] - at(j, c);
                p[c as usize] = mos[i] - (d(i - 1) + d(i + 1) + d(i - bw) + d(i + bw)) * 0.25;
            }
        } else {
            let own = usize::from(own.min(2));
            p[own] = sample;
            p[2 - own] = opposite[i];
        }
        out.push(p);
    }
    out
}
