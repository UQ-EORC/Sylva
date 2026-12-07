// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! Colour ramps for continuous values and distinct colours for labels.

/// A colour ramp over 0..1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ramp {
    Viridis,
    Magma,
    Spectrum,
    Terrain,
    Greys,
}

impl Ramp {
    pub const ALL: [Ramp; 5] = [Ramp::Viridis, Ramp::Magma, Ramp::Spectrum, Ramp::Terrain, Ramp::Greys];

    pub fn name(self) -> &'static str {
        match self {
            Ramp::Viridis => "Viridis",
            Ramp::Magma => "Magma",
            Ramp::Spectrum => "Spectrum",
            Ramp::Terrain => "Terrain",
            Ramp::Greys => "Greys",
        }
    }

    /// Evenly spaced anchor colours, joined by straight lines.
    fn anchors(self) -> &'static [[u8; 3]] {
        match self {
            Ramp::Viridis => &[[68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142], [31, 158, 137], [53, 183, 121], [109, 205, 89], [180, 222, 44], [253, 231, 37]],
            Ramp::Magma => &[[0, 0, 4], [28, 16, 68], [79, 18, 123], [129, 37, 129], [181, 54, 122], [229, 80, 100], [251, 135, 97], [254, 194, 135], [252, 253, 191]],
            Ramp::Spectrum => &[[38, 64, 170], [40, 140, 200], [60, 185, 150], [150, 205, 80], [235, 215, 60], [240, 150, 45], [205, 55, 40]],
            Ramp::Terrain => &[[70, 50, 35], [125, 95, 55], [150, 150, 70], [90, 160, 70], [50, 130, 60], [160, 200, 110], [240, 240, 200]],
            Ramp::Greys => &[[25, 25, 25], [240, 240, 240]],
        }
    }

    /// Colour at `t`, clamped to 0..1.
    pub fn sample(self, t: f64) -> [u8; 3] {
        let a = self.anchors();
        let x = t.clamp(0.0, 1.0) * (a.len() - 1) as f64;
        let i = (x.floor() as usize).min(a.len() - 2);
        let f = x - i as f64;
        let mut out = [0u8; 3];
        for (k, v) in out.iter_mut().enumerate() {
            *v = (a[i][k] as f64 + (a[i + 1][k] as f64 - a[i][k] as f64) * f).round() as u8;
        }
        out
    }
}

/// The colour of points with no value (NaN) or no label.
pub const NO_VALUE: [u8; 3] = [110, 110, 110];

/// A distinct colour for a label. Labels at or below zero mean "none" and are
/// grey; the rest step round the hue circle by the golden angle, so that
/// consecutive labels differ strongly, with brightness varied as well.
pub fn label(id: i64) -> [u8; 3] {
    if id <= 0 {
        return NO_VALUE;
    }
    let k = id as f64;
    let hue = (k * 0.618_033_988_749_895).fract();
    let value = 0.70 + 0.30 * ((k * 0.381_966).fract());
    let saturation = 0.55 + 0.35 * ((k * 0.754_877).fract());
    hsv(hue, saturation, value)
}

fn hsv(h: f64, s: f64, v: f64) -> [u8; 3] {
    let i = (h * 6.0).floor();
    let f = h * 6.0 - i;
    let (p, q, t) = (v * (1.0 - s), v * (1.0 - f * s), v * (1.0 - (1.0 - f) * s));
    let (r, g, b) = match i as i64 % 6 {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    };
    [(r * 255.0).round() as u8, (g * 255.0).round() as u8, (b * 255.0).round() as u8]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ramps_start_and_end_on_their_anchors() {
        for ramp in Ramp::ALL {
            let a = ramp.anchors();
            assert_eq!(ramp.sample(0.0), a[0]);
            assert_eq!(ramp.sample(1.0), a[a.len() - 1]);
            assert_eq!(ramp.sample(-3.0), a[0]);
            assert_eq!(ramp.sample(f64::INFINITY), a[a.len() - 1]);
        }
    }

    #[test]
    fn labels_are_distinct_and_unlabelled_is_grey() {
        assert_eq!(label(0), NO_VALUE);
        assert_eq!(label(-1), NO_VALUE);
        for i in 1..200 {
            let (a, b) = (label(i), label(i + 1));
            let d: i32 = (0..3).map(|k| (a[k] as i32 - b[k] as i32).abs()).sum();
            assert!(d > 60, "labels {i} and {} are too alike: {a:?} {b:?}", i + 1);
        }
    }
}
