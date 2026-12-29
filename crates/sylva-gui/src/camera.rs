// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! Orbit camera and the small amount of matrix algebra the viewer needs.
//!
//! The scene is z-up. All coordinates here are single precision and relative
//! to the scene origin (see `App::origin`), so that projected coordinates of
//! millions of metres keep their millimetres on the GPU.

/// Column-major 4x4 matrix: `m[col][row]`, as WGSL stores it.
pub type Mat4 = [[f32; 4]; 4];
pub type Vec3 = [f32; 3];

pub const IDENTITY: Mat4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

pub fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub fn scale(a: Vec3, s: f32) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

pub fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

pub fn normalize(a: Vec3) -> Vec3 {
    let n = dot(a, a).sqrt();
    if n > 0.0 {
        scale(a, 1.0 / n)
    } else {
        a
    }
}

pub fn mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut out = [[0.0f32; 4]; 4];
    for (c, col) in out.iter_mut().enumerate() {
        for (r, v) in col.iter_mut().enumerate() {
            *v = (0..4).map(|k| a[k][r] * b[c][k]).sum();
        }
    }
    out
}

/// Clip-space position `[x, y, z, w]` of a point.
pub fn project(m: &Mat4, p: Vec3) -> [f32; 4] {
    let mut out = [0.0f32; 4];
    for (r, v) in out.iter_mut().enumerate() {
        *v = m[0][r] * p[0] + m[1][r] * p[1] + m[2][r] * p[2] + m[3][r];
    }
    out
}

/// A camera that orbits a pivot: the usual point cloud viewer control.
#[derive(Debug, Clone, PartialEq)]
pub struct Camera {
    /// The point the camera looks at and turns about.
    pub target: Vec3,
    /// Heading of the eye about the pivot (radians, anticlockwise from +x).
    pub yaw: f32,
    /// Elevation of the eye above the horizontal (radians).
    pub pitch: f32,
    /// Distance from the eye to the pivot (m).
    pub distance: f32,
    /// Vertical field of view (radians), perspective only.
    pub fov: f32,
    /// Orthographic rather than perspective projection.
    pub ortho: bool,
}

impl Default for Camera {
    fn default() -> Self {
        Camera { target: [0.0; 3], yaw: -2.2, pitch: 0.5, distance: 50.0, fov: 45f32.to_radians(), ortho: false }
    }
}

/// What the renderer needs from a camera for one frame.
#[derive(Debug, Clone, Copy)]
pub struct View {
    pub view_proj: Mat4,
    pub near: f32,
    pub far: f32,
    pub ortho: bool,
}

const MAX_PITCH: f32 = 1.5533; // 89 degrees

impl Camera {
    /// Unit vector from the pivot to the eye.
    fn back(&self) -> Vec3 {
        let (sp, cp) = self.pitch.sin_cos();
        let (sy, cy) = self.yaw.sin_cos();
        [cp * cy, cp * sy, sp]
    }

    pub fn eye(&self) -> Vec3 {
        add(self.target, scale(self.back(), self.distance))
    }

    /// Camera axes in world space: `(right, up, forward)`.
    pub fn axes(&self) -> (Vec3, Vec3, Vec3) {
        let f = scale(self.back(), -1.0);
        let r = normalize(cross(f, [0.0, 0.0, 1.0]));
        let u = cross(r, f);
        (r, u, f)
    }

    /// Height of the view at the pivot (m): what one viewport height spans.
    pub fn span(&self) -> f32 {
        2.0 * self.distance * (self.fov * 0.5).tan()
    }

    pub fn view(&self, aspect: f32) -> View {
        let (r, u, f) = self.axes();
        let eye = self.eye();
        // World to camera: x right, y up, z towards the viewer.
        let view: Mat4 = [
            [r[0], u[0], -f[0], 0.0],
            [r[1], u[1], -f[1], 0.0],
            [r[2], u[2], -f[2], 0.0],
            [-dot(r, eye), -dot(u, eye), dot(f, eye), 1.0],
        ];
        let aspect = aspect.max(1e-3);
        let (near, far, proj): (f32, f32, Mat4);
        if self.ortho {
            // The eye sits `distance` back, so everything within `reach` of
            // the pivot along the view direction is kept.
            let reach = (self.distance * 20.0).max(1000.0);
            near = self.distance - reach;
            far = self.distance + reach;
            let h = self.span() * 0.5;
            let w = h * aspect;
            proj = [
                [1.0 / w, 0.0, 0.0, 0.0],
                [0.0, 1.0 / h, 0.0, 0.0],
                [0.0, 0.0, -1.0 / (far - near), 0.0],
                [0.0, 0.0, -near / (far - near), 1.0],
            ];
        } else {
            near = (self.distance * 0.005).max(0.005);
            far = near * 1.0e5;
            let t = 1.0 / (self.fov * 0.5).tan();
            proj = [
                [t / aspect, 0.0, 0.0, 0.0],
                [0.0, t, 0.0, 0.0],
                [0.0, 0.0, far / (near - far), -1.0],
                [0.0, 0.0, near * far / (near - far), 0.0],
            ];
        }
        View { view_proj: mul(&proj, &view), near, far, ortho: self.ortho }
    }

    /// Turn about the pivot by a drag of `(dx, dy)` pixels.
    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.008;
        self.pitch = (self.pitch + dy * 0.008).clamp(-MAX_PITCH, MAX_PITCH);
    }

    /// Slide the pivot in the view plane by a drag of `(dx, dy)` pixels in a viewport `height` pixels tall.
    pub fn pan(&mut self, dx: f32, dy: f32, height: f32) {
        let (r, u, _) = self.axes();
        let k = self.span() / height.max(1.0);
        self.target = add(self.target, add(scale(r, -dx * k), scale(u, dy * k)));
    }

    /// Scale the distance to the pivot; `factor` below 1 moves in.
    pub fn zoom(&mut self, factor: f32) {
        self.distance = (self.distance * factor).clamp(0.01, 1.0e7);
    }

    /// Frame a box given by its corners.
    pub fn fit(&mut self, min: Vec3, max: Vec3) {
        self.target = scale(add(min, max), 0.5);
        let radius = 0.5 * dot(sub(max, min), sub(max, min)).sqrt();
        self.distance = (radius / (self.fov * 0.5).tan()).max(0.5) * 1.1;
    }

    /// Stand at `at` and look level, towards `towards` where that is another place.
    pub fn stand_at(&mut self, at: Vec3, towards: Vec3) {
        let d = sub(towards, at);
        if d[0].hypot(d[1]) > 1e-3 {
            self.yaw = (-d[1]).atan2(-d[0]);
        }
        self.pitch = 0.0;
        self.ortho = false;
        // The pivot is held just before the eye, so that turning the view turns the head.
        self.distance = 0.5;
        self.target = sub(at, scale(self.back(), self.distance));
    }

    /// Look straight down, north up.
    pub fn top(&mut self) {
        self.yaw = -std::f32::consts::FRAC_PI_2;
        self.pitch = MAX_PITCH;
    }

    /// Look horizontally from the direction `yaw_deg` (0 = from +x, 270 = from -y, i.e. from the south).
    pub fn side(&mut self, yaw_deg: f32) {
        self.yaw = yaw_deg.to_radians();
        self.pitch = 0.0;
    }

    /// The line of sight through the pixel `at` of a viewport of `size`
    /// pixels (origin at the top left): a point on it and its direction, a
    /// unit vector away from the eye.
    pub fn ray(&self, at: [f32; 2], size: [f32; 2]) -> (Vec3, Vec3) {
        let (r, u, f) = self.axes();
        let (nx, ny) = (at[0] / size[0] * 2.0 - 1.0, 1.0 - at[1] / size[1] * 2.0);
        let half = (self.fov * 0.5).tan();
        let aspect = (size[0] / size[1]).max(1e-3);
        if self.ortho {
            let h = self.span() * 0.5;
            (add(self.eye(), add(scale(r, nx * h * aspect), scale(u, ny * h))), f)
        } else {
            (self.eye(), normalize(add(f, add(scale(r, nx * half * aspect), scale(u, ny * half)))))
        }
    }

    /// Where the line of sight through a pixel meets the horizontal plane at
    /// height `z`; None when it runs along the plane or meets it behind the eye.
    pub fn on_plane(&self, at: [f32; 2], size: [f32; 2], z: f32) -> Option<Vec3> {
        let (from, dir) = self.ray(at, size);
        if dir[2].abs() < 1e-4 {
            return None;
        }
        let t = (z - from[2]) / dir[2];
        // In orthographic the eye is only a place on the line of sight.
        (self.ortho || t > 0.0).then(|| add(from, scale(dir, t)))
    }

    /// Pixel position of a point in a viewport of `size` pixels with its
    /// origin at the top left, and its depth along the view direction;
    /// None for a point behind the eye.
    pub fn to_screen(&self, p: Vec3, size: [f32; 2]) -> Option<([f32; 2], f32)> {
        let v = self.view(size[0] / size[1]);
        let c = project(&v.view_proj, p);
        if c[3] <= 0.0 {
            return None;
        }
        Some(([(c[0] / c[3] * 0.5 + 0.5) * size[0], (0.5 - c[1] / c[3] * 0.5) * size[1]], c[3]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pivot_projects_to_the_centre() {
        for ortho in [false, true] {
            let cam = Camera { target: [10.0, -4.0, 3.0], ortho, ..Camera::default() };
            let (px, depth) = cam.to_screen(cam.target, [800.0, 600.0]).unwrap();
            assert!((px[0] - 400.0).abs() < 1e-2 && (px[1] - 300.0).abs() < 1e-2, "{px:?}");
            assert!(depth > 0.0);
        }
    }

    #[test]
    fn up_is_up_and_right_is_right() {
        let cam = Camera { yaw: -std::f32::consts::FRAC_PI_2, pitch: 0.0, ..Camera::default() };
        // Seen from the south: +x is to the right, +z is up the screen.
        let (o, _) = cam.to_screen([0.0, 0.0, 0.0], [800.0, 600.0]).unwrap();
        let (x, _) = cam.to_screen([1.0, 0.0, 0.0], [800.0, 600.0]).unwrap();
        let (z, _) = cam.to_screen([0.0, 0.0, 1.0], [800.0, 600.0]).unwrap();
        assert!(x[0] > o[0] && (x[1] - o[1]).abs() < 1e-3);
        assert!(z[1] < o[1] && (z[0] - o[0]).abs() < 1e-3);
    }

    #[test]
    fn depth_runs_from_near_to_far() {
        let cam = Camera::default();
        let v = cam.view(1.0);
        let (_, _, f) = cam.axes();
        let at = |d: f32| {
            let c = project(&v.view_proj, add(cam.eye(), scale(f, d)));
            c[2] / c[3]
        };
        assert!(at(v.near).abs() < 1e-4);
        assert!((at(v.far) - 1.0).abs() < 1e-3);
        assert!(at(cam.distance) > 0.0 && at(cam.distance) < 1.0);
    }

    #[test]
    fn a_line_of_sight_passes_through_its_pixel() {
        let size = [800.0, 500.0];
        for ortho in [false, true] {
            let cam = Camera { target: [3.0, -2.0, 1.0], yaw: 0.7, pitch: 0.6, distance: 40.0, ortho, ..Default::default() };
            for at in [[400.0, 250.0], [10.0, 20.0], [790.0, 480.0], [123.0, 456.0]] {
                let (from, dir) = cam.ray(at, size);
                assert!((dot(dir, dir) - 1.0).abs() < 1e-5);
                for t in [5.0, 40.0, 90.0] {
                    let (px, _) = cam.to_screen(add(from, scale(dir, t)), size).expect("the point is in front of the eye");
                    assert!((px[0] - at[0]).abs() < 0.05 && (px[1] - at[1]).abs() < 0.05, "ortho {ortho}: {at:?} came back as {px:?}");
                }
                // And it meets the ground where the pixel shows it.
                let hit = cam.on_plane(at, size, 0.0).expect("the view looks down");
                assert!(hit[2].abs() < 1e-3);
                let (px, _) = cam.to_screen(hit, size).unwrap();
                assert!((px[0] - at[0]).abs() < 0.05 && (px[1] - at[1]).abs() < 0.05);
            }
        }
        // A level view never meets the ground.
        let level = Camera { pitch: 0.0, ..Default::default() };
        assert!(level.on_plane([400.0, 250.0], size, 0.0).is_none());
    }

    #[test]
    fn fit_frames_the_box() {
        let mut cam = Camera::default();
        cam.fit([0.0, 0.0, 0.0], [40.0, 40.0, 30.0]);
        for corner in [[0.0, 0.0, 0.0], [40.0, 40.0, 30.0], [40.0, 0.0, 30.0], [0.0, 40.0, 0.0]] {
            let (px, _) = cam.to_screen(corner, [600.0, 600.0]).unwrap();
            assert!(px[0] >= 0.0 && px[0] <= 600.0 && px[1] >= 0.0 && px[1] <= 600.0, "{px:?}");
        }
    }
}
