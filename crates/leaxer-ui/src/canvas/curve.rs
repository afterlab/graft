//! Curve widget data: control points in 0..1 per channel, as the JSON a curve input holds
//! (`{"master": [[x, y], …], "r": …}`), picking and editing points, and the sampled curve a node
//! draws (monotone cubic through the points, so it never overshoots).

use serde_json::{Value as Json, json};

pub const CHANNELS: [&str; 4] = ["master", "r", "g", "b"];

pub type Points = Vec<[f32; 2]>;

/// The identity curve.
pub fn identity() -> Points {
    vec![[0.0, 0.0], [1.0, 1.0]]
}

/// The points of one channel in a curve constant (identity when absent or unreadable).
pub fn parse(text: &str, channel: &str) -> Points {
    let parsed: Option<Points> = serde_json::from_str::<Json>(text).ok().and_then(|j| {
        let list = j.get(channel)?.as_array()?;
        let mut points: Points = list
            .iter()
            .filter_map(|p| {
                let (x, y) = (p.get(0)?.as_f64()? as f32, p.get(1)?.as_f64()? as f32);
                (x.is_finite() && y.is_finite()).then(|| [x.clamp(0.0, 1.0), y.clamp(0.0, 1.0)])
            })
            .collect();
        points.sort_by(|a, b| a[0].total_cmp(&b[0]));
        (points.len() >= 2).then_some(points)
    });
    parsed.unwrap_or_else(identity)
}

/// The constant with `channel` replaced by `points` (the other channels are kept).
pub fn with_channel(text: &str, channel: &str, points: &Points) -> String {
    let mut all = match serde_json::from_str::<Json>(text) {
        Ok(Json::Object(o)) => Json::Object(o),
        _ => json!({}),
    };
    all[channel] = json!(points.iter().map(|p| [round(p[0]), round(p[1])]).collect::<Vec<_>>());
    all.to_string()
}

fn round(v: f32) -> f64 {
    (f64::from(v) * 1000.0).round() / 1000.0
}

/// The nearest point to `p` within `grab` (in 0..1 units), if any.
pub fn nearest(points: &Points, p: [f32; 2], grab: [f32; 2]) -> Option<usize> {
    points
        .iter()
        .enumerate()
        .map(|(i, q)| (i, ((q[0] - p[0]) / grab[0]).hypot((q[1] - p[1]) / grab[1])))
        .filter(|(_, d)| *d <= 1.0)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(i, _)| i)
}

/// Adds a point at `p`, keeping the points ordered by x; returns its index.
pub fn insert(points: &mut Points, p: [f32; 2]) -> usize {
    let at = points.iter().position(|q| q[0] > p[0]).unwrap_or(points.len());
    points.insert(at, [p[0].clamp(0.0, 1.0), p[1].clamp(0.0, 1.0)]);
    at
}

/// Moves a point; its x stays between its neighbours (the end points keep x 0 and 1).
pub fn move_to(points: &mut Points, i: usize, p: [f32; 2]) {
    let last = points.len() - 1;
    let x = if i == 0 {
        0.0
    } else if i == last {
        1.0
    } else {
        let eps = 0.005;
        p[0].clamp(points[i - 1][0] + eps, points[i + 1][0] - eps)
    };
    points[i] = [x, p[1].clamp(0.0, 1.0)];
}

/// Removes an inner point (the two end points stay).
pub fn remove(points: &mut Points, i: usize) -> bool {
    if i == 0 || i + 1 >= points.len() {
        return false;
    }
    points.remove(i);
    true
}

/// The curve sampled at `n` evenly spaced x values (monotone cubic Hermite through the points).
pub fn sample(points: &Points, n: usize) -> Vec<[f32; 2]> {
    let k = points.len();
    let dx: Vec<f32> = points.windows(2).map(|w| (w[1][0] - w[0][0]).max(f32::EPSILON)).collect();
    let slope: Vec<f32> = points.windows(2).zip(&dx).map(|(w, d)| (w[1][1] - w[0][1]) / d).collect();
    let mut m = vec![0.0f32; k];
    m[0] = slope[0];
    m[k - 1] = slope[k - 2];
    for i in 1..k - 1 {
        m[i] = if slope[i - 1] * slope[i] <= 0.0 { 0.0 } else { (slope[i - 1] + slope[i]) / 2.0 };
    }
    for i in 0..k - 1 {
        if slope[i] == 0.0 {
            m[i] = 0.0;
            m[i + 1] = 0.0;
        } else {
            let (a, b) = (m[i] / slope[i], m[i + 1] / slope[i]);
            let h = a.hypot(b);
            if h > 3.0 {
                m[i] = 3.0 * a / h * slope[i];
                m[i + 1] = 3.0 * b / h * slope[i];
            }
        }
    }
    (0..n)
        .map(|s| {
            let x = s as f32 / (n - 1) as f32;
            let i = points.windows(2).position(|w| x <= w[1][0]).unwrap_or(k - 2);
            let t = ((x - points[i][0]) / dx[i]).clamp(0.0, 1.0);
            let (t2, t3) = (t * t, t * t * t);
            let y = (2.0 * t3 - 3.0 * t2 + 1.0) * points[i][1]
                + (t3 - 2.0 * t2 + t) * dx[i] * m[i]
                + (-2.0 * t3 + 3.0 * t2) * points[i + 1][1]
                + (t3 - t2) * dx[i] * m[i + 1];
            [x, y.clamp(0.0, 1.0)]
        })
        .collect()
}
