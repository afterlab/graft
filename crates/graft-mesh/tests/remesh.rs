//! Remeshing small shapes of our own: quads only, near the target, without holes, creases and boundaries kept, the
//! same on every system, close to what the C++ release makes of the same shapes.

use graft_mesh::bvh::Bvh;
use graft_mesh::vec::V3;
use graft_mesh::{Output, PolyMesh, Remeshed, Settings, Stop, Target, Watch, load, remesh, write};
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

type Shape = (Vec<V3>, Vec<[u32; 3]>);

/// `n` x `n` squares on each side of a cube; `round` puts the points on the unit sphere.
fn cube(n: usize, round: bool) -> Shape {
    let (mut points, mut faces, mut seen) = (Vec::new(), Vec::new(), HashMap::new());
    for axis in 0..3 {
        for side in [-1.0f32, 1.0] {
            let mut corner = |a: usize, b: usize| {
                let at = |x: usize| {
                    let t = x as f32 / n as f32 * 2.0 - 1.0;
                    if round {
                        libm::tanf(t * std::f32::consts::FRAC_PI_4)
                    } else {
                        t
                    }
                };
                let mut p = [0.0; 3];
                p[axis] = side;
                p[(axis + 1) % 3] = at(a);
                p[(axis + 2) % 3] = at(b) * side;
                let key = p.map(|x| (x * 1e5).round() as i32);
                let p: V3 = p.into();
                *seen.entry(key).or_insert_with(|| {
                    points.push(if round { p.unit() } else { p });
                    points.len() as u32 - 1
                })
            };
            for i in 0..n {
                for j in 0..n {
                    let [a, b, c, d] = [
                        corner(i, j),
                        corner(i + 1, j),
                        corner(i + 1, j + 1),
                        corner(i, j + 1),
                    ];
                    faces.extend([[a, b, c], [a, c, d]]);
                }
            }
        }
    }
    (points, faces)
}

/// A grid of `n` x `m` points, closed into a ring in the directions asked for.
fn grid(n: usize, m: usize, wrap: bool, at: impl Fn(f32, f32) -> V3) -> Shape {
    let mut points = Vec::new();
    for i in 0..n {
        for j in 0..m {
            let last = if wrap { (n, m) } else { (n - 1, m - 1) };
            points.push(at(i as f32 / last.0 as f32, j as f32 / last.1 as f32));
        }
    }
    let end = if wrap { (n, m) } else { (n - 1, m - 1) };
    let mut faces = Vec::new();
    for i in 0..end.0 {
        for j in 0..end.1 {
            let id = |i: usize, j: usize| ((i % n) * m + j % m) as u32;
            let [a, b, c, d] = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
            faces.extend([[a, d, c], [a, c, b]]);
        }
    }
    (points, faces)
}

fn torus() -> Shape {
    const TURN: f32 = std::f32::consts::TAU;
    grid(120, 48, true, |u, v| {
        let r = 1.0 + 0.35 * libm::cosf(v * TURN);
        V3(
            r * libm::cosf(u * TURN),
            0.35 * libm::sinf(v * TURN),
            r * libm::sinf(u * TURN),
        )
    })
}

/// A wavy square sheet from -1 to 1 in x and z.
fn sheet() -> Shape {
    grid(51, 51, false, |u, v| {
        V3(
            v * 2.0 - 1.0,
            0.2 * libm::sinf(3.0 * v) * libm::cosf(4.0 * u),
            u * 2.0 - 1.0,
        )
    })
}

fn run(shape: &Shape, settings: &Settings) -> Remeshed {
    let watch = Watch {
        cancelled: &|| false,
        progress: &|_, _| {},
    };
    remesh(&shape.0, &shape.1, settings, &watch).unwrap()
}

fn asked(output: Output, faces: u32) -> Settings {
    Settings {
        output,
        target: Target::Faces(faces),
        deterministic: true,
        ..Settings::default()
    }
}

/// The sides of faces that no other face continues; a side two faces share the same way fails.
fn open_edges(m: &PolyMesh) -> Vec<(u32, u32)> {
    let mut all = HashSet::new();
    for e in m.faces.edges() {
        assert!(all.insert(e), "two faces run along {e:?} the same way");
    }
    let mut open: Vec<_> = all
        .iter()
        .copied()
        .filter(|&(a, b)| !all.contains(&(b, a)))
        .collect();
    open.sort_unstable();
    open
}

/// The greatest distance from the vertices and face middles of each surface to the other one.
fn apart(a: &Shape, m: &PolyMesh) -> f32 {
    let b: Shape = (m.vertices.clone(), m.triangles().0);
    let one = |from: &Shape, to: &Shape| {
        let tree = Bvh::new(&to.0, &to.1);
        let middles = from.1.iter().map(|f| {
            let [a, b, c] = f.map(|i| from.0[i as usize]);
            (a + b + c) / 3.0
        });
        let all = from.0.iter().copied().chain(middles);
        all.map(|p| tree.nearest(p).unwrap().distance2.sqrt())
            .fold(0.0, f32::max)
    };
    one(a, &b).max(one(&b, a))
}

/// Faces and turning points the C++ release (7b316086, batch mode, deterministic, the same shapes and settings)
/// gives: ours stay close to them, and as close to the input.
#[test]
fn closed_shapes_come_out_whole_and_near_the_target() {
    let shapes = [
        (
            "sphere",
            cube(24, true),
            None,
            [(2076, 8), (2038, 8), (2064, 12)],
        ),
        ("torus", torus(), None, [(2016, 0), (1954, 0), (2000, 22)]),
        (
            "cube",
            cube(20, false),
            Some(30.0),
            [(1944, 8), (1959, 8), (1992, 10)],
        ),
    ];
    for (name, shape, crease_angle, release) in shapes {
        for (output, (faces, turns)) in [Output::Quads, Output::QuadDominant, Output::Triangles]
            .into_iter()
            .zip(release)
        {
            let out = run(
                &shape,
                &Settings {
                    crease_angle,
                    ..asked(output, 2000)
                },
            );
            let m = &out.mesh;
            let what = format!(
                "{name} {output:?}: {} faces, {} singularities",
                m.faces.len(),
                out.singularities
            );
            assert_eq!(open_edges(m), [], "{what}");
            assert!(m.faces.len().abs_diff(2000) < 160, "{what}");
            assert!(
                m.faces.len().abs_diff(faces) < 100,
                "{what}, the release {faces}"
            );
            assert!(
                out.singularities.abs_diff(turns) <= 6,
                "{what}, the release {turns}"
            );
            match output {
                Output::Quads => assert_eq!(m.with_corners(4), m.faces.len(), "{what}"),
                Output::QuadDominant => {
                    assert!(m.with_corners(4) * 100 > m.faces.len() * 92, "{what}")
                }
                Output::Triangles => assert_eq!(m.with_corners(3), m.faces.len(), "{what}"),
            }
            // A closed surface around no (sphere, cube) or one hole (torus): V - E + F.
            let euler =
                m.vertices.len() as i64 - m.faces.corners.len() as i64 / 2 + m.faces.len() as i64;
            assert_eq!(euler, if name == "torus" { 0 } else { 2 }, "{what}");
            let far = apart(&shape, m);
            assert!(
                far < out.edge_length * 0.35,
                "{what}: {far} apart, edges {}",
                out.edge_length
            );
            // The faces look outwards, as the input's.
            let volume: f32 = m
                .triangles()
                .0
                .iter()
                .map(|t| {
                    let [a, b, c] = t.map(|i| m.vertices[i as usize]);
                    a.dot(b.cross(c)) / 6.0
                })
                .sum();
            assert!(volume > 1.0, "{what}: volume {volume}");
        }
    }
}

/// The target may be a vertex count, a face count, an edge length, or a sixteenth of the input's vertices.
#[test]
fn every_kind_of_target_is_met() {
    let shape = cube(24, true);
    let with = |output, target| {
        run(
            &shape,
            &Settings {
                target,
                ..asked(output, 1)
            },
        )
        .mesh
    };
    let near =
        |n: usize, want: usize| assert!(n.abs_diff(want) * 10 < want.max(100), "{n} for {want}");
    near(
        with(Output::Quads, Target::Vertices(1500)).vertices.len(),
        1500,
    );
    near(
        with(Output::Triangles, Target::Vertices(800))
            .vertices
            .len(),
        800,
    );
    near(
        with(Output::Triangles, Target::Faces(1600)).faces.len(),
        1600,
    );
    near(
        with(Output::Quads, Target::Auto).vertices.len(),
        shape.0.len() / 16,
    );
    for output in [Output::Quads, Output::QuadDominant, Output::Triangles] {
        let m = with(output, Target::EdgeLength(0.1));
        let edges: Vec<f32> = m
            .faces
            .edges()
            .map(|(a, b)| (m.vertices[a as usize] - m.vertices[b as usize]).norm())
            .collect();
        let mean = edges.iter().sum::<f32>() / edges.len() as f32;
        assert!((mean - 0.1).abs() < 0.01, "{output:?}: {mean}");
    }
    let watch = Watch {
        cancelled: &|| false,
        progress: &|_, _| {},
    };
    for target in [
        Target::EdgeLength(1e-6),
        Target::EdgeLength(0.0),
        Target::Faces(0),
    ] {
        let r = remesh(
            &shape.0,
            &shape.1,
            &Settings {
                target,
                ..Settings::default()
            },
            &watch,
        );
        assert!(matches!(r, Err(Stop::Invalid(_))), "{target:?}");
    }
}

/// With a crease angle the cube's twelve edges are edges of the output; without one they are rounded.
#[test]
fn creases_stay_sharp() {
    let shape = cube(20, false);
    let on_edges = |crease_angle| {
        let m = run(
            &shape,
            &Settings {
                crease_angle,
                ..asked(Output::Quads, 2000)
            },
        )
        .mesh;
        let sharp = |v: &V3| {
            v.array()
                .iter()
                .filter(|x| (x.abs() - 1.0).abs() < 0.004)
                .count()
                >= 2
        };
        let marks: Vec<bool> = m.vertices.iter().map(sharp).collect();
        // Edges of the output that run along an edge of the cube.
        let along = m
            .faces
            .edges()
            .filter(|&(a, b)| a < b && marks[a as usize] && marks[b as usize]);
        along
            .map(|(a, b)| (m.vertices[a as usize] - m.vertices[b as usize]).norm())
            .sum::<f32>()
    };
    let (kept, rounded) = (on_edges(Some(30.0)), on_edges(None));
    assert!(kept > 0.93 * 24.0, "{kept} of 24");
    assert!(rounded < 0.5 * 24.0, "{rounded} of 24");
}

/// Aligned to boundaries, the sheet's outline is the output's outline.
#[test]
fn boundaries_are_kept() {
    let shape = sheet();
    for output in [Output::Quads, Output::QuadDominant, Output::Triangles] {
        let out = run(
            &shape,
            &Settings {
                align_to_boundaries: true,
                ..asked(output, 2000)
            },
        );
        let m = &out.mesh;
        let open = open_edges(m);
        let length: f32 = open
            .iter()
            .map(|&(a, b)| (m.vertices[a as usize] - m.vertices[b as usize]).norm())
            .sum();
        let ends: HashMap<u32, u32> = open.iter().copied().collect();
        assert_eq!(ends.len(), open.len(), "the outline meets itself");
        let (start, mut at, mut steps) = (open[0].0, open[0].1, 1);
        while at != start {
            at = ends[&at];
            steps += 1;
        }
        assert_eq!(steps, open.len(), "one outline, no holes");
        assert!(
            (8.0..8.8).contains(&length),
            "{output:?}: the outline is {length} long"
        );
        // In a triangle lattice a turning point at the outline can leave out one triangle of the first row, in the
        // release too.
        let (most, few) = if output == Output::Triangles {
            (1.0, 4)
        } else {
            (0.25, 0)
        };
        let off = open.iter().map(|&(a, _)| {
            let V3(x, _, z) = m.vertices[a as usize];
            (x.abs().max(z.abs()) - 1.0).abs() / out.edge_length
        });
        let off: Vec<f32> = off.collect();
        assert!(off.iter().all(|&o| o < most), "{output:?}: {off:?}");
        assert!(
            off.iter().filter(|&&o| o > 0.25).count() <= few,
            "{output:?}: {off:?}"
        );
    }
}

fn digest(m: &PolyMesh) -> u64 {
    let bits = m.vertices.iter().flat_map(|v| v.array()).map(f32::to_bits);
    let all = bits
        .chain(m.faces.corners.iter().copied())
        .chain(m.faces.starts.iter().copied());
    // FNV-1a.
    all.fold(0xcbf2_9ce4_8422_2325, |h, x| {
        (h ^ u64::from(x)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// In deterministic mode the output has the same bits with any number of threads, and on Linux and Windows: these
/// numbers are checked on both.
#[test]
fn deterministic_mode_gives_the_same_bits_everywhere() {
    let shape = torus();
    let mut found = Vec::new();
    for (output, intrinsic, crease_angle) in [
        (Output::Quads, false, None),
        (Output::QuadDominant, true, Some(20.0)),
        (Output::Triangles, false, None),
    ] {
        let settings = Settings {
            intrinsic,
            crease_angle,
            ..asked(output, 1500)
        };
        let with = |threads| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| digest(&run(&shape, &settings).mesh))
        };
        let one = with(1);
        assert_eq!(one, with(7), "{output:?}");
        found.push(one);
    }
    assert_eq!(
        found,
        [
            8992441904702653669,
            11660380426702200352,
            9988348945277128747
        ]
    );
    // Another seed is another start.
    let settings = Settings {
        seed: 5,
        ..asked(Output::Quads, 1500)
    };
    assert_ne!(digest(&run(&shape, &settings).mesh), found[0]);
}

/// Without deterministic mode, and compared along the surface, the output is as whole.
#[test]
fn the_other_ways_are_as_whole() {
    for (deterministic, intrinsic, smooth_iterations) in
        [(false, false, 2), (true, true, 2), (false, true, 0)]
    {
        for output in [Output::Quads, Output::Triangles] {
            let shape = cube(24, true);
            let out = run(
                &shape,
                &Settings {
                    deterministic,
                    intrinsic,
                    smooth_iterations,
                    ..asked(output, 2000)
                },
            );
            assert_eq!(open_edges(&out.mesh), []);
            // Along the surface the lattice is a little denser, in the release too (2286 quads, 2098 triangles).
            assert!(
                out.mesh.faces.len().abs_diff(2000) < 320,
                "{}",
                out.mesh.faces.len()
            );
            assert!(apart(&shape, &out.mesh) < out.edge_length * 0.35);
        }
    }
}

/// A mesh as models make them: every face with corners of its own, a small ball beside the big one, a speck, two
/// cubes that share an edge. Each piece is remeshed and closed; only the speck goes.
#[test]
fn a_model_of_several_pieces_is_remeshed_whole() {
    let (mut points, mut faces) = (Vec::new(), Vec::new());
    let mut add = |shape: Shape, size: f32, at: V3| {
        for f in &shape.1 {
            let base = points.len() as u32;
            points.extend(f.map(|i| shape.0[i as usize] * size + at));
            faces.push([base, base + 1, base + 2]);
        }
    };
    add(cube(16, true), 1.0, V3::ZERO);
    add(cube(6, true), 0.04, V3(1.5, 0.0, 0.0));
    add(cube(2, true), 0.0005, V3(0.0, 2.0, 0.0));
    add(cube(6, false), 0.3, V3(0.0, 0.0, 3.0));
    add(cube(6, false), 0.3, V3(0.6, 0.6, 3.0));
    let out = run(
        &(points, faces),
        &Settings {
            crease_angle: Some(30.0),
            ..asked(Output::Quads, 1000)
        },
    );
    assert_eq!(
        (
            out.pieces,
            out.cleaned.small_pieces,
            out.cleaned.crowded_edges
        ),
        (4, 1, 6)
    );
    let m = &out.mesh;
    assert_eq!(open_edges(m), []);
    let inside = |c: V3, r: f32| m.vertices.iter().filter(|&&v| (v - c).norm() < r).count();
    assert!(
        inside(V3(1.5, 0.0, 0.0), 0.06) >= 24,
        "the small ball is there"
    );
    assert_eq!(inside(V3(0.0, 2.0, 0.0), 0.1), 0, "the speck is not");
    let top = m.vertices.iter().fold(V3::ZERO, |a, &b| a.max(b));
    assert!((top - V3(1.54, 1.0, 3.3)).norm() < 0.05, "{top:?}");
}

/// Rods far thinner than the faces asked for keep their shape instead of vanishing; a thicker one is remeshed. All stay
/// closed.
#[test]
fn thin_parts_are_not_lost() {
    let rod = |radius: f32, at: f32| -> Shape {
        const N: usize = 12;
        let ring = |z: f32| {
            (0..N).map(move |i| {
                let a = i as f32 / N as f32 * std::f32::consts::TAU;
                V3(at + radius * libm::cosf(a), radius * libm::sinf(a), z)
            })
        };
        let n = N as u32;
        let mut faces: Vec<[u32; 3]> = (0..n)
            .flat_map(|i| {
                let j = (i + 1) % n;
                [[i, j, j + n], [i, j + n, i + n]]
            })
            .collect();
        faces.extend((1..n - 1).flat_map(|i| [[0, i + 1, i], [n, n + i, n + i + 1]]));
        (ring(0.0).chain(ring(1.0)).collect(), faces)
    };
    let (mut points, mut faces) = (Vec::new(), Vec::new());
    for (p, f) in [rod(0.0005, 0.0), rod(0.001, 0.5), rod(0.05, 1.0)] {
        let base = points.len() as u32;
        points.extend(p);
        faces.extend(f.iter().map(|t| t.map(|i| i + base)));
    }
    let shape = (points, faces);
    for output in [Output::Quads, Output::Triangles] {
        let target = Target::EdgeLength(0.02);
        let out = run(
            &shape,
            &Settings {
                target,
                ..asked(output, 1)
            },
        );
        assert_eq!((out.pieces, out.kept), (3, 2), "{output:?}");
        assert_eq!(open_edges(&out.mesh), [], "{output:?}");
        assert!(apart(&shape, &out.mesh) < 0.03, "{output:?}");
        if output == Output::Quads {
            assert_eq!(out.mesh.with_corners(4), out.mesh.faces.len());
        }
    }
}

/// Progress only grows and ends at 1, and Cancel ends the run at the next step.
#[test]
fn it_tells_how_far_it_is_and_stops() {
    let shape = cube(24, true);
    let seen = Mutex::new(Vec::new());
    let watch = Watch {
        cancelled: &|| false,
        progress: &|x, what| seen.lock().unwrap().push((x, what.to_owned())),
    };
    remesh(&shape.0, &shape.1, &asked(Output::Quads, 2000), &watch).unwrap();
    let seen = seen.into_inner().unwrap();
    assert!(seen.is_sorted_by(|a, b| a.0 <= b.0) && seen.last().unwrap().0 == 1.0);
    for what in [
        "cleaning up",
        "directions",
        "positions",
        "faces",
        "smoothing",
    ] {
        assert!(seen.iter().any(|s| s.1 == what), "{what}");
    }
    let steps = AtomicUsize::new(0);
    let watch = Watch {
        cancelled: &|| steps.load(Ordering::Relaxed) >= 5,
        progress: &|_, _| {
            steps.fetch_add(1, Ordering::Relaxed);
        },
    };
    assert_eq!(
        remesh(&shape.0, &shape.1, &Settings::default(), &watch).unwrap_err(),
        Stop::Cancelled
    );
    assert!(steps.load(Ordering::Relaxed) < 8);
}

/// Both files keep the faces as polygons, and a PLY of the same mesh reads the same in every encoding.
#[test]
fn files_keep_the_polygons() {
    let dir = std::env::temp_dir().join(format!("graft-remesh-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut m = run(&cube(24, true), &asked(Output::QuadDominant, 300)).mesh;
    m.colors = m
        .vertices
        .iter()
        .map(|v| [v.0 * 0.5 + 0.5, 0.25, 0.0, 1.0])
        .collect();
    let edges = m.faces.edges().filter(|(a, b)| a < b).count();
    let polygons = m.faces.iter().filter(|f| f.len() > 3).count();
    let text = write::obj(&m, "ball");
    std::fs::write(dir.join("ball.obj"), &text).unwrap();
    std::fs::write(dir.join("ball.glb"), write::glb(&m, "ball")).unwrap();
    assert_eq!(
        text.lines().filter(|l| l.starts_with("f ")).count(),
        m.faces.len()
    );

    let head = |format: &str| {
        format!(
            "ply\nformat {format} 1.0\ncomment ours\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\n\
             property uchar red\nproperty uchar green\nproperty uchar blue\nelement face {}\nproperty uchar flags\n\
             property list uchar int vertex_indices\nend_header\n",
            m.vertices.len(),
            m.faces.len()
        )
    };
    let byte = |c: f32| (c * 255.0).round() as u8;
    let mut ascii = head("ascii");
    let (mut little, mut big) = (
        head("binary_little_endian").into_bytes(),
        head("binary_big_endian").into_bytes(),
    );
    for (v, c) in m.vertices.iter().zip(&m.colors) {
        let rgb = [byte(c[0]), byte(c[1]), byte(c[2])];
        ascii += &format!("{} {} {} {} {} {}\n", v.0, v.1, v.2, rgb[0], rgb[1], rgb[2]);
        little.extend(v.array().iter().flat_map(|x| x.to_le_bytes()).chain(rgb));
        big.extend(v.array().iter().flat_map(|x| x.to_be_bytes()).chain(rgb));
    }
    for f in m.faces.iter() {
        ascii += &format!(
            "0 {} {}\n",
            f.len(),
            f.iter().map(u32::to_string).collect::<Vec<_>>().join(" ")
        );
        little.extend(
            [0, f.len() as u8]
                .into_iter()
                .chain(f.iter().flat_map(|i| i.to_le_bytes())),
        );
        big.extend(
            [0, f.len() as u8]
                .into_iter()
                .chain(f.iter().flat_map(|i| i.to_be_bytes())),
        );
    }
    for (name, bytes) in [
        ("ascii.ply", ascii.into_bytes()),
        ("little.ply", little.clone()),
        ("big.ply", big),
    ] {
        std::fs::write(dir.join(name), bytes).unwrap();
    }
    for name in ["ball.obj", "ball.glb", "ascii.ply", "little.ply", "big.ply"] {
        let read = load::load(&dir.join(name), "").unwrap();
        assert_eq!(
            (read.positions.len(), read.polygons),
            (m.vertices.len(), polygons),
            "{name}"
        );
        assert_eq!(
            read.edges().len(),
            edges,
            "{name}: the wireframe has the polygons' own edges"
        );
        assert_eq!(read.positions[7], m.vertices[7].array(), "{name}");
        assert_eq!(read.colors.len(), m.vertices.len(), "{name}");
        if !name.ends_with("ply") {
            assert!((read.colors[7][0] - m.colors[7][0]).abs() < 1e-3, "{name}");
        }
    }
    std::fs::write(dir.join("cut.ply"), &little[..little.len() - 5]).unwrap();
    assert!(
        load::load(&dir.join("cut.ply"), "")
            .err()
            .unwrap()
            .contains("damaged")
    );
    std::fs::write(
        dir.join("cloud.ply"),
        "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nend_header\n1\n",
    )
    .unwrap();
    assert!(
        load::load(&dir.join("cloud.ply"), "")
            .err()
            .unwrap()
            .contains("point cloud")
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A PLY that states more rows than it can hold is refused at once, also when a row holds nothing at all.
#[test]
fn a_ply_with_impossible_counts_is_refused_at_once() {
    let dir = std::env::temp_dir().join(format!("graft-ply-counts-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let start = std::time::Instant::now();
    let xyz = "property float x\nproperty float y\nproperty float z\n";
    let list = "property list uchar int vertex_indices\n";
    for format in ["ascii", "binary_little_endian"] {
        for (elements, says) in [
            ("element vertex 900000000000\n".to_owned(), "damaged"),
            (format!("element vertex 900000000000\n{xyz}"), "damaged"),
            (
                format!("element vertex 0\n{xyz}element face 900000000000\n{list}"),
                "damaged",
            ),
            // Rows of nothing before and after what counts are passed over.
            (
                format!(
                    "element other 900000000000\nelement vertex 0\n{xyz}element face 900000000000\n"
                ),
                "no triangles",
            ),
        ] {
            let path = dir.join("count.ply");
            let text = format!("ply\nformat {format} 1.0\n{elements}end_header\n1 2 3\n");
            std::fs::write(&path, text).unwrap();
            let why = load::load(&path, "").err().unwrap();
            assert!(why.contains(says), "{format}, {elements}: {why}");
        }
    }
    assert!(start.elapsed().as_secs() < 5);
    std::fs::remove_dir_all(&dir).unwrap();
}
