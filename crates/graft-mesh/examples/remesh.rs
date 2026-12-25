//! Remeshes a file from the command line and says what came out:
//! `cargo run -p graft-mesh --example remesh -- in.glb out.obj [quads|quad-dominant|triangles] [faces]
//! [crease=30] [boundaries] [intrinsic] [deterministic] [smooth=2] [colours] [area=0.00001]` (`.glb` writes a GLB); `against=other.obj`
//! says the same of another remesher's output for that input.

use graft_mesh::bvh::Bvh;
use graft_mesh::clean::{NONE, Piece, clean};
use graft_mesh::{Output, PolyMesh, Settings, Target, Watch, load, remesh, vec::V3, write};
use std::path::Path;

fn fan(m: &PolyMesh) -> Vec<[u32; 3]> {
    m.triangles().0
}

/// The mean and the greatest distance from points of one surface to the other.
fn distance(from: (&[V3], &[[u32; 3]]), to: (&[V3], &[[u32; 3]])) -> (f32, f32) {
    let tree = Bvh::new(to.0, to.1);
    let (mut sum, mut most, mut n) = (0.0f64, 0.0f32, 0u32);
    let centres = from.1.iter().map(|f| {
        let [a, b, c] = f.map(|i| from.0[i as usize]);
        (a + b + c) / 3.0
    });
    for p in from.0.iter().copied().chain(centres) {
        let d = tree.nearest(p).map_or(0.0, |x| x.distance2.sqrt());
        sum += f64::from(d);
        most = most.max(d);
        n += 1;
    }
    ((sum / f64::from(n.max(1))) as f32, most)
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [input, output, rest @ ..] = &args[..] else {
        return Err("remesh <in> <out> [options]".into());
    };
    let mut settings = Settings::default();
    let mut colours = false;
    let mut against = None;
    for a in rest {
        let (key, value) = a.split_once('=').unwrap_or((a, ""));
        let number = || value.parse::<f32>().map_err(|e| format!("{a}: {e}"));
        match key {
            "quads" => settings.output = Output::Quads,
            "quad-dominant" => settings.output = Output::QuadDominant,
            "triangles" => settings.output = Output::Triangles,
            "crease" => settings.crease_angle = Some(number()?),
            "smooth" => settings.smooth_iterations = number()? as u32,
            "area" => settings.min_piece_area = number()?,
            "edge" => settings.target = Target::EdgeLength(number()?),
            "seed" => settings.seed = number()? as u64,
            "boundaries" => settings.align_to_boundaries = true,
            "intrinsic" => settings.intrinsic = true,
            "deterministic" => settings.deterministic = true,
            "colours" => colours = true,
            "against" => against = Some(value.to_owned()),
            n => settings.target = Target::Faces(n.parse().map_err(|_| format!("what is {a}?"))?),
        }
    }
    let source = load::load(Path::new(input), "")?;
    let vertices: Vec<V3> = source.positions.iter().map(|&p| p.into()).collect();
    let start = std::time::Instant::now();
    let watch = Watch {
        cancelled: &|| false,
        progress: &|_, _| {},
    };
    let mut out =
        remesh(&vertices, &source.triangles, &settings, &watch).map_err(|e| format!("{e:?}"))?;
    let took = start.elapsed();
    if colours {
        graft_mesh::remesh::carry_colours(&source, &mut out.mesh);
    }
    let m = &out.mesh;
    let bytes = if output.ends_with(".glb") {
        write::glb(m, "remesh")
    } else {
        write::obj(m, "remesh").into_bytes()
    };
    std::fs::write(output, bytes).map_err(|e| e.to_string())?;
    let edges: std::collections::HashSet<(u32, u32)> = m.faces.edges().collect();
    let open = edges
        .iter()
        .filter(|&&(a, b)| !edges.contains(&(b, a)))
        .count();
    let radius = source.radius * 2.0;
    if let Some(path) = against {
        let other = load::load(Path::new(&path), "")?;
        let v: Vec<V3> = other.positions.iter().map(|&p| p.into()).collect();
        let (pieces, _) = clean(&v, &other.triangles, 0.0);
        let mut whole = Piece::default();
        for p in pieces {
            let base = whole.vertices.len() as u32;
            whole.vertices.extend(p.vertices);
            whole
                .faces
                .extend(p.faces.iter().map(|f| f.map(|i| i + base)));
            whole.opposite.extend(p.opposite);
        }
        let open = whole.opposite.iter().filter(|&&o| o == NONE).count();
        let faces = match other.tri_edges.len() {
            0 => other.triangles.len(),
            _ => other.tri_edges.iter().filter(|&&m| m & 1 != 0).count(),
        };
        let (mean, most) = distance(
            (&whole.vertices, &whole.faces),
            (&vertices, &source.triangles),
        );
        let (back, back_most) = distance(
            (&vertices, &source.triangles),
            (&whole.vertices, &whole.faces),
        );
        println!(
            "other: {} vertices, {faces} faces ({} with more than three corners), {open} open edges; \
             out to in mean {:.5} most {:.5}, in to out mean {:.5} most {:.5}",
            whole.vertices.len(),
            other.polygons,
            mean / radius,
            most / radius,
            back / radius,
            back_most / radius
        );
    }
    let (mean, most) = distance((&m.vertices, &fan(m)), (&vertices, &source.triangles));
    let (back, back_most) = distance((&vertices, &source.triangles), (&m.vertices, &fan(m)));
    println!(
        "in: {} vertices, {} triangles\nout: {} vertices, {} faces ({} quads, {} triangles), {open} open edges, {} pieces, {} singularities, edge {}",
        vertices.len(),
        source.triangles.len(),
        m.vertices.len(),
        m.faces.len(),
        m.with_corners(4),
        m.with_corners(3),
        out.pieces,
        out.singularities,
        out.edge_length
    );
    println!("{:?} kept {}", out.cleaned, out.kept);
    println!(
        "distance in shares of the diagonal: out to in mean {:.5} most {:.5}, in to out mean {:.5} most {:.5}; {took:.2?}",
        mean / radius,
        most / radius,
        back / radius,
        back_most / radius
    );
    Ok(())
}
