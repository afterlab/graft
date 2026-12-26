# Remesh (Instant Meshes)

Makes a new mesh of even quads or triangles that follow the shape of the old one. Meshes made by models work as they are: doubled vertices are welded, broken faces dropped, and every separate piece is remeshed. Wire a mesh, or pick a GLB, glTF, OBJ or PLY file. The new mesh has no UVs or textures; Carry colours puts the old colours on its vertices. Runs on the processor.

## Inputs

- **mesh** (`Opaque<graft.mesh3d.mesh>`, optional): The mesh to remesh; it goes before the file.
- **file** (`File<model/*>`, optional): A GLB, glTF, OBJ or PLY file, when no mesh is wired in.
- **Faces** (`String`, default quads): quads: nothing but quads. quad-dominant: quads with a few triangles and pentagons, closer to even squares. triangles: even triangles.
- **Size by** (`String`, default vertices): What sets how fine the mesh is: Count as vertices or as faces, or Edge length.
- **count** (`Int`, default 0): About how many vertices or faces to make. 0: a sixteenth of the vertices the mesh has now.
- **edge_length** (`Float`, default 0.0): The length of an edge in the mesh's own units, when Size by is edge length.
- **crease_angle** (`Float`, default 0.0): Edges that turn by more than this many degrees stay sharp; 30 suits hard surfaces. 0: off.
- **align_to_boundaries** (`Bool`, default false): On an open mesh, the faces run along its open edges.
- **carry_colours** (`Bool`, default false): Colours the new vertices with the base colour of the old mesh's texture, vertex colours or material.
- **save** (`Bool`, default true): Save the new mesh as a GLB and an OBJ in the output folder. Off: both are kept for this session only.
- **filename_prefix** (`String`, default remesh): May name sub-folders (a/b/name); only plain names are used.
- **folder** (`String`, default "", advanced): Where to save. Empty: the outputs folder (the project's, else the one in Preferences). A relative folder is inside it, and a missing one is made. Files that are there are never replaced.
- **smoothness** (`String`, default extrinsic, advanced): extrinsic: the faces line up with the shape's features. intrinsic: they only follow the surface, more evenly.
- **Smoothing steps** (`Int`, default 2, advanced): How often the vertices are evened out and put back on the old surface.
- **Smallest piece** (`Float`, default 1e-05, advanced): Loose pieces with a smaller area are dropped, as a share of the squared bounding-box diagonal; 0 = keep all.
- **deterministic** (`Bool`, default false, advanced): The same mesh on every run and every computer; a little slower.
- **seed** (`Int`, default 0, advanced): Another number gives another layout of the faces.

## Outputs

- **mesh** (`Opaque<graft.mesh3d.mesh>`)
- **GLB** (`File<model/gltf-binary>`)
- **OBJ** (`File<model/obj>`)
- **vertices** (`Int`)
- **faces** (`Int`)

Node type `graft.std@1.0/Remesh`, category `3d/mesh`.
