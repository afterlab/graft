# Load photo and focal length

Read a photo and the focal length its camera wrote in it (EXIF), for nodes that need the camera, such as Image to splat (Sharp). The focal length is the 35 mm equivalent: FocalLengthIn35mmFilm, else FocalLength (a value below 10 mm is a phone's real focal length and is multiplied by 8.4), else 30 mm, as Apple's Sharp reads it; from_exif says whether the photo had one. fov is the matching angle across the photo's width. The picture is read as Load image reads it (turned upright by its EXIF orientation).

## Inputs

- **file** (`File<image/*>`)

## Outputs

- **image** (`Image`)
- **focal_mm** (`Float`)
- **fov** (`Float`)
- **from_exif** (`Bool`)

Node type `graft.mesh3d@1.0/LoadPhotoFocalLength`, category `3d/splat`.
