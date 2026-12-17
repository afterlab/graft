# Upload to object storage

Puts a file into an S3-compatible bucket (Cloudflare R2, AWS S3, SeaweedFS, MinIO …) with one signed PUT (AWS Signature V4, path-style address, up to 5 GB, streamed). No ACL header is sent. An object of the same name is kept and the new one gets -2, -3 … unless Replace is on. Pictures go without their metadata unless Strip metadata is off.

## Inputs

- **endpoint** (`String`, default ""): https://<account>.r2.cloudflarestorage.com, or http://localhost:8333.
- **region** (`String`, default "auto"): auto for R2; the bucket's region for AWS.
- **bucket** (`String`, default "")
- **Access key** (`Opaque<graft.secret>`): A Variable's Secret.
- **Secret key** (`Opaque<graft.secret>`): A Variable's Secret.
- **file** (`File<*/*>`): The file to upload (a list uploads each, in order).
- **name** (`String`, default "{date}/{filename}"): The object's name: {date} (YYYY-MM-DD), {filename}, {stem}, {ext}.
- **Public address** (`String`, default ""): The bucket's public address (https://pub-….r2.dev); the address output uses it.
- **replace** (`Bool`, default false): Replace an object of the same name (off: name-2, name-3 …).
- **strip_metadata** (`Bool`, default true): Upload PNG, JPEG and WebP files without their metadata (the saved file keeps it).

## Outputs

- **Address** (`String`): The object's address: under Public address when set, else the endpoint's.
- **key** (`String`): The object's name in the bucket.

Both keys must have the endpoint's host in their "Only send to". The content type comes from the file's extension. A PUT of the same name and bytes is safe to send again, so a dropped connection, a timeout or a server error is tried up to three times; the name is checked once, before the first try.

Node type `graft.std@1.0/UploadObjectStorage`, category `publish`.
