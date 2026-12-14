"""Faces for the identity adapters and the similarity score: detection (SCRFD), alignment, ArcFace embeddings and face
parsing. The detector and recognizer are ONNX graphs (the antelopev2 set) run by onnxruntime, with the pre- and
post-processing written here, so no face-analysis package is imported."""
