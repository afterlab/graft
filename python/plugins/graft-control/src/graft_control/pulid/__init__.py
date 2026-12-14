"""PuLID (Apache-2.0 release, https://github.com/ToTheBeginning/PuLID): identity from a face through an IDFormer that
reads the ArcFace embedding and EVA02-CLIP features of the parsed face, injected into SDXL's cross attention
(orthogonal to the text attention) or into FLUX.1's double and single blocks (a cross attention on the image stream)."""
