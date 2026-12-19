"""Detect (ultralytics bbox/segm), SamSegment, Sam3Segment, Sam3TrackVideo, RemoveBackground (BiRefNet) and SplitDetections nodes, the `graft.detect.detections`
opaque type and the FaceDetailer subgraph node (which calls core nodes; this plugin requires graft.core). Detector and SAM files are pickles: they load
like any other model file (weights only, plus the network layers an ultralytics file pickles; anything else is refused)."""
