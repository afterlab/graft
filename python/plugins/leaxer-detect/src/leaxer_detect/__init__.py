"""Detect (ultralytics bbox/segm), SamSegment and SplitDetections nodes, the `leaxer.detect.detections`
opaque type and the FaceDetailer subgraph node (which calls core nodes; this plugin requires leaxer.core). Detector and SAM files are pickles: they load
with weights-only unpickling or behind the LoadUnsafeModel approval."""
