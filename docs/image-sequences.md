# Image sequences and timecode

Nodes of the media pack (category Image / IO and Video):

- **Load image sequence**: frame-numbered files (`shot.0101.png`, `shot_0101.tif`) as an Image batch, a Mask (the files' alpha) and a Video at the fps you give. Pick any frame in `file`, or write a `pattern` with `####` or `%04d`. `first_frame` / `last_frame` are frame numbers (0 = open end), `step` keeps every n-th number. Missing numbers stop the load and are listed, unless `gaps` is `skip` or `hold`. `first_number` and `timecode` report where the range starts.
- **Save image sequence**: `<prefix>.<number>.<ext>` with the number from `start_number` and `padding` digits (png, tiff, jpeg, webp; 16 bit for png and tiff; alpha for png, tiff and webp). Existing files are never replaced unless `overwrite` is on (in a `folder` set on the node, only files Graft wrote). Wire `first_number` of the loader into `start_number` to keep the numbering through an edit.
- **Timecode**: frame count to SMPTE timecode and back, non-drop or drop-frame (29.97 and 59.94 fps), with a start offset.
- **Read video timecode** and **Set video timecode**: the start timecode and the reel name stored in a video file. Setting copies the streams without re-encoding; mp4 and mov get a QuickTime timecode track. The mp4 muxer cannot store a reel name, so an mp4 with a reel name is written as .mov. EDL export (Export timeline) uses the reel names it is given by file name, not these tags.

Limits: all frames of a sequence must have the same size; sequences load into memory (the `GRAFT_MEDIA_MEMORY_MB` limit applies), so use a step or a range for very long ones. EXR and DPX are not supported.
