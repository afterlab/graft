# Licences of the Pixal3D port

## Pixal3D (TencentARC/Pixal3D): MIT

MIT License

Copyright (c) 2026 Tencent.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

The release's NOTICE lists TRELLIS.2 (MIT, Microsoft), Direct3D-S2 (MIT), MoGe (MIT) and DINOv2 (Apache-2.0) as
third-party components; only TRELLIS.2 code is reused here, through `graft_3d.trellis2` (its own LICENSE.md).

## NAF (valeoai/NAF): Apache License 2.0

`naf.py` is a modified port of NAF's `src/model/naf.py`, `src/layers/attentions.py` and `src/layers/convolutions.py`,
Copyright the NAF authors (valeo.ai), licensed under the Apache License, Version 2.0
(https://www.apache.org/licenses/LICENSE-2.0). Changes: the neighbourhood attention is computed in PyTorch at the output
pixels that are read (no NATTEN), training-only options are dropped, and the rotary embedding is written from its
description (NAF's `src/layers/rope.py` is under the DINOv3 License and is not copied).

Unless required by applicable law or agreed to in writing, software distributed under the Apache License is distributed
on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

## Example views

The plugin's `examples/input/mv/*.png` (beside `examples/pixal3d-multiview-1024.graft`) are the release's example views (`assets/mv_images/example`, MIT, above), reduced to 512 px.
The plugin's `examples/input/object.png` is the synthetic object of the TRELLIS.2 example.
