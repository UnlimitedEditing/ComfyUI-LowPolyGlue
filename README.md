# ComfyUI-LowPolyGlue

ComfyUI nodes that turn a dense, textured 3D model (for example from TRELLIS.2) into a game-ready low-poly GLB:
closed, a chosen number of triangles (900 by default) and one painted texture sheet. CPU only, nothing to compile, no weights.

Made for **static models** (props, scenery, statues). The result is triangles placed where the shape bends, not quad loops,
so it is not meant for characters that bend.

| Node | Inputs | Outputs |
|---|---|---|
| `LowPolyFromDense` | path of a GLB with a base colour texture; the picture it was made from; optional object mask; `faces`; `sheet` (256, 512, 1024, 2048); `paint_from_picture` | GLB path, preview sheet (picture, front, back, wireframe), report text |

| `LowPolyPrepare` | the first half of the node above | work, `back_render` (the painted model from behind), `object_on_white` (the cut out picture) |
| `LowPolyFinish` | work; `faces`; `sheet`; optional `back_picture` | GLB path, preview sheet, report text |

Use the last two for a better back: let an image-edit model repaint `back_render` in the style of `object_on_white`, keeping outline and
view, and give the result to `LowPolyFinish`. It is projected onto what the first picture does not show, and ignored if the outline changed.

How it works:

1. **Seal.** Image-to-3D models are often hollow, double walled and full of small holes, and tear when reduced. The shape is filled
   from outside and turned into one closed skin on the original surface.
2. **Reduce** that skin to the target, keeping it closed.
3. **Paint.** The colours of the dense model are baked onto the new sheet. The camera of the source picture is searched all the way
   round the model, small shifts lay the picture on the model's own colour borders, and the picture is projected onto the parts it shows, and the other colours are shifted to match it. If the picture does not fit the model, only the model's own colours are used.

The model must face +Z with Y up, as TRELLIS.2 makes it. About 30 to 60 seconds on a desktop processor.

Licence: GPL-3.0 (it uses [PyMeshLab](https://github.com/cnr-isti-vclab/PyMeshLab), GPL-3.0).
