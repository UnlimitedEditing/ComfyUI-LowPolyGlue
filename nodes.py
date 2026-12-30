import os
import time

import numpy as np
from PIL import Image

try:
    import folder_paths
except ImportError:  # outside ComfyUI (tests)
    folder_paths = None


def make(model_path, picture, out_path, faces=900, sheet=1024, mask=None, paint_from_picture=True):
    """dense GLB + its source picture (PIL) -> low-poly GLB at out_path. Returns (preview HxWx3 0..1, report text)"""
    from . import core, preview
    T, t = [], time.time()

    def tick(name):
        nonlocal t
        T.append(f"{name} {time.time() - t:.1f}s"); t = time.time(); print(f"[LowPoly] {T[-1]}", flush=True)
    sheet = min((256, 512, 1024, 2048), key=lambda s: abs(s - sheet))
    d = core.Dense(model_path); core.closed(d, points=3_000_000 if sheet > 512 else 1_200_000); tick(f"sealed {len(d.f)} faces")
    paint, note = None, "own colours only"
    if paint_from_picture:
        paint = core.painter(d, core.cutout(picture, mask), least=.95)
        note = f"picture match {paint.cam.score:.2f} from {np.degrees(paint.cam.x[0]) % 360:.0f} deg, nudge {getattr(paint.cam, 'settle', None)}" + ("" if paint.cam.score >= .95 else " (too low: picture not used, own colours only)"); tick("camera")
    m = core.qem(d.skin, faces, planarquadric=False, qualitythr=.3); tick("reduced")
    low = core.bake(d, m, sheet=sheet, ss=1 if sheet > 1024 else 2, paint=paint); core.save_glb(low, out_path); tick("painted")
    _, normals, _, _ = core.look(low); image = preview.sheet(low, normals.reshape(-1, 3, 3), picture); tick("preview")
    report = f"{len(m.faces)} faces, {sheet} px, {'closed' if m.is_watertight else 'NOT closed'}, {note}; " + ", ".join(T)
    print("[LowPoly]", report, flush=True)
    return image, report


class LowPolyFromDense:
    """Dense textured GLB file + the picture it was made from -> closed low-poly GLB with one painted sheet. CPU only."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_path": ("STRING", {"forceInput": True}),
                "picture": ("IMAGE",),
                "faces": ("INT", {"default": 900, "min": 100, "max": 10000, "tooltip": "triangles of the result"}),
                "sheet": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 256, "tooltip": "texture size: 256, 512, 1024 or 2048"}),
                "paint_from_picture": ("INT", {"default": 1, "min": 0, "max": 1, "tooltip": "1 = project the picture onto the parts it shows; 0 = only the model's own colours"}),
                "filename_prefix": ("STRING", {"default": "lowpoly/model"}),
            },
            "optional": {"mask": ("MASK", {"tooltip": "object mask of the picture (background remover); without it the ground must be plain and light"})},
        }

    RETURN_TYPES = ("STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("glb_path", "preview", "report")
    FUNCTION = "run"
    CATEGORY = "lowpoly"

    def run(self, model_path, picture, faces, sheet, paint_from_picture, filename_prefix, mask=None):
        import torch
        pic = Image.fromarray((picture[0, ..., :3].cpu().numpy().clip(0, 1) * 255).round().astype("uint8"))
        cut = None if mask is None else np.asarray(mask.cpu().float().numpy()).reshape(-1, *mask.shape[-2:])[0]
        folder, name, count, _, _ = folder_paths.get_save_image_path(filename_prefix, folder_paths.get_output_directory())
        os.makedirs(folder, exist_ok=True); path = os.path.join(folder, f"{name}_{count:05}_.glb")
        image, report = make(model_path, pic, path, int(faces), int(sheet), cut, bool(int(paint_from_picture)))
        return path, torch.from_numpy(image.astype("float32"))[None], report


NODE_CLASS_MAPPINGS = {"LowPolyFromDense": LowPolyFromDense}
NODE_DISPLAY_NAME_MAPPINGS = {"LowPolyFromDense": "Low-Poly Model From Dense GLB"}
