import os
import time

import numpy as np
from PIL import Image

try:
    import folder_paths
except ImportError:  # outside ComfyUI (tests)
    folder_paths = None


class Work:
    """what the first step hands to the second"""

    def __init__(self):
        self.times, self.t, self.note, self.back = [], time.time(), "own colours only", None

    def tick(self, name):
        self.times.append(f"{name} {time.time() - self.t:.1f}s"); self.t = time.time(); print(f"[LowPoly] {self.times[-1]}", flush=True)


def prepare(model_path, picture, sheet=1024, mask=None, paint_from_picture=True, back=False):
    """dense GLB + its source picture (PIL) -> sealed model, picture camera, and (back=True) a picture of the painted model from behind"""
    from . import core
    w = Work(); w.picture = picture; w.d = d = core.Dense(model_path); core.closed(d, points=3_000_000 if sheet > 512 else 1_200_000); w.tick(f"sealed {len(d.f)} faces (tunnels {d.tries})"); w.paint = None
    if paint_from_picture:
        w.paint = core.painter(d, core.cutout(picture, mask), least=.95); cam = w.paint.cam
        w.note = f"picture match {cam.score:.2f} from {np.degrees(cam.x[0]) % 360:.0f} deg, nudge {getattr(cam, 'settle', None)}" + ("" if cam.score >= .95 else " (too low: picture not used, own colours only)"); w.tick("camera")
    if back:
        yaw = w.paint.cam.x[0] if w.paint is not None and w.paint.see else 0.
        w.back = core.picture_from(d, w.paint, yaw + np.pi); w.tick("back render")
    return w


def finish(w, out_path, faces=900, sheet=1024, back_picture=None):
    """-> low-poly GLB at out_path. Returns (preview HxWx3 0..1, report text)"""
    from . import core, preview
    w.t = time.time(); d, paint = w.d, w.paint; sheet = min((256, 512, 1024, 2048), key=lambda s: abs(s - sheet)); note = w.note
    if back_picture is not None and w.back is not None:
        render, on, cam = w.back; paint, same = core.add_view(d, paint, cam, back_picture, on, render)
        note += f"; back outline match {same:.2f}, resized {getattr(cam, 'fitted', None)}, nudge {getattr(cam, 'settle', None)}" + ("" if same >= .85 else " (too low: back picture not used)"); w.tick("back camera")
    m = core.qem(d.skin, faces, planarquadric=False, qualitythr=.3); w.tick("reduced")
    low = core.bake(d, m, sheet=sheet, ss=1 if sheet > 1024 else 2, paint=paint); core.save_glb(low, out_path); w.tick("painted")
    _, normals, _, _ = core.look(low); image = preview.sheet(low, normals.reshape(-1, 3, 3), w.picture); w.tick("preview")
    report = f"{len(m.faces)} faces, {sheet} px, {'closed' if m.is_watertight else 'NOT closed'}, {note}; " + ", ".join(w.times)
    print("[LowPoly]", report, flush=True)
    return image, report


def make(model_path, picture, out_path, faces=900, sheet=1024, mask=None, paint_from_picture=True):
    return finish(prepare(model_path, picture, sheet, mask, paint_from_picture), out_path, faces, sheet)


def to_pil(image):
    return Image.fromarray((image[0, ..., :3].cpu().float().numpy().clip(0, 1) * 255).round().astype("uint8"))


def to_image(a):
    import torch
    return torch.from_numpy(np.ascontiguousarray(a, dtype="float32"))[None]


def to_mask(mask):
    return None if mask is None else mask.cpu().float().numpy().reshape(-1, *mask.shape[-2:])[0]


def new_path(prefix):
    folder, name, count, _, _ = folder_paths.get_save_image_path(prefix, folder_paths.get_output_directory())
    os.makedirs(folder, exist_ok=True); return os.path.join(folder, f"{name}_{count:05}_.glb")


PATH = ("STRING", {"forceInput": True})
FACES = ("INT", {"default": 900, "min": 100, "max": 10000, "tooltip": "triangles of the result"})
SHEET = ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 256, "tooltip": "texture size: 256, 512, 1024 or 2048"})
PAINT = ("INT", {"default": 1, "min": 0, "max": 1, "tooltip": "1 = project the picture onto the parts it shows; 0 = only the model's own colours"})
PREFIX = ("STRING", {"default": "lowpoly/model"})
MASK = ("MASK", {"tooltip": "object mask of the picture (background remover); without it the ground must be plain and light"})


class LowPolyFromDense:
    """Dense textured GLB file + the picture it was made from -> closed low-poly GLB with one painted sheet. CPU only."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model_path": PATH, "picture": ("IMAGE",), "faces": FACES, "sheet": SHEET, "paint_from_picture": PAINT, "filename_prefix": PREFIX}, "optional": {"mask": MASK}}

    RETURN_TYPES = ("STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("glb_path", "preview", "report")
    FUNCTION = "run"
    CATEGORY = "lowpoly"

    def run(self, model_path, picture, faces, sheet, paint_from_picture, filename_prefix, mask=None):
        path = new_path(filename_prefix); image, report = make(model_path, to_pil(picture), path, int(faces), int(sheet), to_mask(mask), bool(int(paint_from_picture)))
        return path, to_image(image), report


class LowPolyPrepare:
    """Step 1 of 2: seal the dense model, find the camera of its picture, and render the painted model from behind so that an
    image-edit model can repaint that side."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model_path": PATH, "picture": ("IMAGE",), "paint_from_picture": PAINT}, "optional": {"mask": MASK}}

    RETURN_TYPES = ("LOWPOLY_WORK", "IMAGE", "IMAGE")
    RETURN_NAMES = ("work", "back_render", "object_on_white")
    FUNCTION = "run"
    CATEGORY = "lowpoly"

    def run(self, model_path, picture, paint_from_picture, mask=None):
        from . import core
        pic, cut = to_pil(picture), to_mask(mask); w = prepare(model_path, pic, 1024, cut, bool(int(paint_from_picture)), back=True)
        a, m = core.cutout(pic, cut); a = np.where(m[..., None], a, 1.); ys, xs = np.nonzero(m); k = max(np.ptp(ys), np.ptp(xs)) + 1; side = int(k / .86); y0, x0 = (ys.min() + ys.max() - side) // 2, (xs.min() + xs.max() - side) // 2
        full = Image.new("RGB", (side, side), "white"); full.paste(Image.fromarray((a * 255).round().astype("uint8")), (int(-x0), int(-y0))); a = np.asarray(full.resize((1024, 1024), Image.LANCZOS), float) / 255  # as large as in the back render
        return w, to_image(w.back[0]), to_image(a)


class LowPolyFinish:
    """Step 2 of 2: reduce, unwrap and paint. back_picture = the back render of step 1 after repainting (same outline and view)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"work": ("LOWPOLY_WORK",), "faces": FACES, "sheet": SHEET, "filename_prefix": PREFIX}, "optional": {"back_picture": ("IMAGE",)}}

    RETURN_TYPES = ("STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("glb_path", "preview", "report")
    FUNCTION = "run"
    CATEGORY = "lowpoly"

    def run(self, work, faces, sheet, filename_prefix, back_picture=None):
        import copy
        path = new_path(filename_prefix); w = copy.copy(work); w.times = list(work.times)
        image, report = finish(w, path, int(faces), int(sheet), None if back_picture is None else to_pil(back_picture))
        return path, to_image(image), report


NODE_CLASS_MAPPINGS = {"LowPolyFromDense": LowPolyFromDense, "LowPolyPrepare": LowPolyPrepare, "LowPolyFinish": LowPolyFinish}
NODE_DISPLAY_NAME_MAPPINGS = {"LowPolyFromDense": "Low-Poly Model From Dense GLB", "LowPolyPrepare": "Low-Poly 1: Prepare + Back Render", "LowPolyFinish": "Low-Poly 2: Paint + Finish"}
