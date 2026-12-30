"""Check picture without a graphics context: rays (embree) from an orthographic camera."""
import numpy as np, trimesh
from PIL import Image
from scipy import ndimage


def view(low, normals, yaw, pitch, size=512, wire=False, ss=2, back=(.86, .86, .87)):
    p, f, uv, art = low['p'], low['f'], low['uv'], np.asarray(low['art'], float) / 255
    m = trimesh.Trimesh(p, f, process=False); ce = (p.max(0) + p.min(0)) / 2; r = np.linalg.norm(p - ce, axis=1).max() * 1.02
    y, x = np.radians(yaw), np.radians(pitch); z = np.array([np.sin(y) * np.cos(x), np.sin(x), np.cos(y) * np.cos(x)]); X = np.cross([0, 1, 0], z); X /= np.linalg.norm(X); Y = np.cross(z, X)
    S = size * ss; g = ((np.arange(S) + .5) / S * 2 - 1) * r; gx, gy = np.meshgrid(g, -g); o = ce + 3 * r * z + gx.reshape(-1, 1) * X + gy.reshape(-1, 1) * Y
    tri = m.ray.intersects_first(o, np.tile(-z, (len(o), 1))); hit = np.flatnonzero(tri >= 0); t = tri[hit]; a, b, c = (p[f[t, k]] for k in range(3)); n = np.cross(b - a, c - a)
    at = o[hit] - z * (((o[hit] - a) * n).sum(1) / (n @ z + 1e-12))[:, None]; w = trimesh.triangles.points_to_barycentric(np.stack([a, b, c], 1), at).clip(0, 1); w /= w.sum(1, keepdims=True)
    N = (normals[t] * w[..., None]).sum(1); N /= np.linalg.norm(N, axis=1, keepdims=True).clip(1e-9)
    k = y - np.radians(30); turn = np.array([[np.cos(k), 0, np.sin(k)], [0, 1, 0], [-np.sin(k), 0, np.cos(k)]]); L = lambda v: (N @ turn @ (np.array(v) / np.linalg.norm(v))).clip(0);  # the lamps follow the camera: every side is shown equally bright
    light = .62 + .42 * L((.4, .8, .5)) + .18 * L((-.7, .2, .5))
    if wire:
        q = np.stack([a, b, c], 1); px = 2 * r / S; e = [np.linalg.norm(np.cross(at - q[:, i], q[:, (i + 1) % 3] - q[:, i]), axis=1) / np.linalg.norm(q[:, (i + 1) % 3] - q[:, i], axis=1).clip(1e-9) for i in range(3)]
        k = (np.min(e, 0) / px / ss * 1.4).clip(0, 1)[:, None]; col = (1 - k) * [.08, .1, .16] + k * [.8, .82, .85]
    else:
        u = (uv[f[t]] * w[..., None]).sum(1); h, wd = art.shape[:2]; col = np.stack([ndimage.map_coordinates(art[..., k], [u[:, 1] * h - .5, u[:, 0] * wd - .5], order=1, mode='nearest') for k in range(3)], 1)
    im = np.tile(np.array(back), (S * S, 1)); im[hit] = (col * light[:, None]).clip(0, 1); return im.reshape(size, ss, size, ss, 3).mean((1, 3))


def sheet(low, normals, picture, size=512):
    """source picture | front three quarter | back | wireframe, two by two"""
    k = max(picture.size); sq = Image.new('RGB', (k, k), 'white'); sq.paste(picture.convert('RGB'), ((k - picture.width) // 2, (k - picture.height) // 2))
    src = np.asarray(sq.resize((size, size), Image.LANCZOS), float) / 255
    return np.vstack([np.hstack([src, view(low, normals, 30, 15, size)]), np.hstack([view(low, normals, 210, 15, size), view(low, normals, 30, 15, size, wire=True)])])
