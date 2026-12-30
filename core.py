"""Dense textured GLB (TRELLIS or alike) -> one closed skin -> few faces -> unwrapped and painted, partly from the source picture.
Mesh frame everywhere = glTF frame (Y up, front +Z). uv v runs down (row 0 = top)."""
import numpy as np, pymeshlab, trimesh, xatlas
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
import embreex  # noqa: F401  trimesh falls back to a far slower ray tracer without it, so fail here instead

class Dense:
    def __init__(s, path):
        w = trimesh.load(path, force='mesh', process=False); skin = w.visual.material
        s.p, s.uv = np.array(w.vertices, float), np.array(w.visual.uv) * [1, -1] + [0, 1]
        s.f = np.array(w.faces)
        s.art = np.asarray((getattr(skin, 'baseColorTexture', None) or skin.image).convert('RGB'), float) / 255
        a, b, c = (s.p[s.f[:, k]] for k in range(3)); n = np.cross(b - a, c - a)
        s.area = np.linalg.norm(n, axis=1); s.fn = n / s.area[:, None].clip(1e-12)
        s.shell = np.ones(len(s.f), bool)
    def colour(s, face, bary):
        t = (s.uv[s.f[face]] * bary[..., None]).sum(1); h, w = s.art.shape[:2]
        x, y = (t[:, 0] % 1) * w - .5, (t[:, 1] % 1) * h - .5
        return np.stack([ndimage.map_coordinates(s.art[..., k], [y, x], order=1, mode='nearest') for k in range(3)], 1)

def closed(d, res=200, points=1_200_000):
    """One watertight skin. Voxels of all faces -> flood fill from outside with the holes stopped up (the smallest
    stopper that makes the thing solid) -> marching cubes -> points pulled back onto the dense surface.
    Also sets d.shell = faces that touch the outside, for the bake."""
    from skimage.measure import marching_cubes
    rng = np.random.default_rng(1); n = 2_000_000
    k = rng.choice(len(d.f), n, p=d.area / d.area.sum()); w = rng.dirichlet((1, 1, 1), n); s = (d.p[d.f[k]] * w[..., None]).sum(1)
    lo, hi = d.p.min(0), d.p.max(0); h = (hi - lo).max() / res; lo = lo - 14*h; dim = np.ceil((hi + 14*h - lo) / h).astype(int) + 1
    occ = np.zeros(dim, bool); occ[tuple(np.round((s - lo) / h).astype(int).T)] = True
    def outside(o, far, stop):
        lab, _ = ndimage.label(far > stop); e = lab == lab[0, 0, 0]
        return (ndimage.distance_transform_edt(~e) <= stop + .5) & ~o if stop else e
    c = occ[:dim[0]//2*2, :dim[1]//2*2, :dim[2]//2*2]; c = c.reshape(c.shape[0]//2, 2, c.shape[1]//2, 2, c.shape[2]//2, 2).any((1, 3, 5)); cf = ndimage.distance_transform_edt(~c)  # find the stopper at half size
    vol = [(k, int((~outside(c, cf, k)).sum())) for k in (0, .5, 1, 1.5, 2, 3, 4, 5)]; stop = 2 * next(k for k, v in vol if v > .82 * vol[-1][1]); d.stopper, d.volumes = stop, [v for _, v in vol]
    far = ndimage.distance_transform_edt(~occ); ext = outside(occ, far, stop)
    while stop < 10 and (~ext).sum() < .82 * 8 * vol[-1][1] * .8: stop += 1; ext = outside(occ, far, stop)  # half size can be tighter than full size
    d.stopper = stop
    best = None
    for more, close in ((0, 2.5), (2, 2.5), (0, 4), (2, 4), (4, 5), (6, 7)):  # a leaky model gives a skin full of tiny tunnels, and reducing cannot remove tunnels: close harder until few are left
        ext2 = outside(occ, far, stop + more) if more else ext; solid = ndimage.binary_opening(~ext2, iterations=1) | (occ & ~ext2)
        solid = ndimage.distance_transform_edt(ndimage.distance_transform_edt(~solid) <= close) > close  # tiny tunnels and cracks closed
        solid = ndimage.binary_fill_holes(solid); v, fc, _, _ = marching_cubes(ndimage.gaussian_filter(solid.astype('f4'), .7), .5); m = trimesh.Trimesh(v * h + lo, fc, process=True)
        lab = trimesh.graph.connected_component_labels(m.face_adjacency, node_count=len(m.faces)); tunnels = len(np.unique(lab)) - m.euler_number // 2
        d.tries = getattr(d, 'tries', []) + [tunnels]
        if best is None or tunnels < best[0]: best = (tunnels, m, ext2, more, close)
        if tunnels <= 16: break
    d.tunnels, m, ext, more, d.close = best; d.stopper = stop + more
    if m.volume < 0: m.invert()
    parts = m.split(only_watertight=False); big = max(abs(q.volume) for q in parts); m = trimesh.util.concatenate([q for q in parts if q.volume > .003 * big])
    t = cKDTree(s); dist, near = t.query(m.vertices, workers=-1); pull = dist < 1.6*h; move = np.zeros_like(m.vertices); move[pull] = s[near[pull]] - m.vertices[pull]
    e = m.edges_unique; deg = np.bincount(e.ravel(), minlength=len(m.vertices))[:, None]  # holes take the mean pull of their neighbours
    for _ in range(12):
        avg = np.zeros_like(move); np.add.at(avg, e[:, 0], move[e[:, 1]]); np.add.at(avg, e[:, 1], move[e[:, 0]]); avg /= deg; move = np.where(pull[:, None], .5*move + .5*avg, avg)
    m = trimesh.Trimesh(m.vertices + move, m.faces, process=False)
    g = np.round((d.p[d.f].mean(1) + d.fn * h - lo) / h).astype(int).clip(0, dim - 1); near_out = ndimage.distance_transform_edt(~ext)
    d.shell = near_out[tuple(g.T)] <= 1.5
    import fast_simplification as fs
    for agg, n in ((4, 50000), (2, 50000), (6, 50000), (4, 56000), (4, 44000), (1, 50000)):  # it sometimes pinches an edge; another setting usually does not
        v2, f2 = fs.simplify(np.asarray(m.vertices, 'f4'), np.asarray(m.faces, 'i4'), target_count=min(n, len(m.faces) - 1), agg=agg); d.skin = trimesh.Trimesh(v2, f2, process=True)
        if d.skin.is_watertight: break
    else: d.skin = qem(m, 50000, planarquadric=False, qualitythr=.3)  # slow, but keeps the topology
    d.skin_tree = cKDTree(np.hstack([d.skin.triangles_center, d.skin.face_normals * .06]))
    sf = np.flatnonzero(d.shell); k = rng.choice(len(sf), points, p=d.area[sf] / d.area[sf].sum()); w = rng.dirichlet((1, 1, 1), len(k)); d.cp = (d.p[d.f[sf[k]]] * w[..., None]).sum(1); d.cc = d.colour(sf[k], w)
    d.tree = cKDTree(np.hstack([d.cp, d.fn[sf[k]] * .02]))
    return m

def qem(m, faces, **kw):
    t = pymeshlab.MeshSet(); t.add_mesh(pymeshlab.Mesh(m.vertices, m.faces))
    o = dict(preservenormal=True, preservetopology=True, optimalplacement=True, planarquadric=True, planarweight=.0005, qualitythr=.2); o.update(kw)
    t.meshing_decimation_quadric_edge_collapse(targetfacenum=faces, **o); t.meshing_remove_unreferenced_vertices()
    c = t.current_mesh(); return trimesh.Trimesh(c.vertex_matrix(), c.face_matrix(), process=False)

def corner_normals(p, f, crease=50):
    """per corner normals, smooth below the crease angle, hard above it"""
    a, b, c = (p[f[:, k]] for k in range(3)); n = np.cross(b - a, c - a); u = n / np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12)
    ring = [[] for _ in range(len(p))]
    for i, t in enumerate(f):
        for v in t: ring[v].append(i)
    out = np.zeros((len(f), 3, 3)); lim = np.cos(np.radians(crease))
    for i, t in enumerate(f):
        for k, v in enumerate(t):
            r = np.array(ring[v]); r = r[u[r] @ u[i] > lim]; out[i, k] = n[r].sum(0) if len(r) else u[i]
    return out / np.linalg.norm(out, axis=2, keepdims=True).clip(1e-12)

def smooth_at(m, tri, at):
    b = trimesh.triangles.points_to_barycentric(m.triangles[tri], at).clip(0, 1); n = (m.vertex_normals[m.faces[tri]] * b[..., None]).sum(1); return n / np.linalg.norm(n, axis=1, keepdims=True).clip(1e-9)

def bake(d, m, sheet=512, ss=2, paint=None):
    """Unwrap m and paint it from the dense model: a ray along the smooth normal finds the visible skin."""
    p, f = np.asarray(m.vertices, float), np.asarray(m.faces)
    at = xatlas.Atlas(); at.add_mesh(p.astype('f4'), f.astype('u4'))
    co, po = xatlas.ChartOptions(), xatlas.PackOptions(); po.resolution = sheet; po.padding = 3; co.max_iterations = 4; po.bilinear = True
    at.generate(co, po); keep, tri, uv = at[0]; q = p[keep]
    smooth = trimesh.Trimesh(p, f, process=False).vertex_normals[keep]
    S = sheet * ss; pos, nor, mask = np.zeros((S, S, 3)), np.zeros((S, S, 3)), np.zeros((S, S), 'u1')
    for t in tri:
        c = uv[t] * S - .5; lo = np.floor(c.min(0) - 2*ss).astype(int).clip(0, S-1); hi = np.ceil(c.max(0) + 2*ss).astype(int).clip(0, S-1)
        gx, gy = np.meshgrid(np.arange(lo[0], hi[0]+1), np.arange(lo[1], hi[1]+1)); e1, e2, g = c[1]-c[0], c[2]-c[0], np.stack([gx, gy], -1) - c[0]
        det = e1[0]*e2[1] - e1[1]*e2[0]
        if abs(det) < 1e-9: continue
        a, b = (g[..., 0]*e2[1] - g[..., 1]*e2[0]) / det, (e1[0]*g[..., 1] - e1[1]*g[..., 0]) / det; w = np.stack([1-a-b, a, b], -1)
        ins = (w > -1e-3).all(-1); old = mask[gy, gx]
        wc = w.clip(0); wc /= wc.sum(-1, keepdims=True); near = np.linalg.norm((wc @ c) - np.stack([gx, gy], -1), axis=-1) < 2*ss
        put = (ins & (old < 2)) | (near & (old < 1))
        pos[gy[put], gx[put]] = (wc @ q[t])[put]; nor[gy[put], gx[put]] = (wc @ smooth[t])[put]; mask[gy[put], gx[put]] = np.where(ins[put], 2, 1)
    on = mask > 0; P, N = pos[on], nor[on]; N /= np.linalg.norm(N, axis=1, keepdims=True).clip(1e-9)
    skin = d.skin; ray = skin.ray; reach = .08 * np.ptp(d.p, axis=0).max()  # 1: onto the closed skin (one layer, no holes)
    best = np.full(len(P), np.inf); H, HN = P.copy(), N.copy()
    for sgn in (1, -1):
        loc, ri, ti = ray.intersects_location(P - sgn*N*1e-4, sgn*N, multiple_hits=False)
        dd = np.linalg.norm(loc - P[ri], axis=1); ok = (dd < reach) & ((skin.face_normals[ti] * N[ri]).sum(1) > .1) & (dd < best[ri])
        best[ri[ok]] = dd[ok]; H[ri[ok]] = loc[ok]; HN[ri[ok]] = smooth_at(skin, ti[ok], loc[ok])
    miss = ~np.isfinite(best)
    if miss.any(): _, j = d.skin_tree.query(np.hstack([P[miss], N[miss] * .06]), workers=-1); H[miss] = skin.triangles_center[j]; HN[miss] = skin.face_normals[j]
    _, j = d.tree.query(np.hstack([H, HN * .02]), k=3, workers=-1); col = d.cc[j].mean(1)  # 2: colour of the nearest dense points that face the same way
    if paint is not None: col = paint(H, HN, col)
    img = np.zeros((S, S, 3)); img[on] = col
    i = ndimage.distance_transform_edt(~on, return_distances=False, return_indices=True); img = img[tuple(i)]
    img = img.reshape(sheet, ss, sheet, ss, 3).mean((1, 3))
    return dict(p=q, f=tri, uv=uv, src=keep, art=Image.fromarray((img.clip(0, 1) * 255).round().astype('u1')), missed=float(miss.mean()))

def look(d_or_low, crease=50):
    """-> flat corner arrays for drawing"""
    p, f = d_or_low['p'], d_or_low['f']
    key = d_or_low.get('src'); 
    if key is not None:
        u, inv = np.unique(key, return_inverse=True); base = np.zeros((len(u), 3)); base[inv] = p; cn = corner_normals(base, inv[f], crease)
    else: cn = d_or_low['cn'] if 'cn' in d_or_low else corner_normals(p, f, crease)
    return p[f].reshape(-1, 3), cn.reshape(-1, 3), d_or_low['uv'][f].reshape(-1, 2), d_or_low['art']

def save_glb(low, path, crease=50):
    p, n, t, art = look(low, crease); rows = np.round(np.hstack([p, n, t]), 6); u, inv = np.unique(rows, axis=0, return_inverse=True)
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=art, metallicFactor=0., roughnessFactor=1.)
    trimesh.Trimesh(u[:, :3], inv.reshape(-1, 3), vertex_normals=u[:, 3:6], process=False, visual=trimesh.visual.TextureVisuals(uv=u[:, 6:] * [1, -1] + [0, 1], material=mat)).export(path)

def cutout(pic, mask=None):
    """-> square picture and object mask. mask: 0..1 array of the picture's size (background remover); without it the
    ground must be plain and light"""
    w, h = pic.size; k = max(w, h); n = 2048 if k > 1200 else 1024; z = n // 1024; at = ((k - w) // 2, (k - h) // 2); full = Image.new('RGB', (k, k), 'white'); full.paste(pic.convert('RGB'), at)
    a = np.asarray(full.resize((n, n), Image.LANCZOS), float) / 255
    if mask is not None:
        g = Image.new('L', (k, k)); g.paste(Image.fromarray((np.clip(mask, 0, 1) * 255).astype('u1')).resize((w, h)), at); m = np.asarray(g.resize((n, n), Image.LANCZOS)) > 127
    else:
        e = np.asarray(pic.convert('RGB').resize((256, 256)), float) / 255; bg = np.median(np.concatenate([e[:3].reshape(-1, 3), e[:, :3].reshape(-1, 3), e[:, -3:].reshape(-1, 3)]), 0)
        m = ((bg - a).max(2) > .30) | (a.max(2) - a.min(2) > .10); m = ndimage.binary_opening(ndimage.binary_closing(m, iterations=3*z), iterations=2*z)
    lab, k = ndimage.label(m)
    if k == 0: raise ValueError('no object found in the picture')
    if k > 1: size = ndimage.sum(m, lab, range(1, k + 1)); m = np.isin(lab, 1 + np.flatnonzero(size > .02 * size.max()))
    gaps, k = ndimage.label(~m); size = np.bincount(gaps.ravel()); small = size < 4e-4 * n * n; small[0] = False
    m |= small[gaps]  # only pinholes: the ground seen between branches stays ground
    rim = np.concatenate([a[:8].reshape(-1, 3), a[-8:].reshape(-1, 3), a[:, :8].reshape(-1, 3), a[:, -8:].reshape(-1, 3)]) if mask is None else a[~m]
    if len(rim) and np.median(np.abs(rim - np.median(rim, 0))) < .03:  # plain ground: slivers of it seen through the object are not paint (a big patch is a pale object)
        ground = ndimage.binary_dilation((np.abs(a - np.median(rim, 0)).max(2) < .07) & m, iterations=2*z); lab, k = ndimage.label(ground); size = np.bincount(lab.ravel()); thin = size < 3e-3 * n * n; thin[0] = False; m &= ~ndimage.binary_dilation(thin[lab], iterations=2*z)
    return a, m

class Camera:
    """x = (yaw, pitch, log distance, scale, tx, ty): a pinhole looking at the model's middle; pixels in 0..1, y down"""
    def __init__(s, x, ce): s.x, s.ce = np.array(x, float), ce
    def __call__(s, P):
        yaw, pit, ld, sc, tx, ty = s.x; z = np.array([np.sin(yaw)*np.cos(pit), np.sin(pit), np.cos(yaw)*np.cos(pit)]); X = np.cross([0, 1, 0], z); X /= np.linalg.norm(X); Y = np.cross(z, X)
        D = np.exp(ld); q = P - s.ce; w = D / (D - q @ z); s.eye = s.ce + D * z; return np.stack([.5 + tx + sc * (q @ X) * w, .5 + ty - sc * (q @ Y) * w], -1), q @ z

def rays(x, ce, n, S=None):
    """pinhole rays of an n x n picture for camera x"""
    yaw, pit, ld, sc, tx, ty = x; z = np.array([np.sin(yaw)*np.cos(pit), np.sin(pit), np.cos(yaw)*np.cos(pit)]); X = np.cross([0, 1, 0], z); X /= np.linalg.norm(X); Y = np.cross(z, X); D = np.exp(ld)
    g = (np.arange(n) + .5) / n; gx, gy = np.meshgrid(g, g); v = ((gx.ravel() - .5 - tx) / sc)[:, None] * X - ((gy.ravel() - .5 - ty) / sc)[:, None] * Y - D * z
    return ce + D * z, v / np.linalg.norm(v, axis=1, keepdims=True)

def shot(d, x, ce, n):
    """model with its own colours seen by camera x: colour picture and hit mask"""
    eye, v = rays(x, ce, n); t = d.skin.ray.intersects_first(np.tile(eye, (n * n, 1)), v); hit = t >= 0; im = np.zeros((n * n, 3)); im[hit] = d.face_colour[t[hit]]; return im.reshape(n, n, 3), hit.reshape(n, n)

def fit_camera(d, cut, yaw0=None):
    """camera of the picture: a coarse search all the way round, then silhouette, colour and colour-border agreement on ray-traced views"""
    from scipy.optimize import minimize
    a, m = cut; N = len(a); ce = (d.p.max(0) + d.p.min(0)) / 2
    d.face_colour = d.cc[d.tree.query(np.hstack([d.skin.triangles_center, d.skin.face_normals * .02]), k=5, workers=-1)[1]].mean(1)
    small = lambda n: ((m.reshape(n, N//n, n, N//n).mean((1, 3)) > .5), (a * m[..., None]).reshape(n, N//n, n, N//n, 3).sum((1, 3)) / m.reshape(n, N//n, n, N//n).sum((1, 3)).clip(1)[..., None])
    def edges(im, on): q = ndimage.gaussian_filter(np.where(on[..., None], im, im[on].mean(0)), (1, 1, 0)); return np.sqrt(sum(np.gradient(q, axis=k)**2 for k in (0, 1)).sum(-1))
    def corr(u, v): u, v = u - u.mean(0), v - v.mean(0); return (u * v).sum() / np.sqrt((u * u).sum() * (v * v).sum() + 1e-9)
    def judge(x, n, M, A, E=None):
        im, hit = shot(d, x, ce, n); both = hit & M
        if both.sum() < 20: return 0.
        c = both.sum() / (hit | M).sum() + .6 * corr(im[both], A[both]); return c if E is None else c + .4 * corr(edges(im, hit)[both], E[both])
    def framed(yaw, pit, ld, M):  # scale and shift that put the model's box on the object's box
        n = len(M); ys, xs = np.nonzero(M); w0, h0 = (xs.max() - xs.min() + 1) / n, (ys.max() - ys.min() + 1) / n; uv, _ = Camera((yaw, pit, ld, 1., 0., 0.), ce)(d.cp[::max(1, len(d.cp) // 4000)]); lo, hi = uv.min(0), uv.max(0)
        sc = np.sqrt(w0 * h0 / np.prod(hi - lo)); mid = (lo + hi) / 2 - .5; return np.array([yaw, pit, ld, sc, (xs.max() + xs.min() + 1) / 2 / n - .5 - sc * mid[0], (ys.max() + ys.min() + 1) / 2 / n - .5 - sc * mid[1]])
    M, A = small(64); yaws = np.radians(np.arange(0, 360, 12)) if yaw0 is None else [yaw0]
    tries = [framed(y, p, l, M) for y in yaws for p in (.0, .25, .5) for l in (1., 1.7)]; score = np.array([judge(x, 64, M, A) for x in tries]); pick = []
    for i in np.argsort(-score):
        if all(abs(np.angle(np.exp(1j * (tries[i][0] - tries[k][0])))) > .3 for k in pick): pick.append(i)
        if len(pick) == 4: break
    def refine(x0, n, step, it, E=True):
        M, A = small(n); e = edges(A, M) if E else None; sim = np.vstack([x0] + [x0 + np.eye(6)[i] * q * step for i, q in enumerate((.12, .1, .3, .06 * x0[3], .03, .03))])
        r = minimize(lambda x: -judge(x, n, M, A, e), x0, method='Nelder-Mead', options=dict(initial_simplex=sim, maxiter=it, xatol=1e-5, fatol=1e-5)); return r.x, -r.fun
    best = max((refine(tries[i], 128, 1., 110) for i in pick), key=lambda r: r[1]); x, _ = refine(best[0], 256, .25, 160)
    M, A = small(256); cam = Camera(x, ce); cam.score = judge(x, 256, M, A); return cam

def settle(d, cam, cut, n=512, most=.03, wide=14):
    """small smooth shifts (in picture units) that lay the picture's colour borders on the model's; zero when they do not help"""
    from skimage.registration import optical_flow_tvl1
    a, m = cut; N = len(a); M = m.reshape(n, N//n, n, N//n).mean((1, 3)) > .5; A = a.reshape(n, N//n, n, N//n, 3).mean((1, 3)); im, hit = shot(d, cam.x, cam.ce, n); both = hit & M
    grey = lambda q: q @ [.35, .45, .2]; u, v = grey(im), grey(A); rank = lambda q: np.interp(q, np.quantile(q[both], np.linspace(0, 1, 33)) + np.arange(33) * 1e-9, np.linspace(0, 1, 33)); u, v = rank(u), rank(v); u[~hit] = v[~M] = 1.3  # same tone scale, plain ground
    f = np.array(optical_flow_tvl1(u, v, attachment=8, tightness=.3)); f = np.stack([ndimage.gaussian_filter(np.where(both, q, 0), wide) / ndimage.gaussian_filter(both.astype(float), wide).clip(.05) for q in f]); k = np.linalg.norm(f, axis=0) / (most * n); f /= k.clip(1)
    gy, gx = np.mgrid[:n, :n]; w = ndimage.map_coordinates(v, [gy + f[0], gx + f[1]], order=1, mode='nearest'); before, after = np.abs(u - v)[both].mean(), np.abs(u - w)[both].mean(); cam.settle = f'{np.linalg.norm(f, axis=0)[both].mean() / n * 100:.1f}% (mismatch {before:.3f} to {after:.3f})'
    return f / n if after < .97 * before else f * 0

def projector(d, cam, cut, nudge=True):
    """see(H, HN) -> how well camera cam sees each point (0..1) and the colour of its picture there"""
    a, m = cut; n = len(a); z = n / 1024; inner = ndimage.distance_transform_edt(m) / z; ray = d.skin.ray; shift = settle(d, cam, cut) if nudge else None
    m2 = ndimage.distance_transform_edt(inner < 4, return_distances=False, return_indices=True); clean = a[tuple(m2)]  # no background fringe
    g = (np.arange(256) + .5) / 256; cam(d.p[:1]); _, dirs = rays(cam.x, cam.ce, 256)  # distance picture of the closed skin, near things grown
    loc, ri, _ = ray.intersects_location(np.tile(cam.eye, (len(dirs), 1)), dirs, multiple_hits=False); far = np.full(256 * 256, 99.); far[ri] = np.linalg.norm(loc - cam.eye, axis=1); grown = ndimage.minimum_filter(far.reshape(256, 256), 9)
    def see(H, HN):
        uv, _ = cam(H); eye = cam.eye; v = eye - H; L = np.linalg.norm(v, axis=1); v /= L[:, None]; face = (HN * v).sum(1)
        if shift is not None: q = uv[:, ::-1].T * shift.shape[1] - .5; sv = np.stack([ndimage.map_coordinates(shift[k], q, order=1, mode='nearest') for k in (1, 0)], 1)
        px = (uv + (sv if shift is not None else 0)) * n - .5
        hit = ray.intersects_any(H + HN * .004 + v * .006, v); dep = ndimage.map_coordinates(inner, [px[:, 1], px[:, 0]], order=1, mode='constant')
        gi = np.floor(np.nan_to_num(uv) * 256).astype(int).clip(0, 255); step = L - grown[gi[:, 1], gi[:, 0]] - .06 * np.sqrt(1 - face.clip(0, 1)**2) / face.clip(.2, 1); hit |= step > .035 * np.ptp(d.p, axis=0).max()
        w = np.clip((face - .25) / .3, 0, 1) * np.clip((dep - 2) / 5, 0, 1) * ~hit
        return w, np.stack([ndimage.map_coordinates(clean[..., k], [px[:, 1], px[:, 0]], order=1, mode='nearest') for k in range(3)], 1)
    return see

def painter(d, cut, tone=True, yaw0=None, least=0., nudge=True):
    """paint(H, HN, col): repaint baked colours from the picture: seen points take the picture itself, the others are moved
    the way the seen ones moved (a smooth map learnt from the pairs seen by both)."""
    cam = fit_camera(d, cut, yaw0=yaw0)
    if cam.score < least: paint = lambda H, HN, col: col; paint.cam, paint.see = cam, None; return paint  # the picture does not sit on the model: leave its own paint
    see = projector(d, cam, cut, nudge)
    k = np.random.default_rng(2).choice(len(d.cp), 60000, replace=False); S, C = d.cp[k], d.cc[k]; j = d.skin_tree.query(np.hstack([S, d.tree.data[k, 3:] * 3]))[1]; w, pc = see(S, d.skin.face_normals[j]); use = w > .6
    X, Y = C[use], pc[use]; r = np.random.default_rng(3); cen = X[r.choice(len(X), 1)]
    for _ in range(23): cen = np.vstack([cen, X[np.argmax(((X[:, None] - cen[None])**2).sum(-1).min(1))]])  # spread palette
    for _ in range(8): lab = ((X[:, None] - cen[None])**2).sum(-1).argmin(1); cen = np.array([X[lab == i].mean(0) if (lab == i).any() else cen[i] for i in range(len(cen))])
    num = np.bincount(lab, minlength=24); gain = np.array([np.median(Y[lab == i], 0) - np.median(X[lab == i], 0) if num[i] > 30 else [np.nan]*3 for i in range(24)]); ok = np.isfinite(gain[:, 0])
    def tune(c):
        q = np.exp(-((c[:, None] - cen[ok][None])**2).sum(-1) / (2 * .07**2)) * np.sqrt(num[ok]) + 1e-9; return (c + (q @ gain[ok]) / q.sum(1, keepdims=True)).clip(0, 1)
    def paint(H, HN, col):
        out = np.vstack([tune(c) for c in np.array_split(col, max(1, len(col) // 100000))]) if tone else col
        w, pcol = see(H, HN); return out * (1 - w[:, None]) + pcol * w[:, None]
    paint.cam, paint.see = cam, see; return paint

def picture_from(d, paint, yaw, pitch=.2, n=1024, fill=.86):
    """the painted model on white from another side -> picture, object mask, camera"""
    ce = (d.p.max(0) + d.p.min(0)) / 2; ld = 1.3; uv, _ = Camera((yaw, pitch, ld, 1., 0., 0.), ce)(d.skin.vertices); lo, hi = uv.min(0), uv.max(0); sc = fill / (hi - lo).max(); mid = (lo + hi) / 2 - .5
    cam = Camera((yaw, pitch, ld, sc, -sc * mid[0], -sc * mid[1]), ce); eye, v = rays(cam.x, ce, n); o = np.tile(eye, (n * n, 1)); loc, ri, t = d.skin.ray.intersects_location(o, v, multiple_hits=False)
    N = smooth_at(d.skin, t, loc); col = d.cc[d.tree.query(np.hstack([loc, N * .02]), k=3, workers=-1)[1]].mean(1); im = np.ones((n * n, 3)); im[ri] = paint(loc, N, col) if paint else col; on = np.zeros(n * n, bool); on[ri] = True
    return im.reshape(n, n, 3), on.reshape(n, n), cam

def add_view(d, paint, cam, made, on, render=None, least=.85):
    """paint again, with a repainted picture (PIL) of the model from cam under the first picture. made must keep the outline of the
    render it was made from: returns the agreement of the outlines, and the old paint when that is too low"""
    a = np.asarray(made.convert('RGB').resize(on.shape[::-1], Image.LANCZOS), float) / 255; far = a[~ndimage.binary_dilation(on, iterations=24)]; ground = np.median(far, 0) if len(far) else np.ones(3)
    outline = lambda a: ndimage.binary_fill_holes(ndimage.binary_opening(np.abs(a - ground).max(2) > .08, iterations=2)); overlap = lambda s: (s & on).sum() / max((s | on).sum(), 1); shape = outline(a); iou = overlap(shape)
    if shape.any():  # image models like to resize or move the object a little: lay its box on the box of the render
        box = lambda s: np.array([[np.flatnonzero(s.any(1 - k))[[0, -1]] for k in (0, 1)]], float)[0]; b0, b1 = box(shape), box(on); k = np.ptp(b0, axis=1) / np.ptp(b1, axis=1).clip(1)
        if (np.abs(np.log(k)) < .4).all():
            g = np.indices(on.shape); q = [(g[i] - b1[i, 0]) * k[i] + b0[i, 0] for i in (0, 1)]; a2 = np.stack([ndimage.map_coordinates(a[..., c], q, order=1, mode='constant', cval=ground[c]) for c in range(3)], -1); shape2 = outline(a2)
            if overlap(shape2) > iou: a, shape, iou, cam.fitted = a2, shape2, overlap(shape2), [round(float(v), 2) for v in k]
    if iou < least: return paint, iou
    if not hasattr(d, 'face_colour'): d.face_colour = d.cc[d.tree.query(np.hstack([d.skin.triangles_center, d.skin.face_normals * .02]), k=5, workers=-1)[1]].mean(1)
    if render is not None:  # keep the brush work, move the broad colour halfway to the model's
        both_on = (on & shape).astype(float); soft = ndimage.gaussian_filter(both_on, 40).clip(.02); a = a + .5 * np.stack([ndimage.gaussian_filter((render[..., c] - a[..., c]) * both_on, 40) / soft for c in range(3)], -1)
    pic, m = cutout(Image.fromarray((a.clip(0, 1) * 255).round().astype('u1')), (on & shape).astype(float)); see = projector(d, cam, (pic, m)); first = paint.see if paint else None
    def both(H, HN, col):
        base = paint(H, HN, col) if paint else col; w, c = see(H, HN); keep = first(H, HN)[0] if first else 0.; w = (w * (1 - keep))[:, None]; return base * (1 - w) + c * w
    both.cam, both.see = getattr(paint, 'cam', cam), first; return both, iou
