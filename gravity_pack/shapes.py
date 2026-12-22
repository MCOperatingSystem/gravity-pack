# SPDX-License-Identifier: GPL-3.0-or-later
"""Wraps any mesh in a few convex pieces that fully contain it.

If the pieces of two objects don't overlap, the objects can't either. That makes one cheap check
enough for models of any size.
"""
import bmesh
import numpy as np


def _directions(n):
    k = np.arange(n) + .5
    z = 1 - 2 * k / n
    a = np.pi * (1 + 5 ** .5) * k
    r = np.sqrt(1 - z * z)
    return np.stack([np.cos(a) * r, np.sin(a) * r, z], 1)


_AXES = np.concatenate([np.eye(3), -np.eye(3)])
FEW = np.concatenate([_AXES, _directions(42)])
MANY = np.concatenate([_AXES, _directions(154)])
_CORNERS = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)


class Hull:
    """Convex: its corners, triangles, and planes (n . p <= d inside)."""

    def __init__(self, points):
        bm = bmesh.new()
        try:
            for p in points:
                bm.verts.new(p)
            bmesh.ops.convex_hull(bm, input=bm.verts, use_existing_faces=False)
            bmesh.ops.triangulate(bm, faces=bm.faces)
            bm.verts.index_update()
            tris = np.array([[v.index for v in f.verts] for f in bm.faces], int).reshape(-1, 3)
            pts = np.array([v.co for v in bm.verts], float).reshape(-1, 3)
        finally:
            bm.free()
        used = np.unique(tris)
        lookup = np.zeros(len(pts), int)
        lookup[used] = np.arange(len(used))
        self.verts, self.tris = pts[used], lookup[tris]
        self.volume, self.n, self.d = 0., np.zeros((0, 3)), np.zeros(0)
        if len(self.tris) < 4:
            return
        mid = self.verts.mean(0)
        a, b, c = (self.verts[self.tris[:, i]] for i in range(3))
        n = np.cross(b - a, c - a)
        size = np.linalg.norm(n, axis=1)
        flip = np.einsum("ij,ij->i", n, a - mid) < 0
        self.tris[flip] = self.tris[flip][:, ::-1]
        n[flip] *= -1
        self.volume = float(np.einsum("ij,ij->i", n, a - mid).sum() / 6)
        ok = size > 1e-12 * max(size.max(), 1e-30)
        self.n = n[ok] / size[ok, None]
        self.d = np.einsum("ij,ij->i", self.n, a[ok])

    def outside(self, points):
        """How far each point sticks out (negative: how deep it is inside)."""
        if not len(self.n):
            return np.zeros(len(points))
        out = np.full(len(points), -np.inf)
        for i in range(0, len(self.n), 64):
            out = np.maximum(out, (points @ self.n[i:i + 64].T - self.d[i:i + 64]).max(1))
        return out


    def ahead(self, points, ways):
        """How far each point can go in its direction before it leaves the hull."""
        if not len(self.n):
            return np.zeros(len(points))
        far = np.full(len(points), np.inf)
        for i in range(0, len(self.n), 64):
            n = self.n[i:i + 64].T
            speed = ways @ n
            with np.errstate(divide="ignore", invalid="ignore"):
                t = np.where(speed > 1e-6, (self.d[i:i + 64] - points @ n) / speed, np.inf)
            far = np.minimum(far, t.min(1))
        return np.where(np.isfinite(far), np.maximum(far, 0), 0)


def extremes(points, directions=FEW):
    best = np.concatenate([(points @ directions[i:i + 16].T).argmax(0) for i in range(0, len(directions), 16)])
    return points[np.unique(best)]


def grown(hull, by):
    """The hull with at least `by` more on every side."""
    if by <= 0:
        return hull
    if len(hull.n):
        mid = hull.verts.mean(0)
        inner = float((hull.d - hull.n @ mid).min())
        if inner > .4 * float(np.linalg.norm(hull.verts - mid, axis=1).max()):    # chunky: just scale it
            return Hull(mid + (hull.verts - mid) * (1 + by / inner))
    return Hull((hull.verts[:, None] + _CORNERS[None] * by).reshape(-1, 3))


def around(points, grow, size, directions=FEW):
    """A simple hull that holds all the points with `grow` to spare."""
    points = np.unique(points, axis=0)
    some = extremes(points, directions) if len(points) > 3000 else points
    hull = Hull(some)
    for _ in range(4):
        if len(some) == len(points) or not len(hull.n):
            break
        out = hull.outside(points)
        if out.max() < size * .003:
            break
        far = points[np.argsort(out)[-200:]]
        some = np.unique(np.concatenate([some, extremes(far, FEW[:14]), points[[out.argmax()]]]), axis=0)
        hull = Hull(some)
    spare = float(max(hull.outside(points).max(), 0)) if len(hull.n) else 0.
    spare = 0. if spare < size * 1e-6 else spare
    if not len(hull.verts):         # a single point or a line
        hull.verts = some
    for _ in range(12):
        bigger = grown(hull, spare + grow)
        if not len(bigger.n) or bigger.outside(points).max() <= -grow + size * 1e-5:
            return bigger
        spare = max(spare * 1.6, size * .001)
    low, high = points.min(0), points.max(0)
    return Hull((low + high) / 2 + _CORNERS * ((high - low) / 2 + grow + size * 1e-5))


def light(hull, by, size, most=40):
    """A stand-in for the physics with few corners, about `by` bigger. Nearly exact, not a guarantee."""
    if not len(hull.n):
        return Hull((hull.verts[:, None] + _CORNERS[None] * by).reshape(-1, 3))
    out = hull
    if len(hull.verts) > 16:
        some = extremes(hull.verts, FEW[:14])
        while True:
            out = Hull(some)
            off = out.outside(hull.verts) if len(out.n) else np.linalg.norm(hull.verts - hull.verts[0], axis=1)
            if len(some) >= most or off.max() < size * .002:
                break
            some = np.concatenate([some, hull.verts[[off.argmax()]]])
    # push every corner out so that the faces around it move by that much
    flat = np.ptp(out.verts, axis=0).min() < size * .004 or not len(out.n)
    if flat:
        return Hull((out.verts[:, None] + _CORNERS[None] * by).reshape(-1, 3))
    moved = out.verts.copy()
    for i, v in enumerate(out.verts):
        n = out.n[np.abs(out.n @ v - out.d) < size * 1e-5]
        if len(n):
            way = n.mean(0)
            way /= max(np.linalg.norm(way), 1e-9)
            moved[i] = v + way * min(by / max(float((n @ way).min()), 1e-3), by * 4)
    return Hull(moved)


def hollow(soup):
    return _Piece(soup).hollow > .012 * float(np.ptp(soup.reshape(-1, 3), axis=0).max())


def some(points, most=3000):
    """Evenly picked: enough to judge by, and much faster for heavy meshes."""
    return points[::-(-len(points) // most)]


def simplify(soup, cells=96, limit=20000):
    """Fewer triangles for heavy meshes. Also returns how far the surface may have moved."""
    if len(soup) <= limit:
        return soup, 0.
    flat = soup.reshape(-1, 3)
    low = flat.min(0)
    step = max(float((flat.max(0) - low).max()) / cells, 1e-9)
    ids = np.round((flat - low) / step).astype(np.int64)
    moved = float(np.linalg.norm(ids * step + low - flat, axis=1).max())
    keys = np.sort((ids[:, 0] * 1000003 + ids[:, 1] * 1009 + ids[:, 2]).reshape(-1, 3), axis=1)
    _, first = np.unique(keys, axis=0, return_index=True)
    return (ids * step + low).reshape(-1, 3, 3)[first], moved


def sketch(soup, most):
    """At most about that many triangles, to look at."""
    for cells in (96, 64, 40, 24, 14):
        if len(soup) <= most:
            break
        soup, _ = simplify(soup, cells, most)
    return soup


def clip(soup, axis, at):
    """Cuts triangles in two at a plane: (below, above)."""
    side = soup[:, :, axis] > at
    count = side.sum(1)
    out = []
    for up in (False, True):
        inside = side if up else ~side
        k = count if up else 3 - count
        parts = [soup[k == 3]]
        for n in (1, 2):
            t, ins = soup[k == n], inside[k == n]
            if not len(t):
                continue
            alone = (ins if n == 1 else ~ins).argmax(1)     # the corner that is by itself
            rows = np.arange(len(t))
            a, b, c = (t[rows, (alone + i) % 3] for i in range(3))

            def cross(p, q):
                f = (at - p[:, axis]) / (q[:, axis] - p[:, axis])
                return p + (q - p) * f[:, None]
            ab, ac = cross(a, b), cross(a, c)
            parts += [np.stack([a, ab, ac], 1)] if n == 1 else [np.stack([b, c, ac], 1), np.stack([b, ac, ab], 1)]
        out.append(np.concatenate(parts))
    return out


class _Piece:
    def __init__(self, soup, hull=None):
        self.soup = soup
        points = soup.reshape(-1, 3)
        self.hull = hull or Hull(extremes(some(points)))
        soup = some(soup)
        # hollows: places where a step off the surface is still inside the hull
        normal = np.cross(soup[:, 1] - soup[:, 0], soup[:, 2] - soup[:, 0])
        area = np.linalg.norm(normal, axis=1)
        total = area.sum()
        self.hollow = 0.
        if total > 0:
            free = self.hull.ahead(soup.mean(1), normal / np.maximum(area, 1e-30)[:, None])
            self.hollow = float((free * area).sum() / total)

    def split(self):
        low, high = self.soup.min((0, 1)), self.soup.max((0, 1))
        long = (high - low).max()
        best = None
        for axis in range(3):
            if high[axis] - low[axis] < long * .15:
                continue
            for f in (.5, .25, .75):
                parts = clip(self.soup, axis, low[axis] + (high[axis] - low[axis]) * f)
                if not len(parts[0]) or not len(parts[1]):
                    continue
                hulls = [Hull(extremes(some(p.reshape(-1, 3)))) for p in parts]
                # equal: rather through the middle of the longest side
                cost = sum(h.volume for h in hulls) + self.hull.volume * (
                    .04 * abs(f - .5) + .02 * (1 - (high[axis] - low[axis]) / long))
                if best is None or cost < best[0]:
                    best = cost, parts, hulls
        return [_Piece(p, h) for p, h in zip(best[1], best[2])] if best else None


def pieces(soup, most, exact=1.):
    """Groups of points; the hulls around them follow the shape, hollows included. More exact: it takes
    more pieces before a hollow is left filled."""
    off, waste = .012 / exact, .03 / exact
    size = float(np.ptp(soup.reshape(-1, 3), axis=0).max())
    if np.einsum("ij,ij->i", soup[:, 0], np.cross(soup[:, 1], soup[:, 2])).sum() < 0:
        soup = soup[:, ::-1]        # inside out
    todo, done = [_Piece(soup)], []
    while todo and len(todo) + len(done) < most:
        todo.sort(key=lambda p: p.hollow * p.hull.volume)
        piece = todo.pop()
        parts = piece.split() if piece.hollow > size * off else None
        if parts:
            todo += parts
        else:
            done.append(piece)
    done += todo
    groups = [(p.hull.volume, p.soup.reshape(-1, 3), p.hull) for p in done]
    tried = {}
    while len(groups) > 1:      # put back together what didn't need cutting
        best = None
        for i in range(len(groups)):
            for j in range(i):
                a, b = groups[i], groups[j]
                if ((a[2].verts.min(0) > b[2].verts.max(0) + size * .01)
                        | (b[2].verts.min(0) > a[2].verts.max(0) + size * .01)).any():
                    continue
                pair = id(a[2]), id(b[2])
                if pair not in tried:
                    tried[pair] = Hull(extremes(np.concatenate([a[2].verts, b[2].verts]))), a, b   # a, b: ids stay taken
                hull = tried[pair][0]
                shared = np.minimum(a[2].verts.max(0), b[2].verts.max(0)) - np.maximum(
                    a[2].verts.min(0), b[2].verts.min(0))
                both = max(a[0] + b[0] - float(np.prod(np.maximum(shared, 0))), a[0], b[0])
                extra = hull.volume - both
                if extra < waste * hull.volume and (best is None or extra < best[0]):
                    best = extra, i, j, hull, both
        if not best:
            break
        _, i, j, hull, both = best
        joined = both, np.concatenate([groups[i][1], groups[j][1]]), hull
        groups = [g for k, g in enumerate(groups) if k not in (i, j)] + [joined]
    return [g[1] for g in groups]
