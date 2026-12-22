# SPDX-License-Identifier: GPL-3.0-or-later
"""Runs in its own quiet Blender in the background: lets the shapes fall, shakes them, and makes sure
no two overlap. Writes where everything is to the job folder as it goes."""
import functools
import json
import math
import os
import random
import shutil
import sys
import threading
import time

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import convex_hull_2d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shapes  # noqa: E402

print = functools.partial(print, flush=True)
FOLDER = sys.argv[sys.argv.index("--") + 1]
FPS, SUBSTEPS = 30, 4
BODIES = 1000           # most convex pieces in one run
EXACT = 24              # most pieces for one that can be seen
OK, NO_ROOM = 0, 1


def watch_parent():
    """The pipe closes when Blender quits or crashes: don't stay behind."""
    try:
        while sys.stdin.buffer.read(1):
            pass
    finally:
        shutil.rmtree(FOLDER, ignore_errors=True)
        os._exit(3)


def put(name, write):
    path = os.path.join(FOLDER, name)
    with open(path + ".part", "wb") as f:
        write(f)
    for _ in range(20):
        try:
            os.replace(path + ".part", path)
            return
        except PermissionError:     # Windows, while the other side reads it
            time.sleep(.02)


def tell(stage, done):
    put("progress.json", lambda f: f.write(json.dumps({"stage": stage, "done": round(done, 3)}).encode()))


class Shape:
    def __init__(self, soup, scale, gap, slop, most, exact=1.):
        soup = soup.astype(float) * scale
        soup, moved = shapes.simplify(soup)
        points = soup.reshape(-1, 3)
        size = float(np.ptp(points, axis=0).max())
        groups = shapes.pieces(soup, most, exact) if most > 1 else [points]
        rough = [shapes.Hull(shapes.extremes(g)) for g in groups]
        volumes = np.array([max(h.volume, 1e-9) for h in rough])
        self.centre = (np.array([h.verts.mean(0) if len(h.verts) else g.mean(0)
                                 for h, g in zip(rough, groups)]) * volumes[:, None]).sum(0) / volumes.sum()
        flat = size * .008      # planes and other flat things still need a body
        look = shapes.MANY if len(groups) == 1 else shapes.FEW
        self.real = [shapes.around(g - self.centre, gap / 2 + moved, size, look) for g in groups]
        self.body = [shapes.light(h, flat if np.ptp(h.verts, axis=0).min() < flat else slop, size,
                                  60 if len(groups) == 1 else 32) for h in self.real]
        self.volume = sum(h.volume for h in self.body)
        # hollows only get filled partly by others
        self.takes = (self.volume + shapes.Hull(shapes.extremes(points)).volume) / 2
        self.radius = max(float(np.linalg.norm(h.verts, axis=1).max()) for h in self.body)
        self.verts = np.concatenate([h.verts for h in self.real])
        start = np.cumsum([0] + [len(h.verts) for h in self.real])
        self.firsts = start[:-1]        # one corner of each piece
        self.tris = np.concatenate([h.tris + s for h, s in zip(self.real, start)]).tolist()
        self.piece = np.concatenate([[k] * len(h.tris) for k, h in enumerate(self.real)])   # of each triangle
        self.normals = np.concatenate([np.cross(h.verts[h.tris[:, 1]] - h.verts[h.tris[:, 0]],
                                                h.verts[h.tris[:, 2]] - h.verts[h.tris[:, 0]]) for h in self.real])
        self.normals /= np.maximum(np.linalg.norm(self.normals, axis=1), 1e-12)[:, None]
        self.meshes, self.whole = [], None

    def make_meshes(self):
        if not self.meshes:
            for h in self.body:
                me = bpy.data.meshes.new("piece")
                me.from_pydata(h.verts.tolist(), [], h.tris.tolist())
                self.meshes.append(me)
        return self.meshes

    def make_whole(self):
        """All of it as one mesh, for when it lies still and only holds up others."""
        if not self.whole:
            self.whole = bpy.data.meshes.new("still")
            starts = np.cumsum([0] + [len(h.verts) for h in self.body])
            self.whole.from_pydata(np.concatenate([h.verts for h in self.body]).tolist(), [],
                                   np.concatenate([h.tris + n for h, n in zip(self.body, starts)]).tolist())
        return self.whole


def planes_box(centre, width):
    return [(np.array(n, float), float(np.dot(n, centre)) + width / 2)
            for n in ((1, 0), (-1, 0), (0, 1), (0, -1))]


def planes_around(ring, reach):
    """The straight walls of a convex outline."""
    middle = np.mean(ring, axis=0)
    planes = []
    for p, q in zip(ring, ring[1:] + ring[:1]):
        n = np.array([(q - p)[1], -(q - p)[0]])
        if np.linalg.norm(n) < reach * 1e-5:
            continue
        n /= np.linalg.norm(n)
        if n @ (p - middle) < 0:
            n = -n
        if not any(m @ n > .9999 for m, _ in planes):
            planes.append((n, float(n @ p)))
    return planes


def look_inside(tree, low, high):
    """The inner outline of a container, seen from its middle: (planes, rim height)."""
    mid = (low + high) / 2
    tall = high[2] - low[2]
    reach = float(np.linalg.norm(high[:2] - low[:2]))
    angles = [2 * math.pi * k / 48 for k in range(48)]
    levels = [low[2] + tall * (i + .5) / 24 for i in range(24)]
    rims, hits = [], []
    for a in angles:
        way = Vector((math.cos(a), math.sin(a), 0))
        found = [(z, hit[3]) for z in levels
                 if (hit := tree.ray_cast(Vector((mid[0], mid[1], z)), way, reach))[0] is not None]
        hits.append(found)
        if found:
            rims.append(found[-1][0] + tall / 48)
    rim = float(np.sort(rims)[int(len(rims) * .3)]) if rims else float(high[2])
    edge = []
    for a, found in zip(angles, hits):
        c, s = math.cos(a), math.sin(a)
        near = [d for z, d in found if low[2] + (rim - low[2]) * .5 <= z <= rim]
        side = min((high[0] - low[0]) / 2 / max(abs(c), 1e-6), (high[1] - low[1]) / 2 / max(abs(s), 1e-6))
        d = min(near) if near else side
        edge.append((mid[0] + c * d, mid[1] + s * d))
    ring = [np.array(edge[i]) for i in convex_hull_2d(edge)]
    return planes_around(ring, reach), rim


def outline(soup):
    """The outside of the object used as bounds, facing outwards. An odd shape counts as it is when it's one
    solid thing; anything open, hollow or in parts gets the simplest shape around all of it."""
    soup, _ = shapes.simplify(soup)
    points = np.unique(soup.reshape(-1, 3), axis=0)
    hull = shapes.Hull(points if len(points) < 3000 else shapes.extremes(points, shapes.MANY))
    size = float(np.ptp(points, axis=0).max())
    if hull.volume < size ** 3 * 1e-5:
        raise SystemExit("flat bounds")
    around = hull.verts[hull.tris]
    volume = float(np.einsum("ij,ij->i", soup[:, 0], np.cross(soup[:, 1], soup[:, 2])).sum() / 6)
    if volume < 0:
        soup, volume = soup[:, ::-1], -volume
    if not .35 < volume / hull.volume < .97:
        return around
    _, ids = np.unique(np.round(soup.reshape(-1, 3) / size, 5), axis=0, return_inverse=True)
    ids = ids.reshape(-1, 3)
    edges = np.sort(np.concatenate([ids[:, [0, 1]], ids[:, [1, 2]], ids[:, [2, 0]]]), axis=1)
    _, times = np.unique(edges[edges[:, 0] != edges[:, 1]], axis=0, return_counts=True)
    return soup if (times == 2).all() else around


def area_of(planes, middle, reach):
    """Rough area inside the planes."""
    g = np.linspace(-reach, reach, 60)
    pts = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2) + middle
    inside = np.all([pts @ n <= d for n, d in planes], axis=0)
    return float(inside.mean()) * (2 * reach) ** 2


class World:
    def __init__(self):
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o)
        self.scene = s = bpy.context.scene
        s.render.fps, s.frame_start, s.frame_end = FPS, 1, 100000
        if s.rigidbody_world:
            bpy.ops.rigidbody.world_remove()
        bpy.ops.rigidbody.world_add()
        w = self.world = s.rigidbody_world
        w.collection = bpy.data.collections.new("bodies")
        w.substeps_per_frame, w.solver_iterations = SUBSTEPS, 12
        w.point_cache.frame_end = 100000
        self.frame = 1

    def add(self, name, data, shape, friction, active=False, parent=None):
        o = bpy.data.objects.new(name, data)
        self.scene.collection.objects.link(o)
        self.world.collection.objects.link(o)
        b = o.rigid_body
        b.type = 'ACTIVE' if active else 'PASSIVE'
        b.collision_shape = shape
        b.use_margin, b.collision_margin = True, .004
        b.friction, b.restitution = friction, 0
        o.rotation_mode = 'QUATERNION'
        o.parent = parent
        return o

    def wall(self, n, d, low, high, thick, wide, friction, middle):
        me = bpy.data.meshes.get("wall") or bpy.data.meshes.new("wall")
        if not me.vertices:
            c = [(x, y, z) for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]
            me.from_pydata(c, [], shapes.Hull(np.array(c)).tris.tolist())
        # bake the size in: rigid bodies don't like scaled objects
        me = me.copy()
        me.transform(Matrix.Diagonal((thick, wide, high - low, 1)))
        o = self.add("wall", me, 'BOX', friction)
        along = middle - n * (n @ middle)
        o.location = (*(n * (d + thick / 2) + along), (low + high) / 2)
        o.rotation_quaternion = Quaternion((0, 0, 1), math.atan2(n[1], n[0]))
        return o

    def step(self):
        self.frame += 1
        self.scene.frame_set(self.frame)


def main():
    with open(os.path.join(FOLDER, "job.json")) as f:
        job = json.load(f)
    data = np.load(os.path.join(FOLDER, "job.npz"))
    rng = random.Random(job["seed"])
    mode = job["mode"]
    soups = [data[f"s{i}"] for i in range(job["shapes"])]
    units = job["units"]        # shape, location, quaternion
    tell("Looking at the shapes", 0)

    # everything is worked out at a size the physics is good at: about 2 units an object
    spans = [float(np.ptp(s.reshape(-1, 3), axis=0).max()) for s in soups]
    scale = 2 / max(float(np.median([spans[u[0]] for u in units])), 1e-9)
    gap, slop = job["gap"] * scale, .008
    floor = job["floor"] * scale
    spot = np.array(job["spot"], float) * scale
    static = data["static"].astype(float) * scale
    tree = bounds = None
    if mode == "BOUNDS":
        bounds = outline(data["container"].astype(float) * scale)
        normal = np.cross(bounds[:, 1] - bounds[:, 0], bounds[:, 2] - bounds[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-12)[:, None]
        things, whole = static, np.concatenate([static, bounds])
        tree = BVHTree.FromPolygons(whole.reshape(-1, 3).tolist(),
                                    np.arange(len(whole) * 3).reshape(-1, 3).tolist())
        edge_tree = BVHTree.FromPolygons(bounds.reshape(-1, 3).tolist(),
                                         np.arange(len(bounds) * 3).reshape(-1, 3).tolist())
        # poured in from above, so without a lid at first
        static = np.concatenate([things, bounds[normal[:, 2] < .2]])
    elif len(static):
        tree = BVHTree.FromPolygons(static.reshape(-1, 3).tolist(),
                                    np.arange(len(static) * 3).reshape(-1, 3).tolist())
    box = None
    if mode == "CONTAINER":
        box = data["container"].astype(float) * scale
        c_tree = BVHTree.FromPolygons(box.reshape(-1, 3).tolist(), np.arange(len(box) * 3).reshape(-1, 3).tolist())
        c_low, c_high = box.min((0, 1)), box.max((0, 1))

    count = max(len(units), job["count"])
    cut = [shapes.hollow(shapes.simplify(s.astype(float))[0]) if len(soups) < 200 else True for s in soups]
    many = sum(cut[units[i % len(units)][0]] for i in range(count))
    if job["fill"]:
        many = max(many, 150)
    # when there are few they're all exact from the start, else simple first and refined where it shows
    # one by one only a few move at a time, so then they're always exact
    one, simple = job.get("one"), many * EXACT > BODIES and not job.get("one")
    most = max(1, min(6, BODIES // max(many, 1))) if simple else EXACT
    began, forms = time.time(), []
    for i, soup in enumerate(soups):
        late = time.time() - began > (150 if one else 40)
        forms.append(Shape(soup, scale, gap, slop, 1 if late or not cut[i] else most, 1 if simple else 3))
        simple |= late and cut[i] and not one
        tell("Looking at the shapes", (i + 1) / len(soups))

    def average():
        return float(np.mean([forms[u[0]].takes for u in units]))

    if mode == "CONTAINER":
        planes, rim = look_inside(c_tree, c_low, c_high)
        middle = (c_low[:2] + c_high[:2]) / 2
        reach = float((c_high - c_low)[:2].max()) / 2
        # no use pouring in more copies than can fit
        fits_in = area_of(planes, middle, reach) * (rim - c_low[2]) * .75 / average()
        count = int(max(min(fits_in, job["limit"] if job["fill"] else count), len(units)))
    elif mode == "BOUNDS":
        corners = bounds.reshape(-1, 3)
        c_low, c_high = corners.min(0), corners.max(0)
        middle, reach, rim = (c_low[:2] + c_high[:2]) / 2, float((c_high - c_low)[:2].max()) / 2, floor
        flat = [Vector(p) for p in np.unique(corners[:, :2].round(5), axis=0)]
        planes = planes_around([np.array(flat[i]) for i in convex_hull_2d(flat)], reach)
        fits_in = area_of(planes, middle, reach) * (c_high[2] - c_low[2]) * .65 / average()
        count = int(max(min(fits_in, job["limit"] if job["fill"] else count), len(units)))
    else:
        middle = spot[:2]

    who = [i % len(units) for i in range(count)]            # which selected thing each one is (a copy of)
    form = [forms[units[w][0]] for w in who]
    total = sum(f.takes for f in form)
    biggest = max(f.radius for f in form)
    if mode == "BOX":
        width = job["width"] * scale or max((total / .55) ** (1 / 3), biggest * 2.02)
        planes, rim, reach = planes_box(middle, width), floor, width / 2
    elif mode == "HEAP":
        width = max((total * 2.2) ** (1 / 3) * 1.25, biggest * 2.02)
        planes, reach = planes_box(middle, width), width / 2
        rim = floor
    # for drawing it on the way, as seen from each object's own origin
    put("looks.npz", lambda f: np.savez(f, **{
        f"s{i}": shapes.sketch(soup.astype(float), max(300, min(3000, 600000 // count))).astype(np.float32)
        for i, soup in enumerate(soups)}))
    put("plan.json", lambda f: f.write(json.dumps(who).encode()))

    # where they start: layers above the spot, big ones first
    top = float(c_high[2]) if mode == "BOUNDS" else floor
    if len(static):
        near = static.reshape(-1, 3)
        inside = np.all([near[:, :2] @ n <= d + biggest for n, d in planes], axis=0)
        if inside.any():
            top = max(top, float(near[inside, 2].max()))
    order = list(range(count))
    rng.shuffle(order)
    if mode in ("CONTAINER", "BOUNDS"):      # may overflow: the selected ones go in first, the rest well mixed
        order.sort(key=lambda i: i >= len(units))
    else:                       # small ones trickle down between the big ones
        order.sort(key=lambda i: -math.floor(math.log2(form[i].radius)))
    start = [None] * count
    balls = np.empty((count, 4))        # each one's surrounding ball: middle, radius
    sides, edge = np.array([n for n, _ in planes]), np.array([d for _, d in planes])
    for k, i in enumerate(order):
        r = form[i].radius * 1.01
        tries = np.array([(rng.uniform(-reach, reach), rng.uniform(-reach, reach)) for _ in range(60)]) + middle
        tries = tries[(tries @ sides.T <= edge - r).all(1)]
        if not len(tries):
            tries = np.array([middle], float)
        z = np.full(len(tries), top + .05 + r)
        if k:
            gone = ((tries[:, None] - balls[None, :k, :2]) ** 2).sum(2)
            over = (r + balls[:k, 3]) ** 2 - gone
            z = np.maximum(z, np.where(over > 0, balls[:k, 2] + np.sqrt(np.maximum(over, 0)), -np.inf).max(1))
        best = z.argmin()
        balls[k] = (*tries[best], z[best], r)
        q = Quaternion(units[who[i]][2])
        if job["tumble"]:
            a, b, c = rng.random(), rng.random() * 2 * math.pi, rng.random() * 2 * math.pi
            q = Quaternion((math.sqrt(1 - a) * math.sin(b), math.sqrt(1 - a) * math.cos(b),
                            math.sqrt(a) * math.sin(c), math.sqrt(a) * math.cos(c)))
        start[i] = Vector(balls[k, :3]), q
    sky = float(balls[:, 2].max()) + 3 * biggest

    slip = .6 if mode == "HEAP" else .15
    size = max(reach * 8, biggest * 20, 20)
    # below everything there is, so nothing falls forever
    ground = min(floor, float(static[:, :, 2].min())) if len(static) else floor
    bodies = [None] * count

    def build(solid, top, which, still=()):
        """The physics world: what's solid, walls up to the top, and the objects at their start.
        still: these don't move, they only hold up the others."""
        world = World()
        if len(solid):
            me = bpy.data.meshes.new("things")
            me.from_pydata(solid.reshape(-1, 3).tolist(), [], np.arange(len(solid) * 3).reshape(-1, 3).tolist())
            world.add("things", me, 'MESH', slip)
        me = bpy.data.meshes.new("floor")
        around = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        me.from_pydata([(x * size, y * size, z * 2) for x, y, z in around], [],
                       shapes.Hull(np.array(around, float)).tris.tolist())
        o = world.add("floor", me, 'BOX', slip)
        o.location = (*middle, ground - 2)
        if mode != "HEAP":
            # no longer than needed, or every wall is tested against every object all the time
            thick = biggest * 1.5 + .5
            order = sorted(planes, key=lambda p: math.atan2(p[0][1], p[0][0]))
            for (n0, d0), (n, d), (n1, d1) in zip(order[-1:] + order[:-1], order, order[1:] + order[:1]):
                a, b = (np.linalg.solve(np.array([n, m]), np.array([d, e])) for m, e in ((n0, d0), (n1, d1)))
                turn = min(max(math.acos(min(max(float(n @ m), -1), 1)) for m in (n0, n1)), 2.6)
                wide = float(np.linalg.norm(a - b)) + 2 * thick * math.tan(turn / 2) + .1
                world.wall(n, d, rim, top, thick, wide, .05, (a + b) / 2)
        bodies[:] = [None] * count
        for i in which:
            meshes = form[i].make_meshes()
            if len(meshes) == 1:
                o = world.add("one", meshes[0], 'CONVEX_HULL', slip, True)
            else:
                o = world.add("one", meshes[0], 'COMPOUND', slip, True)
                for me in meshes:
                    world.add("part", me, 'CONVEX_HULL', slip, True, o)
            o.rigid_body.linear_damping, o.rigid_body.angular_damping = .6, .8 if mode == "HEAP" else .5
            # not the real weights: heavy things on light ones would squash into them
            o.rigid_body.mass = min(max(form[i].volume, 1e-3) ** (1 / 3), 3)
            o.location, o.rotation_quaternion = start[i]
            bodies[i] = o
        for i in still:
            o = world.add("still", form[i].make_whole(), 'MESH', slip)
            o.location, o.rotation_quaternion = Vector(pose[i, :3]), Quaternion(pose[i, 3:])
        world.scene.frame_set(1)
        return world

    pose = np.zeros((count, 7))
    pose[:, 3] = 1
    world = build(static, sky, () if one else range(count))

    def poses():
        out = pose.copy()
        for i, o in enumerate(bodies):
            if o is None:
                continue
            loc, q, _ = o.matrix_world.decompose()
            out[i] = (*loc, *q)
        return out

    waiting = np.zeros(count)       # one by one: 1 for what isn't there yet

    def give(name, pose, state=None):
        out = pose.copy()
        for i in range(count):      # from the middle of the body back to the object's own origin
            out[i, :3] = (pose[i, :3] - np.array(Quaternion(pose[i, 3:]) @ Vector(form[i].centre))) / scale
        table = np.concatenate([out, (waiting if state is None else state)[:, None]], 1)
        put(name, lambda f: np.save(f, table))

    # fall, shake, rest
    began, last_told = time.time(), 0
    until = began + job["seconds"]
    pose, calm = poses(), 0
    height = max(float(np.nanmax(pose[:, 2])) - floor, 1)

    def run(stage, frames, share, until_calm=True, gravity=None, calm_at=.06):
        nonlocal pose, calm, last_told
        calm = 0
        for f in range(frames):
            if gravity:
                world.scene.gravity = gravity(f)
            world.step()
            if f % 3 and until_calm:
                continue
            new = poses()
            shift = np.nan_to_num(np.abs(new[:, :3] - pose[:, :3]).max(1))      # nan: not in it
            # in a tight pack one or two may keep jittering: don't wait for them
            moved = float(shift.max() if mode == "HEAP" else np.quantile(shift, .97))
            pose = new
            calm = calm + 1 if moved < .008 and shift.max() < calm_at else 0
            if time.time() - last_told > .2:
                last_told = time.time()
                give("live.npy", pose)
                if stage == "Falling":
                    part = 1 - (float(np.nanmax(pose[:, 2])) - floor) / height
                    tell(stage, share[0] + (share[1] - share[0]) * min(max(part, f / frames), 1))
                else:
                    tell(stage, share[0] + (share[1] - share[0]) * f / frames)
            if job.get("debug") and f % 30 == 0:
                print(stage, f, round(time.time() - began, 1), round(moved, 4), round(float(np.nanmax(pose[:, 2])), 2))
            if until_calm and calm >= 4 or time.time() > until:
                break
            time.sleep(.001)

    def drop_one_by_one():
        """Each falls on what lies there already and comes to rest before the next. Only the ones it lands on
        can still give way, so it takes about as long for the last as for the first."""
        nonlocal world, until
        there, low, high, missed = [], np.zeros((count, 3)), np.zeros((count, 3)), 0
        waiting[:] = 1
        height = floor if mode == "HEAP" else rim

        def measure(i):
            v = form[i].verts @ np.array(Quaternion(pose[i, 3:]).to_matrix()).T + pose[i, :3]
            low[i], high[i] = v.min(0), v.max(0)

        for k, i in enumerate(order):
            q = start[i][1]
            v = form[i].verts @ np.array(q.to_matrix()).T
            lo, hi = v.min(0), v.max(0)
            # a heap grows where it's poured, in walls the lowest place is next
            near = .5 if mode == "HEAP" else 1
            spots = np.array([(rng.uniform(-reach, reach), rng.uniform(-reach, reach))
                              for _ in range(3 if mode == "HEAP" else 40)]) * near + middle
            inside = (spots[:, None] + v[None, :, :2]) @ sides.T <= edge
            spots = spots[inside.all((1, 2))]
            if not len(spots):
                spots = np.array([middle], float)
            idx = np.array(there, int)
            under = [idx[((low[idx, :2] < p + hi[:2]) & (high[idx, :2] > p + lo[:2])).all(1)] for p in spots]
            tops = [high[u, 2].max() if len(u) else top if len(static) else floor for u in under]
            best = int(np.argmin(tops))
            z = max(tops[best], top if len(static) else floor) - lo[2] + .1
            start[i] = Vector((*spots[best], z)), q
            pose[i] = (*start[i][0], *q)
            # those it may land on, unless something rests on them
            free_ones = [int(j) for j in under[best] if not any(
                low[m, 2] > low[j, 2] and (low[m] < high[j] + .05).all() and (high[m] > low[j] - .05).all()
                for m in there if m != j)]
            for j in free_ones:
                start[j] = Vector(pose[j, :3]), Quaternion(pose[j, 3:])
            moving = [i, *free_ones]
            waiting[i] = 0
            world = build(static, max(height, z) + 3 * biggest, moving, [j for j in there if j not in free_ones])
            until = time.time() + 45
            part = .92 / count
            run(f"Dropping {k + 1} of {count}", 60 + int(12 * max(z - floor, 0) ** .5) + 150, (part * k, part * (k + 1)),
                calm_at=.012)
            pose[:] = poses()
            for j in moving:
                measure(j)
            if mode in ("CONTAINER", "BOUNDS") and not pose[i, 2] < (rim if mode == "CONTAINER" else c_high[2]):
                pose[i], waiting[i] = np.nan, 1
                missed += 1
                if missed > 8:      # it's full
                    pose[order[k + 1:]] = np.nan
                    break
            else:
                there.append(i)

    if one:
        drop_one_by_one()
        # all together once more, if that isn't too much
        there = [i for i in range(count) if np.isfinite(pose[i]).all()]
        if there and sum(len(form[i].body) for i in there) < BODIES * 2:
            for i in there:
                start[i] = Vector(pose[i, :3]), Quaternion(pose[i, 3:])
            world, until = build(static, max(sky if mode in ("BOX", "HEAP") else rim, rim), there), time.time() + 60
            run("Settling", 200, (.92, .93))
    else:
        fall = int(60 + 4 * height)
        run("Falling", min(fall, 1500), (0, .7))
        if job["shake"] and mode != "HEAP":
            def tilt(f):
                a, power = f * .9, 6 * (1 - f / 75)
                return (math.cos(a) * power, math.sin(a) * power, -9.81 + 16 * math.sin(f * 1.1) * (1 - f / 75))
            run("Shaking tighter", 75, (.7, .85), False, tilt)
        world.scene.gravity = (0, 0, -9.81)
        run("Settling", 400 if mode == "HEAP" else 120, (.85, .92))

    lost = set()
    state = np.zeros(count)
    exact = {}          # the same shapes again, following every hollow
    refined = set()

    def in_sight():
        """How much of each one can be seen from outside the pile, 0 to 1."""
        verts, tris, spots, n = [], [], [], 0
        for i in range(count):
            if i in lost or not np.isfinite(pose[i]).all():
                spots.append(None)
                continue
            v = form[i].verts @ np.array(Quaternion(pose[i, 3:]).to_matrix()).T + pose[i, :3]
            verts += v.tolist()
            tris += (np.array(form[i].tris) + n).tolist()
            n += len(v)
            spots.append(shapes.extremes(v, shapes.FEW[:18]))
        solid = things if mode == "BOUNDS" else static
        verts += solid.reshape(-1, 3).tolist()
        tris += (np.arange(len(solid) * 3).reshape(-1, 3) + n).tolist()
        everything = BVHTree.FromPolygons(verts, tris)
        ways = [Vector(w) for w in shapes.FEW[6:][::2] if mode == "BOUNDS" or w[2] > .05]
        return [0. if at is None else sum(
            everything.ray_cast(p + w * .02, w)[0] is None for p in map(Vector, at) for w in ways
            ) / len(at) / len(ways) for at in spots]

    def refine():
        """What can be seen gets its exact shape, as far as the physics can take it. The rest stays simple."""
        if not simple:
            return 0
        tell("Refining what's visible", .92)
        seen = in_sight()
        room = BODIES * 1.4 - sum(len(form[i].body) for i in range(count) if i not in lost)
        more, late = 0, time.time() + 45
        for i in sorted(range(count), key=lambda i: -seen[i]):
            s = units[who[i]][0]
            if seen[i] <= 0 or room <= 0:
                break
            if i in refined or not cut[s]:
                continue
            if s not in exact:
                if time.time() > late:
                    continue
                exact[s] = Shape(soups[s], scale, gap, slop, EXACT, 3)
            old, new = form[i], exact[s]
            refined.add(i)
            if len(new.body) <= len(old.body):
                continue
            room -= len(new.body) - len(old.body)
            pose[i, :3] += np.array(Quaternion(pose[i, 3:]).to_matrix()) @ (new.centre - old.centre)
            form[i] = new
            more += 1
        if job.get("debug"):
            print("refined", more, "of", sum(x > 0 for x in seen), "in sight, bodies",
                  sum(len(f.body) for f in form), round(time.time() - began, 1))
        return more

    def again(solid, top, which, stage, frames, share):
        """Goes on from where everything is now, with the shapes and walls as they are now."""
        nonlocal world, until
        for i in which:
            start[i] = Vector(pose[i, :3]), Quaternion(pose[i, 3:])
        world = build(solid, top, which)
        until = max(until, time.time() + 40)
        run(stage, frames, share)

    if bounds is None:
        for k in range(2):      # what sinks away uncovers others
            if not refine():
                break
            again(static, sky, [i for i in range(count) if np.isfinite(pose[i]).all()],
                  "Settling", 90 if k else 200, (.92 + k * .015, .935 + k * .015))
    placed = []         # (low, high, tree, i, rotation, location)

    def shape_at(i, loc, turn):
        v = form[i].verts @ turn.T + loc
        return v, v.min(0), v.max(0)

    def holds(i, turn, loc, points):
        """When no surfaces cross, one point of a piece tells if all of it is inside."""
        p = (points - loc) @ turn
        return any((h.outside(p) < -1e-6).any() for h in form[i].real if len(h.n))

    def free(i, loc, turn):
        v, low, high = shape_at(i, loc, turn)
        if low[2] < ground - 1e-4:
            return None
        near = [p for p in placed if (p[0] <= high).all() and (p[1] >= low).all()]
        own = BVHTree.FromPolygons(v.tolist(), form[i].tris)
        if tree and own.overlap(tree):
            return None
        for p in near:
            if own.overlap(p[2]) or holds(p[3], p[4], p[5], v[form[i].firsts]) or holds(
                    i, turn, loc, form[p[3]].verts[form[p[3]].firsts] @ p[4].T + p[5]):
                return None
        return low, high, own, i, turn, loc

    def fits(i, loc):
        if not np.isfinite(loc).all() or loc[2] < ground - .5:
            return False
        if mode == "BOUNDS":
            near, n, _, _ = edge_tree.find_nearest(loc.tolist())
            return i not in lost and (Vector(loc) - near).dot(n) < 0
        if mode == "CONTAINER":
            return c_low[2] - .1 < loc[2] < rim and all(n @ loc[:2] < d + form[i].radius * .5 for n, d in planes)
        return True

    if bounds is not None:
        def sticks_out(i):
            """How far something is outside the bounds."""
            loc, q = pose[i, :3], np.array(Quaternion(pose[i, 3:]).to_matrix())
            worst = -1.
            for p in np.concatenate([[loc], form[i].verts @ q.T + loc]).tolist():
                near, n, _, far = edge_tree.find_nearest(p)
                if (Vector(p) - near).dot(n) > 0:
                    worst = max(worst, far)
            return worst
        # what reaches over the edge goes, then the rest settles again with the lid on
        lost = {i for i in range(count) if not np.isfinite(pose[i]).all() or sticks_out(i) > form[i].radius * .1}

        def settle(share):
            kept = [i for i in range(count) if i not in lost]
            if kept:
                again(whole, float(c_high[2]) + 1, kept, "Settling", 90, share)

        def fill_up():
            """What didn't fit gets another chance wherever there's still space."""
            placed.clear()
            for i in range(count):
                if i not in lost:
                    turn = np.array(Quaternion(pose[i, 3:]).to_matrix())
                    v, low, high = shape_at(i, pose[i, :3], turn)
                    placed.append((low, high, BVHTree.FromPolygons(v.tolist(), form[i].tris), i, turn, pose[i, :3].copy()))
            until, more = time.time() + 12, 0
            for i in sorted(lost):
                for _ in range(60):
                    if time.time() > until:
                        break
                    loc = np.array([rng.uniform(a, b) for a, b in zip(c_low, c_high)])
                    q = Quaternion(units[who[i]][2])
                    if job["tumble"]:
                        q = Quaternion([rng.gauss(0, 1) for _ in range(4)]).normalized()
                    lost.discard(i)
                    spot = free(i, loc, np.array(q.to_matrix())) if fits(i, loc) else None
                    if spot:
                        placed.append(spot)
                        pose[i] = (*loc, *q)
                        more += 1
                        break
                    lost.add(i)
            placed.clear()
            return more

        refine()
        settle((.92, .93))
        for k in range(3):
            more = fill_up()
            if job.get("debug"):
                print("filled up with", more)
            if not more:
                break
            settle((.93 + k * .006, .936 + k * .006))
        if refine():
            settle((.948, .95))
        # the lid may not have held everything
        lost |= {i for i in range(count) if i not in lost and sticks_out(i) > form[i].radius * .1}

    checked = time.time()
    turns = [np.array(Quaternion(p[3:]).to_matrix()) if np.isfinite(p).all() else np.eye(3) for p in pose]

    def way_out(i, j, hits):
        """The shortest push that gets i out of j, going by the faces of the pieces that touch."""
        best = np.zeros(3)
        pairs = {(form[i].piece[a], form[j].piece[b]) for a, b in hits}
        for a, b in pairs:
            a, b = form[i].real[a], form[j].real[b]
            pa, pb = a.verts @ turns[i].T + pose[i, :3], b.verts @ turns[j].T + pose[j, :3]
            least = None
            for n, own, other in ((-a.n @ turns[i].T, pa, pb), (b.n @ turns[j].T, pb, pa)):
                if not len(n):
                    continue
                # n points from j to i: how far do they reach into each other that way
                deep = (n @ pb.T).max(1) - (n @ pa.T).min(1)
                k = deep.argmin()
                if least is None or deep[k] < least[0]:
                    least = deep[k], n[k]
            if least and least[0] > np.linalg.norm(best):
                best = least[1] * least[0]
        return best

    def ease_apart():
        """The physics lets things sink into each other a hair. Push such pairs apart, a bit at a time."""
        fewest, best = count + 1, (set(), pose.copy())
        known, stale = [None] * count, set(range(count))
        if len(lost) == count:
            return set()
        used = [i for i in range(count) if i not in lost and np.isfinite(pose[i]).all() and pose[i, 2] > ground - .5]
        for turn_no in range(400):
            for i in stale:
                if i in used:
                    v = form[i].verts @ turns[i].T + pose[i, :3]
                    known[i] = v.min(0), v.max(0), BVHTree.FromPolygons(v.tolist(), form[i].tris)
            push = np.zeros((count, 3))
            lows, highs = np.array([known[i][0] for i in used]), np.array([known[i][1] for i in used])
            for a, i in enumerate(used):
                if tree and (hits := known[i][2].overlap(tree)):
                    away = -(form[i].normals[[h[0] for h in hits]] @ turns[i].T).sum(0)
                    push[i] += .01 * away / max(np.linalg.norm(away), 1e-9)
                if lows[a][2] < ground:
                    push[i, 2] += ground - lows[a][2] + .001
                for b in np.flatnonzero((lows[:a] < highs[a]).all(1) & (highs[:a] > lows[a]).all(1)):
                    j = used[b]
                    if hits := known[i][2].overlap(known[j][2]):
                        away = way_out(i, j, hits)
                        away *= .5 + .002 / max(np.linalg.norm(away), 1e-6)
                        push[i] += away
                        push[j] -= away
            stale = set(np.flatnonzero(np.abs(push).max(1) > 1e-9).tolist())
            if job.get("debug") and turn_no % 30 == 0:
                print("easing", turn_no, len(stale), round(time.time() - checked, 1))
            if len(stale) < fewest:
                fewest, best, since = len(stale), (stale, pose.copy()), turn_no
            if not stale or turn_no - since > 40 or time.time() - checked > 20:
                break
            far = np.linalg.norm(push, axis=1)
            pose[:, :3] += push * np.minimum(1, .04 / np.maximum(far, 1e-9))[:, None]
        # some may be locked into each other: keep the best there was, those are moved one by one
        pose[:] = best[1]
        return best[0]

    if mode == "BOX" and not len(static):       # all of it a hair wider first, which solves most
        base = np.array([*middle, floor])
        pose[:, :3] = base + (pose[:, :3] - base) * 1.012
    eased = ease_apart()

    # Now make sure: every pair, the ones that are fine first. Whatever still overlaps
    # is moved to the nearest place where it doesn't.
    nudged = 0
    for k, i in enumerate(sorted(np.argsort(pose[:, 2]).tolist(), key=lambda i: i in eased)):
        loc = pose[i, :3].copy()
        turn = turns[i]
        if not np.isfinite(loc).all() and mode in ("BOX", "HEAP"):
            loc = np.array([*middle, floor + form[i].radius])
        spot_found = free(i, loc, turn) if fits(i, loc) else None
        if spot_found is None and fits(i, loc):
            home = np.array([*(np.array(middle) - loc[:2]), 0.])
            home /= max(np.linalg.norm(home), 1e-9)
            up, side = np.array([0, 0, 1.]), np.array([-home[1], home[0], 0])
            step, before = form[i].radius * .004, 0
            # without a container there's always room on top
            limit = form[i].radius * (.4 if i >= len(units) else 1.5) if mode in ("CONTAINER", "BOUNDS") else sky * 2 + 100
            while spot_found is None and step < limit:
                for way in (up, up + home, home, up + side, up - side) + ((-up, home - up) if bounds is not None else ()):
                    if fits(i, loc + way * step) and (spot_found := free(i, loc + way * step, turn)):
                        break
                else:
                    before, step = step, step * 1.4
            if spot_found:      # and back as close as it goes
                for _ in range(5):
                    half = (before + step) / 2
                    if fits(i, loc + way * half) and (closer := free(i, loc + way * half, turn)):
                        spot_found, step = closer, half
                    else:
                        before = half
            nudged += 1
            if job.get("debug"):
                print("nudged", units[who[i]][0], "by", spot_found and (spot_found[5] - loc).round(3), "size", round(form[i].radius, 2))
        if spot_found is None:
            state[i] = NO_ROOM
        else:
            pose[i, :3] = spot_found[5]
            placed.append(spot_found)
        if k % 20 == 0:
            tell("Checking that nothing overlaps", .95 + .05 * k / count)
    pose = np.nan_to_num(pose)
    give("done.npy", pose, state)
    print("Gravity Pack:", count, "objects,", world.frame, "steps,", len(eased), "stuck,", nudged, "nudged,",
          int(state.sum()), "without room,", round(checked - began, 1), "s falling,",
          round(time.time() - checked, 1), "s checking")


threading.Thread(target=watch_parent, daemon=True).start()
main()
sys.stdout.flush()
os._exit(0)
