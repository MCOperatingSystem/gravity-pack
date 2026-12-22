"""blender -b --factory-startup -P tests/run.py -- CASE   Packs for real, then checks with the real meshes."""
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import gravity_pack  # noqa: E402

gravity_pack.register()
case = sys.argv[sys.argv.index("--") + 1]
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
s = bpy.context.scene.gravity_pack


def lathe(name, profile, seg=24):
    v, f = [], []
    for r, z in profile:
        v += [(r * math.cos(2 * math.pi * k / seg), r * math.sin(2 * math.pi * k / seg), z) for k in range(seg)]
    n = len(profile)
    for i in range(n):
        j = (i + 1) % n
        for k in range(seg):
            f.append((i * seg + k, j * seg + k, j * seg + (k + 1) % seg, i * seg + (k + 1) % seg))
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    return me


def put(me, loc, name="o"):
    o = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(o)
    o.location = loc
    o.select_set(True)
    return o


def goblet(h=.18):
    k = h / .18
    return lathe("goblet", [(x * k, z * k) for x, z in [
        (.001, 0), (.035, 0), (.035, .004), (.006, .012), (.006, .08), (.03, .1), (.042, .13), (.04, .18),
        (.037, .18), (.039, .13), (.027, .103), (.001, .09)]])


def banana(long=.2, thick=.018, bend=2.2, seg=10, rings=24):
    """A bent tube with thin ends: its simple hull is far fatter than itself."""
    r, v, f = long / bend, [], []
    for i in range(rings + 1):
        t = i / rings
        a, w = (t - .5) * bend, thick * (.25 + .75 * min(1, 4 * min(t, 1 - t)) ** .5)
        for k in range(seg):
            b = 2 * math.pi * k / seg
            d = r + w * math.cos(b)
            v.append((d * math.sin(a), w * math.sin(b), d * math.cos(a) - r))
    for i in range(rings):
        f += [(i * seg + k, i * seg + (k + 1) % seg, (i + 1) * seg + (k + 1) % seg, (i + 1) * seg + k) for k in range(seg)]
    f += [tuple(range(seg))[::-1], tuple(rings * seg + k for k in range(seg))]
    me = bpy.data.meshes.new("banana")
    me.from_pydata(v, [], f)
    return me


def crate(w=.6, d=.4, h=.35, t=.02):
    bpy.ops.object.select_all(action='DESELECT')
    v, f = [], []
    for a, b in [((-w/2, -d/2, 0), (w/2, d/2, t)), ((-w/2, -d/2, t), (-w/2+t, d/2, h)), ((w/2-t, -d/2, t), (w/2, d/2, h)),
                 ((-w/2+t, -d/2, t), (w/2-t, -d/2+t, h)), ((-w/2+t, d/2-t, t), (w/2-t, d/2, h))]:
        n = len(v)
        v += [(x, y, z) for x in (a[0], b[0]) for y in (a[1], b[1]) for z in (a[2], b[2])]
        f += [tuple(n + i for i in q) for q in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))]
    me = bpy.data.meshes.new("crate")
    me.from_pydata(v, [], f)
    o = put(me, (3, 1, .5), "crate")
    o.rotation_euler.z = .4
    o.select_set(False)
    return o


def prim(op, **k):
    getattr(bpy.ops.mesh, "primitive_" + op)(**k)
    o = bpy.context.object
    me = o.data
    bpy.data.objects.remove(o)
    return me


things = []
if case == "goblets":
    things = [put(goblet(), (i * .2, 0, 0)) for i in range(3)]
    s.mode, s.container, s.amount = 'CONTAINER', crate(), 'FULL'
    for o in things:
        o.select_set(True)
elif case == "block":
    ms = [prim("monkey_add", size=.4), prim("torus_add", major_radius=.2, minor_radius=.05), prim("cube_add", size=.3),
          prim("cone_add", radius1=.15, depth=.5), prim("cylinder_add", radius=.05, depth=.8), prim("grid_add", size=.3)]
    things = [put(m, (i, 0, .5)) for i, m in enumerate(ms)]
    s.amount, s.count = 'COUNT', 100
elif case == "heap":
    t = put(prim("cube_add", size=2), (0, 0, 0), "table")
    t.select_set(False)
    things = [put(prim("uv_sphere_add", radius=.1), (x * .1, 0, 2 + x * .1)) for x in range(5)]
    things += [put(goblet(.3), (0, .3, 2))]
    s.mode, s.amount, s.count = 'HEAP', 'COUNT', 60
elif case == "heavy":      # detailed models, and a model made of an empty with parts
    me = prim("uv_sphere_add", segments=700, ring_count=350, radius=5)
    things = [put(me, (12 * i, 0, 5)) for i in range(4)]
    for i in range(6):
        e = put(None, (12 * i, 12, 0), "model")
        for z in (0, 6):
            p = put(prim("cube_add", size=4), (0, 0, z + 2), "part")
            p.parent = e
            p.rotation_euler.z = z
            p.select_set(False)
        e.scale = (1, 1.5, .5)
    s.gap = .5
elif case.startswith("bananas"):     # far too many to give each one its exact shape
    things = [put(banana(), (0, 0, 0)), put(banana(.17, .02, 1.6), (.3, 0, 0))]
    s.mode, s.amount, s.count = 'HEAP' if case == "bananas-heap" else 'BOX', 'COUNT', 400
elif case == "bunches":     # heavy models, every one different, simple hulls would keep them far apart
    rng = np.random.default_rng(5)
    for i in range(40):
        me = banana(.2 * rng.uniform(.8, 1.3), .018, rng.uniform(1.6, 2.4), 24, 60)
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        co, v, f = co.reshape(-1, 3) + (0, 0, .12), [], []
        for k in range(5):
            a = (k - 2) * .24
            turn = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
            f += [tuple(x + len(v) for x in p.vertices) for p in me.polygons]
            v += (co @ turn.T).tolist()
        me = bpy.data.meshes.new("bunch")
        me.from_pydata(v, [], f)
        things.append(put(me, (i * .4, 0, 0)))
    s.mode = 'HEAP'
elif case.startswith("one"):         # one by one
    things = [put(banana(), (0, 0, 0)), put(goblet(), (.3, 0, 0)), put(prim("cube_add", size=.08), (.5, 0, 0))]
    s.one, s.amount, s.count, s.mode = True, 'COUNT', 60, 'HEAP'
    if case == "one-crate":
        s.mode, s.container, s.amount = 'CONTAINER', crate(), 'FULL'
    elif case == "one-box":
        s.mode = 'BOX'
    elif case == "one-ball":
        s.mode, s.container, s.amount = 'BOUNDS', put(prim("uv_sphere_add", radius=.22), (2, 0, .22), "limit"), 'FULL'
elif case == "many":
    things = [put(goblet(), (0, 0, 0)), put(prim("ico_sphere_add", radius=.05), (.3, 0, 0))]
    s.amount, s.count = 'COUNT', 500
elif case == "mixed":      # sizes far apart, in a round bucket with a handle
    things = [put(prim("cube_add", size=x), (0, x * 5, .5)) for x in (.02, .05, .15, .3)]
    s.mode, s.amount, s.count = 'CONTAINER', 'COUNT', 150
    b = put(lathe("bucket", [(.001, 0), (.3, 0), (.45, .8), (.44, .8), (.29, .02), (.001, .02)], 32), (-3, 0, 0), "bucket")
    ring = put(prim("torus_add", major_radius=.43, minor_radius=.01), (0, 0, .78), "handle")
    ring.parent, ring.rotation_euler.x = b, math.pi / 2
    s.container = b
    b.select_set(False)
    ring.select_set(False)
elif case.startswith("bounds"):
    # what they're kept in: a turned closed box, a ball, an L, a hollow crate (counts as its outside)
    kind = case[7:]
    if kind == "box":
        b = put(prim("cube_add", size=1), (2, 0, 1), "limit")
        b.scale, b.rotation_euler = (1, .6, .8), (.3, .2, .5)
    elif kind == "ball":
        b = put(prim("uv_sphere_add", radius=.6), (2, 0, .6), "limit")
    elif kind == "L":
        me = bpy.data.meshes.new("L")
        ring = [(0, 0), (1, 0), (1, .4), (.4, .4), (.4, 1), (0, 1)]
        me.from_pydata([(x, y, z) for z in (0, .5) for x, y in ring], [],
                       [(5, 4, 3, 2, 1, 0), (6, 7, 8, 9, 10, 11)] + [(i, (i + 1) % 6, (i + 1) % 6 + 6, i + 6) for i in range(6)])
        b = put(me, (2, 0, 0), "limit")
    else:
        b = crate()
        b.name = "limit"
    k = .6 if kind == "crate" else 1
    things = [put(goblet(.3 * k), (0, 0, 0)), put(prim("ico_sphere_add", radius=.08 * k), (.3, 0, 0)),
              put(prim("cube_add", size=.16 * k), (.5, 0, 0))]
    s.mode, s.container, s.amount = 'BOUNDS', b, 'FULL'
elif case == "sets":       # three crates with the same content, none alike, the originals stay
    s.mode, s.container, s.sets, s.keep = 'CONTAINER', crate(), 3, True
    things = [put(goblet(), (i * .2, 0, 0)) for i in range(5)]
    s.amount, s.count = 'COUNT', 20
elif case == "closed":
    s.mode, s.container = 'CONTAINER', put(prim("cube_add", size=1), (2, 0, 0), "solid")
    things = [put(prim("cube_add", size=.2), (0, i, .5)) for i in range(3)]
bpy.ops.object.select_all(action='DESELECT')
for o in things:
    o.select_set(True)
if case == "heavy":
    for o in bpy.data.objects:
        o.select_set(o.parent is None)
# the same every time here; SEED tries another arrangement
s.fresh, s.seed = False, int(os.environ.get("SEED", 1))
bpy.context.view_layer.update()
before = {o.name: o.matrix_world.copy() for o in bpy.data.objects}
others = [o for o in bpy.data.objects if not o.select_get() and not (o.parent and o.parent.select_get())]

t = time.time()
print("RESULT", bpy.ops.object.gravity_pack(), f"{time.time() - t:.1f}s")
bpy.context.view_layer.update()


def world(o):
    v, f = [], []
    for x in (o, *o.children_recursive):
        if x.type == 'MESH':
            n = len(v)
            v += [x.matrix_world @ p.co for p in x.data.vertices]
            f += [[n + i for i in p.vertices] for p in x.data.polygons]
    a = np.array(v)
    return BVHTree.FromPolygons(v, f), a.min(0), a.max(0), a


def scatter(o, n=1500):
    """Random points all over an object."""
    out, rng = [], np.random.default_rng(1)
    for x in (o, *o.children_recursive):
        if x.type == 'MESH':
            x.data.calc_loop_triangles()
            t = np.array([[x.matrix_world @ x.data.vertices[v].co for v in t.vertices] for t in x.data.loop_triangles[:20000]])
            area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
            w = rng.dirichlet((.5, .5, .5), n)
            out.append((t[rng.choice(len(t), n, p=area / area.sum())] * w[:, :, None]).sum(1))
            out.append(np.array([x.matrix_world @ v.co for v in x.data.vertices]))
    return np.concatenate(out)


units = [o for o in bpy.context.selected_objects if not o.parent]
if case == "closed":
    assert not units and all((o.matrix_world.translation - before[o.name].translation).length < 1e-6 for o in things)
    print("PASS closed")
    sys.exit()
shapes = [world(o) for o in units]
env = [] if s.mode == 'BOUNDS' else [world(o) for o in others + [o for o in bpy.data.objects if o.name.startswith('crate.')] if not o.parent]
bad = 0
for i, a in enumerate(shapes):
    for b in shapes[:i] + env:
        if (a[1] < b[2]).all() and (b[1] < a[2]).all() and a[0].overlap(b[0]):
            bad += 1
allv = np.concatenate([a[3] for a in shapes])
box = allv.max(0) - allv.min(0)
# is everything held up? each has something close below or beside it
loose = 0
for i, a in enumerate(shapes):
    size = float((a[2] - a[1]).max())
    if a[1][2] - (-1 if case == "heap" else 0) < size * .1 + s.gap:
        continue
    pts = scatter(units[i])
    far = size * .13 + s.gap * 1.5      # the simple pieces around odd shapes, like the monkey, leave some space
    near = 9e9
    for b in shapes[:i] + shapes[i + 1:] + env:
        for p in pts[((b[1] - far < pts) & (b[2] + far > pts)).all(1)]:
            near = min(near, b[0].find_nearest(Vector(p), far)[3] or (0 if b[0].find_nearest(Vector(p), far)[0] else 9e9))
            if near < far / 2:
                break
        if near < far / 2:
            break
    if near > far:
        loose += 1
        print("loose", units[i].name, f"{near:.3f} {far:.3f}", a[1].round(3), a[2].round(3))
print(f"units {len(units)} overlaps {bad} loose {loose} size {box.round(2)} low {allv[:, 2].min():.4f}",
      f"objects {len(bpy.data.objects)} rigid {sum(o.rigid_body is not None for o in bpy.data.objects)}")
if s.mode == "BOUNDS":
    import bmesh
    b = bpy.data.objects["limit"]
    bm = bmesh.new()
    bm.from_mesh(b.data)
    if case == "bounds-crate":
        bmesh.ops.delete(bm, geom=bmesh.ops.convex_hull(bm, input=bm.verts)["geom_interior"], context='VERTS')
    bm.transform(b.matrix_world)
    limit = BVHTree.FromBMesh(bm)
    out = 0
    for p in allv:
        near, n, _, far = limit.find_nearest(p)
        out = max(out, far if (Vector(p) - near).dot(n) > 1e-6 else 0)
    solid = 0
    for o in units:
        m = bmesh.new()
        m.from_mesh(o.data)
        solid += m.calc_volume()
    print(f"sticks out {out:.5f}, filled {solid / bm.calc_volume(signed=False):.0%}, wire {b.display_type}")
    assert out < 1e-4 and b.display_type == 'WIRE' and len(units) > 20
if case == "sets":
    assert all(o.matrix_world == before[o.name] for o in things), "an original moved"
    homes = [c for c in bpy.data.collections if c.name.startswith("Gravity Pack")]
    boxes = [o for o in bpy.data.objects if o.name.startswith("crate")]
    assert len(homes) == 3 and len(boxes) == 3 and len(units) == 60
    spots = [np.sort([(o.matrix_world.translation - min(boxes, key=lambda b: (b.matrix_world.translation
             - o.matrix_world.translation).length).matrix_world.translation).x for o in h.objects if o not in boxes])
             for h in homes]
    alike = min(np.abs(spots[i] - spots[j]).max() for i in range(3) for j in range(i))
    print("least different two sets:", alike.round(3))
    assert alike > .01, "two sets look the same"
if case == "block":     # four straight sides: nothing was pushed out through a wall
    assert abs(box[0] - box[1]) < .02 * box[0], "something is outside the block"
out = os.environ.get("SAVE")
if out:
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, case + ".blend"))
assert units and not bad and loose <= len(units) * .02
print("PASS", case)
