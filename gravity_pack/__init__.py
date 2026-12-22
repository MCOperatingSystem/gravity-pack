# SPDX-License-Identifier: GPL-3.0-or-later
"""Gravity Pack: selected objects fall, settle tightly together, and stay normal objects.

The physics runs in a second, low priority Blender in the background (worker.py), so this one
stays usable and a big pile can't freeze or crash it. The scene isn't touched until a pile is done:
until then it's only drawn over the 3D view.
"""
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time

import bpy
import gpu
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Quaternion, Vector

AT_ONCE = 2                     # simulations side by side, the rest wait
LIMIT = 1000                    # most objects in one go
MOST_TRIANGLES = 3_000_000      # of the things they land on
HOLDS = {'CONTAINER', 'BOUNDS'}     # these need an object to pack into
SOLID = {'MESH', 'CURVE', 'SURFACE', 'FONT', 'META', 'CURVES'}


class Problem(Exception):
    """Something the person can fix; the text says how."""


# ---- reading the scene ----

def triangles(obj, matrix):
    """An evaluated object's triangles in the world, as an (n, 3, 3) array."""
    try:
        me = obj.to_mesh()
    except RuntimeError:
        return None
    if me is None:
        return None
    try:
        me.calc_loop_triangles()
        n = len(me.loop_triangles)
        if not n:
            return None
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        tri = np.empty(n * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", tri)
        m = np.array(matrix)
        co = co.reshape(-1, 3).astype(float) @ m[:3, :3].T + m[:3, 3]
        return co[tri].reshape(-1, 3, 3)
    finally:
        obj.to_mesh_clear()


def owner(inst):
    return (inst.parent if inst.is_instance else inst.object).original


def corners(inst):
    m = np.array(inst.matrix_world)
    box = np.array(inst.object.bound_box) @ m[:3, :3].T + m[:3, 3]
    return box.min(0), box.max(0)


def find_units(objects):
    """What falls as one piece: an object with everything parented to it."""
    def top(o):
        while o.parent:
            o = o.parent
        return o
    tops = list(dict.fromkeys(top(o) for o in objects))
    if len(tops) > 1 or not tops:
        return tops
    # all under one parent, like an empty used as a folder: then its parts fall apart,
    # unless only that one thing was meant
    picked = set(objects)
    level = tops
    while len(level) == 1 and level[0] not in picked:
        below = [c for c in level[0].children if c in picked or picked & set(c.children_recursive)]
        if len(below) < 2:
            break
        level = below
    return level


def container_of(context):
    s = context.scene.gravity_pack
    c = s.container
    return c if c and c.name in context.view_layer.objects else None


def picked(context):
    s = context.scene.gravity_pack
    out = [o for o in context.selected_objects if o.type in SOLID | {'EMPTY', 'ARMATURE'}]
    if s.mode in HOLDS and (c := container_of(context)):
        family = {c, *c.children_recursive}
        out = [o for o in out if o not in family]
    return out


def find(collection, uid):
    """Things by their id: Python's own references don't survive an undo."""
    return next((x for x in collection if x.session_uid == uid), None)


def touches(a, b):
    return bool((a[0] < b[1]).all() and (b[0] < a[1]).all())


def copy_tree(root, home):
    """A linked copy of an object with everything parented to it. Shares the meshes, so it's cheap."""
    new = {}
    for o in (root, *root.children_recursive):
        c = new[o] = o.copy()
        home.objects.link(c)
        if o.parent in new:
            c.parent = new[o.parent]
            c.matrix_parent_inverse = o.matrix_parent_inverse
        for m in c.modifiers:       # an armature that was copied along
            if getattr(m, "object", None) in new:
                m.object = new[m.object]
    return new[root]


class Contents:
    """What falls, read from the scene once, for one or more sets."""

    def __init__(self, context):
        s = context.scene.gravity_pack
        self.scene = context.scene.session_uid
        container = self.container = container_of(context) if s.mode in HOLDS else None
        if s.mode in HOLDS and not container:
            raise Problem("Choose the object to fill first, for example a crate." if s.mode == 'CONTAINER' else
                          "Choose the object to use as bounds first.")
        roots = find_units(picked(context))
        if container:
            roots = [r for r in roots if container is not r and container not in r.children_recursive]
        if not roots:
            raise Problem("Select the objects that should fall first.")
        if len(roots) > LIMIT:
            raise Problem(f"That's {len(roots)} objects. Select {LIMIT} or fewer at once.")
        for r in roots:
            if r.library or not r.is_editable:
                raise Problem(f"{r.name} is linked from another file and can't be moved. Make it local first.")

        self.deps = context.evaluated_depsgraph_get()
        index = self.index = {o: i for i, r in enumerate(roots) for o in (r, *r.children_recursive)}
        inside = self.inside = {container, *container.children_recursive} if container else set()
        parts, box = [[] for _ in roots], []
        self.around = []        # the boxes around everything solid, to find free places
        for inst in self.deps.object_instances:
            if inst.object.type not in SOLID:
                continue
            o = owner(inst)
            self.around.append(corners(inst))
            if o in index or o in inside:
                t = triangles(inst.object, inst.matrix_world)
                if t is not None:
                    (parts[index[o]] if o in index else box).append(t)
        keep = [i for i, p in enumerate(parts) if p]
        roots, parts = [roots[i] for i in keep], [np.concatenate(parts[i]) for i in keep]
        if not parts:
            raise Problem("Nothing selected has a visible surface to pack.")
        if container and not box:
            raise Problem(f"{container.name} has no visible surface to fill.")
        self.box = np.concatenate(box) if box else None
        self.bounds = s.mode == 'BOUNDS'
        if self.bounds and np.ptp(self.box.reshape(-1, 3), axis=0).min() <= 0:
            raise Problem(f"{container.name} is flat, so there's no space inside. Use something with a volume.")
        self.box_start = container.matrix_world.copy() if container else None
        self.box_uid = container.session_uid if container else None
        self.uids = [r.session_uid for r in roots]
        self.start = [r.matrix_world.copy() for r in roots]

        # the same thing twice (linked copies, or just equal) is worked out once
        self.shapes, known, self.units, self.frames = [], {}, [], []
        low, high = np.full(3, np.inf), np.full(3, -np.inf)
        self.bulk, self.widest = 0., 0.
        for m, soup in zip(self.start, parts):
            loc, q, _ = m.decompose()
            low, high = np.minimum(low, soup.min((0, 1))), np.maximum(high, soup.max((0, 1)))
            local = ((soup - np.array(loc)) @ np.array(q.to_matrix())).astype(np.float32)
            span = np.ptp(local.reshape(-1, 3), axis=0)
            if not np.isfinite(span).all() or span.max() <= 0:
                raise Problem("One of the selected objects has no size.")
            self.bulk += float(np.prod(np.maximum(span, span.max() * .05)))
            self.widest = max(self.widest, float(np.linalg.norm(span)))
            key = len(local), tuple(np.round(local[::max(len(local) // 50, 1)].ravel() / span.max(), 3)), \
                round(float(span.max()), 6)
            if key not in known:
                known[key] = len(self.shapes)
                self.shapes.append(local)
            self.units.append((known[key], list(loc), list(q)))
            self.frames.append(Matrix.LocRotScale(loc, q, None).inverted())
        self.low, self.high = low, high


class Job:
    """One pile: hands the shapes over, follows along, and puts the objects in place."""

    def __init__(self, context, contents, number, taken, seed):
        """number: which of the sets. taken: the boxes around the other piles being made."""
        s = context.scene.gravity_pack
        self.contents, self.number = contents, number
        self.process = self.folder = self.plan = self.batches = self.live = None
        self.seen, self.ready = 0, None
        self.stage, self.done = "Waiting", 0.
        self.copies_only = s.keep or number > 0
        self.moves = set() if self.copies_only else set(contents.uids)
        self.box_batch = None
        c = contents
        count = len(c.units)
        if s.amount == 'COUNT':
            count = max(count, s.count)
        fill = self.filling = s.amount == 'FULL' and s.mode in HOLDS
        if s.mode == 'BOX' and s.width and s.width < c.widest * .5:
            raise Problem("The block is narrower than the objects. Make Width bigger, or 0 for automatic.")

        # where: here, or in the next free place beside it
        side = max((c.bulk / len(c.units) * count) ** (1 / 3) * (2 if s.mode == 'HEAP' else 1.2), c.widest, s.width)
        if c.container:
            region = c.box.min((0, 1)), c.box.max((0, 1))
            self.name = c.container.name
        else:
            middle = (c.low + c.high) / 2
            half = side * (1 if s.mode == 'HEAP' else .55)
            bottom = c.low[2] if c.low[2] < -1e-4 else 0.
            region = np.array([*(middle[:2] - half), bottom]), np.array([*(middle[:2] + half), bottom + side])
            self.name = find(bpy.data.objects, c.uids[0]).name
        if number:
            self.name += f", set {number + 1}"
        self.shift = np.zeros(3)
        if number or (s.keep and not c.container):
            self.shift = self._free_place(region, c.around, taken)
        elif any(touches(region, t) for t in taken):
            raise Problem(f"{c.container.name} is being filled already." if c.container else
                          "Another pile is landing there right now. Wait for it, or move these away first.")
        self.region = region[0] + self.shift, region[1] + self.shift

        if c.container:
            walls = c.box + self.shift
            floor, static, near = float(self.region[0][2]), [] if c.bounds else [walls], self.region
            middle = (self.region[0] + self.region[1]) / 2
        else:
            middle = middle + self.shift
            floor, static = float(region[0][2]), []
            if s.use_scene:
                floor = self._below(context, middle, c.high[2], floor)
            near = (np.array([middle[0] - side, middle[1] - side, floor - side]),
                    np.array([middle[0] + side, middle[1] + side, floor + max(side * 1.5, c.widest)]))
        if s.use_scene:
            static += self._things(near)

        self.folder = tempfile.mkdtemp(prefix="gravity-pack-")
        arrays = {f"s{i}": a for i, a in enumerate(c.shapes)}
        arrays["static"] = np.concatenate(static) if static else np.zeros((0, 3, 3))
        if c.container:
            arrays["container"] = walls
        np.savez(os.path.join(self.folder, "job.npz"), **arrays)
        with open(os.path.join(self.folder, "job.json"), "w") as f:
            json.dump({"mode": s.mode, "shapes": len(c.shapes), "units": c.units, "count": count, "fill": fill,
                       "limit": LIMIT, "gap": s.gap, "width": s.width, "tumble": s.tumble, "shake": s.shake,
                       "one": s.one,
                       "seed": seed, "floor": floor, "spot": [float(v) for v in middle], "seconds": 240,
                       "debug": bool(os.environ.get("GRAVITY_PACK_DEBUG"))}, f)

    def _free_place(self, region, around, taken):
        low, high = region
        size = high - low
        low, high = low + size * [0, 0, .03], high.copy()       # what it stands on isn't in the way
        full = [b for b in around if touches((low * [0, 0, 1] - [1e9, 1e9, 0], high * [0, 0, 1] + [1e9, 1e9, 0]), b)]

        def blocks(spot, b):
            room = (b[0] < spot[0] - size * .1).all() and (b[1] > spot[1] + size * .1).all()    # it's all inside
            return touches(spot, b) and not room

        for axis in (0, 1):
            for i in range(1, 200):
                shift = np.zeros(3)
                shift[axis] = size[axis] * 1.15 * i
                spot = low + shift, high + shift
                if not any(blocks(spot, b) for b in full) and not any(touches(spot, t) for t in taken):
                    return shift
        raise Problem("There's no free place beside it for another set.")

    def _things(self, near):
        """The triangles of what's around, to land on."""
        c, out, room = self.contents, [], MOST_TRIANGLES
        for inst in c.deps.object_instances:
            if inst.object.type not in SOLID:
                continue
            o = owner(inst)
            if o in c.inside or (o in c.index and self.moves) or o.display_type in {'WIRE', 'BOUNDS'}:
                continue
            a, b = corners(inst)
            if (a > near[1]).any() or (b < near[0]).any():
                continue
            t = triangles(inst.object, inst.matrix_world)
            if t is None:
                continue
            t = t[((t.min(1) <= near[1]) & (t.max(1) >= near[0])).all(1)]
            room -= len(t)
            if room < 0:
                raise Problem("The things around the pile are too detailed for this. "
                              "Hide some, or turn off Land on Things.")
            out.append(t)
        return out

    def _below(self, context, middle, high, floor):
        """The height of what is under the objects."""
        at = Vector((middle[0], middle[1], high + 1e-3))
        for _ in range(200):
            hit, where, _, _, obj, _ = context.scene.ray_cast(self.contents.deps, at, (0, 0, -1))
            if not hit:
                return floor
            if obj.original not in self.contents.index:
                return float(where.z)
            at = where - Vector((0, 0, max(1e-4, abs(where.z) * 1e-5)))
        return floor

    # ---- while it runs ----

    def launch(self):
        """At most two threads and the lowest priority: everything else on the computer goes first."""
        extra = {}
        if sys.platform == "win32":
            extra["creationflags"] = subprocess.IDLE_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW
        self.stage = "Starting"
        with open(os.path.join(self.folder, "log.txt"), "wb") as log:
            self.process = subprocess.Popen(
                [bpy.app.binary_path, "-b", "--factory-startup", "-noaudio", "-t", "2", "--python-exit-code", "1",
                 "-P", os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py"), "--", self.folder],
                stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, **extra)
        if hasattr(os, "setpriority"):
            try:
                os.setpriority(os.PRIO_PROCESS, self.process.pid, 15)
            except OSError:
                pass

    def _read(self, name):
        path = os.path.join(self.folder, name)
        try:
            if name.endswith((".npy", ".npz")):
                return np.load(path)
            with open(path) as f:
                return json.load(f)
        except (OSError, ValueError, EOFError):
            return None

    def _log(self):
        try:
            with open(os.path.join(self.folder, "log.txt"), errors="replace") as f:
                return f.read()
        except OSError:
            return ""

    def poll(self):
        """Looks how far it is. True if there's something new to draw. Sets ready once it's done."""
        if self.ready is not None:
            return False
        over = self.process.poll() is not None      # before reading, so nothing is missed
        before = self.stage, self.done
        if p := self._read("progress.json"):
            self.stage, self.done = p["stage"], p["done"]
        if self.plan is None:
            self.plan = self._read("plan.json")
        if over:
            final = self._read("done.npy")
            if os.environ.get("GRAVITY_PACK_DEBUG"):
                print(self._log())
            if final is None or self.plan is None:
                print("Gravity Pack's helper stopped:\n" + self._log()[-3000:])
                raise RuntimeError("the physics helper stopped")
            self.ready, self.live = final, final
            self.stage, self.done = "Done", 1.
            return True
        path = os.path.join(self.folder, "live.npy")
        if self.plan is not None and os.path.exists(path) and (t := os.stat(path).st_mtime_ns) != self.seen:
            self.seen = t
            if (live := self._read("live.npy")) is not None:
                self.live = live
                return True
        return before != (self.stage, self.done)

    def draw(self):
        """The pile as it is now, over the 3D view."""
        if self.live is None:
            return
        shader = gpu.shader.from_builtin('SMOOTH_COLOR')
        if self.batches is None:
            looks = self._read("looks.npz")
            if looks is None:
                return
            self.batches = [solid(shader, looks[f"s{i}"], (.9, .55, .2)) for i in range(len(self.contents.shapes))]
            if self.contents.container and self.number and len(self.contents.box) < 200000:
                self.box_batch = solid(shader, self.contents.box + self.shift, (.6, .6, .65), .3)
        for i, row in enumerate(self.live):
            if row[7]:      # not there yet, or it didn't fit
                continue
            with gpu.matrix.push_pop():
                gpu.matrix.multiply_matrix(Matrix.LocRotScale(Vector(row[:3]), Quaternion(row[3:7]), None))
                self.batches[self.contents.units[self.plan[i]][0]].draw(shader)
        if self.box_batch:
            self.box_batch.draw(shader)

    def finish(self):
        """Puts the real objects in place. Returns them, and what to say about it."""
        c, table, n = self.contents, self.ready, len(self.contents.units)
        scene = find(bpy.data.scenes, c.scene)
        by_uid = {o.session_uid: o for o in bpy.data.objects}
        roots = [by_uid.get(u) for u in c.uids]
        if scene is None or not any(roots):
            return [], "The objects are gone, so nothing was packed", True
        home = bpy.data.collections.new("Gravity Pack")
        scene.collection.children.link(home)
        moved = Matrix.Identity(4)
        if box := by_uid.get(c.box_uid):
            if self.number:
                new = copy_tree(box, home)
                new.matrix_world = Matrix.Translation(self.shift) @ c.box_start
            else:       # it was moved in the meantime: the contents go along
                moved = box.matrix_world @ c.box_start.inverted_safe()
        packed, stayed, missing = [], 0, 0
        for i, row in enumerate(table):
            w = self.plan[i]
            root, original = roots[w], i < n and not self.copies_only
            if row[7]:
                stayed += original
                missing += not original
                continue
            if root is None:
                continue
            o = root if original else copy_tree(root, home)
            o.matrix_world = moved @ Matrix.LocRotScale(Vector(row[:3]), Quaternion(row[3:7]), None) \
                @ c.frames[w] @ c.start[w]
            packed.append(o)
        if not home.objects:
            bpy.data.collections.remove(home)
        if not packed:
            return [], ("Nothing fitted. The bounds have to be bigger" if c.bounds else
                        "Nothing fitted. The container has to be open at the top and big enough"), True
        if stayed:
            return packed, f"Packed {len(packed)}. {stayed} didn't fit and stayed where they were", True
        if missing and not self.filling:
            return packed, f"Packed {len(packed)} objects, there's no room for more", False
        return packed, f"Packed {len(packed)} objects", False

    def close(self):
        if self.process:
            if self.process.poll() is None:
                self.process.kill()
            self.process.wait()
            if self.process.stdin:
                self.process.stdin.close()
            self.process = None
        if self.folder:
            shutil.rmtree(self.folder, ignore_errors=True)
            self.folder = None


def solid(shader, soup, color, alpha=1.):
    """Triangles with a bit of light on them, ready to draw."""
    n = np.cross(soup[:, 1] - soup[:, 0], soup[:, 2] - soup[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
    light = .55 + .45 * np.abs(n @ np.array([.35, -.45, .82]))
    colors = np.empty((len(soup), 3, 4), np.float32)
    colors[:, :, :3] = (light[:, None] * np.array(color))[:, None]
    colors[:, :, 3] = alpha
    return batch_for_shader(shader, 'TRIS', {"pos": soup.reshape(-1, 3).astype(np.float32),
                                             "color": colors.reshape(-1, 4)})


# ---- all runs together ----

jobs = []
drawing = None
last = ""               # what the last one ended with


def draw_all():
    here = bpy.context.scene.session_uid
    gpu.state.depth_test_set('LESS_EQUAL')
    gpu.state.depth_mask_set(True)
    gpu.state.blend_set('ALPHA')
    try:
        for job in jobs:
            if job.contents.scene == here:
                job.draw()
    finally:
        gpu.state.blend_set('NONE')
        gpu.state.depth_mask_set(False)
        gpu.state.depth_test_set('NONE')


def redraw():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def stop(job):
    if job in jobs:
        jobs.remove(job)
    job.close()
    follow()


def follow():
    """Drawing goes on as long as there's something to draw."""
    global drawing
    if jobs and drawing is None and not bpy.app.background:
        drawing = bpy.types.SpaceView3D.draw_handler_add(draw_all, (), 'WINDOW', 'POST_VIEW')
    elif not jobs and drawing is not None:
        bpy.types.SpaceView3D.draw_handler_remove(drawing, 'WINDOW')
        drawing = None


def busy_hands():
    """In the middle of moving, editing or the like: not the moment to change the scene."""
    for window in bpy.context.window_manager.windows:
        if len(window.modal_operators):
            return True
        if (o := window.view_layer.objects.active) and o.mode != 'OBJECT':
            return True
    return False


def forward():
    """Starts, follows and finishes jobs. Returns what was finished: (job, objects, text, is it a warning)."""
    global last
    ended, changed = [], False
    for job in list(jobs):
        try:
            if job.process is None:
                if sum(j.process is not None and j.ready is None for j in jobs) < AT_ONCE:
                    job.launch()
                    changed = True
                continue
            changed |= job.poll()
            if job.ready is None or not bpy.app.background and busy_hands():
                continue
            ended.append((job, *job.finish()))
        except (RuntimeError, OSError) as e:
            ended.append((job, [], f"Couldn't pack: {e}. Nothing was changed, details are in Blender's console", True))
        stop(job)
        last = f"{job.name}: {ended[-1][2]}"
    if (changed or ended) and not bpy.app.background:
        redraw()
    return ended


def tick():
    ended = forward()
    wm = bpy.context.window_manager
    if ended and wm.windows:
        with bpy.context.temp_override(window=wm.windows[0]):
            if any(e[1] for e in ended):
                bpy.ops.ed.undo_push(message="Drop and Pack")
            texts = [f"{job.name}: {text}" for job, _, text, bad in ended if bad]
            if texts:
                def draw(menu, _context):
                    for t in texts:
                        menu.layout.label(text=t)
                wm.popup_menu(draw, title="Gravity Pack", icon='ERROR')
    return .15 if jobs else None


class GRAVITY_OT_pack(bpy.types.Operator):
    bl_idname = "object.gravity_pack"
    bl_label = "Drop and Pack"
    bl_description = ("Let the selected objects fall and settle tightly together, without overlapping. "
                      "You can go on working, or start another one, while they fall")

    @classmethod
    def poll(cls, context):
        if context.mode != 'OBJECT':
            cls.poll_message_set("Switch to Object Mode first")
            return False
        if not context.selected_objects:
            cls.poll_message_set("Select the objects that should fall first")
            return False
        return True

    def begin(self, context):
        s = context.scene.gravity_pack
        seed = random.randrange(1, 1_000_000) if s.fresh else s.seed
        new = []
        try:
            contents = Contents(context)
            for number in range(s.sets):
                if not s.keep and any(j.moves & set(contents.uids) for j in jobs):
                    raise Problem("Some of these are falling already. Wait for them, or turn on Keep Originals.")
                taken = [j.region for j in jobs + new]
                new.append(Job(context, contents, number, taken, seed + number * 7919))
        except (Problem, OSError) as e:
            for job in new:
                job.close()
            self.report({'WARNING'}, str(e))
            return []
        s.seed = seed
        if contents.bounds and contents.container.display_type not in {'WIRE', 'BOUNDS'}:
            # it would hide everything inside
            contents.container.display_type = 'WIRE'
            contents.container.hide_render = True
            if not bpy.app.background:
                bpy.ops.ed.undo_push(message="Use as Bounds")
        # nothing of the scene may be held on to from here on
        contents.deps = contents.index = contents.inside = None
        contents.container = bool(contents.container)
        jobs.extend(new)
        follow()
        return new

    def invoke(self, context, event):
        if not self.begin(context):
            return {'CANCELLED'}
        if not bpy.app.timers.is_registered(tick):
            bpy.app.timers.register(tick, first_interval=.05)
        return {'FINISHED'}

    def execute(self, context):
        """From a script: waits until it's done."""
        mine = self.begin(context)
        if not mine:
            return {'CANCELLED'}
        packed = []
        while any(j in jobs for j in mine):
            for job, objects, text, bad in forward():
                packed += objects
                self.report({'WARNING' if bad else 'INFO'}, f"{job.name}: {text}")
            time.sleep(.1)
        for o in list(context.selected_objects):
            o.select_set(False)
        context.view_layer.update()
        for root in packed:
            for o in (root, *root.children_recursive):
                if o.name in context.view_layer.objects:
                    o.select_set(True)
        return {'FINISHED'}


class GRAVITY_OT_stop(bpy.types.Operator):
    bl_idname = "object.gravity_pack_stop"
    bl_label = "Cancel"
    bl_description = "Stop this one. Nothing in the scene has changed yet"

    number: IntProperty(options={'HIDDEN'})

    def execute(self, context):
        if 0 <= self.number < len(jobs):
            stop(jobs[self.number])
            redraw()
        return {'FINISHED'}


class GravityPackSettings(bpy.types.PropertyGroup):
    mode: EnumProperty(name="Into", items=[
        ('BOX', "Tight Block", "Packed between four invisible walls, which are gone afterwards"),
        ('CONTAINER', "An Object", "Poured into something, like a crate or a bucket"),
        ('BOUNDS', "Inside Bounds", "Kept inside the outside of an object of any shape. It isn't solid, only the limit"),
        ('HEAP', "Loose Heap", "Poured out with nothing to hold it together")])
    container: PointerProperty(name="Fill", type=bpy.types.Object, description="The object to pack into",
                               poll=lambda self, o: o.type in SOLID | {'EMPTY'})
    amount: EnumProperty(name="Amount", items=[
        ('PICKED', "Selected", "Only the selected objects"),
        ('COUNT', "Up To", "Adds copies of the selected objects until there are this many"),
        ('FULL', "Until Full", "Adds copies until the container is full")])
    count: IntProperty(name="Total", default=100, min=1, max=LIMIT)
    width: FloatProperty(name="Width", subtype='DISTANCE', min=0, description="How wide the block is. 0 is automatic")
    gap: FloatProperty(name="Gap", subtype='DISTANCE', min=0, soft_max=.1, precision=4,
                       description="Extra space to keep between objects")
    tumble: BoolProperty(name="Random Rotation", default=True, description="Off: they start out turned as they are now")
    shake: BoolProperty(name="Shake Tighter", default=True, description="Shakes everything so it sinks closer together")
    one: BoolProperty(name="One by One", description="Drops an object, waits until it lies still, then drops the next. "
                                                     "Takes longer, and every object keeps its exact shape")
    use_scene: BoolProperty(name="Land on Things", default=True,
                            description="Objects around them, like a table, hold them up. Off: only the floor does")
    sets: IntProperty(name="Sets", default=1, min=1, max=20,
                      description="Makes this many piles beside each other, with the same content but each packed "
                                  "differently. A container is copied for each")
    keep: BoolProperty(name="Keep Originals", description="The selected objects stay where they are, copies fall")
    fresh: BoolProperty(name="Different Every Time", default=True,
                        description="Every run gives a new arrangement. Off: the same seed gives the same one again")
    seed: IntProperty(name="Seed", min=0, description="The number behind the last arrangement. "
                                                      "To repeat it, turn off Different Every Time")


class GRAVITY_PT_panel(bpy.types.Panel):
    bl_label = "Gravity Pack"
    bl_category = "Gravity Pack"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_context = "objectmode"

    def draw(self, context):
        s = context.scene.gravity_pack
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        col = layout.column()
        col.prop(s, "mode")
        if s.mode in HOLDS:
            col.prop(s, "container", text="Bounds" if s.mode == 'BOUNDS' else "Fill")
        elif s.mode == 'BOX':
            col.prop(s, "width")
        col = layout.column()
        col.prop(s, "amount")
        if s.amount == 'COUNT':
            col.prop(s, "count")
        elif s.amount == 'FULL' and s.mode not in HOLDS:
            col.label(text="Only for An Object and Inside Bounds", icon='INFO')
        col.prop(s, "sets")
        col = layout.column()
        col.prop(s, "gap")
        col.prop(s, "tumble")
        col.prop(s, "one")
        if s.mode != 'HEAP' and not s.one:
            col.prop(s, "shake")
        col.prop(s, "use_scene")
        col.prop(s, "keep")
        col = layout.column()
        col.prop(s, "fresh")
        row = col.row()
        row.enabled = not s.fresh
        row.prop(s, "seed")
        row = layout.row()
        row.scale_y = 1.6
        row.operator("object.gravity_pack", icon='PHYSICS')
        for i, job in enumerate(jobs):
            row = layout.row(align=True)
            row.progress(factor=job.done, text=f"{job.name}: {job.stage}")
            row.operator("object.gravity_pack_stop", text="", icon='X').number = i
        if last and not jobs:
            layout.label(text=last)


def in_menu(self, context):
    self.layout.separator()
    self.layout.operator("object.gravity_pack", icon='PHYSICS')


@persistent
def forget(*_):
    for job in list(jobs):
        stop(job)


classes = GravityPackSettings, GRAVITY_OT_pack, GRAVITY_OT_stop, GRAVITY_PT_panel


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.gravity_pack = PointerProperty(type=GravityPackSettings)
    bpy.types.VIEW3D_MT_object.append(in_menu)
    bpy.app.handlers.load_pre.append(forget)


def unregister():
    forget()
    if bpy.app.timers.is_registered(tick):
        bpy.app.timers.unregister(tick)
    bpy.app.handlers.load_pre.remove(forget)
    bpy.types.VIEW3D_MT_object.remove(in_menu)
    del bpy.types.Scene.gravity_pack
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
