# SPDX-License-Identifier: GPL-3.0-or-later
"""Gravity Pack: selected objects fall, settle tightly together, and stay normal objects.

The physics runs in a second, low priority Blender in the background (worker.py), so this one
stays usable and a big pile can't freeze or crash it.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import bpy
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty
from mathutils import Matrix, Quaternion, Vector

LIMIT = 1000                    # most objects in one go
MOST_TRIANGLES = 3_000_000      # of the things they land on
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
    if s.mode == 'CONTAINER' and (c := container_of(context)):
        family = {c, *c.children_recursive}
        out = [o for o in out if o not in family]
    return out


class Job:
    """One run: hands the shapes over, follows along, and puts the objects in place."""

    def __init__(self, context):
        s = context.scene.gravity_pack
        self.process = self.folder = None
        self.made, self.plan, self.seen, self.log = [], None, 0, ""
        self.stage, self.done, self.finished = "Starting", 0., False
        self.view_layer = context.view_layer
        container = container_of(context) if s.mode == 'CONTAINER' else None
        if s.mode == 'CONTAINER' and not container:
            raise Problem("Choose the object to fill first, for example a crate.")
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
        self.roots = roots
        try:
            self._prepare(context, s, container)
        except BaseException:
            self.close()
            raise

    def _prepare(self, context, s, container):
        deps = context.evaluated_depsgraph_get()
        index = {}
        for i, r in enumerate(self.roots):
            for o in (r, *r.children_recursive):
                index[o] = i
        parts = [[] for _ in self.roots]
        inside = {container, *container.children_recursive} if container else set()
        box = []
        for inst in deps.object_instances:
            if inst.object.type not in SOLID:
                continue
            o = owner(inst)
            if o in index or o in inside:
                t = triangles(inst.object, inst.matrix_world)
                if t is not None:
                    (parts[index[o]] if o in index else box).append(t)
        keep = [i for i, p in enumerate(parts) if p]
        self.roots, parts = [self.roots[i] for i in keep], [np.concatenate(parts[i]) for i in keep]
        if not parts:
            raise Problem("Nothing selected has a visible surface to pack.")
        if container and not box:
            raise Problem(f"{container.name} has no visible surface to fill.")
        self.start = [r.matrix_world.copy() for r in self.roots]

        # the same thing twice (linked copies, or just equal) is worked out once
        shapes, known, units, self.frames = [], {}, [], []
        low, high = np.full(3, np.inf), np.full(3, -np.inf)
        bulk, widest = 0., 0.
        for m, soup in zip(self.start, parts):
            loc, q, _ = m.decompose()
            low, high = np.minimum(low, soup.min((0, 1))), np.maximum(high, soup.max((0, 1)))
            local = ((soup - np.array(loc)) @ np.array(q.to_matrix())).astype(np.float32)
            span = np.ptp(local.reshape(-1, 3), axis=0)
            if not np.isfinite(span).all() or span.max() <= 0:
                raise Problem("One of the selected objects has no size.")
            bulk += float(np.prod(np.maximum(span, span.max() * .05)))
            widest = max(widest, float(np.linalg.norm(span)))
            key = len(local), tuple(np.round(local[::max(len(local) // 50, 1)].ravel() / span.max(), 3)), \
                round(float(span.max()), 6)
            if key not in known:
                known[key] = len(shapes)
                shapes.append(local)
            units.append((known[key], list(loc), list(q)))
            self.frames.append(Matrix.LocRotScale(loc, q, None).inverted())

        count = len(units)
        if s.amount == 'COUNT':
            count = max(count, s.count)
        fill = self.filling = s.amount == 'FULL' and s.mode == 'CONTAINER'
        middle = (low + high) / 2
        if s.mode == 'BOX' and s.width and s.width < widest * .5:
            raise Problem("The block is narrower than the objects. Make Width bigger, or 0 for automatic.")
        floor, static = 0., []
        if container:
            walls = np.concatenate(box)
            c_low, c_high = walls.min((0, 1)), walls.max((0, 1))
            floor, static = float(c_low[2]), [walls]
            # what's in or right around the container already
            near = c_low, c_high
        else:
            side = max((bulk / len(units) * count) ** (1 / 3) * (2 if s.mode == 'HEAP' else 1.2), widest, s.width)
            floor = min(0., float(low[2])) if low[2] < -1e-4 else 0.
            if s.use_scene:
                floor = self._below(context, deps, middle, high, index, floor)
            near = (np.array([middle[0] - side, middle[1] - side, floor - side]),
                    np.array([middle[0] + side, middle[1] + side, floor + max(side * 1.5, widest)]))
        if s.use_scene:
            room = MOST_TRIANGLES - sum(len(x) for x in static)
            for inst in deps.object_instances:
                if inst.object.type not in SOLID:
                    continue
                o = owner(inst)
                if o in index or o in inside or o.display_type in {'WIRE', 'BOUNDS'}:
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
                static.append(t)

        self.folder = tempfile.mkdtemp(prefix="gravity-pack-")
        arrays = {f"s{i}": a for i, a in enumerate(shapes)}
        arrays["static"] = np.concatenate(static) if static else np.zeros((0, 3, 3))
        if container:
            arrays["container"] = np.concatenate(box)
        np.savez(os.path.join(self.folder, "job.npz"), **arrays)
        with open(os.path.join(self.folder, "job.json"), "w") as f:
            json.dump({"mode": s.mode, "shapes": len(shapes), "units": units, "count": count, "fill": fill,
                       "limit": LIMIT, "gap": s.gap, "width": s.width, "tumble": s.tumble, "shake": s.shake,
                       "seed": s.seed, "floor": floor, "spot": [float(v) for v in middle], "seconds": 240,
                       "debug": bool(os.environ.get("GRAVITY_PACK_DEBUG"))}, f)
        # At most two threads and the lowest priority: everything else on the computer goes first.
        extra = {}
        if sys.platform == "win32":
            extra["creationflags"] = subprocess.IDLE_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW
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

    def _below(self, context, deps, middle, high, index, floor):
        """The height of what is under the objects."""
        at = Vector((middle[0], middle[1], high[2] + 1e-3))
        for _ in range(200):
            hit, where, _, _, obj, _ = context.scene.ray_cast(deps, at, (0, 0, -1))
            if not hit:
                return floor
            if obj.original not in index:
                return float(where.z)
            at = where - Vector((0, 0, max(1e-4, abs(where.z) * 1e-5)))
        return floor

    # ---- while it runs ----

    def _read(self, name):
        path = os.path.join(self.folder, name)
        try:
            if name.endswith(".npy"):
                return np.load(path)
            with open(path) as f:
                return json.load(f)
        except (OSError, ValueError, EOFError):
            return None

    def poll(self):
        """Looks how far it is and moves the objects along. True once it's done."""
        over = self.process.poll() is not None      # before reading, so nothing is missed
        if p := self._read("progress.json"):
            self.stage, self.done = p["stage"], p["done"]
        if self.plan is None and (plan := self._read("plan.json")):
            self._make_copies(plan)
        final = self._read("done.npy") if over else None
        if final is not None:
            if os.environ.get("GRAVITY_PACK_DEBUG"):
                with open(os.path.join(self.folder, "log.txt"), errors="replace") as f:
                    print(f.read())
            self._finish(final)
            return True
        if over:
            try:
                with open(os.path.join(self.folder, "log.txt"), errors="replace") as f:
                    self.log = f.read()[-3000:]
            except OSError:
                pass
            print("Gravity Pack's helper stopped:\n" + self.log)
            raise RuntimeError("the physics helper stopped")
        path = os.path.join(self.folder, "live.npy")
        if self.plan is not None and os.path.exists(path) and (t := os.stat(path).st_mtime_ns) != self.seen:
            self.seen = t
            if (live := self._read("live.npy")) is not None:
                self._place(live)
        return False

    def _make_copies(self, plan):
        self.plan = plan
        self.all = list(self.roots)
        if len(plan) == len(self.roots):
            return
        home = bpy.data.collections.new("Gravity Pack")
        bpy.context.scene.collection.children.link(home)
        self.made.append(home)
        for w in plan[len(self.roots):]:
            root, new = self.roots[w], {}
            for o in (root, *root.children_recursive):
                c = new[o] = o.copy()       # shares the mesh, so a thousand cost little memory
                home.objects.link(c)
                if o.parent in new:
                    c.parent = new[o.parent]
                    c.matrix_parent_inverse = o.matrix_parent_inverse
                for m in c.modifiers:       # an armature that was copied along
                    if getattr(m, "object", None) in new:
                        m.object = new[m.object]
            self.all.append(new[root])
            self.made.append(list(new.values()))

    def _place(self, table):
        for i, row in enumerate(table):
            w = self.plan[i]
            q = Quaternion(row[3:7])
            self.all[i].matrix_world = Matrix.LocRotScale(Vector(row[:3]), q, None) @ self.frames[w] @ self.start[w]

    def _finish(self, table):
        self._place(table)
        n = len(self.roots)
        out = table[:, 7] > 0
        for i in np.flatnonzero(out[:n]):
            self.roots[i].matrix_world = self.start[i]
        groups = self.made[1:]
        for i in np.flatnonzero(out[n:]):
            for o in groups[i]:
                bpy.data.objects.remove(o)
        self.left_out = int(out[:n].sum())
        self.packed = int(len(table) - out.sum())
        self.short = int(out[n:].sum())
        if self.made and not self.made[0].objects:
            bpy.data.collections.remove(self.made[0])
        inside = [o for o, bad in zip(self.all, out) if not bad] if self.packed else []
        for o in list(self.view_layer.objects.selected):
            o.select_set(False)
        for o in inside:
            for x in (o, *o.children_recursive):
                if x.name in self.view_layer.objects:
                    x.select_set(True)
        self.finished = True
        self.close()

    def cancel(self):
        """Everything back where it was."""
        self.close()
        if self.finished:
            return
        for r, m in zip(self.roots, getattr(self, "start", ())):
            r.matrix_world = m
        for group in self.made[1:]:
            for o in group:
                bpy.data.objects.remove(o)
        if self.made:
            bpy.data.collections.remove(self.made[0])
        self.made = []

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


running = None


class GRAVITY_OT_pack(bpy.types.Operator):
    bl_idname = "object.gravity_pack"
    bl_label = "Drop and Pack"
    bl_description = "Let the selected objects fall and settle tightly together, without overlapping"
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        if running:
            cls.poll_message_set("Already packing")
            return False
        if context.mode != 'OBJECT':
            cls.poll_message_set("Switch to Object Mode first")
            return False
        if not context.selected_objects:
            cls.poll_message_set("Select the objects that should fall first")
            return False
        return True

    def invoke(self, context, event):
        return self.begin(context, True)

    def execute(self, context):
        return self.begin(context, False)

    def begin(self, context, modal):
        global running
        try:
            running = Job(context)
        except Problem as e:
            self.report({'WARNING'}, str(e))
            return {'CANCELLED'}
        except OSError as e:
            self.report({'ERROR'}, f"Couldn't start: {e}")
            return {'CANCELLED'}
        if not modal:       # from a script: wait for it
            try:
                while not running.poll():
                    time.sleep(.1)
                return self.done()
            except RuntimeError as e:
                return self.failed(e)
        wm = context.window_manager
        self.timer = wm.event_timer_add(.15, window=context.window)
        wm.progress_begin(0, 100)
        wm.modal_handler_add(self)
        self.show(context)
        return {'RUNNING_MODAL'}

    def show(self, context):
        text = f"Gravity Pack: {running.stage}, {running.done:.0%}.  Esc cancels" if running else None
        context.workspace.status_text_set(text)
        context.window_manager.progress_update(int(running.done * 100) if running else 0)
        for area in context.screen.areas if context.screen else ():
            if area.type == 'VIEW_3D':
                area.header_text_set(text)

    def modal(self, context, event):
        if running is None:         # another file was opened
            self.end(context)
            return {'CANCELLED'}
        if event.type == 'ESC' and event.value == 'PRESS':
            running.cancel()
            self.end(context)
            self.report({'INFO'}, "Cancelled, everything is back where it was")
            return {'CANCELLED'}
        if event.type == 'TIMER':
            try:
                if running.poll():
                    result = self.done()
                    self.end(context)
                    return result
            except (RuntimeError, ReferenceError) as e:
                result = self.failed(e)
                self.end(context)
                return result
            self.show(context)
            return {'RUNNING_MODAL'}
        # looking around is fine, changing things halfway isn't
        if event.type in {'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE', 'MOUSEMOVE', 'TRACKPADPAN',
                          'TRACKPADZOOM', 'MOUSEROTATE', 'WINDOW_DEACTIVATE'} or event.type.startswith(('NUMPAD', 'NDOF')):
            return {'PASS_THROUGH'}
        return {'RUNNING_MODAL'}

    def done(self):
        global running
        job, running = running, None
        if not job.packed:
            self.report({'WARNING'}, "Nothing fitted. The container has to be open at the top and big enough")
        elif job.left_out:
            self.report({'WARNING'}, f"Packed {job.packed}. {job.left_out} didn't fit and went back where they were")
        elif job.short and not job.filling:
            self.report({'INFO'}, f"Packed {job.packed} objects, there's no room for more")
        else:
            self.report({'INFO'}, f"Packed {job.packed} objects")
        return {'FINISHED'}

    def failed(self, error):
        global running
        job, running = running, None
        try:
            job.cancel()
        except ReferenceError:
            job.close()
        self.report({'ERROR'}, f"Couldn't pack: {error}. Everything is back where it was, "
                               "details are in Blender's console")
        return {'CANCELLED'}

    def end(self, context):
        global running
        running = None
        context.window_manager.event_timer_remove(self.timer)
        context.window_manager.progress_end()
        self.show(context)

    def cancel(self, context):      # Blender closes the window
        global running
        if running:
            running.close()
            running = None


class GravityPackSettings(bpy.types.PropertyGroup):
    mode: EnumProperty(name="Into", items=[
        ('BOX', "Tight Block", "Packed between four invisible walls, which are gone afterwards"),
        ('CONTAINER', "An Object", "Poured into something, like a crate or a bucket"),
        ('HEAP', "Loose Heap", "Poured out with nothing to hold it together")])
    container: PointerProperty(name="Fill", type=bpy.types.Object, description="The object to fill, open at the top",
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
    use_scene: BoolProperty(name="Land on Things", default=True,
                            description="Objects around them, like a table, hold them up. Off: only the floor does")
    seed: IntProperty(name="Seed", min=0, description="Another number gives another arrangement")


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
        if s.mode == 'CONTAINER':
            col.prop(s, "container")
        elif s.mode == 'BOX':
            col.prop(s, "width")
        col = layout.column()
        col.prop(s, "amount")
        if s.amount == 'COUNT':
            col.prop(s, "count")
        elif s.amount == 'FULL' and s.mode != 'CONTAINER':
            col.label(text="Only works Into: An Object", icon='INFO')
        col = layout.column()
        col.prop(s, "gap")
        col.prop(s, "tumble")
        if s.mode != 'HEAP':
            col.prop(s, "shake")
        col.prop(s, "use_scene")
        col.prop(s, "seed")
        row = layout.row()
        row.scale_y = 1.6
        row.operator("object.gravity_pack", icon='PHYSICS')


def in_menu(self, context):
    self.layout.separator()
    self.layout.operator("object.gravity_pack", icon='PHYSICS')


@persistent
def forget(*_):
    global running
    if running:
        running.close()
        running = None


classes = GravityPackSettings, GRAVITY_OT_pack, GRAVITY_PT_panel


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.gravity_pack = PointerProperty(type=GravityPackSettings)
    bpy.types.VIEW3D_MT_object.append(in_menu)
    bpy.app.handlers.load_pre.append(forget)


def unregister():
    forget()
    bpy.app.handlers.load_pre.remove(forget)
    bpy.types.VIEW3D_MT_object.remove(in_menu)
    del bpy.types.Scene.gravity_pack
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
