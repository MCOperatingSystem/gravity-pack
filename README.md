# Gravity Pack

A Blender extension: selected objects fall, settle tightly together without overlapping, and stay normal objects.
The physics runs in a second, low priority Blender in the background.

## Install

Download the zip from the [newest release](../../releases/latest) and drag it into Blender 5.3 or newer.
Select objects, press N in the 3D view, open the Gravity Pack tab and click Drop and Pack.

## Work on it

- Release: raise `version` in `gravity_pack/blender_manifest.toml` and merge to main.
- Build: `blender --command extension build --source-dir gravity_pack --output-dir dist`
- Test: `blender -b --factory-startup --python-exit-code 1 -P tests/run.py -- CASE`
  (goblets, block, heap, heavy, many, mixed, closed, sets, bananas-heap, bananas-box, bunches,
  one-heap, one-box, one-crate, one-ball, bounds-box, bounds-ball, bounds-L, bounds-crate). Checks the real meshes for overlaps.

GPL-3.0-or-later
