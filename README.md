# Gravity Pack

A Blender extension: selected objects fall, settle tightly together without overlapping, and stay normal objects.
The physics runs in a second, low priority Blender in the background.

- Build: `blender --command extension build --source-dir gravity_pack --output-dir dist`
- Test: `blender -b --factory-startup --python-exit-code 1 -P tests/run.py -- CASE`
  (goblets, block, heap, heavy, many, mixed, closed). Checks the real meshes for overlaps.

GPL-3.0-or-later
