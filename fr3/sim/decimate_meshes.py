"""Blender script: weld and decimate FAIRINO's STL meshes so the scene renders in real time.

    Blender --background --factory-startup --python fr3/sim/decimate_meshes.py -- RAW_DIR OUT_DIR

RAW_DIR holds the untouched files from FAIR-INNOVATION/frcobot_ros2 (see models/README.md).
Visual use only: collision uses primitives, inertia uses FAIRINO's published numbers.
"""
import os
import sys

import bpy

TARGET = {"base_link": 1800, "shoulder_link": 2600, "upperarm_link": 3600, "forearm_link": 2600,
          "wrist1_link": 2000, "wrist2_link": 2000, "wrist3_link": 1500}
raw, out = sys.argv[sys.argv.index("--") + 1:][:2]
for name, target in TARGET.items():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    bpy.ops.wm.stl_import(filepath=os.path.join(raw, name + ".STL"), forward_axis="Y", up_axis="Z")
    ob = bpy.context.selected_objects[0]
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=1e-5)
    bpy.ops.object.mode_set(mode="OBJECT")
    n = len(ob.data.polygons)
    if n > target:
        m = ob.modifiers.new("d", "DECIMATE")
        m.ratio = target / n
        bpy.ops.object.modifier_apply(modifier="d")
    bpy.ops.wm.stl_export(filepath=os.path.join(out, name + ".stl"), export_selected_objects=True,
                          forward_axis="Y", up_axis="Z", ascii_format=False)
    print("DECIMATED", name, n, "->", len(ob.data.polygons))
