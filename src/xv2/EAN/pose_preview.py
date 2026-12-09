import math
import os
import tempfile

import bpy
import mathutils

from ...utils.blender_compat import iter_action_fcurves

PREVIEW_SIZE = 128
PREVIEW_SAMPLES = 8
# Extra room around the posed bones, so the whole face fits in the preview.
FRAME_MARGIN = 2.2


# Physics parts like hair use their own armatures, which are children of the main armature.
def _preview_objects(arm_obj: bpy.types.Object) -> list[bpy.types.Object]:
    armatures = {arm_obj, *(obj for obj in arm_obj.children_recursive if obj.type == "ARMATURE")}
    meshes = [
        obj
        for obj in bpy.data.objects
        if obj.type == "MESH"
        and any(mod.type == "ARMATURE" and mod.object in armatures for mod in obj.modifiers)
    ]
    return [*armatures, *meshes] if meshes else []


def _posed_bone_names(action: bpy.types.Action) -> set[str]:
    return {
        fcurve.data_path.split('"')[1]
        for fcurve in iter_action_fcurves(action)
        if fcurve.data_path.startswith("pose.bones[")
    }


def _new_preview_scene(objects: list[bpy.types.Object]):
    scene = bpy.data.scenes.new("XV2 Pose Preview")
    for obj in objects:
        scene.collection.objects.link(obj)
    engines = scene.render.bl_rna.properties["engine"].enum_items.keys()
    # Blender 4.2 and some later 4.x versions name EEVEE "BLENDER_EEVEE_NEXT".
    scene.render.engine = (
        "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else "BLENDER_EEVEE"
    )
    scene.eevee.taa_render_samples = PREVIEW_SAMPLES
    scene.world = bpy.data.worlds.new("XV2 Pose Preview")
    scene.world.color = (0.5, 0.5, 0.5)
    scene.render.resolution_x = scene.render.resolution_y = PREVIEW_SIZE
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    camera = bpy.data.objects.new(
        "XV2 Pose Preview Camera", bpy.data.cameras.new("XV2 Pose Preview")
    )
    camera.data.type = "ORTHO"
    scene.collection.objects.link(camera)
    scene.camera = camera
    return scene, camera


def _aim_camera(camera, arm_obj: bpy.types.Object, bone_names: set[str]) -> None:
    points = [
        arm_obj.matrix_world @ arm_obj.pose.bones[name].head
        for name in bone_names
        if name in arm_obj.pose.bones
    ]
    low = mathutils.Vector(map(min, zip(*points, strict=True)))
    high = mathutils.Vector(map(max, zip(*points, strict=True)))
    center = (low + high) / 2
    size = max(high.x - low.x, high.z - low.z, 0.01) * FRAME_MARGIN
    # Imported characters face +Y, so the camera sits in front and looks along -Y.
    camera.location = center + mathutils.Vector((0.0, size * 4, 0.0))
    camera.rotation_euler = (math.pi / 2, 0.0, math.pi)
    camera.data.ortho_scale = size
    camera.data.clip_end = size * 10


def _render_preview(scene, action: bpy.types.Action, path: str) -> None:
    scene.render.filepath = path
    bpy.ops.render.render(scene=scene.name, write_still=True)
    image = bpy.data.images.load(path)
    preview = action.preview_ensure()
    preview.image_size = (PREVIEW_SIZE, PREVIEW_SIZE)
    preview.image_pixels_float = image.pixels[:]
    bpy.data.images.remove(image)


def render_pose_previews(arm_obj: bpy.types.Object, actions: list[bpy.types.Action]) -> int:
    objects = _preview_objects(arm_obj)
    if not objects or not actions:
        return 0

    animation = arm_obj.animation_data
    old_action = animation.action
    scene, camera = _new_preview_scene(objects)
    path = os.path.join(tempfile.gettempdir(), "xv2_pose_preview.png")
    try:
        for action in actions:
            animation.action = action
            scene.frame_set(0)
            _aim_camera(camera, arm_obj, _posed_bone_names(action))
            _render_preview(scene, action, path)
    finally:
        animation.action = old_action
        camera_data = camera.data
        bpy.data.objects.remove(camera)
        bpy.data.cameras.remove(camera_data)
        world = scene.world
        bpy.data.scenes.remove(scene)
        bpy.data.worlds.remove(world)
        if os.path.exists(path):
            os.remove(path)
    return len(actions)
