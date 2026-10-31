import contextlib

import bpy
from bpy.props import CollectionProperty, IntProperty

from .addon_ops import (
    MENU_CLASSES,
    OPERATOR_CLASSES,
    menu_func,
    menu_func_add,
    menu_func_export,
    register_icons,
    unregister_icons,
)
from .addon_ops.auto_ids import register_auto_ids_handler, unregister_auto_ids_handler
from .ui import (
    PANEL_CLASSES,
    CameraEANProperties,
    DATA_PT_xv2_camera_actions,
    EMD_OT_texture_sampler_add,
    EMD_OT_texture_sampler_remove,
    EMD_UL_texture_samplers,
    EMDTextureSamplerPropertyGroup,
    PROPERTIES_PT_emd_texture_samplers,
    XV2_OT_cam_create_actions,
    XV2_OT_cam_link_bone,
    XV2_OT_cam_rename_actions,
    XV2_OT_scd_link_to_armature,
)
from .utils.blender_compat import check_blender_version
from .xv2.old_props import register_old_props_handler, unregister_old_props_handler
from .xv2.props import (
    PROPERTY_CLASSES,
    XV2ActionProperties,
    XV2ArmatureProperties,
    XV2BoneProperties,
    XV2ImageProperties,
    XV2MapProperties,
    XV2MaterialProperties,
    XV2MeshProperties,
)

UI_CLASSES = [
    EMDTextureSamplerPropertyGroup,
    EMD_UL_texture_samplers,
    EMD_OT_texture_sampler_add,
    EMD_OT_texture_sampler_remove,
    PROPERTIES_PT_emd_texture_samplers,
    XV2_OT_scd_link_to_armature,
    CameraEANProperties,
    DATA_PT_xv2_camera_actions,
    XV2_OT_cam_create_actions,
    XV2_OT_cam_link_bone,
    XV2_OT_cam_rename_actions,
    *PANEL_CLASSES,
]

CLASSES = [
    *PROPERTY_CLASSES,
    *UI_CLASSES,
    *MENU_CLASSES,
    *OPERATOR_CLASSES,
]


def _register_class(cls):
    try:
        bpy.utils.register_class(cls)
    except ValueError:
        with contextlib.suppress(RuntimeError):
            bpy.utils.unregister_class(cls)
        bpy.utils.register_class(cls)


def _unregister_class(cls):
    with contextlib.suppress(RuntimeError):
        bpy.utils.unregister_class(cls)


def register():
    check_blender_version()
    register_icons()

    for cls in CLASSES:
        _register_class(cls)

    bpy.types.Object.xv2_armature = bpy.props.PointerProperty(type=XV2ArmatureProperties)
    bpy.types.Bone.xv2_bone = bpy.props.PointerProperty(type=XV2BoneProperties)
    bpy.types.Action.xv2_action = bpy.props.PointerProperty(type=XV2ActionProperties)
    bpy.types.Object.xv2_mesh = bpy.props.PointerProperty(type=XV2MeshProperties)
    bpy.types.Material.xv2_material = bpy.props.PointerProperty(type=XV2MaterialProperties)
    bpy.types.Image.xv2_image = bpy.props.PointerProperty(type=XV2ImageProperties)
    bpy.types.Object.xv2_map = bpy.props.PointerProperty(type=XV2MapProperties)
    bpy.types.Material.emd_texture_samplers = CollectionProperty(
        type=EMDTextureSamplerPropertyGroup
    )
    bpy.types.Material.emd_texture_samplers_index = IntProperty(default=0)
    bpy.types.Scene.xv2_cam_props = bpy.props.PointerProperty(type=CameraEANProperties)
    bpy.types.Camera.xv2_fov = bpy.props.FloatProperty(
        name="XV2 FOV (deg)", description="XV2 vertical FOV in degrees", default=40.0
    )
    bpy.types.Camera.xv2_roll = bpy.props.FloatProperty(
        name="XV2 Roll (deg)", description="XV2 roll in degrees", default=0.0
    )

    bpy.types.TOPBAR_MT_file_import.append(menu_func)
    bpy.types.TOPBAR_MT_file_export.append(menu_func_export)
    bpy.types.VIEW3D_MT_add.append(menu_func_add)
    register_auto_ids_handler()
    register_old_props_handler()


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(menu_func)
    bpy.types.TOPBAR_MT_file_export.remove(menu_func_export)
    bpy.types.VIEW3D_MT_add.remove(menu_func_add)
    unregister_auto_ids_handler()
    unregister_old_props_handler()

    del bpy.types.Object.xv2_armature
    del bpy.types.Bone.xv2_bone
    del bpy.types.Action.xv2_action
    del bpy.types.Object.xv2_mesh
    del bpy.types.Material.xv2_material
    del bpy.types.Image.xv2_image
    del bpy.types.Object.xv2_map
    del bpy.types.Material.emd_texture_samplers
    del bpy.types.Material.emd_texture_samplers_index
    del bpy.types.Scene.xv2_cam_props
    del bpy.types.Camera.xv2_fov
    del bpy.types.Camera.xv2_roll

    for cls in reversed(CLASSES):
        _unregister_class(cls)

    unregister_icons()


if __name__ == "__main__":
    register()
