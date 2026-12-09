import bpy
from bpy.props import CollectionProperty, IntProperty, PointerProperty, StringProperty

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
    CAMERA_FOV_PROPERTY,
    OUTLINE_PROPERTY,
    UI_CLASSES,
    CameraEANProperties,
    EMDTextureSamplerPropertyGroup,
)
from .xv2.CPK import set_temp_dir
from .xv2.old_props import register_old_props_handler, unregister_old_props_handler
from .xv2.props import (
    HOLD_LEFT_PROPERTY,
    HOLD_RIGHT_PROPERTY,
    PROPERTY_CLASSES,
    XV2ActionProperties,
    XV2ArmatureProperties,
    XV2BCSProperties,
    XV2BoneProperties,
    XV2ImageProperties,
    XV2MapProperties,
    XV2MaterialProperties,
    XV2MeshProperties,
)


class XV2Preferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    cpk_dir: StringProperty(  # type: ignore
        name="Game CPK Folder",
        description="Folder with data.cpk, like DB Xenoverse 2/cpk",
        subtype="DIR_PATH",
    )
    temp_dir: StringProperty(  # type: ignore
        name="Temp Folder",
        description=(
            "Folder for the copies of game files and the game file browser. Empty uses the "
            "system temp folder"
        ),
        subtype="DIR_PATH",
        update=lambda self, _context: set_temp_dir(bpy.path.abspath(self.temp_dir)),
    )

    def draw(self, context):
        self.layout.prop(self, "cpk_dir")
        row = self.layout.row()
        row.prop(self, "temp_dir")
        row.operator("xv2.delete_game_file_copies", icon="TRASH")


CLASSES = [
    XV2Preferences,
    *PROPERTY_CLASSES,
    *UI_CLASSES,
    *MENU_CLASSES,
    *OPERATOR_CLASSES,
]


ATTACHED_PROPERTIES = (
    (bpy.types.Object, "xv2_armature", PointerProperty(type=XV2ArmatureProperties)),
    (bpy.types.Object, "xv2_bcs", PointerProperty(type=XV2BCSProperties)),
    (bpy.types.Bone, "xv2_bone", PointerProperty(type=XV2BoneProperties)),
    (bpy.types.PoseBone, "xv2_hold_right", HOLD_RIGHT_PROPERTY),
    (bpy.types.PoseBone, "xv2_hold_left", HOLD_LEFT_PROPERTY),
    (bpy.types.Action, "xv2_action", PointerProperty(type=XV2ActionProperties)),
    (bpy.types.Object, "xv2_mesh", PointerProperty(type=XV2MeshProperties)),
    (bpy.types.Material, "xv2_material", PointerProperty(type=XV2MaterialProperties)),
    (bpy.types.Image, "xv2_image", PointerProperty(type=XV2ImageProperties)),
    (bpy.types.Object, "xv2_map", PointerProperty(type=XV2MapProperties)),
    (
        bpy.types.Material,
        "emd_texture_samplers",
        CollectionProperty(type=EMDTextureSamplerPropertyGroup),
    ),
    (bpy.types.Material, "emd_texture_samplers_index", IntProperty(default=0)),
    (bpy.types.Scene, "xv2_cam_props", PointerProperty(type=CameraEANProperties)),
    (bpy.types.Object, "xv2_fov", CAMERA_FOV_PROPERTY),
    (bpy.types.Scene, "xv2_outline", OUTLINE_PROPERTY),
)


def register():
    register_icons()

    for cls in CLASSES:
        bpy.utils.register_class(cls)

    for owner, name, prop in ATTACHED_PROPERTIES:
        setattr(owner, name, prop)

    set_temp_dir(bpy.path.abspath(bpy.context.preferences.addons[__package__].preferences.temp_dir))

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

    for owner, name, _prop in ATTACHED_PROPERTIES:
        delattr(owner, name)

    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

    unregister_icons()
