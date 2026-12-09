import bpy
from bpy.props import BoolProperty, StringProperty
from bpy.types import Operator
from bpy_extras.io_utils import ExportHelper, ImportHelper

from ..utils import is_armature, report_export, set_standard_view
from ..xv2.EAN.exporter_cam import export_cam_ean
from ..xv2.EAN.exporter_char import export_ean
from ..xv2.EAN.importer import import_cam_ean, import_ean_animations
from ..xv2.EAN.names import CAMERA_NODE_PREFIX, CAMERA_TARGET_PREFIX
from ..xv2.EAN.pose_preview import render_pose_previews
from ..xv2.ESK.rig import build_control_rig
from ..xv2.props import (
    CONTROL_RIG_IMPORT_PROPERTY,
    DUMMY_KEYS_PROPERTY,
    GAME_VIEW_IMPORT_PROPERTY,
)

BAKE_VISUAL_KEYING_PROPERTY = BoolProperty(
    name="Bake with Visual Keying",
    description="Sample every frame so constraint, driver, and IK motion is baked into the export",
    default=True,
)


class IMPORT_OT_cam_ean(Operator, ImportHelper):
    bl_idname = "import_scene.xv2_cam_ean"
    bl_label = "Import Camera EAN (Xenoverse 2)"

    filename_ext = ".cam.ean"
    filter_glob: StringProperty(default="*.cam.ean", options={"HIDDEN"})  # type: ignore
    game_view: GAME_VIEW_IMPORT_PROPERTY  # type: ignore

    def execute(self, context):
        created = import_cam_ean(self.filepath, unmirror=self.game_view)
        if created:
            set_standard_view(context.scene)
            self.report({"INFO"}, "Imported camera EAN")
            return {"FINISHED"}

        self.report({"WARNING"}, "The file is not a camera EAN, or the import created nothing.")
        return {"CANCELLED"}


class IMPORT_OT_ean(Operator, ImportHelper):
    bl_idname = "import_scene.xv2_ean"
    bl_label = "Import EAN (Xenoverse 2)"

    filename_ext = ".ean"
    filter_glob: StringProperty(default="*.ean", options={"HIDDEN"})  # type: ignore
    replace_armature: BoolProperty(  # type: ignore
        name="Replace selected armature",
        description="Ignore the selected armature and build one from the EAN skeleton",
        default=False,
    )
    pose_assets: BoolProperty(  # type: ignore
        name="Pose Library",
        description=(
            "Mark each one-frame animation as a pose asset, for example the faces in a fce.ean"
        ),
        default=False,
    )
    control_rig: CONTROL_RIG_IMPORT_PROPERTY  # type: ignore
    game_view: GAME_VIEW_IMPORT_PROPERTY  # type: ignore

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "replace_armature")
        layout.prop(self, "pose_assets")
        layout.prop(self, "control_rig")
        layout.prop(self, "game_view")

    def execute(self, context):
        target = context.object if is_armature(context.object) else None
        old_actions = set(bpy.data.actions)
        arm = import_ean_animations(
            self.filepath,
            target_armature=target,
            replace_armature=self.replace_armature,
            pose_assets=self.pose_assets,
        )
        if arm:
            if self.control_rig:
                build_control_rig(arm)
            if self.game_view:
                arm.xv2_armature.game_view = True
            set_standard_view(context.scene)
            if self.pose_assets:
                poses = [
                    action
                    for action in bpy.data.actions
                    if action.asset_data and action not in old_actions
                ]
                if not render_pose_previews(arm, poses):
                    self.report(
                        {"WARNING"}, "No mesh uses this armature, so the poses have no previews."
                    )
                    return {"FINISHED"}
            self.report({"INFO"}, f"Imported EAN onto armature {arm.name}")
            return {"FINISHED"}
        self.report({"WARNING"}, "Nothing imported.")
        return {"CANCELLED"}


class EXPORT_OT_cam_ean(Operator, ExportHelper):
    bl_idname = "export_scene.xv2_cam_ean"
    bl_label = "Export Camera EAN (Xenoverse 2)"

    filename_ext = ".cam.ean"
    filter_glob: StringProperty(default="*.cam.ean", options={"HIDDEN"})  # type: ignore
    bake_visual_keying: BAKE_VISUAL_KEYING_PROPERTY  # type: ignore

    def check(self, context):
        # The default check() sees only ".ean" in ".cam.ean". It adds the extension again on each
        # key press.
        filepath = self.filepath
        if not filepath:
            return False
        base = filepath
        while base.lower().endswith((".cam", ".ean")):
            base = base[:-4]
        new_path = base + self.filename_ext
        if new_path != filepath:
            self.filepath = new_path
            return True
        return False

    def draw(self, context):
        self.layout.prop(self, "bake_visual_keying")

    def execute(self, context):
        rig = context.object
        ok = export_cam_ean(self.filepath, rig_obj=rig, bake_visual_keying=self.bake_visual_keying)
        if ok:
            self.report({"INFO"}, "Exported Camera EAN")
            return {"FINISHED"}
        self.report(
            {"ERROR"},
            f"Failed to export Camera EAN. Select a camera rig ({CAMERA_NODE_PREFIX}/"
            f"{CAMERA_TARGET_PREFIX} actions) "
            "or a legacy rig (camera named 'Node' with +Name/-Name action pairs).",
        )
        return {"CANCELLED"}


class EXPORT_OT_ean(Operator, ExportHelper):
    bl_idname = "export_scene.xv2_ean"
    bl_label = "Export EAN (Xenoverse 2)"

    filename_ext = ".ean"
    filter_glob: StringProperty(default="*.ean", options={"HIDDEN"})  # type: ignore
    add_dummy_rest_keys: DUMMY_KEYS_PROPERTY  # type: ignore
    bake_visual_keying: BAKE_VISUAL_KEYING_PROPERTY  # type: ignore

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "add_dummy_rest_keys")
        layout.prop(self, "bake_visual_keying")

    def execute(self, context):
        result = export_ean(
            self.filepath,
            context.object,
            add_dummy_rest=self.add_dummy_rest_keys,
            bake_visual_keying=self.bake_visual_keying,
        )
        return report_export(self, result, "EAN")


CLASSES = [
    IMPORT_OT_cam_ean,
    IMPORT_OT_ean,
    EXPORT_OT_cam_ean,
    EXPORT_OT_ean,
]
