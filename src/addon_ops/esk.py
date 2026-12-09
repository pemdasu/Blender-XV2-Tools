from bpy.props import BoolProperty, EnumProperty, StringProperty
from bpy.types import Operator
from bpy_extras.io_utils import ExportHelper, ImportHelper

from ..utils import report_export, set_standard_view
from ..xv2.ESK.exporter import export_esk
from ..xv2.ESK.importer import import_esk
from ..xv2.ESK.rig import (
    LIMBS,
    SWITCH_LABELS,
    build_control_rig,
    has_control_rig,
    match_ik_to_pose,
)
from ..xv2.props import (
    CONTROL_RIG_IMPORT_PROPERTY,
    GAME_VIEW_IMPORT_PROPERTY,
)

LIMB_ITEMS = tuple((limb[0], SWITCH_LABELS[limb[0]], "") for limb in LIMBS)


class IMPORT_OT_esk(Operator, ImportHelper):
    bl_idname = "import_scene.xv2_esk"
    bl_label = "Import ESK (Xenoverse 2)"

    filename_ext = ".esk"
    filter_glob: StringProperty(default="*.esk", options={"HIDDEN"})  # type: ignore
    control_rig: CONTROL_RIG_IMPORT_PROPERTY  # type: ignore
    game_view: GAME_VIEW_IMPORT_PROPERTY  # type: ignore

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "control_rig")
        layout.prop(self, "game_view")

    def execute(self, context):
        arm = import_esk(self.filepath)
        if arm:
            if self.control_rig:
                build_control_rig(arm)
            arm.xv2_armature.game_view = self.game_view
            set_standard_view(context.scene)
            self.report({"INFO"}, f"Imported ESK armature {arm.name}")
            return {"FINISHED"}
        self.report({"ERROR"}, "Failed to import ESK.")
        return {"CANCELLED"}


class EXPORT_OT_esk(Operator, ExportHelper):
    bl_idname = "export_scene.xv2_esk"
    bl_label = "Export ESK (Xenoverse 2)"

    filename_ext = ".esk"
    filter_glob: StringProperty(default="*.esk", options={"HIDDEN"})  # type: ignore

    def execute(self, context):
        return report_export(self, export_esk(self.filepath, context.object), "ESK")


class XV2_OT_match_ik_to_pose(Operator):
    bl_idname = "xv2.match_ik_to_pose"
    bl_label = "Match IK to Pose"
    bl_description = "Move the IK controls to the current pose, then switch those limbs to IK"
    bl_options = {"REGISTER", "UNDO"}

    limbs: EnumProperty(  # type: ignore
        name="Limbs",
        items=LIMB_ITEMS,
        options={"ENUM_FLAG"},
        default={item[0] for item in LIMB_ITEMS},
    )
    whole_action: BoolProperty(  # type: ignore
        name="Whole Action",
        description="Match every frame of the active action, not only the current frame",
        default=False,
    )
    insert_keys: BoolProperty(  # type: ignore
        name="Insert Keyframes",
        description="Key the IK controls and switches. Whole Action always inserts keyframes",
        default=True,
    )

    @classmethod
    def poll(cls, context):
        return has_control_rig(context.object)

    def execute(self, context):
        arm = context.object
        frames = [context.scene.frame_current]
        if self.whole_action:
            action = arm.animation_data.action if arm.animation_data else None
            if action is None:
                self.report({"ERROR"}, "The armature has no active action.")
                return {"CANCELLED"}
            first, last = (round(frame) for frame in action.frame_range)
            frames = list(range(first, last + 1))
        matched = match_ik_to_pose(arm, self.limbs, frames, self.insert_keys or self.whole_action)
        if not matched:
            self.report({"ERROR"}, "The rig has none of the chosen IK limbs.")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Matched {len(matched)} limb(s) on {len(frames)} frame(s).")
        return {"FINISHED"}


CLASSES = [
    IMPORT_OT_esk,
    EXPORT_OT_esk,
    XV2_OT_match_ik_to_pose,
]
