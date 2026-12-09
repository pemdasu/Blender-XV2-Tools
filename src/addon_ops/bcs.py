import struct
from pathlib import Path

import bpy
from bpy.props import BoolProperty, EnumProperty, IntProperty, StringProperty
from bpy.types import Operator
from bpy_extras.io_utils import ExportHelper, ImportHelper

from ..utils import report_export, set_standard_view
from ..xv2.BCS import PART_FILE_NAMES, PartType, main_esk
from ..xv2.BCS.bake import bake_body
from ..xv2.BCS.exporter import patch_bcs
from ..xv2.BCS.scene import (
    add_part,
    apply_body,
    bcs_armature,
    build_colliders,
    find_game_file,
    reload_bcs,
    remove_part,
    select_part_set,
    setup_character,
)
from ..xv2.ESK.importer import import_esk
from ..xv2.ESK.rig import build_control_rig
from ..xv2.props import (
    BCS_USE_CPK_DESCRIPTION,
    CONTROL_RIG_IMPORT_PROPERTY,
    GAME_VIEW_IMPORT_PROPERTY,
    MERGE_BY_DISTANCE_PROPERTY,
    MERGE_DISTANCE_PROPERTY,
    REUSE_MATERIALS_PROPERTY,
    TRIS_TO_QUADS_PROPERTY,
    USE_CPK_LABEL,
)

MESH_OPTIONS = ("tris_to_quads", "auto_merge_by_distance", "merge_distance", "reuse_materials")


class IMPORT_OT_bcs(Operator, ImportHelper):
    bl_idname = "import_scene.xv2_bcs"
    bl_label = "Import BCS (Xenoverse 2)"
    bl_description = "Import the character ESK and the parts of one BCS part set"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".bcs"
    filter_glob: StringProperty(default="*.bcs", options={"HIDDEN"})  # type: ignore
    part_set: IntProperty(name="Partset", default=0, min=0)  # type: ignore
    use_cpk: BoolProperty(  # type: ignore
        name=USE_CPK_LABEL, description=BCS_USE_CPK_DESCRIPTION, default=True
    )
    control_rig: CONTROL_RIG_IMPORT_PROPERTY  # type: ignore
    game_view: GAME_VIEW_IMPORT_PROPERTY  # type: ignore
    tris_to_quads: TRIS_TO_QUADS_PROPERTY  # type: ignore
    auto_merge_by_distance: MERGE_BY_DISTANCE_PROPERTY  # type: ignore
    merge_distance: MERGE_DISTANCE_PROPERTY  # type: ignore
    reuse_materials: REUSE_MATERIALS_PROPERTY  # type: ignore

    def draw(self, context):
        layout = self.layout
        for name in ("part_set", "use_cpk", "control_rig", "game_view", *MESH_OPTIONS):
            if name != "merge_distance" or self.auto_merge_by_distance:
                layout.prop(self, name)

    def execute(self, context):
        code = Path(self.filepath).stem.upper()
        esk_name = main_esk(code)
        esk = find_game_file(context, self.filepath, esk_name, self.use_cpk)
        arm = import_esk(esk) if esk else None
        if arm is None:
            self.report({"ERROR"}, f"Could not load {esk_name}")
            return {"CANCELLED"}
        for name in MESH_OPTIONS:
            setattr(arm.xv2_bcs, name, getattr(self, name))
        try:
            setup_character(context, arm, self.filepath, self.part_set, self.use_cpk)
        except (OSError, ValueError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        if self.control_rig:
            build_control_rig(arm)
        arm.xv2_armature.game_view = self.game_view
        set_standard_view(context.scene)
        self.report({"INFO"}, f"Imported {code} part set {self.part_set}")
        return {"FINISHED"}


class XV2_OT_bcs_reload(Operator):
    bl_idname = "xv2.bcs_reload"
    bl_label = "Reload Parts"
    bl_description = "Read the part set from the BCS file again and import all parts"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bcs_armature(context.object) is not None

    def execute(self, context):
        try:
            reload_bcs(context, bcs_armature(context.object))
        except (OSError, ValueError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class EXPORT_OT_bcs(Operator, ExportHelper):
    bl_idname = "export_scene.xv2_bcs"
    bl_label = "Export BCS (Xenoverse 2)"
    bl_description = (
        "Save the part set, body and skeleton data edits into a copy of the imported BCS file"
    )

    filename_ext = ".bcs"
    filter_glob: StringProperty(default="*.bcs", options={"HIDDEN"})  # type: ignore

    @classmethod
    def poll(cls, context):
        return bcs_armature(context.object) is not None

    def invoke(self, context, event):
        self.filepath = bpy.path.abspath(bcs_armature(context.object).xv2_bcs.bcs_path)
        return super().invoke(context, event)

    def execute(self, context):
        props = bcs_armature(context.object).xv2_bcs
        try:
            data = patch_bcs(Path(bpy.path.abspath(props.bcs_path)).read_bytes(), props)
            Path(self.filepath).write_bytes(data)
        except (OSError, ValueError, struct.error) as error:
            return report_export(self, (False, str(error)), "BCS")
        return report_export(self, (True, None), "BCS")


class XV2_OT_bcs_apply_body(Operator):
    bl_idname = "xv2.bcs_apply_body"
    bl_label = "Apply Body Scale"
    bl_description = (
        "Make the active body scale the rest pose of the skeleton and the shape of the meshes, so "
        "ESK and EMD export write them scaled. Body Scale turns off"
    )
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        arm = bcs_armature(context.object)
        return arm is not None and arm.xv2_bcs.use_body

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        arm = bcs_armature(context.object)
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        try:
            bake_body(context, arm)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        context.view_layer.objects.active = arm
        self.report({"INFO"}, "Applied the body scale to the rest pose and the meshes")
        return {"FINISHED"}


class XV2_OT_bcs_add_part_set(Operator):
    bl_idname = "xv2.bcs_add_part_set"
    bl_label = "Add Partset"
    bl_description = "Add an empty partset after the last one and show it"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bcs_armature(context.object) is not None

    def execute(self, context):
        props = bcs_armature(context.object).xv2_bcs
        set_id = max((item.set_id for item in props.part_sets), default=-1) + 1
        props.part_sets.add().set_id = set_id
        props.part_set = set_id
        return {"FINISHED"}


class XV2_OT_bcs_remove_part_set(Operator):
    bl_idname = "xv2.bcs_remove_part_set"
    bl_label = "Remove Partset"
    bl_description = "Remove the shown partset. Export leaves its slot empty"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        arm = bcs_armature(context.object)
        return (
            arm is not None
            and arm.xv2_bcs.active_part_set is not None
            and len(arm.xv2_bcs.part_sets) > 1
        )

    def execute(self, context):
        arm = bcs_armature(context.object)
        props = arm.xv2_bcs
        index = next(i for i, item in enumerate(props.part_sets) if item.set_id == props.part_set)
        props.part_sets.remove(index)
        # The Partset value now names an empty slot, so this moves to the partset before it.
        select_part_set(context, arm)
        return {"FINISHED"}


# Blender needs a lasting reference to dynamic enum items.
_part_type_items: list[tuple[str, str, str]] = []


def _missing_part_types(_self, context):
    arm = bcs_armature(context.object)
    used = {slot.part_type for slot in arm.xv2_bcs.parts} if arm else set()
    _part_type_items[:] = [
        (str(int(part_type)), PART_FILE_NAMES[part_type].replace("_", " "), "")
        for part_type in PartType
        if part_type not in used
    ]
    return _part_type_items


class XV2_OT_bcs_add_part(Operator):
    bl_idname = "xv2.bcs_add_part"
    bl_label = "Add Part"
    bl_description = "Add a part of a type that this partset does not have"
    bl_options = {"REGISTER", "UNDO"}

    part_type: EnumProperty(name="Part Type", items=_missing_part_types)  # type: ignore

    @classmethod
    def poll(cls, context):
        arm = bcs_armature(context.object)
        return arm is not None and arm.xv2_bcs.active_part_set is not None

    def execute(self, context):
        if not self.part_type:
            self.report({"ERROR"}, "This partset has all part types")
            return {"CANCELLED"}
        add_part(context, bcs_armature(context.object), int(self.part_type))
        return {"FINISHED"}


class XV2_OT_bcs_remove_part(Operator):
    bl_idname = "xv2.bcs_remove_part"
    bl_label = "Remove Part"
    bl_description = "Remove the selected part from this partset"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        arm = bcs_armature(context.object)
        return arm is not None and 0 <= arm.xv2_bcs.active_part < len(arm.xv2_bcs.parts)

    def execute(self, context):
        arm = bcs_armature(context.object)
        remove_part(arm, arm.xv2_bcs.active_part)
        return {"FINISHED"}


class XV2_OT_bcs_list_edit(Operator):
    bl_idname = "xv2.bcs_list_edit"
    bl_label = "Edit BCS List"
    bl_description = "Add an item, or remove this item"
    bl_options = {"REGISTER", "UNDO"}

    target: EnumProperty(  # type: ignore
        items=(
            ("bodies", "Bodies", ""),
            ("bone_scales", "Bone Scales", ""),
            ("skeleton1", "Skeleton Data 1", ""),
            ("skeleton2", "Skeleton Data 2", ""),
        )
    )
    remove: BoolProperty()  # type: ignore
    index: IntProperty()  # type: ignore

    @classmethod
    def poll(cls, context):
        return bcs_armature(context.object) is not None

    def execute(self, context):
        arm = bcs_armature(context.object)
        props = arm.xv2_bcs
        active = {
            "bodies": "active_body",
            "skeleton1": "active_collider1",
            "skeleton2": "active_collider2",
        }.get(self.target)
        if self.target == "bone_scales":
            if not 0 <= props.active_body < len(props.bodies):
                return {"CANCELLED"}
            items = props.bodies[props.active_body].bone_scales
        else:
            items = getattr(props, self.target)
        if self.remove:
            if not 0 <= self.index < len(items):
                return {"CANCELLED"}
            items.remove(self.index)
            if active:
                setattr(props, active, min(getattr(props, active), len(items) - 1))
        else:
            body_id = max((body.body_id for body in props.bodies), default=-1) + 1
            item = items.add()
            if self.target == "bodies":
                item.body_id = body_id
            elif context.active_bone and context.active_bone.name in arm.data.bones:
                item.bone_name = context.active_bone.name
            if active:
                setattr(props, active, len(items) - 1)
        if self.target in ("bodies", "bone_scales"):
            apply_body(arm)
        else:
            build_colliders(arm)
        return {"FINISHED"}


CLASSES = [
    IMPORT_OT_bcs,
    XV2_OT_bcs_reload,
    EXPORT_OT_bcs,
    XV2_OT_bcs_apply_body,
    XV2_OT_bcs_add_part_set,
    XV2_OT_bcs_remove_part_set,
    XV2_OT_bcs_add_part,
    XV2_OT_bcs_remove_part,
    XV2_OT_bcs_list_edit,
]
