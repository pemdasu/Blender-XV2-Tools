from bpy.props import BoolProperty, IntProperty, StringProperty
from bpy.types import Operator
from bpy_extras.io_utils import ExportHelper, ImportHelper

from ..xv2.EMA.exporter import export_ema
from ..xv2.EMA.importer import import_ema_animations
from ..xv2.EMA.material import export_mat_ema, import_mat_ema
from ..xv2.EMM.exporter import collect_object_materials


def is_obj_ema_path(path: str) -> bool:
    return path.lower().endswith(".obj.ema")


def is_mat_ema_path(path: str) -> bool:
    return path.lower().endswith(".mat.ema")


def _context_materials(context) -> list:
    active = context.active_object
    if active is not None and active.type == "ARMATURE":
        objects = active.children_recursive
    else:
        objects = context.selected_objects
    return collect_object_materials(objects)


class IMPORT_OT_ema(Operator, ImportHelper):
    bl_idname = "import_scene.xv2_ema"
    bl_label = "Import EMA (Xenoverse 2)"

    filename_ext = ".ema"
    filter_glob: StringProperty(default="*.obj.ema;*.mat.ema", options={"HIDDEN"})  # type: ignore
    replace_armature: BoolProperty(  # type: ignore
        name="Replace selected armature",
        description="Ignore the selected armature and build one from the EMA skeleton",
        default=False,
    )
    animation_index: IntProperty(  # type: ignore
        name="Active Animation",
        description="mat.ema animation to set active on the materials",
        default=0,
        min=0,
    )

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "replace_armature")
        layout.prop(self, "animation_index")

    def execute(self, context):
        if is_mat_ema_path(self.filepath):
            return self._import_mat(context)
        if not is_obj_ema_path(self.filepath):
            self.report({"ERROR"}, "Only .obj.ema and .mat.ema files are supported.")
            return {"CANCELLED"}
        target = context.object if context.object and context.object.type == "ARMATURE" else None
        try:
            arm = import_ema_animations(
                self.filepath,
                target_armature=target,
                replace_armature=self.replace_armature,
                preserve_bone_axes=True,
            )
        except (RuntimeError, OSError, ValueError, TypeError) as error:
            self.report({"ERROR"}, f"Failed to import EMA: {error}")
            return {"CANCELLED"}

        if arm:
            context.scene.view_settings.view_transform = "Standard"
            self.report({"INFO"}, f"Imported EMA onto armature {arm.name}")
            return {"FINISHED"}
        self.report({"WARNING"}, "Nothing imported.")
        return {"CANCELLED"}

    def _import_mat(self, context):
        materials = _context_materials(context)
        if not materials:
            self.report({"ERROR"}, "Select the EMO armature or meshes that use these materials.")
            return {"CANCELLED"}
        try:
            count = import_mat_ema(
                self.filepath,
                materials,
                animation_index=self.animation_index,
                warn=lambda message: self.report({"WARNING"}, message),
            )
        except (RuntimeError, OSError, ValueError, TypeError) as error:
            self.report({"ERROR"}, f"Failed to import mat.ema: {error}")
            return {"CANCELLED"}
        if count == 0:
            self.report({"WARNING"}, "No material names matched the mat.ema.")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Animated {count} materials")
        return {"FINISHED"}


class EXPORT_OT_ema(Operator, ExportHelper):
    bl_idname = "export_scene.xv2_ema"
    bl_label = "Export EMA (Xenoverse 2)"

    filename_ext = ".ema"
    filter_glob: StringProperty(default="*.obj.ema;*.mat.ema", options={"HIDDEN"})  # type: ignore
    add_dummy_rest_keys: BoolProperty(  # type: ignore
        name="Add Dummy Keyframes",
        description="Add a rest pose keyframe at frame 0 for bones with no keyframes",
        default=False,
    )

    def execute(self, context):
        if is_mat_ema_path(self.filepath):
            ok, error = export_mat_ema(self.filepath, _context_materials(context))
            if ok:
                self.report({"INFO"}, "Exported mat.ema")
                return {"FINISHED"}
            self.report({"ERROR"}, error or "Failed to export mat.ema.")
            return {"CANCELLED"}
        if not is_obj_ema_path(self.filepath):
            self.report({"ERROR"}, "EMA export only writes .obj.ema and .mat.ema files.")
            return {"CANCELLED"}
        arm = context.object if context.object and context.object.type == "ARMATURE" else None
        if arm is None:
            self.report({"ERROR"}, "Select an armature to export.")
            return {"CANCELLED"}
        ok, error = export_ema(self.filepath, arm, add_dummy_rest=self.add_dummy_rest_keys)
        if ok:
            self.report({"INFO"}, "Exported EMA")
            return {"FINISHED"}
        self.report({"ERROR"}, error or "Failed to export EMA.")
        return {"CANCELLED"}


CLASSES = [
    IMPORT_OT_ema,
    EXPORT_OT_ema,
]
