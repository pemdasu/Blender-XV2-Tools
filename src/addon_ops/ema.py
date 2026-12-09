from bpy.props import BoolProperty, IntProperty, StringProperty
from bpy.types import Operator
from bpy_extras.io_utils import ExportHelper, ImportHelper

from ..utils import is_armature, report_export, set_standard_view
from ..xv2.EMA.exporter import export_ema
from ..xv2.EMA.importer import import_ema_animations
from ..xv2.EMA.material import export_mat_ema, import_mat_ema
from ..xv2.EMM.exporter import collect_object_materials
from ..xv2.props import DUMMY_KEYS_PROPERTY


def context_materials(context) -> list:
    active = context.active_object
    objects = active.children_recursive if is_armature(active) else context.selected_objects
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
        if self.filepath.lower().endswith(".mat.ema"):
            return self._import_mat(context)
        if not self.filepath.lower().endswith(".obj.ema"):
            self.report({"ERROR"}, "Only .obj.ema and .mat.ema files are supported.")
            return {"CANCELLED"}
        target = context.object if is_armature(context.object) else None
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
            set_standard_view(context.scene)
            self.report({"INFO"}, f"Imported EMA onto armature {arm.name}")
            return {"FINISHED"}
        self.report({"WARNING"}, "Nothing imported.")
        return {"CANCELLED"}

    def _import_mat(self, context):
        materials = context_materials(context)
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
    add_dummy_rest_keys: DUMMY_KEYS_PROPERTY  # type: ignore

    def execute(self, context):
        if self.filepath.lower().endswith(".mat.ema"):
            result = export_mat_ema(self.filepath, context_materials(context))
            return report_export(self, result, "mat.ema")
        if not self.filepath.lower().endswith(".obj.ema"):
            self.report({"ERROR"}, "EMA export only writes .obj.ema and .mat.ema files.")
            return {"CANCELLED"}
        result = export_ema(self.filepath, context.object, add_dummy_rest=self.add_dummy_rest_keys)
        return report_export(self, result, "EMA")


CLASSES = [
    IMPORT_OT_ema,
    EXPORT_OT_ema,
]
