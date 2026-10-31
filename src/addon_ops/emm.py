from bpy.props import StringProperty
from bpy.types import Operator
from bpy_extras.io_utils import ExportHelper

from ..xv2.EMM.exporter import collect_object_materials, export_emm


class EXPORT_OT_emm(Operator, ExportHelper):
    bl_idname = "export_scene.xv2_emm"
    bl_label = "Export EMM (Xenoverse 2)"
    bl_description = (
        "Export the materials of the selected meshes, or of every mesh under the active armature"
    )

    filename_ext = ".emm"
    filter_glob: StringProperty(default="*.emm", options={"HIDDEN"})  # type: ignore

    def execute(self, context):
        active = context.active_object
        if active is not None and active.type == "ARMATURE":
            objects = active.children_recursive
        else:
            objects = context.selected_objects
        ok, error = export_emm(self.filepath, collect_object_materials(objects))
        if not ok:
            self.report({"ERROR"}, error or "Failed to export EMM.")
            return {"CANCELLED"}
        self.report({"INFO"}, "Exported EMM")
        return {"FINISHED"}


CLASSES = [EXPORT_OT_emm]
