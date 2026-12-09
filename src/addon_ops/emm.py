from bpy.props import StringProperty
from bpy.types import Operator
from bpy_extras.io_utils import ExportHelper

from ..utils import report_export
from ..xv2.EMM.exporter import export_emm
from .ema import context_materials


class EXPORT_OT_emm(Operator, ExportHelper):
    bl_idname = "export_scene.xv2_emm"
    bl_label = "Export EMM (Xenoverse 2)"
    bl_description = (
        "Export the materials of the selected meshes, or of every mesh under the active armature"
    )

    filename_ext = ".emm"
    filter_glob: StringProperty(default="*.emm", options={"HIDDEN"})  # type: ignore

    def execute(self, context):
        result = export_emm(self.filepath, context_materials(context))
        return report_export(self, result, "EMM")


CLASSES = [EXPORT_OT_emm]
