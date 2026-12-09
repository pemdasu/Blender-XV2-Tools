from bpy.props import StringProperty
from bpy.types import Operator
from bpy_extras.io_utils import ExportHelper, ImportHelper

from ..utils import report_export, selected_paths
from ..xv2.NSK.exporter import export_nsk
from ..xv2.NSK.importer import import_nsk
from ..xv2.props import REUSE_MATERIALS_PROPERTY, SPLIT_SUBMESHES_PROPERTY, MeshImportOptions


class IMPORT_OT_nsk(Operator, ImportHelper, MeshImportOptions):
    bl_idname = "import_scene.xv2_nsk"
    bl_label = "Import NSK (Xenoverse 2)"

    filename_ext = ".nsk"
    filter_glob: StringProperty(default="*.nsk", options={"HIDDEN"})  # type: ignore

    split_into_submeshes: SPLIT_SUBMESHES_PROPERTY  # type: ignore
    reuse_materials: REUSE_MATERIALS_PROPERTY  # type: ignore

    def draw(self, context):
        self.draw_mesh_options(self.layout)

    def execute(self, context):
        paths = selected_paths(self)

        for path in paths:
            import_nsk(
                path,
                self.import_custom_normals,
                self.auto_merge_by_distance,
                self.merge_distance,
                self.tris_to_quads,
                self.split_into_submeshes,
                reuse_materials=self.reuse_materials,
                warn=lambda msg: self.report({"WARNING"}, msg),
            )

        return {"FINISHED"}


class EXPORT_OT_nsk(Operator, ExportHelper):
    bl_idname = "export_scene.xv2_nsk"
    bl_label = "Export NSK (Xenoverse 2)"

    filename_ext = ".nsk"
    filter_glob: StringProperty(default="*.nsk", options={"HIDDEN"})  # type: ignore

    def execute(self, context):
        return report_export(self, export_nsk(self.filepath, context.object), "NSK")


CLASSES = [
    IMPORT_OT_nsk,
    EXPORT_OT_nsk,
]
