from bpy.props import BoolProperty, StringProperty
from bpy.types import Operator
from bpy_extras.io_utils import ExportHelper, ImportHelper

from ..utils import report_export, selected_paths
from ..xv2.EMO.exporter import export_emo
from ..xv2.EMO.importer import import_emo
from ..xv2.props import REUSE_MATERIALS_PROPERTY, SPLIT_SUBMESHES_PROPERTY, MeshImportOptions


class IMPORT_OT_emo(Operator, ImportHelper, MeshImportOptions):
    bl_idname = "import_scene.xv2_emo"
    bl_label = "Import EMO (Xenoverse 2)"

    filename_ext = ".emo"
    filter_glob: StringProperty(default="*.emo", options={"HIDDEN"})  # type: ignore

    split_into_submeshes: SPLIT_SUBMESHES_PROPERTY  # type: ignore
    preserve_structure: BoolProperty(  # type: ignore
        name="Preserve EMO hierarchy (empties)",
        default=True,
    )
    reuse_materials: REUSE_MATERIALS_PROPERTY  # type: ignore

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "import_custom_normals")
        layout.prop(self, "tris_to_quads")
        layout.prop(self, "auto_merge_by_distance")
        layout.prop(self, "preserve_structure")
        layout.prop(self, "reuse_materials")
        if self.auto_merge_by_distance:
            layout.prop(self, "merge_distance")

    def execute(self, context):
        paths = selected_paths(self)

        for path in paths:
            import_emo(
                path,
                self.import_custom_normals,
                self.auto_merge_by_distance,
                self.merge_distance,
                self.tris_to_quads,
                self.split_into_submeshes,
                preserve_structure=self.preserve_structure,
                reuse_materials=self.reuse_materials,
                warn=lambda msg: self.report({"WARNING"}, msg),
            )

        return {"FINISHED"}


class EXPORT_OT_emo(Operator, ExportHelper):
    bl_idname = "export_scene.xv2_emo"
    bl_label = "Export EMO (Xenoverse 2)"

    filename_ext = ".emo"
    filter_glob: StringProperty(default="*.emo", options={"HIDDEN"})  # type: ignore

    def execute(self, context):
        return report_export(self, export_emo(self.filepath, context.object), "EMO")


CLASSES = [
    IMPORT_OT_emo,
    EXPORT_OT_emo,
]
