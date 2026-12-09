import os
from pathlib import Path

import bpy
from bpy.props import BoolProperty, IntProperty, StringProperty
from bpy.types import Operator
from bpy_extras.io_utils import ExportHelper, ImportHelper

from ..utils import selected_paths
from ..xv2.BCS import chara_file, main_esk
from ..xv2.BCS.scene import find_game_file
from ..xv2.EMD.exporter import export_selected
from ..xv2.EMD.importer import import_emd
from ..xv2.ESK import link_scd_armatures
from ..xv2.ESK.rig import build_control_rig
from ..xv2.props import (
    CONTROL_RIG_IMPORT_PROPERTY,
    GAME_VIEW_IMPORT_PROPERTY,
    IMPORT_NORMALS_PROPERTY,
    MERGE_BY_DISTANCE_PROPERTY,
    MERGE_DISTANCE_PROPERTY,
    REUSE_MATERIALS_PROPERTY,
    TRIS_TO_QUADS_PROPERTY,
    USE_CPK_LABEL,
)


# The game keeps the files of GOK_000_Bust.emd in data/chara/GOK. "" means not found.
def _game_files(context, emd_path: str) -> dict[str, str]:
    stem = Path(emd_path).stem
    code = stem.split("_")[0].upper()
    files = {
        ext: find_game_file(context, emd_path, chara_file(code, stem, ext), True)
        for ext in (".esk", ".emm", ".emb", ".dyt.emb")
    }
    # A part EMD has no ESK of its own. It uses the character skeleton.
    files[".esk"] = files[".esk"] or find_game_file(context, emd_path, main_esk(code), True)
    return files


class IMPORT_OT_emd(Operator, ImportHelper):
    bl_idname = "import_scene.xv2_emd"
    bl_label = "Import EMD (Xenoverse 2)"

    files: bpy.props.CollectionProperty(type=bpy.types.OperatorFileListElement)  # type: ignore
    directory: StringProperty(subtype="DIR_PATH")  # type: ignore

    filename_ext = ".emd"
    filter_glob: StringProperty(default="*.emd;*.esk", options={"HIDDEN"})  # type: ignore

    auto_detect_esk: BoolProperty(  # type: ignore
        name="Auto-detect ESK",
        default=True,
    )
    import_custom_normals: IMPORT_NORMALS_PROPERTY  # type: ignore
    tris_to_quads: TRIS_TO_QUADS_PROPERTY  # type: ignore
    auto_merge_by_distance: MERGE_BY_DISTANCE_PROPERTY  # type: ignore
    merge_distance: MERGE_DISTANCE_PROPERTY  # type: ignore
    reuse_materials: REUSE_MATERIALS_PROPERTY  # type: ignore
    use_cpk: BoolProperty(  # type: ignore
        name=USE_CPK_LABEL,
        description="Read the ESK, EMM, EMB and DYT from the game CPK files when they are not "
        "next to the EMD",
        default=True,
    )
    control_rig: CONTROL_RIG_IMPORT_PROPERTY  # type: ignore
    game_view: GAME_VIEW_IMPORT_PROPERTY  # type: ignore
    ignore_lod_files: BoolProperty(  # type: ignore
        name="Ignore LOD Files",
        description="Skip EMD files whose name contains _LOD, such as _LOD01",
        default=True,
    )
    dyt_entry_index: IntProperty(  # type: ignore
        name="DYT Entry Index",
        description="DYT texture entry to use (e.g. 2 -> DATA002)",
        default=0,
        min=0,
    )

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "auto_detect_esk")
        layout.prop(self, "import_custom_normals")
        layout.prop(self, "dyt_entry_index")
        layout.prop(self, "tris_to_quads")
        layout.prop(self, "auto_merge_by_distance")
        layout.prop(self, "control_rig")
        layout.prop(self, "game_view")
        layout.prop(self, "use_cpk")
        layout.prop(self, "ignore_lod_files")
        layout.prop(self, "reuse_materials")
        if self.auto_merge_by_distance:
            layout.prop(self, "merge_distance")
        if not self.auto_detect_esk:
            layout.label(text="Tip: select an .esk in the file browser.")

    def execute(self, context):
        all_paths = selected_paths(self)
        esk_paths = [path for path in all_paths if path.lower().endswith(".esk")]
        paths = [path for path in all_paths if not path.lower().endswith(".esk")]
        esk_path = "" if self.auto_detect_esk else next(iter(esk_paths), "")
        if not paths:
            self.report({"ERROR"}, "Select one or more .emd files to import.")
            return {"CANCELLED"}

        def is_scd_path(p: str) -> bool:
            return "_scd" in Path(p).stem.lower()

        if self.ignore_lod_files:
            before_count = len(paths)
            paths = [path for path in paths if "_lod" not in Path(path).stem.lower()]
            skipped_count = before_count - len(paths)
            if skipped_count:
                self.report({"INFO"}, f"Skipped {skipped_count} LOD EMD file(s).")

        if not paths:
            self.report({"ERROR"}, "No non-LOD .emd files selected to import.")
            return {"CANCELLED"}

        # Import the non-SCD files first to get the main armature. Then import the SCD files.
        paths_sorted = sorted(paths, key=is_scd_path)

        main_arm_obj = None
        for path in paths_sorted:
            scd_file = is_scd_path(path)
            shared = None if scd_file else main_arm_obj

            game_files = _game_files(context, path) if self.use_cpk else {}
            # An SCD part has its own physics skeleton, so it never uses the selected ESK.
            arm_obj, _ = import_emd(
                path,
                ("" if scd_file else esk_path) or game_files.get(".esk", ""),
                self.import_custom_normals,
                self.auto_merge_by_distance,
                self.merge_distance,
                self.tris_to_quads,
                split_submeshes=False,
                shared_armature=shared,
                return_armature=True,
                dyt_entry_index=self.dyt_entry_index,
                reuse_materials=self.reuse_materials,
                emm_override=game_files.get(".emm", ""),
                emb_override=game_files.get(".emb", ""),
                dyt_override=game_files.get(".dyt.emb", ""),
                warn=lambda msg: self.report({"WARNING"}, msg),
            )

            if not scd_file and main_arm_obj is None:
                main_arm_obj = arm_obj

            if scd_file and main_arm_obj is not None and arm_obj is not None:
                link_scd_armatures(arm_obj, main_arm_obj)

        if main_arm_obj is not None:
            if self.control_rig:
                build_control_rig(main_arm_obj)
            main_arm_obj.xv2_armature.game_view = self.game_view
        return {"FINISHED"}


class EXPORT_OT_emd(Operator, ExportHelper):
    bl_idname = "export_scene.xv2_emd"
    bl_label = "Export EMD (Xenoverse 2)"

    filename_ext = ".emd"
    filter_glob: StringProperty(default="*.emd", options={"HIDDEN"})  # type: ignore

    def execute(self, context):
        output_dir = os.path.dirname(self.filepath) if self.filepath else ""
        if not output_dir:
            self.report({"ERROR"}, "Choose an output file path.")
            return {"CANCELLED"}
        if not os.path.isdir(output_dir):
            self.report({"ERROR"}, f"Directory does not exist: {output_dir}")
            return {"CANCELLED"}

        written = export_selected(context, output_dir)
        if not written:
            self.report(
                {"WARNING"}, "No meshes exported. Select meshes that are parented to an armature."
            )
            return {"CANCELLED"}

        self.report({"INFO"}, f"Exported {len(written)} EMD file(s).")
        return {"FINISHED"}


CLASSES = [
    IMPORT_OT_emd,
    EXPORT_OT_emd,
]
