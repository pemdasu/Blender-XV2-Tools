import os
from collections.abc import Iterator

from bpy.props import BoolProperty, StringProperty
from bpy.types import Operator
from bpy_extras.io_utils import ExportHelper, ImportHelper

from ..utils import game_cpk_dir, report_export, selected_paths
from ..xv2.FMP.exporter import export_map
from ..xv2.FMP.importer import import_map_in_steps
from ..xv2.props import (
    REUSE_MATERIALS_PROPERTY,
    SPLIT_SUBMESHES_PROPERTY,
    USE_CPK_LABEL,
    MeshImportOptions,
)


class IMPORT_OT_map(Operator, ImportHelper, MeshImportOptions):
    bl_idname = "import_scene.xv2_map"
    bl_label = "Import MAP (Xenoverse 2)"

    filename_ext = ".map"
    filter_glob: StringProperty(default="*.map", options={"HIDDEN"})  # type: ignore

    split_into_submeshes: SPLIT_SUBMESHES_PROPERTY  # type: ignore
    reuse_materials: REUSE_MATERIALS_PROPERTY  # type: ignore
    import_colliders: BoolProperty(  # type: ignore
        name="Import colliders",
        description="Create collider empties with their XV2 map data",
        default=True,
    )
    import_collision_meshes: BoolProperty(  # type: ignore
        name="Import collider meshes",
        description="Create mesh objects from collision vertex/index data",
        default=True,
    )
    use_collection_instances: BoolProperty(  # type: ignore
        name="Use collection instances (faster)",
        description=(
            "Reuse imported NSK scenes as Blender collection instances. Faster and lighter, "
            "but less direct per-instance mesh editing"
        ),
        default=False,
    )
    use_cpk: BoolProperty(  # type: ignore
        name=USE_CPK_LABEL,
        description="Read the NSK, EMB, EMM and DYT files that are not next to the MAP from the "
        "game CPK files",
        default=True,
    )
    _timer = None
    _paths: list[str]
    _cpk_dir: str
    _next_path_index: int
    _active_iterator: Iterator[tuple[int, int, str]] | None
    _imported_count: int

    def draw(self, context):
        layout = self.layout
        self.draw_mesh_options(layout)
        layout.prop(self, "import_colliders")
        if self.import_colliders:
            layout.prop(self, "import_collision_meshes")
        layout.prop(self, "use_collection_instances")
        layout.prop(self, "use_cpk")

    def _cleanup_modal(self, context):
        wm = context.window_manager
        if self._timer is not None:
            wm.event_timer_remove(self._timer)
            self._timer = None
        wm.progress_end()
        context.window.cursor_set("DEFAULT")
        context.workspace.status_text_set(None)

    def _start_next_import(self, context) -> bool:
        if self._next_path_index >= len(self._paths):
            return False

        self._next_path_index += 1
        self._active_iterator = import_map_in_steps(
            self._active_path(),
            import_normals=self.import_custom_normals,
            merge_by_distance=self.auto_merge_by_distance,
            merge_distance=self.merge_distance,
            tris_to_quads=self.tris_to_quads,
            split_submeshes=self.split_into_submeshes,
            import_colliders=self.import_colliders,
            import_collision_meshes=self.import_collision_meshes,
            use_collection_instances=self.use_collection_instances,
            reuse_materials=self.reuse_materials,
            cpk_dir=self._cpk_dir,
            warn=lambda msg: self.report({"WARNING"}, msg),
        )
        return True

    def _active_path(self) -> str:
        return self._paths[self._next_path_index - 1]

    def modal(self, context, event):
        if event.type == "ESC":
            self._cleanup_modal(context)
            self.report({"WARNING"}, "MAP import cancelled.")
            return {"CANCELLED"}

        if event.type != "TIMER":
            return {"RUNNING_MODAL"}

        if self._active_iterator is None and not self._start_next_import(context):
            self._cleanup_modal(context)
            if self._imported_count == 0:
                self.report({"WARNING"}, "No MAP files were imported.")
                return {"CANCELLED"}
            self.report({"INFO"}, f"Imported {self._imported_count} MAP file(s).")
            return {"FINISHED"}

        try:
            done_steps, total_steps, message = next(self._active_iterator)
            path_progress = done_steps / total_steps if total_steps else 1.0
            context.window_manager.progress_update(self._next_path_index - 1 + path_progress)
            context.workspace.status_text_set(message)
            return {"RUNNING_MODAL"}
        except StopIteration as stop:
            if stop.value is not None:
                self._imported_count += 1
            context.window_manager.progress_update(float(self._next_path_index))
            self._active_iterator = None
            return {"RUNNING_MODAL"}
        except (RuntimeError, OSError, ValueError, TypeError) as exc:
            self._cleanup_modal(context)
            self.report(
                {"ERROR"}, f"Failed to import MAP {os.path.basename(self._active_path())}: {exc}"
            )
            return {"CANCELLED"}

    def execute(self, context):
        self._paths = selected_paths(self)
        self._cpk_dir = game_cpk_dir(context) if self.use_cpk else ""
        self._next_path_index = 0
        self._active_iterator = None
        self._imported_count = 0

        wm = context.window_manager
        wm.progress_begin(0.0, float(len(self._paths)))
        context.window.cursor_set("WAIT")
        context.workspace.status_text_set("[MAP] Starting import...")
        self._timer = wm.event_timer_add(0.01, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}


class EXPORT_OT_map(Operator, ExportHelper):
    bl_idname = "export_scene.xv2_map"
    bl_label = "Export MAP (Xenoverse 2)"

    filename_ext = ".map"
    filter_glob: StringProperty(default="*.map", options={"HIDDEN"})  # type: ignore
    export_collision_meshes: BoolProperty(  # type: ignore
        name="Export collision meshes (EXPERIMENTAL)",
        description=(
            "Write edited collision mesh vertices and triangles back into the source MAP file. "
            "Export skips colliders that use convex shapes"
        ),
        default=False,
    )
    export_linked_nsk: BoolProperty(  # type: ignore
        name="Export linked NSK files (EXPERIMENTAL)",
        description=(
            "Also export NSK files referenced by MAP entities using their MAP relative paths"
        ),
        default=False,
    )

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "export_collision_meshes")
        layout.prop(self, "export_linked_nsk")

    def execute(self, context):
        result = export_map(
            self.filepath,
            export_collision_meshes=self.export_collision_meshes,
            export_linked_nsk=self.export_linked_nsk,
            warn=lambda msg: self.report({"WARNING"}, msg),
        )
        return report_export(self, result, "MAP")


CLASSES = [
    IMPORT_OT_map,
    EXPORT_OT_map,
]
