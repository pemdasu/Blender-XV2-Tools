import os

import bpy


def addon_preferences(context):
    return context.preferences.addons[__package__.rpartition(".")[0]].preferences


def game_cpk_dir(context) -> str:
    return bpy.path.abspath(addon_preferences(context).cpk_dir)


def read_cstring(data: bytes, offset: int) -> str:
    end = data.find(b"\0", offset)
    return data[offset : end if end >= 0 else len(data)].decode("utf8", errors="ignore")


def is_armature(obj) -> bool:
    return obj is not None and obj.type == "ARMATURE"


def selected_paths(operator) -> list[str]:
    paths = [os.path.join(operator.directory, file_entry.name) for file_entry in operator.files]
    return paths or [operator.filepath]


def report_export(operator, result: tuple[bool, str | None], label: str) -> set[str]:
    ok, error = result
    if ok:
        operator.report({"INFO"}, f"Exported {label}")
        return {"FINISHED"}
    operator.report({"ERROR"}, error or f"Failed to export {label}.")
    return {"CANCELLED"}


def set_standard_view(scene: bpy.types.Scene) -> None:
    scene.view_settings.view_transform = "Standard"


def new_empty(
    collection, name: str, size: float, parent: bpy.types.Object | None = None
) -> bpy.types.Object:
    empty = bpy.data.objects.new(name, None)
    empty.empty_display_type = "PLAIN_AXES"
    empty.empty_display_size = size
    collection.objects.link(empty)
    if parent is not None:
        empty.parent = parent
    return empty


def parent_keep_world(child: bpy.types.Object, parent: bpy.types.Object) -> None:
    if child.parent is parent:
        return
    world_matrix = child.matrix_world.copy()
    # New parents have no world matrix until the view layer updates.
    bpy.context.view_layer.update()
    child.parent = parent
    child.matrix_world = world_matrix


def remove_unused_vertex_groups(obj: bpy.types.Object):
    if obj.type != "MESH" or not obj.vertex_groups:
        return

    used_indices = {element.group for vertex in obj.data.vertices for element in vertex.groups}

    for index in range(len(obj.vertex_groups) - 1, -1, -1):
        if index not in used_indices:
            obj.vertex_groups.remove(obj.vertex_groups[index])
