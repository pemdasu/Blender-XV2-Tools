import bpy

from .blender_warnings import warn_on_error


def _version_text(version) -> str:
    return ".".join(str(part) for part in version)


def check_blender_version(min_version: tuple[int, int, int]) -> None:
    version = bpy.app.version
    if version >= min_version:
        return

    raise RuntimeError(
        f"Blender XV2 Tools needs Blender {_version_text(min_version)} or newer. "
        f"You are running Blender {_version_text(version)}."
    )


# UILayout.panel exists from Blender 4.1. Older versions draw the section always open.
def layout_panel(layout, idname: str):
    if "panel" in bpy.types.UILayout.bl_rna.functions:
        return layout.panel(idname, default_closed=True)
    box = layout.box()
    return box.row(), box


def iter_action_fcurves(action):
    if action is None:
        return

    fcurves = getattr(action, "fcurves", None)
    if fcurves is not None:
        yield from fcurves
        return

    for layer in action.layers:
        for strip in layer.strips:
            for channelbag in strip.channelbags:
                yield from channelbag.fcurves


def find_action_fcurve(action, data_path: str, index: int = 0):
    if action is None:
        return None

    fcurves = getattr(action, "fcurves", None)
    if fcurves is not None:
        return fcurves.find(data_path, index=index)

    for fcurve in iter_action_fcurves(action):
        if fcurve.data_path == data_path and fcurve.array_index == index:
            return fcurve
    return None


def ensure_action_fcurve(action, data_block, data_path: str, index: int = 0):
    fcurve = find_action_fcurve(action, data_path, index=index)
    if fcurve is not None:
        return fcurve

    ensure_for_data_block = getattr(action, "fcurve_ensure_for_datablock", None)
    if ensure_for_data_block is not None:
        return ensure_for_data_block(data_block, data_path, index=index)

    return action.fcurves.new(data_path, index=index)


def calc_split_normals(mesh: bpy.types.Mesh) -> None:
    calc_normals_split = getattr(mesh, "calc_normals_split", None)
    if calc_normals_split is not None:
        with warn_on_error(
            "Could not calculate split normals",
            RuntimeError,
        ):
            calc_normals_split()


def set_custom_split_normals(mesh: bpy.types.Mesh, loop_normals) -> bool:
    create_normals_split = getattr(mesh, "create_normals_split", None)
    if create_normals_split is not None:
        with warn_on_error(
            "Could not create custom split normals",
            RuntimeError,
        ):
            create_normals_split()

    try:
        mesh.normals_split_custom_set(loop_normals)
    except RuntimeError:
        clear_custom_split_normals(mesh)
        return False

    with warn_on_error("Could not validate custom split normals", RuntimeError):
        mesh.validate(clean_customdata=False)
    return True


def clear_custom_split_normals(mesh: bpy.types.Mesh) -> None:
    free_normals_split = getattr(mesh, "free_normals_split", None)
    if free_normals_split is not None:
        with warn_on_error(
            "Could not clear custom split normals",
            RuntimeError,
        ):
            free_normals_split()
