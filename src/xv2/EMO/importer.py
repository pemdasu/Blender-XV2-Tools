from __future__ import annotations

from collections.abc import Callable

from ..props import to_s32
from .EMO import parse_emo


def _store_bone_rest_scales(arm_obj, skeleton) -> None:
    # Edit bones cannot hold scale, so store it on the bone and apply it again on export.
    for esk_bone in skeleton.bones:
        bone = arm_obj.data.bones.get(esk_bone.name)
        if bone is None:
            continue
        bone.xv2_bone.rest_scale = esk_bone.matrix.to_scale()


def import_emo(
    path: str,
    import_normals: bool = False,
    import_tangents: bool = False,
    merge_by_distance: bool = False,
    merge_distance: float = 0.0001,
    tris_to_quads: bool = False,
    split_submeshes: bool = True,
    return_armature: bool = False,
    preserve_structure: bool = True,
    reuse_materials: bool = True,
    warn: Callable[[str], None] | None = None,
):
    from ..EMD.importer import import_emd

    emo = parse_emo(path)
    if emo.emd_file is None:
        raise ValueError("Failed to convert EMO data to in-memory EMD data.")

    arm_obj, esk = import_emd(
        path,
        esk_override="",
        import_normals=import_normals,
        import_tangents=import_tangents,
        merge_by_distance=merge_by_distance,
        merge_distance=merge_distance,
        tris_to_quads=tris_to_quads,
        split_submeshes=split_submeshes,
        shared_armature=None,
        return_armature=True,
        preserve_structure=preserve_structure,
        dyt_entry_index=0,
        warn=warn,
        preloaded_emd=emo.emd_file,
        preloaded_esk=emo.skeleton,
        source_format="EMO",
        preserve_bone_axes=True,
        disable_dyt=False,
        force_shader_template=None,
        reuse_materials=reuse_materials,
    )

    if arm_obj is not None:
        arm_obj.xv2_armature.emo_version = to_s32(emo.version)
        arm_obj.xv2_armature.emo_i24 = to_s32(emo.i_24)
        _store_bone_rest_scales(arm_obj, emo.skeleton)

    if return_armature:
        return arm_obj, esk
    return None


__all__ = ["import_emo"]
