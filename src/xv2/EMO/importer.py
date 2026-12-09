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
    merge_by_distance: bool = False,
    merge_distance: float = 0.0001,
    tris_to_quads: bool = False,
    split_submeshes: bool = True,
    preserve_structure: bool = True,
    reuse_materials: bool = True,
    warn: Callable[[str], None] | None = None,
) -> None:
    from ..EMD.importer import import_emd

    emo = parse_emo(path)

    arm_obj, _esk = import_emd(
        path,
        import_normals=import_normals,
        merge_by_distance=merge_by_distance,
        merge_distance=merge_distance,
        tris_to_quads=tris_to_quads,
        split_submeshes=split_submeshes,
        return_armature=True,
        preserve_structure=preserve_structure,
        warn=warn,
        preloaded_emd=emo.emd_file,
        preloaded_esk=emo.skeleton,
        source_format="EMO",
        preserve_bone_axes=True,
        reuse_materials=reuse_materials,
    )

    if arm_obj is not None:
        arm_obj.xv2_armature.emo_version = to_s32(emo.version)
        arm_obj.xv2_armature.emo_i24 = to_s32(emo.i_24)
        _store_bone_rest_scales(arm_obj, emo.skeleton)


__all__ = ["import_emo"]
