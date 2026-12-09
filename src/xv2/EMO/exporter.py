from __future__ import annotations

from pathlib import Path

import bpy

from ...utils import is_armature
from ..ESK.ESK import rest_scale_matrix
from ..ESK.exporter import build_skeleton_from_armature, get_or_create_skeleton_id
from ..NSK.exporter import (
    _apply_model_empty_transforms_to_skeleton,
    _build_emd_from_armature_hierarchy,
)
from .EMO import EMOFile, build_emo_bytes, convert_emd_to_emo_parts


def _restore_bone_rest_scales(arm_obj: bpy.types.Object, esk_file) -> None:
    bones = esk_file.bones
    scales = [rest_scale_matrix(arm_obj.data.bones.get(bone.name)) for bone in bones]
    for bone, scale in zip(bones, scales, strict=True):
        parent_scale = scales[bone.parent_index] if 0 <= bone.parent_index < len(bones) else None
        if parent_scale is not None:
            # The Blender rest pose has no parent scale, so remove it from the local matrix of the
            # child.
            bone.matrix = parent_scale.inverted_safe() @ bone.matrix
        if scale is not None:
            bone.matrix = bone.matrix @ scale


def export_emo(filepath: str, arm_obj: bpy.types.Object) -> tuple[bool, str | None]:
    if not is_armature(arm_obj):
        return False, "Select an armature to export."

    try:
        esk_file = build_skeleton_from_armature(arm_obj)
        esk_file.skeleton_id = get_or_create_skeleton_id(arm_obj)
        _restore_bone_rest_scales(arm_obj, esk_file)
        # The *_model empty is the part bone, scale included, and the vertices are local to it.
        _apply_model_empty_transforms_to_skeleton(esk_file, arm_obj, use_empty_scale=True)
        # The game draws EMO parts as bone world @ vertex, so no bind shrink applies.
        emd_file = _build_emd_from_armature_hierarchy(arm_obj, use_bind_bones=False)
        if not emd_file.models:
            return False, "No mesh models found under this armature."
        emo_bytes = build_emo_bytes(
            EMOFile(
                version=arm_obj.xv2_armature.emo_version & 0xFFFFFFFF,
                i_24=arm_obj.xv2_armature.emo_i24 & 0xFFFFFFFF,
                skeleton=esk_file,
                parts=convert_emd_to_emo_parts(emd_file, esk_file),
            )
        )
        Path(filepath).write_bytes(emo_bytes)
        return True, None
    except (RuntimeError, OSError, ValueError, TypeError) as exc:
        return False, f"Could not export EMO: {exc}"


__all__ = ["export_emo"]
