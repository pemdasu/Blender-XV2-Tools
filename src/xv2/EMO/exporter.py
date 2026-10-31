from __future__ import annotations

from pathlib import Path

import bpy

from ..EAN.exporter_char import _build_skeleton_from_armature
from ..ESK.ESK import rest_scale_matrix
from ..ESK.exporter import get_or_create_skeleton_id
from ..NSK.exporter import (
    _apply_model_empty_transforms_to_skeleton,
    _build_emd_from_armature_hierarchy,
)
from .EMO import build_emo_bytes_from_emd_esk


def _restore_bone_rest_scales(arm_obj: bpy.types.Object, esk_file) -> None:
    bones = esk_file.bones
    scales = [rest_scale_matrix(arm_obj.data.bones.get(bone.name)) for bone in bones]
    for bone, scale in zip(bones, scales, strict=True):
        parent_scale = scales[bone.parent_index] if 0 <= bone.parent_index < len(bones) else None
        if parent_scale is not None:
            # The Blender rest pose has no parent scale, so remove it from the child's local matrix.
            bone.matrix = parent_scale.inverted_safe() @ bone.matrix
        if scale is not None:
            bone.matrix = bone.matrix @ scale


def _clear_bind_bones(arm_obj: bpy.types.Object) -> None:
    # The game draws EMO parts as bone world @ vertex, so no bind shrink applies.
    for obj in arm_obj.children_recursive:
        if obj.type == "MESH":
            obj.xv2_mesh.bind_bones.clear()


def export_emo(filepath: str, arm_obj: bpy.types.Object) -> tuple[bool, str | None]:
    if arm_obj is None or arm_obj.type != "ARMATURE":
        return False, "Select an armature to export."

    try:
        esk_file, _skeleton_bytes, _rest_locals = _build_skeleton_from_armature(arm_obj)
        esk_file.skeleton_id = get_or_create_skeleton_id(arm_obj)
        _restore_bone_rest_scales(arm_obj, esk_file)
        # The *_model empty is the part bone, scale included, and the vertices are local to it.
        _apply_model_empty_transforms_to_skeleton(esk_file, arm_obj, use_empty_scale=True)
        _clear_bind_bones(arm_obj)
        emd_file = _build_emd_from_armature_hierarchy(arm_obj)
        if not emd_file.models:
            return False, "No mesh models found under this armature."
        emo_bytes = build_emo_bytes_from_emd_esk(
            emd_file,
            esk_file,
            version=arm_obj.xv2_armature.emo_version & 0xFFFFFFFF,
            i_24=arm_obj.xv2_armature.emo_i24 & 0xFFFFFFFF,
        )
        Path(filepath).write_bytes(emo_bytes)
        return True, None
    except (RuntimeError, OSError, ValueError, TypeError) as exc:
        return False, f"Unexpected error while exporting EMO: {exc}"


__all__ = ["export_emo"]
