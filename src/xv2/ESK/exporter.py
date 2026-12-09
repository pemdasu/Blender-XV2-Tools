import struct
import traceback
from pathlib import Path

import bpy
import mathutils

from ...utils import is_armature
from ...utils.binary import u32
from .ESK import (
    DEFAULT_BONE_EXTRA_BYTES,
    ESK_Bone,
    ESK_File,
    build_skeleton_bytes,
    new_skeleton_id,
    pack_esk_header,
    patch_skeleton_template,
    set_child_sibling_indices,
)
from .race import race_ik_bytes
from .rig import is_rig_bone


def build_skeleton_from_armature(arm_obj: bpy.types.Object) -> ESK_File:
    bones: list[ESK_Bone] = []
    arm_bones = [bone for bone in arm_obj.data.bones if not is_rig_bone(bone.name)]

    props = arm_obj.xv2_armature
    root_name = props.root_name.strip() or arm_obj.name
    root_matrix = mathutils.Matrix([props.root_matrix[row * 4 : row * 4 + 4] for row in range(4)])
    root_bone = ESK_Bone(root_name, 0, root_matrix, -1, -1, -1)
    bones.append(root_bone)

    bone_indices = {bone.name: idx + 1 for idx, bone in enumerate(arm_bones)}

    for idx, bone in enumerate(arm_bones):
        parent_idx = bone_indices.get(bone.parent.name, 0) if bone.parent else 0
        local_mat = (
            bone.parent.matrix_local.inverted() @ bone.matrix_local
            if bone.parent
            else bone.matrix_local.copy()
        )
        bones.append(ESK_Bone(bone.name, idx + 1, local_mat, parent_idx, -1, -1))

    set_child_sibling_indices(bones)
    return ESK_File(bones=bones)


def get_or_create_skeleton_id(arm_obj: bpy.types.Object) -> int:
    props = arm_obj.xv2_armature
    text = props.skeleton_id.strip()
    try:
        skeleton_id = int(text) if text else 0
    except ValueError as exc:
        raise ValueError(f"Skeleton ID '{text}' is not a whole number.") from exc
    if not 0 <= skeleton_id < (1 << 64):
        raise ValueError(f"Skeleton ID {skeleton_id} does not fit in 64 bits.")
    if skeleton_id == 0:
        skeleton_id = new_skeleton_id()
        props.skeleton_id = str(skeleton_id)
    return skeleton_id


def _export_using_source_template(
    filepath: str,
    source_path: str,
    bones: list[ESK_Bone],
    skeleton_flag: int,
    skeleton_id: int,
) -> bool:
    src = Path(source_path)
    if not src.is_file():
        return False

    try:
        out = patch_skeleton_template(src.read_bytes(), bones, absolute=True)
        if out is None:
            return False
        skeleton_offset = u32(out, 16)
        struct.pack_into("<h", out, skeleton_offset + 2, skeleton_flag)
        struct.pack_into("<Q", out, skeleton_offset + 28, skeleton_id)
        Path(filepath).write_bytes(out)
        return True
    except (OSError, TypeError, ValueError, struct.error):
        return False


def export_esk(
    filepath: str,
    arm_obj: bpy.types.Object,
) -> tuple[bool, str | None]:
    if not is_armature(arm_obj):
        return False, "Select an armature to export."

    try:
        esk = build_skeleton_from_armature(arm_obj)
        props = arm_obj.xv2_armature
        skeleton_flag = props.skeleton_flag
        skeleton_id = get_or_create_skeleton_id(arm_obj)
        source_path = props.esk_template_path.strip()
        if source_path and _export_using_source_template(
            filepath, source_path, esk.bones, skeleton_flag, skeleton_id
        ):
            return True, None

        # A new armature with a vanilla race skeleton gets the race IK chains.
        ik_bytes = race_ik_bytes(esk)
        skeleton_bytes = build_skeleton_bytes(
            esk.bones,
            skeleton_flag,
            skeleton_id,
            alignment=16,
            absolute=True,
            ik_bytes=ik_bytes,
            extra_bytes=DEFAULT_BONE_EXTRA_BYTES * len(esk.bones) if ik_bytes else None,
        )
        Path(filepath).write_bytes(pack_esk_header(props) + skeleton_bytes)
        return True, None
    except (RuntimeError, OSError, ValueError, TypeError, struct.error) as exc:
        traceback.print_exc()
        return False, f"Unexpected error while exporting: {exc}"
