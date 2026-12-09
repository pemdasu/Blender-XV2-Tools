from __future__ import annotations

import struct

from ...utils import read_cstring
from ...utils.binary import pad_to, u16, u32, u64
from ..ESK import DEFAULT_BONE_EXTRA_BYTES, ESK_Bone, ESK_File
from ..ESK.ESK import read_matrix


def _to_parent_index(value: int) -> int:
    return -1 if value == 0xFFFF else int(value)


def parse_ema_skeleton_as_esk(data: bytes, skeleton_offset: int) -> tuple[ESK_File, list[int]]:
    if skeleton_offset <= 0:
        raise ValueError("EMA/EMO skeleton offset is invalid.")
    if skeleton_offset + 64 > len(data):
        raise ValueError("EMA/EMO skeleton header is out of range.")

    ik2_count = u16(data, skeleton_offset + 2)
    if ik2_count != 0:
        raise ValueError("EMA/EMO skeleton IK2 data is not supported.")

    bone_count = u16(data, skeleton_offset + 0)
    bone_offset_rel = u32(data, skeleton_offset + 8)
    names_offset_rel = u32(data, skeleton_offset + 12)
    abs_matrix_offset_rel = u32(data, skeleton_offset + 28)
    skeleton_flag = u16(data, skeleton_offset + 54)
    skeleton_id = u64(data, skeleton_offset + 56)

    bone_offset = skeleton_offset + bone_offset_rel
    names_offset = skeleton_offset + names_offset_rel
    abs_matrix_offset = skeleton_offset + abs_matrix_offset_rel if abs_matrix_offset_rel else 0

    esk = ESK_File()
    esk.skeleton_flag = int(skeleton_flag)
    esk.skeleton_id = int(skeleton_id)

    bone_part_indices: list[int] = []
    for bone_index in range(int(bone_count)):
        offset = bone_offset + (bone_index * 80)
        parent_idx = _to_parent_index(u16(data, offset + 0))
        child_idx = _to_parent_index(u16(data, offset + 2))
        sibling_idx = _to_parent_index(u16(data, offset + 4))
        part_idx = int(u16(data, offset + 6))

        # EMA and EMO store this matrix transposed, compared to Blender.
        relative_matrix = read_matrix(data, offset + 16).transposed()
        bone = ESK_Bone(
            name=f"bone_{bone_index}",
            index=bone_index,
            matrix=relative_matrix,
            parent_index=parent_idx,
            child_index=child_idx,
            sibling_index=sibling_idx,
        )

        if abs_matrix_offset:
            bone.absolute_matrix = read_matrix(
                data, abs_matrix_offset + bone_index * 64
            ).transposed()

        esk.bones.append(bone)
        bone_part_indices.append(part_idx)

    for bone_index in range(int(bone_count)):
        name_rel = u32(data, names_offset + (bone_index * 4))
        if name_rel:
            name = read_cstring(data, skeleton_offset + name_rel)
            if name:
                esk.bones[bone_index].name = name

    return esk, bone_part_indices


def to_u16_index(value: int) -> int:
    if value < 0:
        return 0xFFFF
    return value & 0xFFFF


def build_ema_skeleton_bytes(
    skeleton: ESK_File, part_index_by_bone_name: dict[str, int] | None = None
) -> bytes:
    # EMO skeletons link bones to EMO parts. EMA skeletons have no parts.
    part_index_by_bone_name = part_index_by_bone_name or {}
    bones = list(skeleton.bones)
    bone_count = len(bones)

    # The names offset (12) and extra values offset (24) are set below.
    out = bytearray(
        struct.pack(
            "<HHIIIIIIIIiiiiHHQ",
            bone_count & 0xFFFF,
            *(0,) * 2,
            64,
            *(0,) * 11,
            int(skeleton.skeleton_flag) & 0xFFFF,
            int(skeleton.skeleton_id) & 0xFFFFFFFFFFFFFFFF,
        )
    )

    for bone in bones:
        # Parent, child and sibling, EmoPartIndex, I_08, IK flag, F_12, then the matrix.
        out += struct.pack(
            "<HHHHHHf16f",
            to_u16_index(int(bone.parent_index)),
            to_u16_index(int(bone.child_index)),
            to_u16_index(int(bone.sibling_index)),
            to_u16_index(int(part_index_by_bone_name.get(str(bone.name), 0xFFFF))),
            0xFFFF,
            0,
            0.0,
            *(value for row in bone.matrix.transposed() for value in row),
        )

    struct.pack_into("<I", out, 12, len(out))
    names_ptr_start = len(out)
    out.extend(b"\x00" * (4 * bone_count))
    for bone_index, bone in enumerate(bones):
        name_offset = len(out)
        struct.pack_into("<I", out, names_ptr_start + (bone_index * 4), name_offset)
        out.extend(str(bone.name).encode("utf8", errors="ignore") + b"\x00")

    pad_to(out, 16)
    struct.pack_into("<I", out, 24, len(out))
    out.extend(DEFAULT_BONE_EXTRA_BYTES * bone_count)
    return bytes(out)


__all__ = ["build_ema_skeleton_bytes", "parse_ema_skeleton_as_esk", "to_u16_index"]
