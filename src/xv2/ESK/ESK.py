import math
import secrets
import struct
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import bpy
import mathutils

from ...utils import read_cstring
from ...utils.binary import i16, i32, pad_to, u16, u32, u64
from ..consts import ENDIAN_MARKER, ESK_SIGNATURE, SCD_LINK_CONSTRAINT_NAME, XV2_VERSION
from ..props import to_s32

DEFAULT_BONE_EXTRA_BYTES = b"\x00\x00\x00\x00\xff\xff\x00\x00"


@dataclass(eq=False)
class ESK_Bone:
    name: str
    index: int
    matrix: mathutils.Matrix
    parent_index: int = -1
    child_index: int = -1
    sibling_index: int = -1
    absolute_matrix: mathutils.Matrix | None = None


@dataclass(eq=False)
class ESK_File:
    bones: list[ESK_Bone] = field(default_factory=list)
    version: int = XV2_VERSION
    i_10: int = 0
    i_12: int = 0
    i_24: int = 0
    skeleton_flag: int = 0
    skeleton_id: int = 0

    def index_by_name(self) -> dict[str, int]:
        return {bone.name: bone.index for bone in self.bones if bone.name}


def _flatten_matrix(matrix: mathutils.Matrix) -> list[float]:
    return [float(matrix[row][col]) for row in range(4) for col in range(4)]


def read_matrix(data: bytes, offset: int) -> mathutils.Matrix:
    return mathutils.Matrix(
        [struct.unpack_from("<4f", data, offset + 16 * row) for row in range(4)]
    )


def skeleton_tables(bones: list[ESK_Bone]) -> bytes:
    # The bone index table, the name offset table and the names, after a 36-byte header.
    names = [bone.name.encode("ascii", "ignore") + b"\x00" for bone in bones]
    out = bytearray()
    for bone in bones:
        out += struct.pack("<hhhH", bone.parent_index, bone.child_index, bone.sibling_index, 0)
    name_offset = 36 + len(bones) * 12
    for name in names:
        out += struct.pack("<I", name_offset)
        name_offset += len(name)
    return bytes(out + b"".join(names))


def pack_relative_transforms(bones: list[ESK_Bone]) -> bytes:
    out = bytearray()
    for bone in bones:
        loc, rot, scale = bone.matrix.decompose()
        out += struct.pack("<12f", *loc, 1.0, rot.x, rot.y, rot.z, rot.w, *scale, 1.0)
    return bytes(out)


def bone_chain(bones: list[ESK_Bone], index: int) -> list[int]:
    chain: list[int] = []
    while 0 <= index < len(bones) and index not in chain:
        chain.append(index)
        index = bones[index].parent_index
    return chain


def bone_world_matrix(
    bones: list[ESK_Bone], index: int, cache: dict[int, mathutils.Matrix]
) -> mathutils.Matrix:
    if index not in cache:
        bone = bones[index]
        matrix = bone.matrix.copy()
        if 0 <= bone.parent_index < len(bones) and bones[bone.parent_index] is not bone:
            matrix = bone_world_matrix(bones, bone.parent_index, cache) @ matrix
        cache[index] = matrix
    return cache[index]


def pack_absolute_transforms(bones: list[ESK_Bone]) -> bytes:
    out = bytearray()
    cache: dict[int, mathutils.Matrix] = {}
    for index in range(len(bones)):
        for row in bone_world_matrix(bones, index, cache).inverted_safe().transposed():
            out += struct.pack("<4f", *row)
    return bytes(out)


def set_child_sibling_indices(bones: list[ESK_Bone]) -> None:
    for bone in bones:
        bone.child_index = -1
        bone.sibling_index = -1
    children_by_parent: dict[int, list[int]] = defaultdict(list)
    for bone in bones[1:]:
        children_by_parent[bone.parent_index].append(bone.index)
    for parent_index, child_indices in children_by_parent.items():
        if 0 <= parent_index < len(bones):
            bones[parent_index].child_index = child_indices[0]
        for child_index, next_index in zip(child_indices, child_indices[1:], strict=False):
            bones[child_index].sibling_index = next_index


def build_skeleton_bytes(
    bones: list[ESK_Bone],
    skeleton_flag: int,
    skeleton_id: int,
    *,
    alignment: int,
    relative_bytes: bytes | None = None,
    absolute: bool = False,
    ik_bytes: bytes = b"",
    extra_bytes: bytes | None = None,
) -> bytes:
    bone_count = len(bones)
    # The relative transform, absolute transform, IK and extra value offsets are set below.
    data = bytearray(
        struct.pack(
            "<hhIIIIIIQ",
            bone_count,
            skeleton_flag,
            36,
            36 + bone_count * 8,
            0,
            0,
            0,
            0,
            skeleton_id & 0xFFFFFFFFFFFFFFFF,
        )
    )
    data += skeleton_tables(bones)
    pad_to(data, alignment)
    struct.pack_into("<I", data, 12, len(data))
    data += pack_relative_transforms(bones) if relative_bytes is None else relative_bytes
    if absolute:
        struct.pack_into("<I", data, 16, len(data))
        data += pack_absolute_transforms(bones)
    if ik_bytes:
        struct.pack_into("<I", data, 20, len(data))
        data += ik_bytes
    # EAN files point the extra value offset at the end even with no extra values.
    if extra_bytes is not None:
        struct.pack_into("<I", data, 24, len(data))
        data += extra_bytes
    return bytes(data)


def pack_esk_header(props) -> bytes:
    # The skeleton starts at 32. The NSK export sets the EMD offset later.
    return struct.pack(
        "<IHHHHIIIII",
        ESK_SIGNATURE,
        ENDIAN_MARKER,
        0x001C,
        props.esk_version,
        props.esk_i10,
        props.esk_i12 & 0xFFFFFFFF,
        32,
        0,
        props.esk_i24 & 0xFFFFFFFF,
        0,
    )


def patch_skeleton_template(data: bytes, bones: list[ESK_Bone], absolute: bool) -> bytearray | None:
    # Writes the new transforms into a source file with the same bones, so its other data stays.
    if len(data) < 32 or u32(data, 0) != ESK_SIGNATURE:
        return None
    skeleton_offset = u32(data, 16)
    template_names = [bone.name for bone in read_skeleton(data, skeleton_offset).bones]
    if template_names != [bone.name for bone in bones]:
        return None

    patches = [(skeleton_offset + u32(data, skeleton_offset + 12), pack_relative_transforms(bones))]
    absolute_offset = u32(data, skeleton_offset + 16)
    if absolute and absolute_offset:
        patches.append((skeleton_offset + absolute_offset, pack_absolute_transforms(bones)))
    if any(offset + len(blob) > len(data) for offset, blob in patches):
        return None

    out = bytearray(data)
    for offset, blob in patches:
        out[offset : offset + len(blob)] = blob
    if not absolute:
        # The absolute transforms are not rewritten, so the game must not read the old ones.
        struct.pack_into("<I", out, skeleton_offset + 16, 0)
    return out


def rest_scale_matrix(bone: "bpy.types.Bone | None") -> mathutils.Matrix | None:
    # Edit bones cannot hold the rest scale. None when it is 1.
    if bone is None:
        return None
    scale = mathutils.Vector(bone.xv2_bone.rest_scale)
    if all(abs(value - 1.0) <= 1e-6 for value in scale):
        return None
    return mathutils.Matrix.Diagonal(scale).to_4x4()


def new_skeleton_id() -> int:
    return secrets.randbits(64) or 1


def store_source_skeleton(arm_obj: bpy.types.Object, esk: ESK_File) -> None:
    if not esk.bones:
        return
    props = arm_obj.xv2_armature
    props.root_name = esk.bones[0].name or arm_obj.name
    props.root_matrix = _flatten_matrix(esk.bones[0].matrix)


def store_esk_header(arm_obj: bpy.types.Object, esk: ESK_File, template_path: str) -> None:
    props = arm_obj.xv2_armature
    props.esk_template_path = template_path
    props.esk_version = esk.version
    props.esk_i10 = esk.i_10
    props.esk_i12 = to_s32(esk.i_12)
    props.esk_i24 = to_s32(esk.i_24)
    props.skeleton_flag = esk.skeleton_flag
    props.skeleton_id = str(int(esk.skeleton_id))


def read_skeleton(data: bytes, offset: int) -> ESK_File:
    skeleton = ESK_File()
    if offset <= 0:
        return skeleton

    bone_count = i16(data, offset + 0)
    bone_index_table_offset = i32(data, offset + 4) + offset
    name_table_offset = i32(data, offset + 8) + offset
    relative_transform_offset = i32(data, offset + 12) + offset

    for bone_index in range(bone_count):
        parent_idx, child_idx, sibling_idx = struct.unpack_from(
            "<hhh", data, bone_index_table_offset + 8 * bone_index
        )
        name = read_cstring(data, offset + i32(data, name_table_offset + 4 * bone_index))

        t_off = relative_transform_offset + 48 * bone_index
        px, py, pz, pw, rx, ry, rz, rw, sx, sy, sz, sw = struct.unpack_from("<12f", data, t_off)
        matrix = mathutils.Matrix.LocRotScale(
            mathutils.Vector((px * pw, py * pw, pz * pw)),
            mathutils.Quaternion((rw, rx, ry, rz)),
            mathutils.Vector((sx * sw, sy * sw, sz * sw)),
        )
        skeleton.bones.append(
            ESK_Bone(name, bone_index, matrix, parent_idx, child_idx, sibling_idx)
        )

    return skeleton


def parse_esk_bytes(data: bytes) -> ESK_File:
    if u32(data, 0) != ESK_SIGNATURE:
        raise ValueError("Invalid ESK signature")

    skeleton_offset = u32(data, 16)
    esk = read_skeleton(data, skeleton_offset)
    esk.version = u16(data, 8)
    esk.i_10 = u16(data, 10)
    esk.i_12 = u32(data, 12)
    esk.i_24 = u32(data, 24)
    esk.skeleton_flag = i16(data, skeleton_offset + 2)
    esk.skeleton_id = u64(data, skeleton_offset + 28)

    absolute_offset = u32(data, skeleton_offset + 16)
    if absolute_offset:
        for bone in esk.bones:
            bone.absolute_matrix = read_matrix(
                data, skeleton_offset + absolute_offset + 64 * bone.index
            )
    return esk


def parse_esk(path: str) -> ESK_File:
    return parse_esk_bytes(Path(path).read_bytes())


def esk_armature_name(esk: ESK_File) -> str:
    return esk.bones[0].name if esk.bones else "Armature"


def finish_esk_armature(arm_obj: bpy.types.Object, esk: ESK_File, source_path: str) -> None:
    store_esk_header(arm_obj, esk, source_path)
    orient_armature(arm_obj)
    if arm_obj.data:
        arm_obj.data.display_type = "STICK"


def orient_armature(arm_obj: bpy.types.Object) -> None:
    # The game is Y up. Blender is Z up.
    arm_obj.rotation_euler[0] = math.radians(90.0)


def build_armature(
    esk: ESK_File,
    armature_name: str = "ESK_Armature",
    preserve_bone_axes: bool = False,
) -> bpy.types.Object:
    # object.add(enter_editmode=True) stays in Object mode outside the 3D View, for example
    # from a Properties panel callback, and then no bone can be added.
    context = bpy.context
    if context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    arm = bpy.data.armatures.new(armature_name)
    arm_obj = bpy.data.objects.new(armature_name, arm)
    context.collection.objects.link(arm_obj)
    for obj in context.selected_objects:
        obj.select_set(False)
    arm_obj.select_set(True)
    context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    bones = esk.bones[1:]

    ebones_by_index: dict[int, bpy.types.EditBone] = {}

    for bone in bones:
        edit_bone = arm.edit_bones.new(bone.name or f"bone_{bone.index}")
        ebones_by_index[bone.index] = edit_bone

    world_mats: dict[int, mathutils.Matrix] = {}

    def compute_world(bone_data: ESK_Bone) -> mathutils.Matrix:
        if bone_data.index in world_mats:
            return world_mats[bone_data.index]
        matrix = bone_data.matrix.copy()
        loc, rot, scale = matrix.decompose()
        if abs(scale.x - 1.0) > 1e-5 or abs(scale.y - 1.0) > 1e-5 or abs(scale.z - 1.0) > 1e-5:
            matrix = mathutils.Matrix.LocRotScale(loc, rot, mathutils.Vector((1.0, 1.0, 1.0)))
        if (
            0 <= bone_data.parent_index < len(esk.bones)
            and esk.bones[bone_data.parent_index] is not bone_data
        ):
            parent_bone = esk.bones[bone_data.parent_index]
            matrix = compute_world(parent_bone) @ matrix
        world_mats[bone_data.index] = matrix
        return matrix

    def compute_world_abs(bone_data: ESK_Bone) -> mathutils.Matrix | None:
        if bone_data.absolute_matrix is None:
            return None
        # ESK absolute matrices are stored with translation in the last row.
        return bone_data.absolute_matrix.transposed().inverted()

    def get_bone_length(bone_data: ESK_Bone, head: mathutils.Vector) -> float:
        length = 0.0
        if 0 < bone_data.child_index < len(esk.bones):
            child_bone = esk.bones[bone_data.child_index]
            child_world = compute_world_abs(child_bone) or compute_world(child_bone)
            length = (child_world.to_translation() - head).length
        else:
            length = bone_data.matrix.to_translation().length
        if length <= 1e-6:
            return 0.1
        return length

    def orient_edit_bone(
        edit_bone: bpy.types.EditBone,
        world_matrix: mathutils.Matrix,
        bone_length: float,
    ) -> None:
        head = world_matrix.to_translation()
        rotation_matrix = world_matrix.to_quaternion().to_matrix()

        direction = rotation_matrix @ mathutils.Vector((0.0, 1.0, 0.0))
        if direction.length <= 1e-6:
            direction = mathutils.Vector((0.0, 1.0, 0.0))
        else:
            direction.normalize()

        edit_bone.head = head
        edit_bone.tail = head + (direction * bone_length)

        # Keep the source Z axis as the roll reference, so mirrored chains get the same orientation.
        roll_ref = rotation_matrix @ mathutils.Vector((0.0, 0.0, 1.0))
        if roll_ref.length <= 1e-6:
            roll_ref = rotation_matrix @ mathutils.Vector((1.0, 0.0, 0.0))
        if roll_ref.length > 1e-6:
            roll_ref.normalize()
            if abs(direction.dot(roll_ref)) > 0.999:
                fallback_ref = rotation_matrix @ mathutils.Vector((1.0, 0.0, 0.0))
                if fallback_ref.length > 1e-6:
                    fallback_ref.normalize()
                    if abs(direction.dot(fallback_ref)) <= 0.999:
                        roll_ref = fallback_ref
            if abs(direction.dot(roll_ref)) <= 0.999:
                edit_bone.align_roll(roll_ref)

    for bone in bones:
        edit_bone = ebones_by_index[bone.index]

        is_thumb = "thumb" in (bone.name or "").lower()
        if is_thumb:
            world_matrix = compute_world_abs(bone) or compute_world(bone)
        else:
            world_matrix = compute_world(bone)
        if preserve_bone_axes:
            bone_length = get_bone_length(bone, world_matrix.to_translation())
            orient_edit_bone(edit_bone, world_matrix, bone_length)
            if is_thumb:
                edit_bone.roll -= math.radians(90.0)
        else:
            if is_thumb:
                head = world_matrix.to_translation()
                rotation_matrix = world_matrix.to_quaternion().to_matrix()
                bone_length = get_bone_length(bone, head)
                direction = rotation_matrix @ mathutils.Vector((0.0, 1.0, 0.0))
                if direction.length <= 1e-6:
                    direction = mathutils.Vector((0.0, 1.0, 0.0))
                direction.normalize()

                tail = head + (direction * bone_length)
                edit_bone.head = head
                edit_bone.tail = tail

                ref_axis = rotation_matrix @ mathutils.Vector((1.0, 0.0, 0.0))
                if ref_axis.length <= 1e-6:
                    ref_axis = mathutils.Vector((0.0, 0.0, 1.0))
                edit_bone.align_roll(ref_axis)
                edit_bone.roll -= math.radians(90.0)
            else:
                head = world_matrix.to_translation()
                rotation_matrix = world_matrix.to_3x3()
                tail = head + (rotation_matrix @ mathutils.Vector((0.0, 0.1, 0.0)))
                edit_bone.head = head
                edit_bone.tail = tail
                # Head and tail only fix the Y axis. The roll keeps any spin around it.
                edit_bone.align_roll(rotation_matrix @ mathutils.Vector((0.0, 0.0, 1.0)))

        if bone.parent_index > 0 and bone.parent_index in ebones_by_index:
            edit_bone.parent = ebones_by_index[bone.parent_index]
            edit_bone.use_connect = False

    bpy.ops.object.mode_set(mode="OBJECT")
    arm_obj.location = (0.0, 0.0, 0.0)
    store_source_skeleton(arm_obj, esk)
    return arm_obj


def _remove_scd_constraints(pose_bone: bpy.types.PoseBone) -> None:
    for constraint in list(pose_bone.constraints):
        if constraint.name == SCD_LINK_CONSTRAINT_NAME or constraint.name.startswith(
            f"{SCD_LINK_CONSTRAINT_NAME}_"
        ):
            pose_bone.constraints.remove(constraint)


def link_scd_armatures(
    source: bpy.types.Object,
    target: bpy.types.Object,
) -> tuple[int, int]:
    if source is None or target is None or source.data is None or target.data is None:
        return 0, 0

    source.xv2_armature.scd_target = target
    # The SCD armature sits exactly on its target, so Unmirror mirrors it with the target.
    source.parent = target
    source.matrix_parent_inverse.identity()
    source.matrix_basis.identity()

    added = 0
    skipped = 0
    for pose_bone in source.pose.bones:
        _remove_scd_constraints(pose_bone)
        name = pose_bone.name
        if name.lower().startswith("scd_") or name not in target.data.bones:
            skipped += 1
            continue
        constraint = pose_bone.constraints.new(type="COPY_TRANSFORMS")
        constraint.name = SCD_LINK_CONSTRAINT_NAME
        constraint.target = target
        constraint.subtarget = name
        added += 1

    return added, skipped
