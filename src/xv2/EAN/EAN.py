from __future__ import annotations

import enum
import struct
from dataclasses import dataclass, field
from pathlib import Path

from ...utils import read_cstring
from ...utils.binary import i16, i32, pad_to, u16
from ..consts import EAN_SIGNATURE, ENDIAN_MARKER
from ..ESK.ESK import ESK_File, read_skeleton


class IntPrecision(enum.IntEnum):
    _8BIT = 0
    _16BIT = 1


class FloatPrecision(enum.IntEnum):
    _16BIT = 1
    _32BIT = 2


class ComponentType(enum.IntEnum):
    Position = 0
    Rotation = 1
    Scale = 2
    Unknown = 255


@dataclass
class EANKeyframe:
    frame_index: int
    x: float
    y: float
    z: float
    w: float


@dataclass
class EANAnimationComponent:
    type: ComponentType
    i_01: int
    i_02: int
    keyframes: list[EANKeyframe] = field(default_factory=list)


@dataclass
class EANNode:
    bone_name: str
    components: list[EANAnimationComponent] = field(default_factory=list)


@dataclass
class EANAnimation:
    name: str
    index: int
    float_precision: FloatPrecision
    nodes: list[EANNode] = field(default_factory=list)


@dataclass
class EANFile:
    is_camera: bool
    i_08: int
    i_17: int
    skeleton: ESK_File
    animations: list[EANAnimation] = field(default_factory=list)


def read_ean(path: str | Path) -> EANFile:
    return read_ean_bytes(Path(path).read_bytes())


def read_ean_bytes(data: bytes) -> EANFile:
    return _EANParser(data).parse()


class _EANParser:
    def __init__(self, data: bytes):
        self.data = data

    def parse(self) -> EANFile:
        animation_count = u16(self.data, 18)
        skeleton_offset = i32(self.data, 20)
        animation_table_offset = i32(self.data, 24)
        animation_names_offset = i32(self.data, 28)

        i_08 = i32(self.data, 8)
        is_camera = self.data[16] != 0
        i_17 = self.data[17]

        skeleton = read_skeleton(self.data, skeleton_offset)

        animations: list[EANAnimation] = []
        for i in range(animation_count):
            anim_ptr = i32(self.data, animation_table_offset + 4 * i)
            name_ptr = i32(self.data, animation_names_offset + 4 * i)
            if anim_ptr == 0:
                continue
            animation = self._parse_animation(anim_ptr, name_ptr, i, skeleton)
            animations.append(animation)

        return EANFile(
            is_camera=is_camera,
            i_08=i_08,
            i_17=i_17,
            skeleton=skeleton,
            animations=animations,
        )

    def _parse_animation(
        self, offset: int, name_offset: int, anim_index: int, skeleton: ESK_File
    ) -> EANAnimation:
        index_size = self.data[offset + 2]
        float_size = self.data[offset + 3]
        node_count = i32(self.data, offset + 8)
        node_table_offset = i32(self.data, offset + 12) + offset

        float_precision = FloatPrecision(float_size)
        nodes: list[EANNode] = []

        for _ in range(node_count):
            node_ptr = i32(self.data, node_table_offset) + offset
            bone_index = i16(self.data, node_ptr)
            bone_name = (
                skeleton.bones[bone_index].name
                if 0 <= bone_index < len(skeleton.bones)
                else f"bone_{bone_index}"
            )
            keyframed_count = i16(self.data, node_ptr + 2)
            keyframed_offset = i32(self.data, node_ptr + 4) + node_ptr

            components: list[EANAnimationComponent] = []
            for _ in range(keyframed_count):
                comp_ptr = i32(self.data, keyframed_offset) + node_ptr
                comp_type = (
                    ComponentType(self.data[comp_ptr + 0])
                    if self.data[comp_ptr + 0] in ComponentType._value2member_map_
                    else ComponentType.Unknown
                )
                i_01 = self.data[comp_ptr + 1]
                i_02 = i16(self.data, comp_ptr + 2)

                keyframe_count = i32(self.data, comp_ptr + 4)
                index_list_offset = i32(self.data, comp_ptr + 8) + comp_ptr
                matrix_offset = i32(self.data, comp_ptr + 12) + comp_ptr

                keyframes = self._parse_keyframes(
                    index_list_offset,
                    matrix_offset,
                    keyframe_count,
                    IntPrecision(index_size),
                    float_precision,
                )

                components.append(
                    EANAnimationComponent(
                        type=comp_type,
                        i_01=i_01,
                        i_02=i_02,
                        keyframes=keyframes,
                    )
                )

                keyframed_offset += 4

            nodes.append(EANNode(bone_name=bone_name, components=components))
            node_table_offset += 4

        name = read_cstring(self.data, name_offset) or str(anim_index)

        return EANAnimation(
            name=name,
            index=anim_index,
            float_precision=float_precision,
            nodes=nodes,
        )

    def _parse_keyframes(
        self,
        index_offset: int,
        float_offset: int,
        count: int,
        index_size: IntPrecision,
        float_size: FloatPrecision,
    ) -> list[EANKeyframe]:
        index_format = "<B" if index_size == IntPrecision._8BIT else "<H"
        float_format = "<4e" if float_size == FloatPrecision._16BIT else "<4f"
        index_step = struct.calcsize(index_format)
        float_step = struct.calcsize(float_format)
        keyframes: list[EANKeyframe] = []
        for keyframe_index in range(count):
            (frame,) = struct.unpack_from(
                index_format, self.data, index_offset + keyframe_index * index_step
            )
            x, y, z, w = struct.unpack_from(
                float_format, self.data, float_offset + keyframe_index * float_step
            )
            keyframes.append(EANKeyframe(frame_index=frame, x=x, y=y, z=z, w=w))
        return keyframes


# Each node is (bone index, components) and each component is (type, i_01, i_02, keyframes),
# with keyframes as (frame, x, y, z, w).
def pack_animation(nodes: list, frame_count: int, end_padding: int = 0) -> bytes:
    index_size = IntPrecision._16BIT if frame_count > 255 else IntPrecision._8BIT
    index_format = "<H" if index_size == IntPrecision._16BIT else "<B"
    # 16-bit floats snap root motion meters from the origin to 2 mm steps, which stutters.
    header = (index_size, FloatPrecision._32BIT, frame_count, len(nodes), 16)
    data = bytearray(struct.pack("<2xBBIII", *header))
    node_table = len(data)
    data += bytes(4 * len(nodes))
    for node_index, (bone_index, components) in enumerate(nodes):
        node_start = len(data)
        struct.pack_into("<I", data, node_table + 4 * node_index, node_start)
        data += struct.pack("<hhI", bone_index, len(components), 8)
        component_table = len(data)
        data += bytes(4 * len(components))
        for component_index, (component_type, i_01, i_02, keyframes) in enumerate(components):
            component_start = len(data)
            relative_start = component_start - node_start
            struct.pack_into("<I", data, component_table + 4 * component_index, relative_start)
            data += struct.pack("<BBhIII", component_type, i_01, i_02, len(keyframes), 16, 0)
            data += b"".join(struct.pack(index_format, keyframe[0]) for keyframe in keyframes)
            pad_to(data, 16)
            struct.pack_into("<I", data, component_start + 12, len(data) - component_start)
            for _, x, y, z, w in keyframes:
                data += struct.pack("<4f", x, y, z, w)
    data += bytes(end_padding)
    return bytes(data)


def build_ean_file_bytes(
    *,
    version: int,
    is_camera: bool,
    i_17: int,
    skeleton_bytes: bytes,
    animations: dict[int, tuple[bytes, str]],
    animation_alignment: int,
) -> bytes:
    animation_count = max(animations) + 1
    # The skeleton, animation table and name table offsets (20, 24, 28) are set below.
    out = bytearray(
        struct.pack(
            "<IHHIIBBH12x",
            EAN_SIGNATURE,
            ENDIAN_MARKER,
            32,
            version,
            0,
            int(is_camera),
            i_17,
            animation_count,
        )
    )
    struct.pack_into("<I", out, 20, len(out))
    out += skeleton_bytes

    animation_table_offset = len(out)
    struct.pack_into("<I", out, 24, animation_table_offset)
    out += bytes(4 * animation_count)
    for index, (anim_bytes, _) in sorted(animations.items()):
        pad_to(out, animation_alignment)
        struct.pack_into("<I", out, animation_table_offset + 4 * index, len(out))
        out += anim_bytes

    name_table_offset = len(out)
    struct.pack_into("<I", out, 28, name_table_offset)
    out += bytes(4 * animation_count)
    for index, (_, name) in sorted(animations.items()):
        struct.pack_into("<I", out, name_table_offset + 4 * index, len(out))
        out += name.encode("ascii", "ignore") + b"\x00"
    return bytes(out)
