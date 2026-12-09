from __future__ import annotations

import math
import struct
from pathlib import Path

import bpy
import mathutils

from ...utils import is_armature
from ...utils.binary import pad_to
from ..consts import (
    EMA_ANIM_TYPE_OBJ,
    EMA_FLOAT16,
    EMA_SIGNATURE,
    EMA_TYPE_OBJ,
    ENDIAN_MARKER,
)
from ..EAN import ComponentType, read_ean_bytes
from ..EAN.exporter_char import build_ean_bytes
from ..ESK.exporter import get_or_create_skeleton_id
from .skeleton import build_ema_skeleton_bytes

# (bone index, parameter, component, [(frame, value)])
EmaCommand = tuple[int, int, int, list[tuple[int, float]]]
# Command flags, high nibble.
INT16_FOR_TIME = 0x02
INT16_FOR_VALUE_INDEX = 0x04


def _build_rotation_axis_values(
    keyframes,
) -> tuple[list[tuple[int, float]], list[tuple[int, float]], list[tuple[int, float]]]:
    x_values: list[tuple[int, float]] = []
    y_values: list[tuple[int, float]] = []
    z_values: list[tuple[int, float]] = []
    previous_euler: mathutils.Euler | None = None

    for keyframe in keyframes:
        quaternion = mathutils.Quaternion(
            (
                float(keyframe.w),
                float(keyframe.x),
                float(keyframe.y),
                float(keyframe.z),
            )
        )
        quaternion.normalize()
        if previous_euler is None:
            euler = quaternion.to_euler("XYZ")
        else:
            euler = quaternion.to_euler("XYZ", previous_euler)
        previous_euler = euler.copy()
        frame_index = int(keyframe.frame_index)
        x_values.append((frame_index, math.degrees(euler.x)))
        y_values.append((frame_index, math.degrees(euler.y)))
        z_values.append((frame_index, math.degrees(euler.z)))

    return x_values, y_values, z_values


def _collect_obj_commands(animation, bone_index_by_name: dict[str, int]) -> list[EmaCommand]:
    commands: list[EmaCommand] = []
    for node in animation.nodes:
        bone_index = bone_index_by_name.get(node.bone_name)
        if bone_index is None:
            continue
        for component in node.components:
            if component.type == ComponentType.Unknown:
                continue
            parameter = int(component.type)
            keyframes = sorted(component.keyframes, key=lambda key: key.frame_index)
            if not keyframes:
                continue
            if component.type == ComponentType.Rotation:
                axis_values = _build_rotation_axis_values(keyframes)
            else:
                axis_values = (
                    [(int(key.frame_index), float(key.x)) for key in keyframes],
                    [(int(key.frame_index), float(key.y)) for key in keyframes],
                    [(int(key.frame_index), float(key.z)) for key in keyframes],
                    [(int(key.frame_index), float(key.w)) for key in keyframes],
                )
            for axis, values in enumerate(axis_values):
                commands.append((int(bone_index), int(parameter), axis, values))
    return commands


def _build_animation_record(
    commands: list[EmaCommand], anim_type: int, float_type: int, name: str
) -> bytes:
    end_frame = max(frame for *_keys, values in commands for frame, _value in values)
    # The game reads the key after the current one without a bounds check. A command that
    # ends before end_frame crashes the game when playback passes its last key.
    commands = [
        (*head, keys if keys[-1][0] == end_frame else [*keys, (end_frame, keys[-1][1])])
        for *head, keys in commands
    ]
    # The value count (4), name offset (12) and values offset (16) are set below.
    out = bytearray(
        struct.pack(
            "<HHIBBHII",
            end_frame & 0xFFFF,
            len(commands) & 0xFFFF,
            0,
            anim_type,
            0,
            float_type,
            0,
            0,
        )
    )

    command_ptrs_start = len(out)
    out.extend(b"\x00" * (4 * len(commands)))
    values: list[bytes] = []
    value_index_by_bytes: dict[bytes, int] = {}
    value_format = "<e" if float_type == EMA_FLOAT16 else "<f"

    for command_index, (bone_index, parameter, axis, keyframes) in enumerate(commands):
        command_start = len(out)
        struct.pack_into("<I", out, command_ptrs_start + (command_index * 4), command_start)

        int16_for_time = any(frame > 255 for frame, _value in keyframes)
        flags_a = axis & 0x03
        flags_b = INT16_FOR_VALUE_INDEX
        if int16_for_time:
            flags_b |= INT16_FOR_TIME
        flags = (flags_a & 0x0F) | ((flags_b & 0x0F) << 4)

        index_offset_field = command_start + 6
        out += struct.pack(
            "<HBBHH",
            bone_index & 0xFFFF,
            parameter & 0xFF,
            flags & 0xFF,
            len(keyframes) & 0xFFFF,
            0,
        )

        frames = [frame for frame, _value in keyframes]
        if any(frame < 0 or frame > 0xFFFF for frame in frames):
            raise ValueError("EMA export supports keyframes in 0..65535 range.")
        out += struct.pack(f"<{len(frames)}{'H' if int16_for_time else 'B'}", *frames)
        # Every command starts 4-byte aligned, so file alignment is command alignment.
        pad_to(out, 4)

        index_offset = len(out) - command_start
        struct.pack_into("<H", out, index_offset_field, index_offset & 0xFFFF)

        for _frame, value in keyframes:
            packed = struct.pack(value_format, float(value))
            value_index = value_index_by_bytes.get(packed)
            if value_index is None:
                value_index = len(values)
                if value_index > 0xFFFF:
                    raise ValueError("EMA export value table exceeded 65535 unique entries.")
                values.append(packed)
                value_index_by_bytes[packed] = value_index
            # The value index, a padding byte and linear interpolation.
            out += struct.pack("<HBB", value_index & 0xFFFF, 0, 0)

    struct.pack_into("<I", out, 4, len(values))
    struct.pack_into("<I", out, 16, len(out))
    for value in values:
        out.extend(value)
    pad_to(out, 4)

    name_blob = name.encode("utf8", errors="ignore")[:255]
    if name_blob:
        struct.pack_into("<I", out, 12, len(out))
        out.extend(b"\x00" * 10)
        out.extend(struct.pack("<B", len(name_blob)))
        out.extend(name_blob)
        out.extend(b"\x00")

    return bytes(out)


def ean_to_ema_bytes(
    ean_file,
    *,
    version: int,
    i_20: int,
    i_24: int,
    i_28: int,
) -> bytes:
    if not ean_file.skeleton:
        raise ValueError("EAN data has no skeleton; EMA export requires a skeleton.")

    bone_index_by_name = ean_file.skeleton.index_by_name()
    animations_by_index: dict[int, bytes] = {}
    for animation in ean_file.animations:
        commands = _collect_obj_commands(animation, bone_index_by_name)
        if commands:
            animations_by_index[int(animation.index)] = _build_animation_record(
                commands, EMA_ANIM_TYPE_OBJ, EMA_FLOAT16, str(animation.name or animation.index)
            )
    return _build_ema_file_bytes(
        EMA_TYPE_OBJ,
        animations_by_index,
        build_ema_skeleton_bytes(ean_file.skeleton),
        version=version,
        i_20=i_20,
        i_24=i_24,
        i_28=i_28,
    )


def _build_ema_file_bytes(
    ema_type: int,
    animations_by_index: dict[int, bytes],
    skeleton_bytes: bytes,
    *,
    version: int,
    i_20: int = 0,
    i_24: int = 0,
    i_28: int = 0,
) -> bytes:
    if not animations_by_index:
        raise ValueError("No exportable animation data was found.")
    animation_count = max(animations_by_index) + 1
    # The skeleton offset (12) is set below.
    out = bytearray(
        struct.pack(
            "<IHHIIHHIII",
            EMA_SIGNATURE,
            ENDIAN_MARKER,
            32,
            int(version),
            0,
            animation_count & 0xFFFF,
            ema_type,
            int(i_20),
            int(i_24),
            int(i_28),
        )
    )

    animation_ptrs_start = len(out)
    out.extend(b"\x00" * (4 * animation_count))
    for animation_index in range(animation_count):
        animation_blob = animations_by_index.get(animation_index)
        if animation_blob is None:
            continue
        struct.pack_into("<I", out, animation_ptrs_start + (animation_index * 4), len(out))
        out.extend(animation_blob)

    pad_to(out, 16)
    struct.pack_into("<I", out, 12, len(out))
    out.extend(skeleton_bytes)
    return bytes(out)


def export_ema(
    filepath: str,
    arm_obj: bpy.types.Object,
    *,
    add_dummy_rest: bool = False,
) -> tuple[bool, str | None]:
    if not is_armature(arm_obj):
        return False, "Select an armature to export."

    try:
        ean_data, error = build_ean_bytes(arm_obj, add_dummy_rest=add_dummy_rest)
        if ean_data is None:
            return False, error or "Failed to export intermediate EAN data."

        ean_file = read_ean_bytes(ean_data)
        ean_file.skeleton.skeleton_id = get_or_create_skeleton_id(arm_obj)
        props = arm_obj.xv2_armature
        ema_bytes = ean_to_ema_bytes(
            ean_file,
            version=props.ema_version & 0xFFFFFFFF,
            i_20=props.ema_i20 & 0xFFFFFFFF,
            i_24=props.ema_i24 & 0xFFFFFFFF,
            i_28=props.ema_i28 & 0xFFFFFFFF,
        )
        Path(filepath).write_bytes(ema_bytes)
        return True, None
    except (RuntimeError, OSError, ValueError, TypeError) as exc:
        return False, f"Unexpected error while exporting EMA: {exc}"


__all__ = ["ean_to_ema_bytes", "export_ema"]
