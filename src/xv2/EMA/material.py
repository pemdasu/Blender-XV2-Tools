from __future__ import annotations

import re
import struct
from collections.abc import Callable
from pathlib import Path

import bpy

from ...utils.blender_compat import ensure_action_fcurve, iter_action_fcurves
from ..consts import EMA_ANIM_TYPE_MAT, EMA_MAT_FLOAT32, EMA_TYPE_MAT, INTERP_LINEAR, XV2_VERSION
from ..EMD.material_sync import PARAM_GROUP_NODES
from ..EMM.exporter import emm_material_order
from .EMA import EMACommand, _evaluate_command, parse_ema
from .exporter import EmaCommand, _build_animation_record, _build_ema_file_bytes

MAT_ANIMATION_NAME = "MATERIAL_ANIMATION"
_SOCKET_PATH = re.compile(
    r'nodes\["(?P<node>[^"]+)"\]\.inputs\[(?P<key>\d+|"[^"]+")\]\.default_value'
)
# mat.ema parameters 0-3 are MatCol0-3 (RGBA) and 4-5 are TexScrl0-1 (UV).
_SOCKET_BY_COMMAND = {
    **{(p, c): f"MatCol{p}{axis}" for p in range(4) for c, axis in enumerate("RGBA")},
    **{(4 + p, c): f"TexScrl{p}{axis}" for p in range(2) for c, axis in enumerate("UV")},
}
_COMMAND_BY_SOCKET = {socket: command for command, socket in _SOCKET_BY_COMMAND.items()}


def material_key(mat: bpy.types.Material) -> str:
    return mat.xv2_material.emm_name or mat.name


def _find_socket_node(mat: bpy.types.Material, socket: str) -> str | None:
    nodes = mat.node_tree.nodes
    for node_name in PARAM_GROUP_NODES:
        node = nodes.get(node_name)
        if node is not None and socket in node.inputs:
            return node_name
    return None


def _command_points(command: EMACommand) -> list[tuple[int, float]]:
    keys = command.keyframes
    if all(key.interpolation == INTERP_LINEAR for key in keys):
        return [(key.time, key.value) for key in keys]
    # The import bakes bezier keys on each frame, because their control point convention is unknown.
    return [
        (frame, _evaluate_command(command, frame, keys[0].value))
        for frame in range(keys[0].time, keys[-1].time + 1)
    ]


def _write_fcurve(fcurve: bpy.types.FCurve, command: EMACommand) -> None:
    points = _command_points(command)
    fcurve.keyframe_points.clear()
    fcurve.keyframe_points.add(len(points))
    interpolation = "CONSTANT" if command.no_interpolation else "LINEAR"
    for point, (frame, value) in zip(fcurve.keyframe_points, points, strict=True):
        point.co = (float(frame), float(value))
        point.interpolation = interpolation
    fcurve.update()


def import_mat_ema(
    path: str,
    materials: list[bpy.types.Material],
    animation_index: int,
    warn: Callable[[str], None],
) -> int:
    # EMA frame N lands on Blender frame N.
    ema_file = parse_ema(path)
    if ema_file.ema_type != EMA_TYPE_MAT:
        raise ValueError(f"Expected a material EMA (type {EMA_TYPE_MAT}), got {ema_file.ema_type}.")
    materials_by_key: dict[str, list[bpy.types.Material]] = {}
    for mat in materials:
        if mat.node_tree is not None:
            materials_by_key.setdefault(material_key(mat).lower(), []).append(mat)

    stem = Path(path).name.split(".")[0]
    active_actions: dict[bpy.types.Material, bpy.types.Action] = {}
    for animation in ema_file.animations:
        for node in animation.nodes:
            matches = materials_by_key.get(node.bone_name.lower())
            if not matches:
                warn(f"No selected material is named '{node.bone_name}'.")
                continue
            for mat in matches:
                key = material_key(mat)
                action = bpy.data.actions.new(f"{stem}_{animation.index}_{key}")
                action.use_fake_user = True
                action_props = action.xv2_action
                action_props.ema_index = animation.index
                action_props.ema_name = animation.name
                action_props.ema_material = key
                action_props.ema_version = ema_file.version
                tree = mat.node_tree
                # Assigning first gives the action a slot for this node tree.
                (tree.animation_data or tree.animation_data_create()).action = action
                for command in node.commands:
                    socket = _SOCKET_BY_COMMAND.get((command.parameter, command.component))
                    node_name = _find_socket_node(mat, socket) if socket else None
                    if node_name is None:
                        warn(
                            f"'{mat.name}' has no socket for parameter {command.parameter} "
                            f"component {command.component}."
                        )
                        continue
                    data_path = f'nodes["{node_name}"].inputs["{socket}"].default_value'
                    _write_fcurve(ensure_action_fcurve(action, tree, data_path), command)
                if animation.index == animation_index or mat not in active_actions:
                    active_actions[mat] = action

    for mat, action in active_actions.items():
        mat.node_tree.animation_data.action = action
    return len(active_actions)


def _fcurve_points(fcurve: bpy.types.FCurve) -> list[tuple[int, float]]:
    points = fcurve.keyframe_points
    frames = [point.co[0] for point in points]
    if any(frame < 0 for frame in frames):
        raise ValueError(f"'{fcurve.data_path}' has keys before frame 0.")
    exact = all(
        point.interpolation == "LINEAR" and point.co[0] == round(point.co[0]) for point in points
    )
    if exact:
        return [(round(point.co[0]), float(point.co[1])) for point in points]
    first, last = round(min(frames)), round(max(frames))
    return [(frame, float(fcurve.evaluate(frame))) for frame in range(first, last + 1)]


def _fcurve_socket(mat: bpy.types.Material, data_path: str) -> str | None:
    match = _SOCKET_PATH.fullmatch(data_path)
    node = mat.node_tree.nodes.get(match["node"]) if match else None
    if node is None:
        return None
    key = match["key"]
    if key.startswith('"'):
        socket = node.inputs.get(key.strip('"'))
    else:
        socket = node.inputs[int(key)] if int(key) < len(node.inputs) else None
    if socket is None or socket.name not in _COMMAND_BY_SOCKET:
        return None
    return socket.name


def _material_actions(mat: bpy.types.Material) -> set[bpy.types.Action]:
    key = material_key(mat)
    actions = {action for action in bpy.data.actions if action.xv2_action.ema_material == key}
    anim_data = mat.node_tree.animation_data if mat.node_tree else None
    if anim_data is not None and anim_data.action is not None:
        actions.add(anim_data.action)
    return actions


def _build_mat_skeleton_bytes(names: list[str]) -> bytes:
    bone_count = len(names)
    bones_offset = 64
    names_offset = bones_offset + 80 * bone_count
    out = bytearray(names_offset)
    struct.pack_into("<HHIII", out, 0, bone_count, 0, 0, bones_offset, names_offset)
    # Game files set this flag on the first bone only and leave every other field zero.
    struct.pack_into("<H", out, bones_offset + 10, 1)
    out.extend(b"\x00" * (4 * bone_count))
    for index, name in enumerate(names):
        struct.pack_into("<I", out, names_offset + 4 * index, len(out))
        out.extend(name.encode("utf8") + b"\x00")
    return bytes(out)


def export_mat_ema(filepath: str, materials: list[bpy.types.Material]) -> tuple[bool, str | None]:
    try:
        # The game matches mat.ema skeleton bones to EMM materials by index, not by name. So the
        # skeleton lists every material in EMM order.
        ordered = emm_material_order(materials)
        bone_index_by_name = {material_key(mat): index for index, mat in enumerate(ordered)}
        commands_by_index: dict[int, list[EmaCommand]] = {}
        anim_names: dict[int, str] = {}
        version = XV2_VERSION
        for mat in ordered:
            key = material_key(mat)
            for action in _material_actions(mat):
                action_props = action.xv2_action
                index = action_props.ema_index
                anim_names.setdefault(index, action_props.ema_name or MAT_ANIMATION_NAME)
                version = action_props.ema_version or version
                for fcurve in iter_action_fcurves(action):
                    socket = _fcurve_socket(mat, fcurve.data_path)
                    if socket is None:
                        raise ValueError(
                            f"'{action.name}' animates '{fcurve.data_path}', "
                            "which a mat.ema cannot store."
                        )
                    if not fcurve.keyframe_points:
                        continue
                    bone_index = bone_index_by_name[key]
                    parameter, component = _COMMAND_BY_SOCKET[socket]
                    commands_by_index.setdefault(index, []).append(
                        (bone_index, parameter, component, _fcurve_points(fcurve))
                    )

        if not commands_by_index:
            raise ValueError("No material has keys on a MatCol or TexScrl socket.")
        animations = {
            index: _build_animation_record(
                commands, EMA_ANIM_TYPE_MAT, EMA_MAT_FLOAT32, anim_names[index]
            )
            for index, commands in commands_by_index.items()
        }
        data = _build_ema_file_bytes(
            EMA_TYPE_MAT,
            animations,
            _build_mat_skeleton_bytes(list(bone_index_by_name)),
            version=version,
        )
        Path(filepath).write_bytes(data)
        return True, None
    except (RuntimeError, OSError, ValueError, TypeError) as exc:
        return False, f"Failed to export mat.ema: {exc}"


__all__ = ["export_mat_ema", "import_mat_ema", "material_key"]
