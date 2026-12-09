import math
import struct
from collections.abc import Sequence
from pathlib import Path

import bpy
import mathutils

from ...utils.blender_compat import find_action_fcurve, iter_action_fcurves
from ..consts import CAMERA_FOV_AT_SCALE_1, XV2_VERSION
from ..ESK.ESK import ESK_Bone, build_skeleton_bytes, new_skeleton_id
from .EAN import ComponentType, build_ean_file_bytes, pack_animation
from .importer import track_target
from .names import (
    CAMERA_NODE_PREFIX,
    CAMERA_SENSOR_SIZE,
    camera_action_base,
    camera_action_names,
    is_camera_target,
)


def _map_vec_to_xv2(vector: mathutils.Vector) -> tuple[float, float, float]:
    return (vector.x, vector.z, -vector.y)


def _collect_frames_from_action(action: bpy.types.Action, data_paths: Sequence[str]) -> set[int]:
    frames: set[int] = set()
    if action is None:
        return frames
    for fcurve in iter_action_fcurves(action):
        if fcurve.data_path in data_paths:
            frames.update(int(round(point.co.x)) for point in fcurve.keyframe_points)
    return frames


def _eval_scalar(
    action: bpy.types.Action, data_path: str, frame: int, default: float = 0.0, index: int = 0
) -> float:
    if action is None:
        return default
    fcurve = find_action_fcurve(action, data_path, index=index)
    return fcurve.evaluate(frame) if fcurve else default


def _calc_edge_frames(
    keyframes: list[tuple[int, float, float, float, float]], frame_count: int
) -> list[tuple[int, float, float, float, float]]:
    if not keyframes:
        return keyframes
    frames = {keyframe[0] for keyframe in keyframes}
    first = min(frames)
    last = max(frames)
    keyframe_by_frame = {keyframe[0]: keyframe for keyframe in keyframes}

    if 0 not in frames:
        keyframe_by_frame[0] = (0, *keyframe_by_frame[first][1:])
    end_frame = max(frame_count - 1, last)
    if end_frame not in frames:
        keyframe_by_frame[end_frame] = (end_frame, *keyframe_by_frame[last][1:])

    return [keyframe_by_frame[f] for f in sorted(keyframe_by_frame.keys())]


def _write_skeleton_single_node() -> bytes:
    # Camera EANs store 0 in the W values of the position and the scale.
    transform = struct.pack("<12f", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0)
    return build_skeleton_bytes(
        [ESK_Bone("Node", 0, mathutils.Matrix())],
        0,
        new_skeleton_id(),
        alignment=4,
        relative_bytes=transform,
        extra_bytes=b"",
    )


def _active_object(kind: str) -> bpy.types.Object | None:
    obj = bpy.context.object
    return obj if obj and obj.type == kind else None


# Pairs +Name / -Name actions by the shared suffix, sorted by the suffix.
def _legacy_pairs() -> dict[str, tuple[bpy.types.Action, bpy.types.Action]]:
    plus_actions: dict[str, bpy.types.Action] = {}
    minus_actions: dict[str, bpy.types.Action] = {}
    for action in bpy.data.actions:
        if action.name.startswith("+"):
            plus_actions.setdefault(action.name[1:], action)
        elif action.name.startswith("-"):
            minus_actions.setdefault(action.name[1:], action)
    return {
        base: (plus_actions[base], minus_actions[base])
        for base in sorted(plus_actions)
        if base in minus_actions
    }


def _detect_cam_mode(active: bpy.types.Object | None) -> str | None:
    # A file can hold both camera rigs. The action of the active object picks which one exports.
    if active is not None:
        if active.type == "CAMERA":
            action = active.animation_data.action if active.animation_data else None
            if action and action.name.startswith("+"):
                return "legacy"
        elif active.type == "EMPTY" and any(child.type == "CAMERA" for child in active.children):
            return "importer"

    if any(action.name.startswith(CAMERA_NODE_PREFIX) for action in bpy.data.actions):
        return "importer"
    if _legacy_pairs():
        return "legacy"
    return None


CollectedAnimations = tuple[list[bytes], list[str]]


def _swap_action(obj: bpy.types.Object, action: bpy.types.Action | None):
    # Returns the old action. Animation data that this function makes stays, with no action.
    anim_data = obj.animation_data or obj.animation_data_create()
    old_action = anim_data.action
    anim_data.action = action
    return old_action


def _pack_rig(
    cam_obj: bpy.types.Object,
    cam_action: bpy.types.Action | None,
    target_obj: bpy.types.Object | None,
    target_action: bpy.types.Action | None,
    frames: list[int],
    scale_values,
) -> bytes:
    scene = bpy.context.scene
    depsgraph = bpy.context.view_layer.depsgraph
    original_frame = scene.frame_current
    frame_count = max(frames) + 1

    # Assign the actions for now, so the evaluated rig gives the baked motion.
    old_cam_action = _swap_action(cam_obj, cam_action)
    old_target_action = _swap_action(target_obj, target_action) if target_obj else None

    # Positions are relative to the rig, so an unmirrored rig (scale X -1) exports the game values.
    to_rig = cam_obj.parent.matrix_world.inverted() if cam_obj.parent else mathutils.Matrix()
    pos_keyframes: list[tuple[int, float, float, float, float]] = []
    scale_keyframes: list[tuple[int, float, float, float, float]] = []
    target_keyframes: list[tuple[int, float, float, float, float]] = []
    for frame in frames:
        scene.frame_set(frame)
        bpy.context.view_layer.update()

        cam_eval = cam_obj.evaluated_get(depsgraph)
        targ_eval = target_obj.evaluated_get(depsgraph) if target_obj else None
        cam_loc = to_rig @ cam_eval.matrix_world.translation
        pos_keyframes.append((frame, *_map_vec_to_xv2(cam_loc), 1.0))
        roll, fov = scale_values(frame, cam_eval, targ_eval, cam_action, target_action)
        scale_keyframes.append((frame, roll, fov, 0.0, 0.0))
        if targ_eval:
            targ_loc = to_rig @ targ_eval.matrix_world.translation
            target_keyframes.append((frame, *_map_vec_to_xv2(targ_loc), 1.0))

    # Put back the old actions and frame, so the export changes nothing.
    cam_obj.animation_data.action = old_cam_action
    if target_obj:
        target_obj.animation_data.action = old_target_action
    scene.frame_set(original_frame)

    components = [
        (ComponentType.Position, pos_keyframes),
        (ComponentType.Scale, scale_keyframes),
    ]
    if target_keyframes:
        components.append((ComponentType.Rotation, target_keyframes))
    packed = [
        (comp_type, 3, 0, _calc_edge_frames(keyframes, frame_count))
        for comp_type, keyframes in components
    ]
    return pack_animation([(0, packed)], frame_count)


def _collect_importer_rig_animations(
    rig_obj: bpy.types.Object | None,
    bake_visual_keying: bool = True,
) -> CollectedAnimations | None:
    cam_obj = None
    target_obj = None

    if rig_obj:
        for child in rig_obj.children:
            if child.type == "CAMERA":
                cam_obj = child
            elif is_camera_target(child):
                target_obj = child
    if cam_obj is None:
        cam_obj = _active_object("CAMERA")
    if cam_obj is None:
        return None

    if target_obj is None:
        target_obj = track_target(cam_obj)

    # Actions with an EAN index come first in index order, the rest follow by name.
    base_entries = sorted(
        (
            (action.xv2_action.ean_index, base)
            for action in bpy.data.actions
            if (base := camera_action_base(action.name)) is not None
        ),
        key=lambda entry: (entry[0] < 0, entry[0] if entry[0] >= 0 else entry[1]),
    )
    base_names = [base for _index, base in base_entries]
    if not base_names:
        return None

    def scale_values(frame, cam_eval, targ_eval, cam_action, target_action):
        if bake_visual_keying:
            # Read the evaluated rig, so the bake includes the drivers and constraints on roll and
            # FOV.
            roll_rad = targ_eval.rotation_euler[1] if targ_eval else 0.0
            fov_scale = cam_eval.scale[0]
        else:
            default_roll = target_obj.rotation_euler[1] if target_obj else 0.0
            roll_rad = _eval_scalar(target_action, "rotation_euler", frame, default_roll, 1)
            fov_scale = _eval_scalar(cam_action, "scale", frame, cam_obj.scale[0], 0)
        return -roll_rad, math.radians(CAMERA_FOV_AT_SCALE_1 * fov_scale)

    animations_bytes: list[bytes] = []
    for base in base_names:
        cam_name, target_name = camera_action_names(base)
        cam_action = bpy.data.actions.get(cam_name)
        target_action = bpy.data.actions.get(target_name)

        frames = set()
        frames.update(_collect_frames_from_action(cam_action, ("location", "scale")))
        frames.update(_collect_frames_from_action(target_action, ("location", "rotation_euler")))
        if not frames:
            frames.add(0)
        if bake_visual_keying:
            # Sample every frame to keep the constraint and driver motion between sparse keys.
            frames = set(range(min(frames), max(frames) + 1))

        animations_bytes.append(
            _pack_rig(cam_obj, cam_action, target_obj, target_action, sorted(frames), scale_values)
        )

    return animations_bytes, base_names


def _find_legacy_target(
    cam_obj: bpy.types.Object, target_action: bpy.types.Action
) -> bpy.types.Object | None:
    owner = next(
        (
            obj
            for obj in bpy.data.objects
            if obj.animation_data and obj.animation_data.action is target_action
        ),
        None,
    )
    return owner if owner is not None else track_target(cam_obj)


def _collect_legacy_animations() -> CollectedAnimations | None:
    cam_obj = _active_object("CAMERA")
    if cam_obj is None:
        cam_obj = next(
            (obj for obj in bpy.data.objects if obj.type == "CAMERA" and obj.name == "Node"),
            None,
        )
    if cam_obj is None:
        cam_obj = next((obj for obj in bpy.data.objects if obj.type == "CAMERA"), None)
    if cam_obj is None:
        return None

    pairs = _legacy_pairs()
    if not pairs:
        return None

    sensor = getattr(cam_obj.data, "sensor_width", CAMERA_SENSOR_SIZE)

    def scale_values(frame, cam_eval, _targ_eval, cam_action, target_action):
        scale_y = cam_eval.matrix_world.to_scale().y
        fov = 2.0 * math.atan(sensor / (2.0 * scale_y)) if abs(scale_y) > 1e-6 else 0.0
        roll = _eval_scalar(target_action, "rotation_euler", frame, 0.0, index=1)
        # Old rigs flip the roll when the raw camera location Y plus the action location Y is 0 or
        # more.
        if _eval_scalar(cam_action, "location", frame, 0.0, index=1) >= 0:
            roll = -roll
        return roll, fov

    animations_bytes: list[bytes] = []
    for cam_action, target_action in pairs.values():
        target_obj = _find_legacy_target(cam_obj, target_action)

        # The constraint stack makes the motion, so sample every frame of the pair. The control
        # empties keep their own actions, so their constraints still drive the camera.
        frame_count = max(int(cam_action.frame_range[1]), int(target_action.frame_range[1])) + 1
        animations_bytes.append(
            _pack_rig(
                cam_obj,
                cam_action,
                target_obj,
                target_action,
                list(range(frame_count)),
                scale_values,
            )
        )

    return animations_bytes, list(pairs)


def export_cam_ean(
    filepath: str,
    rig_obj: bpy.types.Object | None = None,
    bake_visual_keying: bool = True,
) -> bool:
    if rig_obj is None:
        rig_obj = _active_object("EMPTY")

    mode = _detect_cam_mode(bpy.context.object)
    if mode == "importer":
        collected = _collect_importer_rig_animations(rig_obj, bake_visual_keying)
    elif mode == "legacy":
        collected = _collect_legacy_animations()
    else:
        return False

    if not collected:
        return False
    animations_bytes, names = collected
    data = build_ean_file_bytes(
        version=XV2_VERSION,
        is_camera=True,
        i_17=4,
        skeleton_bytes=_write_skeleton_single_node(),
        animations=dict(enumerate(zip(animations_bytes, names, strict=True))),
        animation_alignment=16,
    )
    Path(filepath).write_bytes(data)
    return True
