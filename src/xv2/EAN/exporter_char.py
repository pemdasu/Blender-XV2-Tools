import re
import struct
import traceback
from collections import defaultdict
from pathlib import Path

import bpy
import mathutils

from ...utils import is_armature, read_cstring
from ...utils.binary import i16, u32
from ...utils.blender_compat import iter_action_fcurves
from ..consts import EAN_SIGNATURE
from ..ESK.ESK import (
    DEFAULT_BONE_EXTRA_BYTES,
    ESK_File,
    build_skeleton_bytes,
    new_skeleton_id,
    read_skeleton,
    rest_scale_matrix,
)
from ..ESK.exporter import build_skeleton_from_armature
from .EAN import ComponentType, build_ean_file_bytes, pack_animation
from .names import build_action_name, split_action_name

COMPONENT_PATHS = {
    "location": ComponentType.Position,
    "rotation_quaternion": ComponentType.Rotation,
    "scale": ComponentType.Scale,
}


def _collect_actions(bone_names: set[str]) -> list[bpy.types.Action]:
    actions: list[bpy.types.Action] = []
    for act in bpy.data.actions:
        for fc in iter_action_fcurves(act):
            if not fc.data_path.startswith('pose.bones["'):
                continue
            if fc.data_path.split('"')[1] in bone_names:
                actions.append(act)
                break
    return actions


# Returns (version, i17, skeleton bytes, skeleton, rest locals), or None.
def _load_source_ean_template(source_path: str) -> tuple | None:
    try:
        if not source_path:
            return None
        source_file = Path(source_path)
        if not source_file.is_file():
            return None

        data = source_file.read_bytes()
        if len(data) < 32 or u32(data, 0) != EAN_SIGNATURE:
            return None

        version = u32(data, 8)
        skeleton_offset, animation_table_offset = struct.unpack_from("<II", data, 20)
        if skeleton_offset <= 0 or animation_table_offset <= skeleton_offset:
            return None
        if animation_table_offset > len(data):
            return None

        bone_count = i16(data, skeleton_offset + 0)
        name_table_offset = u32(data, skeleton_offset + 8) + skeleton_offset
        if bone_count < 0 or name_table_offset + bone_count * 4 > len(data):
            return None
        source_esk = read_skeleton(data, skeleton_offset)
        rest_locals = {bone.name: bone.matrix.copy() for bone in source_esk.bones}

        skeleton_bytes = data[skeleton_offset:animation_table_offset]
        return version, data[17], skeleton_bytes, source_esk, rest_locals
    except (OSError, struct.error, TypeError, ValueError):
        return None


def action_anim_index(action: bpy.types.Action, fallback_idx: int) -> int:
    idx = action.xv2_action.ean_index
    if idx >= 0:
        return idx
    parts = split_action_name(action.name)
    return fallback_idx if parts is None else parts[1]


def _action_sort_key(action: bpy.types.Action) -> tuple:
    idx = action.xv2_action.ean_index
    if idx >= 0:
        return (0, idx, action.name)
    parts = split_action_name(action.name)
    if parts is not None:
        return (1, parts[1], action.name)
    return (2, action.name)


def _patch_skeleton_rest_transforms(
    skeleton_bytes: bytes,
    rest_locals: dict[str, mathutils.Matrix],
) -> bytes:
    try:
        data = bytearray(skeleton_bytes)
        if len(data) < 36:
            return skeleton_bytes

        bone_count = i16(data, 0)
        name_rel = u32(data, 8)
        skin_rel = u32(data, 12)
        if bone_count <= 0:
            return skeleton_bytes
        if name_rel <= 0 or skin_rel <= 0:
            return skeleton_bytes
        if name_rel + bone_count * 4 > len(data):
            return skeleton_bytes
        if skin_rel + bone_count * 48 > len(data):
            return skeleton_bytes

        for bone_index in range(bone_count):
            name_off_rel = u32(data, name_rel + 4 * bone_index)
            if not (0 <= name_off_rel < len(data)):
                continue
            bone_name = read_cstring(data, name_off_rel)
            local_mat = rest_locals.get(bone_name)
            if local_mat is None:
                continue

            t_off = skin_rel + 48 * bone_index
            src_sx, src_sy, src_sz, src_sw = struct.unpack_from("<4f", data, t_off + 32)
            src_scale = (src_sx * src_sw, src_sy * src_sw, src_sz * src_sw)
            if (
                abs(src_scale[0] - 1.0) > 1e-5
                or abs(src_scale[1] - 1.0) > 1e-5
                or abs(src_scale[2] - 1.0) > 1e-5
            ):
                continue

            loc, rot, scale = local_mat.decompose()
            transform = (*loc, 1.0, rot.x, rot.y, rot.z, rot.w, *scale, 1.0)
            struct.pack_into("<12f", data, t_off, *transform)

        return bytes(data)
    except (struct.error, TypeError, ValueError):
        return skeleton_bytes


def _build_animation_bytes(
    action: bpy.types.Action,
    arm_obj: bpy.types.Object,
    esk: ESK_File,
    rest_locals: dict[str, mathutils.Matrix],
    depsgraph: bpy.types.Depsgraph,
    add_dummy_rest: bool = False,
    bake_visual_keying: bool = True,
) -> bytes:
    scene = bpy.context.scene
    original_frame = scene.frame_current

    frames_by_bone: dict[str, dict[ComponentType, set[int]]] = defaultdict(
        lambda: {comp_type: set() for comp_type in COMPONENT_PATHS.values()}
    )
    global_frames: set[int] = set()
    esk_bone_names = {bone.name for bone in esk.bones if bone.index != 0}
    action_paths: set[str] = set()
    keyed_bones: set[str] = set()

    for fc in iter_action_fcurves(action):
        action_paths.add(fc.data_path)
        if not fc.data_path.startswith('pose.bones["'):
            continue
        bone_name = fc.data_path.split('"')[1]
        keyed_bones.add(bone_name)
        if bone_name not in esk_bone_names:
            continue
        target = COMPONENT_PATHS.get(fc.data_path.rsplit(".", 1)[-1])
        if target is None:
            continue
        frames = {int(round(pt.co.x)) for pt in fc.keyframe_points}
        frames_by_bone[bone_name][target].update(frames)
        global_frames.update(frames)

    # A constrained or IK bone moves only through pose.bones[*].matrix. So sample every frame of the
    # action to bake that motion and eased curves.
    visual_bones: set[str] = set()
    if bake_visual_keying:
        drivers = arm_obj.animation_data.drivers if arm_obj.animation_data else ()
        # A switch driver reads one channel, like location[0]. Action F-curves have no index.
        driver_inputs = {
            fc.data_path: [
                re.sub(r"\[\d+\]$", "", target.data_path)
                for variable in fc.driver.variables
                for target in variable.targets
            ]
            for fc in drivers
        }
        identity = mathutils.Matrix()

        def influence_animated(constraint) -> bool:
            path = constraint.path_from_id("influence")
            inputs = driver_inputs.get(path, ())
            return path in action_paths or any(source in action_paths for source in inputs)

        # A constraint at influence 0 does nothing unless the action animates its influence or
        # the switch that drives it. Skipping it keeps FK actions sparse.
        def moves_bone(constraint) -> bool:
            if constraint.mute:
                return False
            if constraint.influence <= 0 and not influence_animated(constraint):
                return False
            # An unkeyed control at rest adds no local rotation.
            if (
                constraint.type == "COPY_ROTATION"
                and constraint.mix_mode == "ADD"
                and constraint.owner_space == constraint.target_space == "LOCAL"
            ):
                control = arm_obj.pose.bones.get(constraint.subtarget)
                return (
                    control is None
                    or control.matrix_basis != identity
                    or constraint.subtarget in keyed_bones
                )
            return True

        constrained_bones = {
            pbone.name
            for pbone in arm_obj.pose.bones
            if pbone.name in esk_bone_names and any(map(moves_bone, pbone.constraints))
        }
        export_bones = set(frames_by_bone.keys()) | constrained_bones
        if export_bones:
            key_frames = set(global_frames)
            curve_range = getattr(action, "curve_frame_range", None) or action.frame_range
            range_start = int(round(curve_range[0]))
            range_end = int(round(curve_range[1]))
            if key_frames:
                range_start = min(range_start, min(key_frames))
                range_end = max(range_end, max(key_frames))
            range_start = max(0, range_start)
            range_end = max(range_end, range_start)
            dense_frames = set(range(range_start, range_end + 1))
            for bone_name in export_bones:
                frames_by_bone[bone_name] = {
                    comp_type: set(dense_frames) for comp_type in COMPONENT_PATHS.values()
                }
            global_frames.update(dense_frames)
            visual_bones = export_bones

    dummy_bones: set[str] = set()
    if add_dummy_rest:
        for bone in esk.bones:
            if bone.index == 0:
                continue
            bone_frames = frames_by_bone[bone.name]
            if any(bone_frames.values()):
                continue
            dummy_bones.add(bone.name)
            for frames in bone_frames.values():
                frames.add(0)
            global_frames.add(0)

    if not global_frames:
        return b""

    frame_count = max(global_frames) + 1

    # Group the bones by frame, so frame_set runs once for each frame.
    frames_to_bones: dict[int, list[str]] = defaultdict(list)
    sample_frames_by_bone: dict[str, set[int]] = {}
    for bone_name, comp_frames in frames_by_bone.items():
        sample_frames = set().union(*comp_frames.values())
        if not sample_frames:
            continue
        sample_frames_by_bone[bone_name] = sample_frames
        if bone_name in dummy_bones:
            continue
        for f in sample_frames:
            frames_to_bones[f].append(bone_name)

    samples: dict[
        str, dict[int, tuple[mathutils.Vector, mathutils.Quaternion, mathutils.Vector]]
    ] = defaultdict(dict)
    # Game local = parent rest scale^-1 @ Blender local @ own rest scale.
    rest_scale_fix: dict[str, tuple[mathutils.Matrix, mathutils.Matrix]] = {}
    for bone in arm_obj.data.bones:
        parent_scale = rest_scale_matrix(bone.parent)
        own_scale = rest_scale_matrix(bone)
        if parent_scale is not None or own_scale is not None:
            rest_scale_fix[bone.name] = (
                parent_scale.inverted_safe() if parent_scale else mathutils.Matrix.Identity(4),
                own_scale or mathutils.Matrix.Identity(4),
            )
    for frame in sorted(frames_to_bones.keys()):
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        arm_eval = arm_obj.evaluated_get(depsgraph)
        for bone_name in frames_to_bones[frame]:
            pbone = arm_eval.pose.bones.get(bone_name)
            if pbone is None:
                continue
            if bone_name in visual_bones:
                # The visual transform relative to the parent pose, with constraints and IK.
                parent = pbone.parent
                parent_mat = parent.matrix if parent else mathutils.Matrix.Identity(4)
                baked_local = parent_mat.inverted_safe() @ pbone.matrix
            else:
                delta = mathutils.Matrix.LocRotScale(
                    pbone.location.copy(),
                    pbone.rotation_quaternion.copy(),
                    pbone.scale.copy(),
                )
                rest_local = rest_locals.get(bone_name, mathutils.Matrix.Identity(4))
                baked_local = rest_local @ delta
            fix = rest_scale_fix.get(bone_name)
            if fix is not None:
                baked_local = fix[0] @ baked_local @ fix[1]
            loc, rot, scl = baked_local.decompose()
            samples[bone_name][frame] = (loc, rot, scl)

    for bone_name in dummy_bones:
        rest_local = rest_locals.get(bone_name, mathutils.Matrix.Identity(4))
        samples[bone_name][0] = rest_local.decompose()

    nodes = []
    for bone in esk.bones:
        if bone.index == 0:
            continue  # skip the dummy root
        if arm_obj.pose.bones.get(bone.name) is None:
            continue
        if not sample_frames_by_bone.get(bone.name):
            continue
        pad_last = bone.name not in dummy_bones
        comps = [
            (comp_type, 7, 0, _component_keyframes(samples[bone.name], comp_type, frames))
            for comp_type, frames in frames_by_bone[bone.name].items()
            if frames
        ]
        for _comp_type, _i01, _i02, keyframes in comps:
            if keyframes[0][0] != 0:
                keyframes.insert(0, (0, *keyframes[0][1:]))
            if pad_last and keyframes[-1][0] != frame_count - 1:
                keyframes.append((frame_count - 1, *keyframes[-1][1:]))
        if comps:
            nodes.append((bone.index, comps))

    scene.frame_set(original_frame)

    if not nodes:
        return b""
    return pack_animation(nodes, frame_count, end_padding=12)


def _component_keyframes(bone_samples, comp_type: ComponentType, frames: set[int]) -> list[tuple]:
    keyframes = []
    for frame in sorted(frames):
        loc, rot, scl = bone_samples[frame]
        if comp_type == ComponentType.Rotation:
            keyframes.append((frame, rot.x, rot.y, rot.z, rot.w))
        else:
            vector = loc if comp_type == ComponentType.Position else scl
            keyframes.append((frame, vector.x, vector.y, vector.z, 1.0))
    return keyframes


def build_ean_bytes(
    arm_obj: bpy.types.Object,
    add_dummy_rest: bool = False,
    bake_visual_keying: bool = True,
) -> tuple[bytes | None, str | None]:
    if not is_armature(arm_obj):
        return None, "Select an armature to export."

    original_action = None
    restore_action = False

    try:
        esk = build_skeleton_from_armature(arm_obj)
        rest_locals = {bone.name: bone.matrix for bone in esk.bones[1:]}
        props = arm_obj.xv2_armature
        header_version = props.ean_version & 0xFFFFFFFF
        header_i17 = props.ean_i17
        source_template = _load_source_ean_template(props.ean_template_path.strip())
        if source_template:
            (
                header_version,
                header_i17,
                skeleton_bytes,
                source_esk,
                source_rest_locals,
            ) = source_template
            if source_esk.bones:
                esk = source_esk
            rest_locals = {**source_rest_locals, **rest_locals}
        else:
            skeleton_bytes = build_skeleton_bytes(
                esk.bones,
                0,
                new_skeleton_id(),
                alignment=4,
                extra_bytes=DEFAULT_BONE_EXTRA_BYTES * len(esk.bones),
            )
        skeleton_bytes = _patch_skeleton_rest_transforms(
            skeleton_bytes,
            rest_locals,
        )
        actual_bone_names = {b.name for b in esk.bones if b.index != 0}

        collected_actions = _collect_actions(actual_bone_names | set(arm_obj.data.bones.keys()))
        actions = [act for act in collected_actions if split_action_name(act.name)]
        if not collected_actions:
            return None, f"No actions with pose bone keyframes found on armature {arm_obj.name}."
        if not actions:
            arm_name = arm_obj.name or "Armature"
            example_name = build_action_name(arm_name, 0, "Idle")
            return None, (
                f"Actions must be named '<prefix>|<index>|<label>' (e.g. {example_name})."
            )
        armature_prefixed_actions = [a for a in actions if a.name.startswith(f"{arm_obj.name}|")]
        if armature_prefixed_actions:
            actions = armature_prefixed_actions

        if arm_obj.animation_data is None:
            arm_obj.animation_data_create()
        original_action = arm_obj.animation_data.action
        restore_action = True

        animations_by_index: dict[int, tuple[bytes, str]] = {}
        max_index = -1
        for fallback_idx, act in enumerate(sorted(actions, key=_action_sort_key)):
            anim_index = action_anim_index(act, fallback_idx)
            anim_label = split_action_name(act.name)[2]

            arm_obj.animation_data.action = act
            bpy.context.view_layer.update()

            anim_bytes = _build_animation_bytes(
                act,
                arm_obj,
                esk,
                rest_locals,
                bpy.context.view_layer.depsgraph,
                add_dummy_rest=add_dummy_rest,
                bake_visual_keying=bake_visual_keying,
            )
            if not anim_bytes:
                continue
            animations_by_index[anim_index] = (anim_bytes, anim_label)
            max_index = max(max_index, anim_index)

        if max_index < 0:
            return (
                None,
                "Animations were found but none had exportable keyframes on pose bones "
                "(location/rotation/scale).",
            )

        ean_bytes = build_ean_file_bytes(
            version=header_version,
            is_camera=False,
            i_17=header_i17 & 0xFF,
            skeleton_bytes=skeleton_bytes,
            animations=animations_by_index,
            animation_alignment=16,
        )
        return ean_bytes, None
    except (RuntimeError, OSError, ValueError, TypeError, struct.error) as exc:
        traceback.print_exc()
        return None, f"Unexpected error while exporting: {exc}"
    finally:
        if restore_action and getattr(arm_obj, "animation_data", None):
            arm_obj.animation_data.action = original_action


def export_ean(
    filepath: str,
    arm_obj: bpy.types.Object,
    add_dummy_rest: bool = False,
    bake_visual_keying: bool = True,
) -> tuple[bool, str | None]:
    data, error = build_ean_bytes(arm_obj, add_dummy_rest, bake_visual_keying)
    if data is None:
        return False, error
    try:
        Path(filepath).write_bytes(data)
    except OSError as exc:
        return False, f"Unexpected error while exporting: {exc}"
    return True, None
