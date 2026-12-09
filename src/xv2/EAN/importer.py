import contextlib
import math
import os

import bpy
import mathutils

from ...utils import is_armature, new_empty
from ...utils.blender_warnings import warn_on_error
from ..consts import CAMERA_FOV_AT_SCALE_1
from ..ESK import build_armature, esk_armature_name, link_scd_armatures, orient_armature
from ..ESK.ESK import rest_scale_matrix
from ..ESK.rig import SWITCHES, is_rig_bone, switch_bone
from ..props import to_s32
from .EAN import ComponentType, EANAnimation, EANFile, EANNode, read_ean
from .names import (
    CAMERA_SENSOR_SIZE,
    CAMERA_TARGET_NAME,
    build_action_name,
    camera_action_names,
)


def _find_cam_node(anim: EANAnimation) -> EANNode | None:
    for node in anim.nodes:
        if node.bone_name.lower() == "node":
            return node
    return anim.nodes[0] if anim.nodes else None


def _find_target_node(anim: EANAnimation, cam_node: EANNode | None) -> EANNode | None:
    others = [node for node in anim.nodes if node is not cam_node]
    for node in others:
        if node.bone_name.lower() == CAMERA_TARGET_NAME.lower():
            return node
    return others[0] if others else cam_node


def _map_vec(x: float, y: float, z: float) -> tuple[float, float, float]:
    return (x, -z, y)


def _get_component(node: EANNode, comp_type: ComponentType):
    return next((comp for comp in node.components if comp.type == comp_type), None)


def _get_armature(
    ean: EANFile,
    target_armature: bpy.types.Object | None,
    transform_ref: bpy.types.Object | None = None,
    preserve_bone_axes: bool = False,
) -> bpy.types.Object:
    if is_armature(target_armature):
        return target_armature

    arm_name = esk_armature_name(ean.skeleton)
    armature_obj = build_armature(
        ean.skeleton,
        armature_name=arm_name,
        preserve_bone_axes=preserve_bone_axes,
    )
    armature_obj.xv2_armature.skeleton_id = str(int(ean.skeleton.skeleton_id))
    armature_obj.xv2_armature.skeleton_flag = ean.skeleton.skeleton_flag
    if transform_ref:
        armature_obj.matrix_world = transform_ref.matrix_world.copy()
    else:
        orient_armature(armature_obj)
    armature_obj.data.display_type = "STICK"
    return armature_obj


def _interp_component(
    comp, frame: int, default_vals: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    if comp is None or not comp.keyframes:
        return default_vals

    keyframes = sorted(comp.keyframes, key=lambda k: k.frame_index)
    prev = None
    nxt = None
    for keyframe in keyframes:
        if keyframe.frame_index == frame:
            return (keyframe.x, keyframe.y, keyframe.z, keyframe.w)
        if keyframe.frame_index < frame:
            prev = keyframe
        if keyframe.frame_index > frame:
            nxt = keyframe
            break

    if prev is None:
        prev_vals = default_vals
        prev_frame = frame - 1
    else:
        prev_vals = (prev.x, prev.y, prev.z, prev.w)
        prev_frame = prev.frame_index

    if nxt is None:
        next_vals = default_vals
        next_frame = frame + 1
    else:
        next_vals = (nxt.x, nxt.y, nxt.z, nxt.w)
        next_frame = nxt.frame_index

    if next_frame == prev_frame:
        return prev_vals

    factor = (frame - prev_frame) / float(next_frame - prev_frame)
    return tuple(prev_vals[i] + (next_vals[i] - prev_vals[i]) * factor for i in range(4))


def _prep_action(obj: bpy.types.Object, action_name: str) -> bpy.types.Action:
    obj.animation_data_create()
    action = bpy.data.actions.new(action_name)
    obj.animation_data.action = action
    action.use_fake_user = True
    return action


def _apply_camera_keyframes(camera: bpy.types.Object, anim: EANAnimation, action_name: str):
    node = _find_cam_node(anim)
    if node is None:
        return

    _prep_action(camera, action_name).xv2_action.ean_index = anim.index

    pos_comp = _get_component(node, ComponentType.Position)
    scale_comp = _get_component(node, ComponentType.Scale)

    camera.rotation_mode = "XYZ"

    if pos_comp:
        for keyframe in pos_comp.keyframes:
            camera.location = _map_vec(keyframe.x, keyframe.y, keyframe.z)
            camera.keyframe_insert(data_path="location", frame=keyframe.frame_index)

    if scale_comp:
        for keyframe in scale_comp.keyframes:
            fov_scale = math.degrees(keyframe.y) / CAMERA_FOV_AT_SCALE_1
            camera.scale = (fov_scale, fov_scale, fov_scale)
            camera.keyframe_insert(data_path="scale", frame=keyframe.frame_index)


def _apply_target_keyframes(target: bpy.types.Object, anim: EANAnimation, action_name: str):
    cam_node = _find_cam_node(anim)
    node = _find_target_node(anim, cam_node)
    if node is None:
        return

    _prep_action(target, action_name).xv2_action.ean_index = anim.index
    target.rotation_mode = "XYZ"

    comp = _get_component(node, ComponentType.Rotation) or _get_component(
        node, ComponentType.Position
    )
    if comp:
        for keyframe in comp.keyframes:
            target.location = _map_vec(keyframe.x, keyframe.y, keyframe.z)
            target.keyframe_insert(data_path="location", frame=keyframe.frame_index)

    # EAN keeps the roll on the camera node. In Blender the target rotation rolls the view.
    roll_comp = _get_component(cam_node, ComponentType.Scale) if cam_node else None
    if roll_comp:
        for keyframe in roll_comp.keyframes:
            target.rotation_euler[1] = -keyframe.x
            target.keyframe_insert(data_path="rotation_euler", index=1, frame=keyframe.frame_index)


def create_camera_rig() -> tuple[bpy.types.Object, bpy.types.Object, bpy.types.Object]:
    collection = bpy.context.collection
    rig = new_empty(collection, "CameraRig", 0.01)
    target = new_empty(collection, CAMERA_TARGET_NAME, 0.25, rig)

    cam_data = bpy.data.cameras.new("Node")
    cam_obj = bpy.data.objects.new("Node", cam_data)
    cam_data.sensor_fit = "VERTICAL"
    cam_data.sensor_width = CAMERA_SENSOR_SIZE
    cam_data.sensor_height = CAMERA_SENSOR_SIZE
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.parent = rig

    track = cam_obj.constraints.new(type="TRACK_TO")
    track.target = target
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"
    track.use_target_z = True

    # The track constraint uses the target Z axis as up, so rotating the target on Y rolls the view.
    add_fov_driver(cam_obj)
    return rig, target, cam_obj


def track_target(cam_obj: bpy.types.Object) -> bpy.types.Object | None:
    return next(
        (con.target for con in cam_obj.constraints if con.type == "TRACK_TO" and con.target),
        None,
    )


def add_fov_driver(cam_obj: bpy.types.Object) -> None:
    cam_data = cam_obj.data
    cam_data.driver_remove("lens")
    lens_driver = cam_data.driver_add("lens").driver
    lens_driver.type = "SCRIPTED"
    lens_driver.expression = (
        f"(sensor*0.5)/tan(max(1e-6, radians({CAMERA_FOV_AT_SCALE_1}*scale)*0.5))"
    )
    var_scale = lens_driver.variables.new()
    var_scale.name = "scale"
    var_scale.targets[0].id_type = "OBJECT"
    var_scale.targets[0].id = cam_obj
    var_scale.targets[0].data_path = "scale[0]"
    var_sensor = lens_driver.variables.new()
    var_sensor.name = "sensor"
    var_sensor.targets[0].id_type = "CAMERA"
    var_sensor.targets[0].id = cam_data
    var_sensor.targets[0].data_path = "sensor_height"


def import_cam_ean(path: str, unmirror: bool = False) -> list[bpy.types.Object]:
    ean: EANFile = read_ean(path)
    if not ean.is_camera:
        return []

    rig, target, cam_obj = create_camera_rig()
    if unmirror:
        # Track To rebuilds an unmirrored camera rotation, so only the positions flip.
        rig.scale.x = -1.0
    for anim in ean.animations:
        node_name, target_name = camera_action_names(anim.name)
        _apply_camera_keyframes(cam_obj, anim, node_name)
        _apply_target_keyframes(target, anim, target_name)
    return [rig, target, cam_obj]


def import_ean_animations(
    path: str,
    target_armature: bpy.types.Object | None = None,
    replace_armature: bool = False,
    preserve_bone_axes: bool = False,
    pose_assets: bool = False,
) -> bpy.types.Object | None:
    ean: EANFile = read_ean(path)
    return import_ean_data(
        ean,
        source_path=path,
        target_armature=target_armature,
        replace_armature=replace_armature,
        preserve_bone_axes=preserve_bone_axes,
        pose_assets=pose_assets,
    )


def import_ean_data(
    ean: EANFile,
    *,
    source_path: str,
    target_armature: bpy.types.Object | None = None,
    replace_armature: bool = False,
    preserve_bone_axes: bool = False,
    pose_assets: bool = False,
) -> bpy.types.Object | None:
    if ean.is_camera:
        import_cam_ean(source_path)
        return None

    def _relink_armature(old_arm: bpy.types.Object, new_arm: bpy.types.Object) -> None:
        for coll in getattr(old_arm, "users_collection", []):
            if new_arm.name not in {obj.name for obj in coll.objects}:
                coll.objects.link(new_arm)

        new_arm.parent = old_arm.parent
        new_arm.matrix_parent_inverse = old_arm.matrix_parent_inverse.copy()

        for child in list(old_arm.children):
            child.parent = new_arm

        for obj in bpy.data.objects:
            for mod in obj.modifiers:
                if mod.type == "ARMATURE" and getattr(mod, "object", None) is old_arm:
                    mod.object = new_arm
            for constraint in obj.constraints:
                if getattr(constraint, "target", None) is old_arm:
                    constraint.target = new_arm

    old_arm = target_armature if replace_armature else None
    ean_arm_name = esk_armature_name(ean.skeleton)

    arm_obj = _get_armature(
        ean,
        None if replace_armature else target_armature,
        transform_ref=target_armature if replace_armature else None,
        preserve_bone_axes=preserve_bone_axes,
    )

    if replace_armature and old_arm:
        scd_sources = [
            obj
            for obj in bpy.data.objects
            if obj.type == "ARMATURE" and obj.xv2_armature.scd_target == old_arm
        ]
        arm_data = old_arm.data
        arm_obj.name = ean_arm_name
        arm_obj.data.name = ean_arm_name
        _relink_armature(old_arm, arm_obj)
        for scd_arm in scd_sources:
            with warn_on_error(
                "Could not relink an SCD armature after replacing the EAN armature",
                AttributeError,
                RuntimeError,
            ):
                link_scd_armatures(scd_arm, arm_obj)
        with contextlib.suppress(RuntimeError):
            bpy.data.objects.remove(old_arm, do_unlink=True)
        if arm_data and arm_data.users == 0:
            with contextlib.suppress(RuntimeError):
                bpy.data.armatures.remove(arm_data, do_unlink=True)

    props = arm_obj.xv2_armature
    if not props.is_property_set("skeleton_flag"):
        props.skeleton_flag = 0
    props.ean_template_path = os.path.abspath(source_path)
    props.ean_version = to_s32(ean.i_08)
    props.ean_i17 = ean.i_17

    action_prefix = arm_obj.name or ean_arm_name
    for anim in sorted(ean.animations, key=lambda a: a.index):
        anim_base = anim.name or f"Anim_{anim.index}"
        action_name = build_action_name(action_prefix, anim.index, anim_base)
        action = _prep_action(arm_obj, action_name)

        anim_frames: set[int] = set()
        keyed_bones: set[str] = set()

        for node in anim.nodes:
            pose_bone = arm_obj.pose.bones.get(node.bone_name)
            if pose_bone is None:
                continue
            keyed_bones.add(node.bone_name)

            pos_comp = _get_component(node, ComponentType.Position)
            rot_comp = _get_component(node, ComponentType.Rotation)
            scale_comp = _get_component(node, ComponentType.Scale)

            frames: set[int] = {0}
            for comp in (pos_comp, rot_comp, scale_comp):
                if comp:
                    frames.update(keyframe.frame_index for keyframe in comp.keyframes)

            bone = pose_bone.bone
            if bone.parent is not None:
                arm_rest = bone.parent.matrix_local.inverted_safe() @ bone.matrix_local
            else:
                arm_rest = bone.matrix_local.copy()
            rest_loc, rest_rot, _rest_scale = arm_rest.decompose()
            default_pos = (rest_loc.x, rest_loc.y, rest_loc.z, 1.0)
            default_rot = (rest_rot.x, rest_rot.y, rest_rot.z, rest_rot.w)
            default_scale = (1.0, 1.0, 1.0, 1.0)

            rest_inv = mathutils.Matrix.LocRotScale(
                rest_loc, rest_rot, mathutils.Vector((1.0, 1.0, 1.0))
            ).inverted_safe()

            pose_bone.rotation_mode = "QUATERNION"
            parent_rest_scale = rest_scale_matrix(bone.parent)
            own_rest_scale = rest_scale_matrix(bone)

            for frame in sorted(frames):
                anim_frames.add(frame)
                pos_vals = _interp_component(pos_comp, frame, default_pos)
                rot_vals = _interp_component(rot_comp, frame, default_rot)
                scale_vals = _interp_component(scale_comp, frame, default_scale)

                baked_local = mathutils.Matrix.LocRotScale(
                    mathutils.Vector(pos_vals[:3]),
                    mathutils.Quaternion((rot_vals[3], rot_vals[0], rot_vals[1], rot_vals[2])),
                    mathutils.Vector(scale_vals[:3]),
                )

                # The game skins with its scaled rest pose.
                # Blender skins with the unscaled rest pose.
                if parent_rest_scale is not None:
                    baked_local = parent_rest_scale @ baked_local
                if own_rest_scale is not None:
                    baked_local = baked_local @ own_rest_scale.inverted_safe()

                delta = rest_inv @ baked_local

                loc, quat, scl = delta.decompose()

                pose_bone.location = loc
                pose_bone.keyframe_insert(data_path="location", frame=frame)
                pose_bone.rotation_quaternion = quat
                pose_bone.keyframe_insert(data_path="rotation_quaternion", frame=frame)
                pose_bone.scale = scl
                pose_bone.keyframe_insert(data_path="scale", frame=frame)

        if pose_assets and anim_frames == {0}:
            # A pose asset keys only the bones it moves, so the other bones keep their pose.
            action.asset_mark()
            # fce.ean and fce.lip.ean use the same pose names. The tag shows the source file.
            action.asset_data.tags.new(os.path.basename(source_path))
        elif anim_frames:
            first_frame = min(anim_frames)
            identity_quat = mathutils.Quaternion((1.0, 0.0, 0.0, 0.0))
            switch_bones = {switch_bone(switch) for switch in SWITCHES}
            for pose_bone in arm_obj.pose.bones:
                if pose_bone.name in keyed_bones:
                    continue
                if is_rig_bone(pose_bone.name):
                    # EAN data is FK, so the action keys every rig switch at FK.
                    if pose_bone.name in switch_bones:
                        pose_bone.location.x = 0.0
                        pose_bone.keyframe_insert("location", index=0, frame=first_frame)
                    continue
                pose_bone.rotation_mode = "QUATERNION"
                pose_bone.location = (0.0, 0.0, 0.0)
                pose_bone.keyframe_insert(data_path="location", frame=first_frame)
                pose_bone.rotation_quaternion = identity_quat
                pose_bone.keyframe_insert(data_path="rotation_quaternion", frame=first_frame)
                pose_bone.scale = (1.0, 1.0, 1.0)
                pose_bone.keyframe_insert(data_path="scale", frame=first_frame)

            action.frame_range = (min(anim_frames), max(anim_frames))

    return arm_obj
