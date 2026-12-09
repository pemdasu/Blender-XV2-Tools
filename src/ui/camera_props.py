import bpy
from bpy.props import EnumProperty, FloatProperty, StringProperty
from mathutils import Matrix

from ..utils import is_armature, new_empty, parent_keep_world
from ..xv2.consts import CAMERA_FOV_AT_SCALE_1
from ..xv2.EAN.importer import track_target
from ..xv2.EAN.names import (
    CAMERA_TARGET_NAME,
    DEFAULT_CAMERA_ACTION,
    camera_action_base,
    camera_action_names,
    is_camera_target,
)
from ..xv2.props import armature_poll
from .panels import XV2PanelBase


def _find_camera_object(context):
    if context.object and context.object.type == "CAMERA":
        return context.object
    return next(
        (obj for obj in bpy.data.objects if context.camera and obj.data == context.camera), None
    )


def _find_camera_target(context):
    return next((obj for obj in context.collection.objects if is_camera_target(obj)), None)


def _ean_anim_items(self, context):
    bases = dict.fromkeys(
        base for base in map(camera_action_base, bpy.data.actions.keys()) if base is not None
    )
    return [(base, base, "") for base in bases] or [("NONE", "None", "No EAN actions found")]


def _bone_items(self, context):
    arm = getattr(self, "link_armature", None)
    if not is_armature(arm):
        return [("NONE", "None", "No armature")]
    return [(bone.name, bone.name, "") for bone in arm.data.bones]


def _set_action(obj, action) -> None:
    obj.animation_data_create()
    obj.animation_data.action = action


def _apply_selected_animation(self, context):
    cam_obj = _find_camera_object(context)
    if cam_obj is None:
        return
    base = self.xv2_cam_anim
    if base == "NONE":
        return
    node_name, target_name = camera_action_names(base)
    node_action = bpy.data.actions.get(node_name)
    target_action = bpy.data.actions.get(target_name)

    if node_action:
        _set_action(cam_obj, node_action)

    target_obj = _find_camera_target(context)
    if target_action and target_obj is not None:
        _set_action(target_obj, target_action)


def _current_base_from_actions(context) -> str | None:
    cam_obj = _find_camera_object(context)
    if cam_obj and cam_obj.animation_data and cam_obj.animation_data.action:
        return camera_action_base(cam_obj.animation_data.action.name)
    return None


def _get_camera_fov(self) -> float:
    return CAMERA_FOV_AT_SCALE_1 * self.scale[0]


def _set_camera_fov(self, value: float) -> None:
    fov_scale = value / CAMERA_FOV_AT_SCALE_1
    self.scale = (fov_scale, fov_scale, fov_scale)


# Blender cannot key a get/set property. So this changes the camera scale, and the scale gets the
# keys.
CAMERA_FOV_PROPERTY = FloatProperty(
    name="FOV",
    description="Vertical field of view in degrees. Changes the camera scale",
    min=1.0,
    max=179.0,
    get=_get_camera_fov,
    set=_set_camera_fov,
    options=set(),
)


def _find_or_create_rig(cam_obj: bpy.types.Object, target: bpy.types.Object) -> bpy.types.Object:
    if cam_obj.parent and cam_obj.parent.type == "EMPTY":
        return cam_obj.parent
    if target.parent and target.parent.type == "EMPTY":
        return target.parent
    return new_empty(bpy.context.collection, "CameraRig", 0.25)


class XV2_OT_cam_link_bone(bpy.types.Operator):
    bl_idname = "xv2_cam.link_bone"
    bl_label = "Link to Bone"
    bl_description = "Attach camera rig to selected armature/bone via Child Of"

    @classmethod
    def poll(cls, context):
        return _find_camera_object(context) is not None

    def execute(self, context):
        cam_obj = _find_camera_object(context)
        props = context.scene.xv2_cam_props
        arm_obj = props.link_armature
        bone_name = props.link_bone

        if not is_armature(arm_obj) or bone_name in ("", "NONE"):
            self.report({"ERROR"}, "Select an armature and bone")
            return {"CANCELLED"}

        target_obj = _find_camera_target(context)
        if target_obj is None:
            self.report({"ERROR"}, f"{CAMERA_TARGET_NAME} not found in this collection")
            return {"CANCELLED"}

        rig = _find_or_create_rig(cam_obj, target_obj)
        parent_keep_world(cam_obj, rig)
        parent_keep_world(target_obj, rig)

        constraint = rig.constraints.get("XV2_BoneLink")
        if constraint and constraint.type != "CHILD_OF":
            rig.constraints.remove(constraint)
            constraint = None
        if constraint is None:
            constraint = rig.constraints.new(type="CHILD_OF")
        constraint.name = "XV2_BoneLink"
        constraint.target = arm_obj
        constraint.subtarget = bone_name
        constraint.inverse_matrix = Matrix.Identity(4)

        for axis in "xyz":
            setattr(constraint, f"use_rotation_{axis}", False)
            setattr(constraint, f"use_scale_{axis}", False)
            setattr(constraint, f"use_location_{axis}", True)

        self.report({"INFO"}, f"Linked camera rig to {arm_obj.name}:{bone_name}")
        return {"FINISHED"}


class CameraEANProperties(bpy.types.PropertyGroup):
    xv2_cam_anim: EnumProperty(
        name="Animation",
        description="Select a camera/target EAN animation",
        items=_ean_anim_items,
        update=_apply_selected_animation,
    )  # type: ignore
    xv2_cam_new_name: StringProperty(
        name="New Action Name",
        description="Base name for new Node/Target camera actions",
        default=DEFAULT_CAMERA_ACTION,
    )  # type: ignore
    xv2_cam_rename_name: StringProperty(
        name="Rename Action",
        description="New base name for the currently assigned Node/Target actions",
        default="",
    )  # type: ignore
    link_armature: bpy.props.PointerProperty(  # type: ignore
        name="Armature",
        type=bpy.types.Object,
        poll=armature_poll,
    )
    link_bone: EnumProperty(  # type: ignore
        name="Bone",
        description="Bone to link the camera rig to",
        items=_bone_items,
    )


class XV2_OT_cam_create_actions(bpy.types.Operator):
    bl_idname = "xv2_cam.create_actions"
    bl_label = "Create new action"
    bl_description = "Create Node and Target actions and assign them to the camera and target"

    def execute(self, context):
        cam_obj = _find_camera_object(context)
        if cam_obj is None:
            self.report({"ERROR"}, "No camera selected")
            return {"CANCELLED"}

        base = context.scene.xv2_cam_props.xv2_cam_new_name.strip() or DEFAULT_CAMERA_ACTION
        node_name, target_name = camera_action_names(base)

        target_obj = _find_camera_target(context)
        if target_obj is None:
            self.report({"ERROR"}, f"{CAMERA_TARGET_NAME} not found in this collection")
            return {"CANCELLED"}

        for obj, action_name in ((cam_obj, node_name), (target_obj, target_name)):
            action = bpy.data.actions.get(action_name) or bpy.data.actions.new(action_name)
            action.use_fake_user = True
            _set_action(obj, action)

        frame = context.scene.frame_current
        cam_obj.keyframe_insert("location", frame=frame)
        cam_obj.keyframe_insert("scale", frame=frame)
        target_obj.keyframe_insert("location", frame=frame)
        target_obj.keyframe_insert("rotation_euler", index=1, frame=frame)

        context.scene.xv2_cam_props.xv2_cam_anim = base
        self.report({"INFO"}, f"Assigned actions {node_name}, {target_name}")
        return {"FINISHED"}


class XV2_OT_cam_rename_actions(bpy.types.Operator):
    bl_idname = "xv2_cam.rename_actions"
    bl_label = "Rename action"
    bl_description = "Rename the assigned Node and Target actions to a new base name"

    def execute(self, context):
        cam_obj = _find_camera_object(context)
        if cam_obj is None:
            self.report({"ERROR"}, "No camera selected")
            return {"CANCELLED"}

        current_base = (
            _current_base_from_actions(context) or context.scene.xv2_cam_props.xv2_cam_anim
        )
        if not current_base or current_base == "NONE":
            self.report({"ERROR"}, "No active camera action to rename")
            return {"CANCELLED"}

        new_base = context.scene.xv2_cam_props.xv2_cam_rename_name.strip()
        if not new_base:
            self.report({"ERROR"}, "Provide a new name")
            return {"CANCELLED"}

        node_old, target_old = camera_action_names(current_base)
        node_new, target_new = camera_action_names(new_base)

        for old, new in ((node_old, node_new), (target_old, target_new)):
            act = bpy.data.actions.get(old)
            if act:
                act.name = new
                act.use_fake_user = True

        _set_action(cam_obj, bpy.data.actions.get(node_new))

        target_obj = _find_camera_target(context)
        if target_obj:
            _set_action(target_obj, bpy.data.actions.get(target_new))

        context.scene.xv2_cam_props.xv2_cam_anim = new_base
        self.report({"INFO"}, f"Renamed actions to base '{new_base}'")
        return {"FINISHED"}


class XV2_OT_cam_key_fov(bpy.types.Operator):
    bl_idname = "xv2_cam.key_fov"
    bl_label = "Key FOV"
    bl_description = "Insert a keyframe for the FOV. The key goes on the camera scale"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _find_camera_object(context) is not None

    def execute(self, context):
        _find_camera_object(context).keyframe_insert("scale", frame=context.scene.frame_current)
        return {"FINISHED"}


class DATA_PT_xv2_camera_actions(XV2PanelBase, bpy.types.Panel):
    bl_label = "XV2 Camera"
    bl_context = "data"

    @classmethod
    def poll(cls, context):
        return context.camera is not None

    def draw(self, context):
        layout = self.layout
        props = context.scene.xv2_cam_props
        current_base = _current_base_from_actions(context)
        if current_base and props.xv2_cam_anim != current_base:
            box = layout.box()
            box.label(text=f"Active node action: {current_base}", icon="INFO")

        box_anim = layout.box()
        box_anim.label(text="Animations", icon="ACTION")
        box_anim.prop(props, "xv2_cam_anim", text="Select")
        if props.xv2_cam_anim == "NONE":
            box_anim.label(text="No EAN actions found.", icon="INFO")
        else:
            box_anim.label(text="Sets actions on Node/Target (if found).")

        cam_obj = _find_camera_object(context)
        if cam_obj:
            box_create = layout.box()
            box_create.label(text="Create / Rename", icon="FILE_NEW")
            fov_box = layout.box()
            fov_box.label(text="Lens", icon="CAMERA_DATA")
            row = fov_box.row(align=True)
            row.prop(cam_obj, "xv2_fov", text="FOV (deg)")
            row.operator("xv2_cam.key_fov", text="", icon="KEY_HLT")
            target_obj = track_target(cam_obj)
            if target_obj is not None:
                fov_box.prop(target_obj, "rotation_euler", index=1, text="Roll")

            box_create.prop(props, "xv2_cam_new_name", text="New action base")
            box_create.operator("xv2_cam.create_actions", icon="ADD")
            box_create.prop(props, "xv2_cam_rename_name", text="Rename action")
            box_create.operator("xv2_cam.rename_actions", icon="GREASEPENCIL")

            box_link = layout.box()
            box_link.label(text="Bone Link", icon="CONSTRAINT")
            box_link.prop(props, "link_armature", text="Armature")
            box_link.prop(props, "link_bone", text="Bone")
            box_link.operator("xv2_cam.link_bone", icon="CONSTRAINT")
        else:
            layout.label(text="Select a camera object.", icon="INFO")


CLASSES = [
    CameraEANProperties,
    DATA_PT_xv2_camera_actions,
    XV2_OT_cam_create_actions,
    XV2_OT_cam_key_fov,
    XV2_OT_cam_link_bone,
    XV2_OT_cam_rename_actions,
]
