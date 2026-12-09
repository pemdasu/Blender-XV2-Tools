import bmesh
import bpy
from bpy.props import EnumProperty, IntProperty, StringProperty
from bpy.types import Menu

from ..utils import is_armature, new_empty, parent_keep_world
from ..xv2.EAN.exporter_char import action_anim_index
from ..xv2.EAN.importer import create_camera_rig
from ..xv2.EAN.names import DEFAULT_CAMERA_ACTION, build_action_name
from ..xv2.EMD.importer import create_material
from ..xv2.ESK import build_armature, finish_esk_armature, orient_armature
from ..xv2.ESK.race import RACES, race_esk
from ..xv2.props import MAP_ROLES

BASE_BONE_NAME = "b_C_Base"


def _link(context, obj: bpy.types.Object, parent: bpy.types.Object | None = None):
    context.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    return obj


def _new_empty(context, name: str, parent: bpy.types.Object | None = None) -> bpy.types.Object:
    return new_empty(context.collection, name, 0.1, parent)


def _new_cube_mesh(name: str) -> bpy.types.Mesh:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    # +Y is up inside the rotated armature.
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.translate(bm, verts=bm.verts, vec=(0.0, 0.5, 0.0))
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def _remove_unused_data(collection, name: str) -> None:
    # A deleted object leaves its data with no users. Remove that data, so the new data keeps the
    # name.
    old = collection.get(name)
    if old is not None and old.users == 0:
        collection.remove(old)


def _to_object_mode(context) -> None:
    if context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")


def _select_only(context, obj: bpy.types.Object) -> None:
    for selected in context.selected_objects:
        selected.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj


def _new_basic_armature(context, name: str) -> bpy.types.Object:
    arm_obj = _link(context, bpy.data.objects.new(name, bpy.data.armatures.new(name)))
    orient_armature(arm_obj)
    arm_obj.data.display_type = "STICK"
    arm_obj.xv2_armature.root_name = name
    _select_only(context, arm_obj)
    bpy.ops.object.mode_set(mode="EDIT")
    base_bone = arm_obj.data.edit_bones.new(BASE_BONE_NAME)
    base_bone.head = (0.0, 0.0, 0.0)
    base_bone.tail = (0.0, 0.1, 0.0)
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


def _new_race_armature(context, name: str, race: str) -> bpy.types.Object:
    esk = race_esk(race)
    arm_obj = build_armature(esk, name)
    # Keep the race skeleton ID so the ESK matches the game race EAN files.
    finish_esk_armature(arm_obj, esk, "")
    arm_obj.xv2_armature.root_name = f"EXP_{name}"
    _select_only(context, arm_obj)
    return arm_obj


class XV2_OT_create_character(bpy.types.Operator):
    bl_idname = "xv2.create_character"
    bl_label = "XV2 Character Model"
    bl_description = (
        "Create an armature with a model and mesh ready for EMD, NSK or EMO export. "
        "Uses the active mesh, or adds a cube"
    )
    bl_options = {"REGISTER", "UNDO"}

    name: StringProperty(name="Name", default="NEW_000")  # type: ignore
    skeleton: EnumProperty(  # type: ignore
        name="Skeleton",
        items=(
            ("BASIC", "Basic", "One b_C_Base bone"),
            *((race, race, f"Vanilla {race} race skeleton") for race in RACES),
        ),
        default="BASIC",
    )

    def invoke(self, context, _event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        name = self.name.strip() or "NEW_000"
        object_names = (name, f"{name}_model", f"{name}_mesh", f"{name}_submesh")
        taken = [object_name for object_name in object_names if object_name in bpy.data.objects]
        if taken:
            self.report({"ERROR"}, f"'{taken[0]}' already exists. Pick another name.")
            return {"CANCELLED"}
        active = context.active_object
        source_mesh = active if active is not None and active.type == "MESH" else None
        _to_object_mode(context)

        _remove_unused_data(bpy.data.armatures, name)
        if self.skeleton == "BASIC":
            arm_obj = _new_basic_armature(context, name)
        else:
            arm_obj = _new_race_armature(context, name, self.skeleton)

        model_empty = _new_empty(context, f"{name}_model", arm_obj)
        mesh_empty = _new_empty(context, f"{name}_mesh", model_empty)

        if source_mesh is None:
            mesh_name = f"{name}_submesh"
            _remove_unused_data(bpy.data.meshes, mesh_name)
            mesh_data = _new_cube_mesh(mesh_name)
            mesh_obj = _link(context, bpy.data.objects.new(mesh_name, mesh_data), mesh_empty)
        else:
            mesh_obj = source_mesh
            parent_keep_world(mesh_obj, mesh_empty)

        bone_names = {bone.name for bone in arm_obj.data.bones}
        if not any(group.name in bone_names for group in mesh_obj.vertex_groups):
            group = mesh_obj.vertex_groups.new(name=BASE_BONE_NAME)
            group.add(range(len(mesh_obj.data.vertices)), 1.0, "REPLACE")
        if not any(mod.type == "ARMATURE" for mod in mesh_obj.modifiers):
            mesh_obj.modifiers.new("Armature", "ARMATURE").object = arm_obj
        if not mesh_obj.data.materials:
            mesh_obj.data.materials.append(create_material(name))

        _select_only(context, arm_obj)
        return {"FINISHED"}


class XV2_OT_create_animation(bpy.types.Operator):
    bl_idname = "xv2.create_animation"
    bl_label = "XV2 Animation"
    bl_description = "Add an EAN animation to the active armature, keyed at its rest pose"
    bl_options = {"REGISTER", "UNDO"}

    label: StringProperty(name="Name", default="NEW_ANIM")  # type: ignore
    index: IntProperty(  # type: ignore
        name="EAN Index",
        description="-1 uses the next free index",
        default=-1,
        min=-1,
    )

    @classmethod
    def poll(cls, context):
        return is_armature(context.active_object)

    def execute(self, context):
        arm_obj = context.active_object
        used = {
            action_anim_index(action, -1)
            for action in bpy.data.actions
            if action.name.startswith(f"{arm_obj.name}|")
        }
        index = self.index if self.index >= 0 else max(used, default=-1) + 1
        if index in used:
            self.report({"ERROR"}, f"EAN index {index} is already used on {arm_obj.name}.")
            return {"CANCELLED"}

        label = self.label.strip() or "NEW_ANIM"
        action = bpy.data.actions.new(build_action_name(arm_obj.name, index, label))
        action.use_fake_user = True
        action.xv2_action.ean_index = index
        arm_obj.animation_data_create()
        arm_obj.animation_data.action = action
        frame = context.scene.frame_current
        for pose_bone in arm_obj.pose.bones:
            rotation_path = (
                "rotation_quaternion"
                if pose_bone.rotation_mode == "QUATERNION"
                else "rotation_euler"
            )
            for data_path in ("location", rotation_path, "scale"):
                pose_bone.keyframe_insert(data_path, frame=frame, group=pose_bone.name)
        return {"FINISHED"}


class XV2_OT_create_camera(bpy.types.Operator):
    bl_idname = "xv2.create_camera"
    bl_label = "XV2 Camera"
    bl_description = "Create a camera rig with Node and Target actions for Camera EAN export"
    bl_options = {"REGISTER", "UNDO"}

    name: StringProperty(name="Animation Name", default=DEFAULT_CAMERA_ACTION)  # type: ignore

    def execute(self, context):
        _to_object_mode(context)
        _rig, target, cam_obj = create_camera_rig()
        # The track constraint needs the camera and the target apart. The camera starts behind a
        # standing character.
        cam_obj.location = (0.0, -3.0, 1.5)
        target.location = (0.0, 0.0, 1.0)
        _select_only(context, cam_obj)
        context.scene.xv2_cam_props.xv2_cam_new_name = self.name.strip() or DEFAULT_CAMERA_ACTION
        return bpy.ops.xv2_cam.create_actions()


def _map_root(obj: bpy.types.Object | None) -> bpy.types.Object | None:
    while obj is not None and obj.xv2_map.role != "MAP":
        obj = obj.parent
    return obj


def _next_child_index(parent: bpy.types.Object, role: str, field: str) -> int:
    used = [
        getattr(child.xv2_map, field) for child in parent.children if child.xv2_map.role == role
    ]
    return max(used, default=-1) + 1


def _add_map_object(context, root: bpy.types.Object, name: str) -> bpy.types.Object:
    map_object = _new_empty(context, f"{name}_object", root)
    map_object.xv2_map.role = "OBJECT"
    map_object.xv2_map.object_name = name
    return map_object


def _add_map_entity(
    context,
    map_object: bpy.types.Object,
    name: str,
    model_arm: bpy.types.Object | None,
) -> bpy.types.Object:
    index = _next_child_index(map_object, "ENTITY", "entity_index")
    object_name = map_object.xv2_map.object_name or map_object.name
    entity = _new_empty(context, f"{object_name}_{name}_entity_{index:02d}", map_object)
    props = entity.xv2_map
    props.role = "ENTITY"
    props.entity_index = index
    props.has_visual = True
    props.visual_name = name
    if model_arm is not None:
        parent_keep_world(model_arm, entity)
        root = _map_root(map_object)
        stage_folder = root.name.removesuffix("_map") if root is not None else name
        nsk_name = model_arm.xv2_armature.nsk_name or model_arm.name
        nsk_stem = nsk_name[:-4] if nsk_name.lower().endswith(".nsk") else nsk_name
        lod = props.lods.add()
        # Game maps store NSK paths relative to the stage folder. That folder has the map name.
        lod.nsk_file = f"{stage_folder}/{nsk_stem}.nsk"
        lod.emm_file = f"{stage_folder}/{nsk_stem}.emm"
    return entity


def _add_map_collider(context, map_object: bpy.types.Object) -> bpy.types.Object:
    index = _next_child_index(map_object, "COLLIDER", "collider_index")
    object_name = map_object.xv2_map.object_name or map_object.name
    collider = _new_empty(context, f"{object_name}_collider_{index:03d}", map_object)
    collider.xv2_map.role = "COLLIDER"
    collider.xv2_map.collider_index = index
    return collider


def _add_collision_mesh(context, collider: bpy.types.Object) -> bpy.types.Object:
    name = f"{collider.name}_collision"
    _remove_unused_data(bpy.data.meshes, name)
    mesh_obj = _link(context, bpy.data.objects.new(name, _new_cube_mesh(name)), collider)
    mesh_obj.xv2_map.role = "COLLISION_MESH"
    return mesh_obj


class XV2_OT_create_map(bpy.types.Operator):
    bl_idname = "xv2.create_map"
    bl_label = "Stage Map"
    bl_description = (
        "Create a MAP root with one object and entity. "
        "An active armature becomes the entity's NSK model"
    )
    bl_options = {"REGISTER", "UNDO"}

    name: StringProperty(name="Name", default="NEW")  # type: ignore

    def execute(self, context):
        name = self.name.strip() or "NEW"
        active = context.active_object
        model_arm = active if is_armature(active) else None
        _to_object_mode(context)

        root = _new_empty(context, f"{name}_map")
        root.xv2_map.role = "MAP"
        map_object = _add_map_object(context, root, name)
        _add_map_entity(context, map_object, name, model_arm)
        _select_only(context, root)
        return {"FINISHED"}


MAP_PART_ITEMS = (
    ("OBJECT", "Map Object", "Add an object under the selected map root"),
    ("ENTITY", "Entity", "Add an entity under the selected map object"),
    ("COLLIDER", "Collider", "Add a collider under the selected map object"),
    ("COLLISION_MESH", "Collision Mesh", "Add a collision mesh under the selected collider"),
)
MAP_ROLE_LABELS = {role: label for role, label, _description in MAP_ROLES}
MAP_PART_PARENT_ROLES = {
    "OBJECT": "MAP",
    "ENTITY": "OBJECT",
    "COLLIDER": "OBJECT",
    "COLLISION_MESH": "COLLIDER",
}


class XV2_OT_add_map_part(bpy.types.Operator):
    bl_idname = "xv2.add_map_part"
    bl_label = "Add Map Part"
    bl_description = "Add a map part under the selected map, object or collider"
    bl_options = {"REGISTER", "UNDO"}

    role: EnumProperty(name="Part", items=MAP_PART_ITEMS)  # type: ignore
    name: StringProperty(name="Name", default="NEW")  # type: ignore

    @classmethod
    def description(cls, _context, properties):
        return next(item[2] for item in MAP_PART_ITEMS if item[0] == properties.role)

    def execute(self, context):
        parent = context.active_object
        parent_role = MAP_PART_PARENT_ROLES[self.role]
        if parent is None or parent.xv2_map.role != parent_role:
            self.report({"ERROR"}, f"Select a map {MAP_ROLE_LABELS[parent_role]} first.")
            return {"CANCELLED"}
        _to_object_mode(context)
        name = self.name.strip() or "NEW"
        if self.role == "OBJECT":
            part = _add_map_object(context, parent, name)
        elif self.role == "ENTITY":
            part = _add_map_entity(context, parent, name, None)
        elif self.role == "COLLIDER":
            part = _add_map_collider(context, parent)
        else:
            part = _add_collision_mesh(context, parent)
        _select_only(context, part)
        return {"FINISHED"}


class VIEW3D_MT_xv2_add_map(Menu):
    bl_idname = "VIEW3D_MT_xv2_add_map"
    bl_label = "Map"

    def draw(self, _context):
        layout = self.layout
        layout.operator(XV2_OT_create_map.bl_idname, icon="WORLD")
        layout.separator()
        for role, label, _description in MAP_PART_ITEMS:
            layout.operator(XV2_OT_add_map_part.bl_idname, text=label).role = role


class VIEW3D_MT_xv2_add(Menu):
    bl_idname = "VIEW3D_MT_xv2_add"
    bl_label = "Dragon Ball XV2"

    def draw(self, _context):
        layout = self.layout
        layout.operator(XV2_OT_create_character.bl_idname, icon="ARMATURE_DATA")
        layout.operator(XV2_OT_create_animation.bl_idname, icon="ACTION")
        layout.operator(XV2_OT_create_camera.bl_idname, icon="CAMERA_DATA")
        layout.menu(VIEW3D_MT_xv2_add_map.bl_idname, icon="WORLD")


CLASSES = [
    XV2_OT_create_character,
    XV2_OT_create_animation,
    XV2_OT_create_camera,
    XV2_OT_create_map,
    XV2_OT_add_map_part,
    VIEW3D_MT_xv2_add_map,
    VIEW3D_MT_xv2_add,
]
