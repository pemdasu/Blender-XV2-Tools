import bpy
from bpy.props import EnumProperty, IntProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

from ..utils import is_armature
from ..utils.blender_compat import layout_panel
from ..xv2.BCS import PART_FILE_NAMES, PartType, eye_move_scale
from ..xv2.BCS.BCS import SKELETONS, read_bcs
from ..xv2.BCS.scene import bcs_armature
from ..xv2.ESK.ESK import new_skeleton_id
from ..xv2.ESK.rig import (
    HOLD_HANDS,
    SWITCH_LABELS,
    has_control_rig,
    hold_bone,
    is_accessory,
    switch_bone,
)


def _draw_fields(layout, data, names) -> None:
    for name in names:
        layout.prop(data, name)


class XV2PanelBase:
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"


class XV2ArmaturePanelBase(XV2PanelBase):
    bl_context = "data"

    @classmethod
    def poll(cls, context):
        return is_armature(context.object)


def active_material(context):
    return context.material or (context.object.active_material if context.object else None)


class XV2_OT_new_skeleton_id(bpy.types.Operator):
    bl_idname = "xv2.new_skeleton_id"
    bl_label = "New Skeleton ID"
    bl_description = "Give the active armature a new random skeleton ID"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return is_armature(context.object)

    def execute(self, context):
        context.object.xv2_armature.skeleton_id = str(new_skeleton_id())
        return {"FINISHED"}


class XV2_OT_load_eye_scale(bpy.types.Operator, ImportHelper):
    bl_idname = "xv2.load_eye_scale"
    bl_label = "Load Eye Scale From BCS"
    bl_description = "Read the eye move scale from the eye part of a BCS file"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".bcs"
    filter_glob: StringProperty(default="*.bcs", options={"HIDDEN"})  # type: ignore
    part_set: IntProperty(name="Partset", default=0, min=0)  # type: ignore

    @classmethod
    def poll(cls, context):
        return is_armature(context.object)

    def invoke(self, context, event):
        bcs = context.object.xv2_bcs
        if bcs.bcs_path:
            self.filepath = bpy.path.abspath(bcs.bcs_path)
            self.part_set = bcs.part_set
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        name = bpy.path.basename(self.filepath)
        try:
            bcs = read_bcs(self.filepath)
        except (OSError, ValueError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        part_set = next((item for item in bcs.part_sets if item.id == self.part_set), None)
        eye = part_set.parts.get(PartType.FaceEye) if part_set else None
        if eye is None:
            self.report({"ERROR"}, f"{name} part set {self.part_set} has no eye part")
            return {"CANCELLED"}
        scale = eye_move_scale(eye)
        context.object.xv2_armature.eye_move_scale = scale
        self.report({"INFO"}, f"{name} eye move scale {scale[0]:.3f}, {scale[1]:.3f}")
        return {"FINISHED"}


class DATA_PT_xv2_skeleton(XV2ArmaturePanelBase, bpy.types.Panel):
    bl_label = "XV2 Skeleton"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        arm_obj = context.object
        props = arm_obj.xv2_armature

        layout.prop(props, "game_view")
        layout.prop(props, "root_name")
        row = layout.row(align=True)
        row.prop(props, "skeleton_id")
        row.operator(XV2_OT_new_skeleton_id.bl_idname, text="", icon="FILE_REFRESH")
        _draw_fields(layout, props, ("skeleton_flag", "esk_version"))
        row = layout.row(align=True)
        row.prop(props, "scd_target")
        row.operator("xv2.scd_link_to_armature", text="", icon="CON_TRANSFORM")


class DATA_PT_xv2_animation(XV2ArmaturePanelBase, bpy.types.Panel):
    bl_label = "XV2 Animation"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        arm_obj = context.object
        action = arm_obj.animation_data.action if arm_obj.animation_data else None
        if action is not None:
            layout.prop(action.xv2_action, "ean_index")
        _draw_fields(layout, arm_obj.xv2_armature, ("ean_version", "ema_version"))


class DATA_PT_xv2_model(XV2ArmaturePanelBase, bpy.types.Panel):
    bl_label = "XV2 Model"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        props = context.object.xv2_armature
        _draw_fields(layout, props, ("emo_version", "nsk_name", "nsk_root_name"))


def _draw_rig_switches(layout, arm_obj) -> None:
    layout.use_property_split = True
    for switch, label in SWITCH_LABELS.items():
        handle = arm_obj.pose.bones.get(switch_bone(switch))
        if handle is not None:
            layout.prop(handle, "location", index=0, text=label)
    layout.operator("xv2.match_ik_to_pose", icon="CON_KINEMATIC")
    row = layout.row(align=True)
    row.prop(arm_obj.xv2_armature, "eye_move_scale")
    row.operator(XV2_OT_load_eye_scale.bl_idname, text="", icon="IMPORT")
    bones = arm_obj.data.bones
    for pose_bone in arm_obj.pose.bones:
        if not is_accessory(pose_bone.name):
            continue
        sides = [
            switch for side, switch, _hand in HOLD_HANDS if hold_bone(side, pose_bone.name) in bones
        ]
        if sides:
            _draw_fields(layout.column(heading=pose_bone.name), pose_bone, sides)


class _RigPanel:
    @classmethod
    def poll(cls, context):
        return has_control_rig(context.object)

    def draw(self, context):
        _draw_rig_switches(self.layout, context.object)


class DATA_PT_xv2_rig(_RigPanel, XV2PanelBase, bpy.types.Panel):
    bl_label = "Rig"
    bl_context = "data"
    bl_parent_id = "DATA_PT_xv2_skeleton"


class VIEW3D_PT_xv2_rig(_RigPanel, bpy.types.Panel):
    bl_label = "XV2 Rig"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "XV2"


def _draw_bcs_parts(layout, arm_obj) -> None:
    layout.use_property_split = True
    props = arm_obj.xv2_bcs
    _draw_fields(layout, props, ("bcs_path", "use_cpk", "tris_to_quads", "auto_merge_by_distance"))
    if props.auto_merge_by_distance:
        layout.prop(props, "merge_distance")
    layout.prop(props, "reuse_materials")
    row = layout.row(align=True)
    row.prop(props, "part_set")
    row.label(text=f"{len(props.part_sets)} sets")
    row.operator("xv2.bcs_add_part_set", text="", icon="ADD")
    row.operator("xv2.bcs_remove_part_set", text="", icon="REMOVE")
    row.operator("xv2.bcs_reload", text="", icon="FILE_REFRESH")
    row.operator("export_scene.xv2_bcs", text="", icon="EXPORT")
    part_set = props.active_part_set
    if part_set is not None:
        row = layout.row()
        row.template_list("XV2_UL_bcs_parts", "", part_set, "parts", props, "active_part", rows=10)
        column = row.column(align=True)
        column.operator_menu_enum("xv2.bcs_add_part", "part_type", text="", icon="ADD")
        column.operator("xv2.bcs_remove_part", text="", icon="REMOVE")
    if not 0 <= props.active_part < len(props.parts):
        return
    part = props.parts[props.active_part]
    fields = (
        "chara_code",
        "model",
        "model2",
        "emd_path",
        "emm_path",
        "emb_path",
        "texture",
        "flags",
    )
    _draw_fields(layout.column(heading="Part"), part, fields)
    for index, physics in enumerate(part.physics_parts):
        box = layout.box()
        box.label(text=f"Physics {index}: {physics.bone_to_attach}")
        fields = ("chara_code", "emd_path", "emm_path", "emb_path", "scd_path", "texture", "flags")
        _draw_fields(box.column(), physics, fields)
    _draw_bcs_body(layout, props)
    for number in SKELETONS:
        _draw_bcs_skeleton(layout, props, number)


def _draw_bcs_body(layout, props) -> None:
    header, body = layout_panel(layout, "xv2_bcs_body")
    header.use_property_split = False
    header.prop(props, "use_body")
    if body is None:
        return
    row = body.row()
    row.template_list("XV2_UL_bcs_bodies", "", props, "bodies", props, "active_body", rows=3)
    _draw_bcs_list_buttons(row.column(align=True), "bodies", props.active_body)
    body.operator("xv2.bcs_apply_body", icon="CHECKMARK")
    if not 0 <= props.active_body < len(props.bodies):
        return
    column = body.column(align=True)
    column.use_property_split = False
    for index, bone_scale in enumerate(props.bodies[props.active_body].bone_scales):
        row = column.split(factor=0.4, align=True)
        row.prop(bone_scale, "bone_name", text="")
        values = row.row(align=True)
        values.prop(bone_scale, "scale", text="")
        _draw_bcs_list_button(values, "bone_scales", index)
    _draw_bcs_list_button(column, "bone_scales", text="Add Bone")


def _draw_bcs_list_buttons(layout, target: str, active: int) -> None:
    _draw_bcs_list_button(layout, target)
    _draw_bcs_list_button(layout, target, active)


def _draw_bcs_list_button(layout, target: str, index: int | None = None, text: str = "") -> None:
    op = layout.operator("xv2.bcs_list_edit", text=text, icon="ADD" if index is None else "REMOVE")
    op.target = target
    op.remove = index is not None
    op.index = index or 0


COLLIDER_SIZE_LABELS = {
    "BOX": ("Width", "Height", "Depth"),
    "SPHERE": ("Radius",),
    "CYLINDER": ("Radius", "Length"),
    "CAPSULE": ("Radius", "Length"),
}


def _draw_bcs_skeleton(layout, props, number: int) -> None:
    header, body = layout_panel(layout, f"xv2_bcs_skeleton{number}")
    header.use_property_split = False
    header.prop(props, f"show_skeleton{number}")
    if body is None:
        return
    active = f"active_collider{number}"
    row = body.row()
    row.template_list("XV2_UL_bcs_colliders", "", props, f"skeleton{number}", props, active, rows=3)
    _draw_bcs_list_buttons(row.column(align=True), f"skeleton{number}", getattr(props, active))
    colliders = getattr(props, f"skeleton{number}")
    index = getattr(props, active)
    if not 0 <= index < len(colliders):
        return
    collider = colliders[index]
    _draw_fields(body, collider, ("bone_name", "shape", "offset", "rotation"))
    column = body.column(align=True)
    for index, label in enumerate(COLLIDER_SIZE_LABELS[collider.shape]):
        column.prop(collider, "size", index=index, text=label)
    body.prop(collider, "collision_filter")


class XV2_UL_bcs_parts(bpy.types.UIList):
    def draw_item(self, _context, layout, _data, item, _icon, _active_data, _active_prop, _index):
        layout.use_property_split = False
        row = layout.row(align=True)
        row.prop(item, "show", text="")
        split = row.split(factor=0.5)
        split.label(text=PART_FILE_NAMES.get(item.part_type, "Part").replace("_", " "))
        model = item.emd_path.rsplit("/", 1)[-1] or (
            f"{item.chara_code} {item.model:03d}" if item.model >= 0 else "No model"
        )
        right = split.row(align=True)
        right.label(text=model)
        if item.physics_parts:
            right.label(text=str(len(item.physics_parts)), icon="PHYSICS")


class XV2_UL_bcs_bodies(bpy.types.UIList):
    def draw_item(self, _context, layout, _data, item, _icon, _active_data, _active_prop, _index):
        row = layout.row()
        row.label(text=f"Body {item.body_id}")
        row.label(text=f"{len(item.bone_scales)} bones")


class XV2_UL_bcs_colliders(bpy.types.UIList):
    def draw_item(self, _context, layout, _data, item, _icon, _active_data, _active_prop, _index):
        row = layout.row()
        row.label(text=item.bone_name or "No bone")
        row.label(text=layout.enum_item_name(item, "shape", item.shape))


class _BCSPanel:
    bl_label = "XV2 BCS Parts"

    @classmethod
    def poll(cls, context):
        return bcs_armature(context.object) is not None

    def draw(self, context):
        _draw_bcs_parts(self.layout, bcs_armature(context.object))


class DATA_PT_xv2_bcs(_BCSPanel, XV2PanelBase, bpy.types.Panel):
    bl_context = "data"


class VIEW3D_PT_xv2_bcs(_BCSPanel, bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "XV2"


class DATA_PT_xv2_skeleton_unknown(XV2PanelBase, bpy.types.Panel):
    bl_label = "Unknown"
    bl_context = "data"
    bl_parent_id = "DATA_PT_xv2_skeleton"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        props = context.object.xv2_armature
        _draw_fields(
            layout,
            props,
            (
                "esk_i10",
                "esk_i12",
                "esk_i24",
                "ean_i17",
                "emo_i24",
                "ema_i20",
                "ema_i24",
                "ema_i28",
            ),
        )
        col = layout.column(align=True)
        col.label(text="Root Matrix")
        for row_index in range(4):
            row = col.row(align=True)
            for column_index in range(4):
                row.prop(props, "root_matrix", index=row_index * 4 + column_index, text="")


class BONE_PT_xv2_bone(XV2PanelBase, bpy.types.Panel):
    bl_label = "XV2 Bone"
    bl_context = "bone"

    @classmethod
    def poll(cls, context):
        return context.bone is not None

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.prop(context.bone.xv2_bone, "rest_scale")


class DATA_PT_xv2_mesh(XV2PanelBase, bpy.types.Panel):
    bl_label = "XV2 Mesh"
    bl_context = "data"

    @classmethod
    def poll(cls, context):
        return context.object is not None and context.object.type == "MESH"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        props = context.object.xv2_mesh
        layout.prop(props, "emd_version")
        if props.bind_bones:
            col = layout.column(heading="Bind Bones")
            for item in props.bind_bones:
                col.label(text=f"{item.name}: scale {item.scale:.4f}")


class MATERIAL_PT_xv2_vertex_format(XV2PanelBase, bpy.types.Panel):
    bl_label = "Vertex Format"
    bl_context = "material"
    bl_parent_id = "PROPERTIES_PT_emd_texture_samplers"

    def draw(self, context):
        layout = self.layout
        material = active_material(context)
        props = material.xv2_material
        layout.prop(props, "vertex_format", expand=True)
        if props.vertex_flags == 0:
            layout.label(text="Export picks the format from the mesh.", icon="INFO")


class XV2_OT_map_list_edit(bpy.types.Operator):
    bl_idname = "xv2.map_list_edit"
    bl_label = "Edit Map List"
    bl_description = "Add or remove an item"
    bl_options = {"REGISTER", "UNDO"}

    collection: EnumProperty(items=(("lods", "LODs", ""), ("havok_params", "Havok", "")))  # type: ignore
    index: IntProperty(default=-1)  # type: ignore

    def execute(self, context):
        items = getattr(context.object.xv2_map, self.collection)
        if self.index < 0:
            item = items.add()
            if self.collection == "lods":
                item.index = len(items) - 1
        elif self.index < len(items):
            items.remove(self.index)
        return {"FINISHED"}


def _draw_list_buttons(layout, collection: str, index: int = -1) -> None:
    op = layout.operator(
        XV2_OT_map_list_edit.bl_idname,
        text="" if index >= 0 else "Add",
        icon="REMOVE" if index >= 0 else "ADD",
    )
    op.collection = collection
    op.index = index


def _draw_entity(layout, props) -> None:
    _draw_fields(layout, props, ("entity_index", "has_visual"))
    if props.has_visual:
        _draw_fields(layout, props, ENTITY_VISUAL_FIELDS)
        box = layout.box()
        box.label(text="LODs")
        for item_index, item in enumerate(props.lods):
            row = box.row(align=True)
            row.prop(item, "nsk_file", text="")
            row.prop(item, "emm_file", text="")
            row.prop(item, "distance", text="")
            _draw_list_buttons(row, "lods", item_index)
        _draw_list_buttons(box, "lods")
    col = layout.column(heading="Active LOD")
    _draw_fields(col, props, ("nsk_file", "emm_file", "lod_distance"))


def _draw_flags(layout, props, int_name: str, enum_name: str) -> None:
    col = layout.column(heading="Flags")
    col.prop(props, enum_name, expand=True)
    layout.prop(props, int_name, text="Raw Flags")


def _draw_map(layout, props) -> None:
    _draw_fields(layout, props, ("source_path", "version"))
    _draw_flags(layout, props, "map_flags", "known_map_flags")
    col = layout.column(heading="Settings")
    _draw_fields(col, props, MAP_SETTINGS_FIELDS)


def _draw_object(layout, props) -> None:
    _draw_fields(
        layout, props, ("object_name", "object_index", "instance_index", "initial_entity_index")
    )
    _draw_flags(layout, props, "flags", "known_flags")


def _draw_collider(layout, props) -> None:
    _draw_fields(layout, props, ("collider_index", "action_offset", "breakable_state_delay"))
    for name in PHYSICS_DESCRIPTOR_NAMES:
        descriptor = getattr(props, name)
        box = layout.box()
        box.prop(descriptor, "enabled", text=props.bl_rna.properties[name].name)
        if descriptor.enabled:
            _draw_fields(box, descriptor, PHYSICS_DESCRIPTOR_FIELDS)


def _draw_collision_mesh(layout, props) -> None:
    box = layout.box()
    box.label(text="Havok Entries (face attribute: havok_entry)")
    for entry_index, entry in enumerate(props.havok_entries):
        box.prop(entry, "fragment_group", text=f"Entry {entry_index} Fragment Group")


def _draw_collider_unknown(layout, props) -> None:
    _draw_fields(layout, props, ("collider_i20", "collider_i22", "collider_f24"))
    box = layout.box()
    box.label(text="Havok Parameters")
    for item_index, item in enumerate(props.havok_params):
        row = box.row(align=True)
        row.prop(item, "param1", text="")
        row.prop(item, "param2", text="")
        _draw_list_buttons(row, "havok_params", item_index)
    _draw_list_buttons(box, "havok_params")
    for name in PHYSICS_DESCRIPTOR_NAMES:
        descriptor = getattr(props, name)
        if descriptor.enabled:
            col = layout.column(heading=props.bl_rna.properties[name].name)
            col.prop(descriptor, "i_04")


PHYSICS_DESCRIPTOR_NAMES = ("physics_descriptor", "breakable_state_descriptor")
PHYSICS_DESCRIPTOR_FIELDS = (
    "motion_type",
    "physics_material_index",
    "motion_preset_index",
    "collision_layer",
    "mass",
    "volume",
    "center_of_mass",
    "inertia",
    "quaternion",
    "initial_linear_velocity",
    "initial_angular_velocity",
)
MAP_SETTINGS_FIELDS = (
    "stage_width",
    "stage_center",
    "near_distance",
    "far_distance",
    "default_fov",
)
ENTITY_VISUAL_FIELDS = (
    "visual_name",
    "emb_file",
    "ema_file",
    "material_ema_file",
    "shadow_nsk_file",
    "animation_update_rate",
    "material_animation_update_rate",
    "lod_index",
)
ROLE_DRAWERS = {
    "MAP": _draw_map,
    "OBJECT": _draw_object,
    "ENTITY": _draw_entity,
    "COLLIDER": _draw_collider,
    "COLLISION_MESH": _draw_collision_mesh,
}
MAP_UNKNOWN_FIELDS = {
    "MAP": ("i_12",),
    "OBJECT": ("object_i04", "f_32", "instance_data_json"),
    "ENTITY": ("entity_i04", "visual_i04"),
}


class OBJECT_PT_xv2_map(XV2PanelBase, bpy.types.Panel):
    bl_label = "XV2 Map"
    bl_context = "object"

    @classmethod
    def poll(cls, context):
        obj = context.object
        return obj is not None and (obj.type in {"EMPTY", "MESH"} or obj.xv2_map.role != "NONE")

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        props = context.object.xv2_map
        layout.prop(props, "role")
        draw_role = ROLE_DRAWERS.get(props.role)
        if draw_role is not None:
            draw_role(layout, props)


class OBJECT_PT_xv2_map_unknown(XV2PanelBase, bpy.types.Panel):
    bl_label = "Unknown"
    bl_context = "object"
    bl_parent_id = "OBJECT_PT_xv2_map"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return context.object.xv2_map.role in {"MAP", "OBJECT", "ENTITY", "COLLIDER"}

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        props = context.object.xv2_map
        if props.role == "COLLIDER":
            _draw_collider_unknown(layout, props)
        else:
            _draw_fields(layout, props, MAP_UNKNOWN_FIELDS[props.role])


class IMAGE_PT_xv2_emb(bpy.types.Panel):
    bl_label = "XV2 EMB"
    bl_space_type = "IMAGE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Image"

    @classmethod
    def poll(cls, context):
        return context.space_data.image is not None

    def draw(self, context):
        layout = self.layout
        props = context.space_data.image.xv2_image
        _draw_fields(layout, props, ("emb_path", "entry_index", "entry_name"))


CLASSES = [
    XV2_OT_new_skeleton_id,
    XV2_OT_load_eye_scale,
    DATA_PT_xv2_skeleton,
    DATA_PT_xv2_animation,
    DATA_PT_xv2_model,
    DATA_PT_xv2_rig,
    VIEW3D_PT_xv2_rig,
    XV2_UL_bcs_parts,
    XV2_UL_bcs_bodies,
    XV2_UL_bcs_colliders,
    DATA_PT_xv2_bcs,
    VIEW3D_PT_xv2_bcs,
    DATA_PT_xv2_skeleton_unknown,
    BONE_PT_xv2_bone,
    DATA_PT_xv2_mesh,
    MATERIAL_PT_xv2_vertex_format,
    XV2_OT_map_list_edit,
    OBJECT_PT_xv2_map,
    OBJECT_PT_xv2_map_unknown,
    IMAGE_PT_xv2_emb,
]
