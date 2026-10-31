import bpy
from bpy.props import EnumProperty, IntProperty

from ..xv2.ESK.ESK import new_skeleton_id
from .samplers import active_material


def _draw_fields(layout, data, names) -> None:
    for name in names:
        layout.prop(data, name)


class XV2PanelBase:
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"


class XV2_OT_new_skeleton_id(bpy.types.Operator):
    bl_idname = "xv2.new_skeleton_id"
    bl_label = "New Skeleton ID"
    bl_description = "Give the active armature a new random skeleton ID"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.object is not None and context.object.type == "ARMATURE"

    def execute(self, context):
        context.object.xv2_armature.skeleton_id = str(new_skeleton_id())
        return {"FINISHED"}


class DATA_PT_xv2_skeleton(XV2PanelBase, bpy.types.Panel):
    bl_label = "XV2 Skeleton"
    bl_context = "data"

    @classmethod
    def poll(cls, context):
        return context.object is not None and context.object.type == "ARMATURE"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        arm_obj = context.object
        props = arm_obj.xv2_armature

        col = layout.column(heading="Skeleton")
        col.prop(props, "root_name")
        row = col.row(align=True)
        row.prop(props, "skeleton_id")
        row.operator(XV2_OT_new_skeleton_id.bl_idname, text="", icon="FILE_REFRESH")
        _draw_fields(col, props, ("skeleton_flag", "esk_version"))

        col = layout.column(heading="Animation")
        action = arm_obj.animation_data.action if arm_obj.animation_data else None
        if action is not None:
            col.prop(action.xv2_action, "ean_index", text=f"{action.name} Index")
        _draw_fields(col, props, ("ean_version", "ema_version"))

        col = layout.column(heading="Model")
        _draw_fields(col, props, ("emo_version", "nsk_name", "nsk_root_name"))

        row = layout.row(align=True)
        row.prop(props, "scd_target")
        row.operator("xv2.scd_link_to_armature", text="", icon="CON_TRANSFORM")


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
        _draw_fields(layout, props, ("visual_name", "emb_file", "ema_file", "lod_index"))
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


def _draw_collider(layout, props) -> None:
    _draw_fields(layout, props, ("collider_index", "action_offset"))
    for name in ("subpart1", "subpart2"):
        subpart = getattr(props, name)
        box = layout.box()
        box.prop(subpart, "enabled", text=SUBPART_LABELS[name])
        if subpart.enabled:
            _draw_fields(box, subpart, ("mass", "width", "quaternion"))


def _draw_collider_unknown(layout, props) -> None:
    _draw_fields(layout, props, ("collider_i20", "collider_i22", "collider_f24", "collider_f28"))
    box = layout.box()
    box.label(text="Havok Parameters")
    for item_index, item in enumerate(props.havok_params):
        row = box.row(align=True)
        row.prop(item, "param1", text="")
        row.prop(item, "param2", text="")
        _draw_list_buttons(row, "havok_params", item_index)
    _draw_list_buttons(box, "havok_params")
    for name in ("subpart1", "subpart2"):
        subpart = getattr(props, name)
        if not subpart.enabled:
            continue
        col = layout.column(heading=SUBPART_LABELS[name])
        _draw_fields(
            col,
            subpart,
            SUBPART_UNKNOWN_FIELDS,
        )


SUBPART_LABELS = {"subpart1": "Subpart 1", "subpart2": "Subpart 2"}
SUBPART_UNKNOWN_FIELDS = (
    "i_00",
    "i_02",
    "i_04",
    "i_06",
    "i_08",
    "f_16",
    "f_20",
    "f_24",
    "f_28",
    "f_32",
    "f_36",
    "f_40",
    "f_44",
    "f_48",
    "f_52",
)
MAP_FIELDS = {
    "MAP": ("source_path", "version"),
    "OBJECT": ("object_name", "object_index", "instance_index", "initial_entity_index"),
    "COLLISION_MESH": ("collision_type",),
}
MAP_UNKNOWN_FIELDS = {
    "MAP": ("i_08", "i_12", "i_96"),
    "OBJECT": ("object_i04", "flags", "f_32", "instance_data_json"),
    "ENTITY": (
        "entity_i04",
        "visual_i04",
        "visual_i24",
        "visual_i28",
        "visual_i36",
        "visual_f40",
        "visual_f44",
    ),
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
        if props.role == "ENTITY":
            _draw_entity(layout, props)
        elif props.role == "COLLIDER":
            _draw_collider(layout, props)
        else:
            _draw_fields(layout, props, MAP_FIELDS.get(props.role, ()))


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


classes = [
    XV2_OT_new_skeleton_id,
    DATA_PT_xv2_skeleton,
    DATA_PT_xv2_skeleton_unknown,
    BONE_PT_xv2_bone,
    DATA_PT_xv2_mesh,
    MATERIAL_PT_xv2_vertex_format,
    XV2_OT_map_list_edit,
    OBJECT_PT_xv2_map,
    OBJECT_PT_xv2_map_unknown,
    IMAGE_PT_xv2_emb,
]
