import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    IntVectorProperty,
    PointerProperty,
    StringProperty,
)

from .consts import (
    EMD_DEFAULT_VERSION,
    VERTEX_BLENDWEIGHT,
    VERTEX_COLOR,
    VERTEX_COMPRESSED,
    VERTEX_NORMAL,
    VERTEX_POSITION,
    VERTEX_TANGENT,
    VERTEX_TEX2UV,
    VERTEX_TEXUV,
)
from .EMM import EMM_DEFAULT_HEADER_SIZE, EMM_DEFAULT_VERSION

IDENTITY_MATRIX = tuple(float(row == col) for row in range(4) for col in range(4))


def to_s32(value: int) -> int:
    # Blender int properties are signed 32-bit. The add-on stores u32 fields as signed values.
    value = int(value) & 0xFFFFFFFF
    return value - (1 << 32) if value >= (1 << 31) else value


def armature_poll(_self, obj):
    return obj.type == "ARMATURE"


class XV2ArmatureProperties(bpy.types.PropertyGroup):
    esk_template_path: StringProperty(  # type: ignore
        name="ESK Template",
        description="ESK, EMD or NSK file. Export reuses its skeleton layout",
        subtype="FILE_PATH",
    )
    esk_version: IntProperty(name="ESK Version", default=37568, min=0, max=0xFFFF)  # type: ignore
    esk_i10: IntProperty(name="I_10", default=0, min=0, max=0xFFFF)  # type: ignore
    esk_i12: IntProperty(name="I_12", default=0)  # type: ignore
    esk_i24: IntProperty(name="I_24", default=0)  # type: ignore
    skeleton_flag: IntProperty(name="Skeleton Flag", default=1)  # type: ignore
    skeleton_id: StringProperty(  # type: ignore
        name="Skeleton ID",
        description="64-bit skeleton ID. Leave empty to create a new one on export",
    )
    root_name: StringProperty(  # type: ignore
        name="Root Bone",
        description="Name of the skeleton root bone. Empty uses the armature name",
    )
    root_matrix: FloatVectorProperty(  # type: ignore
        name="Root Matrix",
        size=16,
        default=IDENTITY_MATRIX,
    )
    nsk_root_name: StringProperty(name="NSK Root Bone")  # type: ignore
    nsk_name: StringProperty(name="NSK Name")  # type: ignore
    emo_version: IntProperty(name="EMO Version", default=0x92C0)  # type: ignore
    emo_i24: IntProperty(name="I_24", default=0)  # type: ignore
    ema_version: IntProperty(name="EMA Version", default=0x92C0)  # type: ignore
    ema_i20: IntProperty(name="I_20", default=0)  # type: ignore
    ema_i24: IntProperty(name="I_24", default=0)  # type: ignore
    ema_i28: IntProperty(name="I_28", default=0)  # type: ignore
    ean_template_path: StringProperty(  # type: ignore
        name="EAN Template",
        description="EAN file. Export reuses its skeleton layout",
        subtype="FILE_PATH",
    )
    ean_version: IntProperty(name="EAN Version", default=37568)  # type: ignore
    ean_i17: IntProperty(name="I_17", default=4, min=0, max=255)  # type: ignore
    scd_target: PointerProperty(  # type: ignore
        name="SCD Target",
        description="Armature this SCD armature follows",
        type=bpy.types.Object,
        poll=armature_poll,
    )


class XV2BoneProperties(bpy.types.PropertyGroup):
    rest_scale: FloatVectorProperty(  # type: ignore
        name="Rest Scale",
        description="Bone scale from the source file. Edit bones cannot hold scale",
        size=3,
        default=(1.0, 1.0, 1.0),
    )


class XV2ActionProperties(bpy.types.PropertyGroup):
    ean_index: IntProperty(  # type: ignore
        name="EAN Index",
        description="Animation index in the EAN file. -1 reads it from the action name",
        default=-1,
        min=-1,
    )
    ema_index: IntProperty(name="EMA Index", min=0)  # type: ignore
    ema_name: StringProperty(  # type: ignore
        name="EMA Name",
        description="Animation name in the mat.ema file. Empty uses MATERIAL_ANIMATION",
    )
    ema_material: StringProperty(  # type: ignore
        name="EMA Material",
        description="Material this mat.ema animation belongs to",
    )
    ema_version: IntProperty(  # type: ignore
        name="EMA Version",
        description="mat.ema file version. 0 uses the default version",
        min=0,
    )


class XV2BindBone(bpy.types.PropertyGroup):
    pivot: FloatVectorProperty(name="Pivot", size=3)  # type: ignore
    scale: FloatProperty(name="Scale", default=1.0)  # type: ignore


class XV2MeshProperties(bpy.types.PropertyGroup):
    emd_version: IntProperty(name="EMD Version", default=EMD_DEFAULT_VERSION)  # type: ignore
    bind_bones: CollectionProperty(  # type: ignore
        name="Bind Bones",
        description="Bones with a tiny source scale. Import grows their mesh and export shrinks it",
        type=XV2BindBone,
    )


def _update_emm_params(self, context) -> None:
    # Lazy import: material sync loads the ESK and NSK modules, which import this module.
    from .EMD.material_sync import update_emm_params

    update_emm_params(self, context)


class XV2EmmParameter(bpy.types.PropertyGroup):
    type: IntProperty(name="Type")  # type: ignore
    value: StringProperty(name="Value", update=_update_emm_params)  # type: ignore


VERTEX_FORMAT_ITEMS = (
    ("POSITION", "Position", "", VERTEX_POSITION),
    ("NORMAL", "Normal", "", VERTEX_NORMAL),
    ("TEXUV", "UV", "", VERTEX_TEXUV),
    ("TEX2UV", "UV 2", "", VERTEX_TEX2UV),
    ("COLOR", "Color", "", VERTEX_COLOR),
    ("TANGENT", "Tangent", "", VERTEX_TANGENT),
    ("BLENDWEIGHT", "Bone Weights", "", VERTEX_BLENDWEIGHT),
    ("COMPRESSED", "Compressed", "Store positions and UVs as half floats", VERTEX_COMPRESSED),
)
VERTEX_FORMAT_MASK = sum(item[3] for item in VERTEX_FORMAT_ITEMS)


def _get_vertex_format(self) -> int:
    return self.vertex_flags & VERTEX_FORMAT_MASK


def _set_vertex_format(self, value: int) -> None:
    # Keep bits that have no checkbox.
    self.vertex_flags = (self.vertex_flags & ~VERTEX_FORMAT_MASK) | value


class XV2MaterialProperties(bpy.types.PropertyGroup):
    vertex_flags: IntProperty(  # type: ignore
        name="Vertex Flags",
        description="EMD vertex format. 0 picks the format from the mesh data on export",
        default=0,
        min=0,
    )
    vertex_format: EnumProperty(  # type: ignore
        name="Vertex Format",
        description="EMD vertex data. Leave all off to pick the format from the mesh on export",
        items=VERTEX_FORMAT_ITEMS,
        options={"ENUM_FLAG"},
        get=_get_vertex_format,
        set=_set_vertex_format,
    )
    emm_name: StringProperty(name="EMM Name")  # type: ignore
    emm_shader: StringProperty(name="Shader", update=_update_emm_params)  # type: ignore
    emm_params: CollectionProperty(name="EMM Parameters", type=XV2EmmParameter)  # type: ignore
    emm_index: IntProperty(  # type: ignore
        name="EMM Index",
        description="Position of the material in the EMM file. -1 adds it at the end",
        default=-1,
        min=-1,
    )
    emm_i66: IntProperty(name="I_66", default=0xFFFF, min=0, max=0xFFFF)  # type: ignore
    emm_version: IntProperty(name="EMM Version", default=EMM_DEFAULT_VERSION)  # type: ignore
    emm_header_size: IntProperty(name="EMM Header Size", default=EMM_DEFAULT_HEADER_SIZE)  # type: ignore
    has_emm_extra_data: BoolProperty(name="Has Extra Data")  # type: ignore
    emm_extra_data: IntVectorProperty(name="Extra Data", size=17)  # type: ignore
    shader_template: StringProperty(name="Shader Template")  # type: ignore


class XV2ImageProperties(bpy.types.PropertyGroup):
    emb_path: StringProperty(name="EMB File", subtype="FILE_PATH")  # type: ignore
    source_token: StringProperty(name="Source Token")  # type: ignore
    entry_index: IntProperty(name="EMB Entry", default=-1, min=-1)  # type: ignore
    entry_name: StringProperty(name="Entry Name")  # type: ignore


MAP_ROLES = (
    ("NONE", "None", "Not part of a map"),
    ("MAP", "Map", "Map root"),
    ("OBJECT", "Object", "Map object"),
    ("ENTITY", "Entity", "Visual entity of a map object"),
    ("COLLIDER", "Collider", "Collider of a map object"),
    ("COLLISION_MESH", "Collision Mesh", "Collision mesh of a collider"),
)


class XV2MapLod(bpy.types.PropertyGroup):
    index: IntProperty(name="Index")  # type: ignore
    distance: FloatProperty(name="Distance", default=10000.0)  # type: ignore
    nsk_file: StringProperty(name="NSK File")  # type: ignore
    emm_file: StringProperty(name="EMM File")  # type: ignore


class XV2HavokParameter(bpy.types.PropertyGroup):
    param1: IntProperty(name="Param 1")  # type: ignore
    param2: IntProperty(name="Param 2")  # type: ignore


class XV2ColliderSubpart(bpy.types.PropertyGroup):
    enabled: BoolProperty(name="Enabled")  # type: ignore
    i_00: IntProperty(name="I_00", min=0, max=0xFFFF)  # type: ignore
    i_02: IntProperty(name="I_02", min=0, max=0xFFFF)  # type: ignore
    i_04: IntProperty(name="I_04", min=0, max=0xFFFF)  # type: ignore
    i_06: IntProperty(name="I_06", min=0, max=0xFFFF)  # type: ignore
    i_08: IntProperty(name="I_08")  # type: ignore
    mass: FloatProperty(name="Mass")  # type: ignore
    f_16: FloatProperty(name="F_16")  # type: ignore
    f_20: FloatProperty(name="F_20")  # type: ignore
    f_24: FloatProperty(name="F_24")  # type: ignore
    f_28: FloatProperty(name="F_28")  # type: ignore
    f_32: FloatProperty(name="F_32")  # type: ignore
    f_36: FloatProperty(name="F_36")  # type: ignore
    f_40: FloatProperty(name="F_40")  # type: ignore
    f_44: FloatProperty(name="F_44")  # type: ignore
    f_48: FloatProperty(name="F_48")  # type: ignore
    f_52: FloatProperty(name="F_52")  # type: ignore
    width: FloatVectorProperty(name="Width", size=3)  # type: ignore
    quaternion: FloatVectorProperty(name="Rotation", size=4, default=(0.0, 0.0, 0.0, 1.0))  # type: ignore


class XV2MapProperties(bpy.types.PropertyGroup):
    role: EnumProperty(name="Map Role", items=MAP_ROLES, default="NONE")  # type: ignore

    source_path: StringProperty(  # type: ignore
        name="Source MAP",
        description="MAP file. Export reuses its layout",
        subtype="FILE_PATH",
    )
    version: IntProperty(name="Version", default=0x20900)  # type: ignore
    i_08: IntProperty(name="I_08", default=18)  # type: ignore
    i_12: IntProperty(name="I_12", default=0)  # type: ignore
    i_96: IntVectorProperty(name="I_96", size=4)  # type: ignore

    object_index: IntProperty(  # type: ignore
        name="Object Index",
        description="Index of the object in the MAP file. -1 adds it as a new object",
        default=-1,
        min=-1,
    )
    object_name: StringProperty(name="Object Name")  # type: ignore
    object_i04: IntProperty(name="I_04", min=0, max=0xFFFF)  # type: ignore
    flags: IntProperty(name="Flags", min=0, max=0xFFFF)  # type: ignore
    instance_index: IntProperty(  # type: ignore
        name="Instance Index",
        description="-1 reads the instance index from the object name",
        default=-1,
        min=-1,
    )
    initial_entity_index: IntProperty(name="Initial Entity", min=0, max=0xFFFF)  # type: ignore
    f_32: FloatProperty(name="F_32")  # type: ignore
    instance_data_json: StringProperty(name="Instance Data")  # type: ignore

    entity_index: IntProperty(  # type: ignore
        name="Entity Index",
        description="Index of the entity in the MAP file. -1 adds it as a new entity",
        default=-1,
        min=-1,
    )
    entity_i04: IntProperty(name="I_04")  # type: ignore
    has_visual: BoolProperty(name="Has Visual")  # type: ignore
    visual_name: StringProperty(name="Visual Name")  # type: ignore
    visual_i04: IntProperty(name="I_04")  # type: ignore
    visual_i24: IntProperty(name="I_24", default=-1)  # type: ignore
    visual_i28: IntProperty(name="I_28", default=-1)  # type: ignore
    visual_i36: IntProperty(name="I_36", default=-1)  # type: ignore
    visual_f40: FloatProperty(name="F_40", default=60.0)  # type: ignore
    visual_f44: FloatProperty(name="F_44", default=60.0)  # type: ignore
    emb_file: StringProperty(name="EMB File")  # type: ignore
    ema_file: StringProperty(name="EMA File")  # type: ignore
    lod_index: IntProperty(name="Active LOD", min=0)  # type: ignore
    lods: CollectionProperty(name="LODs", type=XV2MapLod)  # type: ignore
    nsk_file: StringProperty(name="NSK File")  # type: ignore
    emm_file: StringProperty(name="EMM File")  # type: ignore
    lod_distance: FloatProperty(name="LOD Distance", default=10000.0)  # type: ignore

    collider_index: IntProperty(name="Collider Index", default=-1, min=-1)  # type: ignore
    collider_i20: IntProperty(name="I_20", min=0, max=0xFFFF)  # type: ignore
    collider_i22: IntProperty(name="I_22", default=0xFFFF, min=0, max=0xFFFF)  # type: ignore
    collider_f24: FloatProperty(name="F_24")  # type: ignore
    collider_f28: FloatProperty(name="F_28")  # type: ignore
    action_offset: IntProperty(name="Action Offset")  # type: ignore
    havok_params: CollectionProperty(name="Havok Parameters", type=XV2HavokParameter)  # type: ignore
    subpart1: PointerProperty(name="Subpart 1", type=XV2ColliderSubpart)  # type: ignore
    subpart2: PointerProperty(name="Subpart 2", type=XV2ColliderSubpart)  # type: ignore

    collision_type: IntProperty(  # type: ignore
        name="Collision Type",
        description="-1 leaves the collision type unset",
        default=-1,
        min=-1,
    )


PROPERTY_CLASSES = [
    XV2ArmatureProperties,
    XV2BoneProperties,
    XV2ActionProperties,
    XV2BindBone,
    XV2MeshProperties,
    XV2EmmParameter,
    XV2MaterialProperties,
    XV2ImageProperties,
    XV2MapLod,
    XV2HavokParameter,
    XV2ColliderSubpart,
    XV2MapProperties,
]
