import math
import re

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

from ..utils import is_armature
from .BCS.BCS import ColliderShape
from .consts import (
    VERTEX_BLENDWEIGHT,
    VERTEX_COLOR,
    VERTEX_COMPRESSED,
    VERTEX_NORMAL,
    VERTEX_POSITION,
    VERTEX_TANGENT,
    VERTEX_TEX2UV,
    VERTEX_TEXUV,
    XV2_VERSION,
)
from .EMM import EMM_DEFAULT_HEADER_SIZE
from .FMP.FMP import MOTION_TYPES

IDENTITY_MATRIX = tuple(float(row == col) for row in range(4) for col in range(4))


def to_s32(value: int) -> int:
    # Blender int properties are signed 32-bit. The add-on stores u32 fields as signed values.
    value = int(value) & 0xFFFFFFFF
    return value - (1 << 32) if value >= (1 << 31) else value


def armature_poll(_self, obj):
    return is_armature(obj)


def _tag_object(self, _context) -> None:
    # The IK constraints read these values through drivers. Drivers update only when the object is
    # tagged.
    self.id_data.update_tag()


def _switch(name: str, description: str):
    return FloatProperty(name=name, description=description, min=0.0, max=1.0, update=_tag_object)


def _set_game_view(self, _context) -> None:
    obj = self.id_data
    if (obj.scale.x < 0) == self.game_view:
        return
    obj.scale.x = -obj.scale.x
    # A half turn of the rig board cancels the mirror on it, so its labels still read correctly.
    from .ESK.rig import set_board_turn

    set_board_turn(obj, self.game_view)


GAME_VIEW_DESCRIPTION = (
    "Mirror the armature on X so the model faces the way it does in game. Export does not change"
)
USE_CPK_LABEL = "Use Game CPK Files"
BCS_USE_CPK_DESCRIPTION = "Read files that are not next to the BCS file from the game CPK files"


class XV2ArmatureProperties(bpy.types.PropertyGroup):
    game_view: BoolProperty(  # type: ignore
        name="Unmirror", description=GAME_VIEW_DESCRIPTION, update=_set_game_view
    )
    esk_template_path: StringProperty(  # type: ignore
        name="ESK Template",
        description="ESK, EMD or NSK file. Export reuses its skeleton layout",
        subtype="FILE_PATH",
    )
    esk_version: IntProperty(name="ESK Version", default=XV2_VERSION, min=0, max=0xFFFF)  # type: ignore
    esk_i10: IntProperty(name="I_10", default=0, min=0, max=0xFFFF)  # type: ignore
    esk_i12: IntProperty(name="I_12", default=0)  # type: ignore
    esk_i24: IntProperty(name="I_24", default=0)  # type: ignore
    skeleton_flag: IntProperty(name="Skeleton Flag", default=1)  # type: ignore
    skeleton_id: StringProperty(  # type: ignore
        name="Skeleton ID",
        description="64-bit skeleton ID. Leave empty to create a new one on export",
    )
    root_name: StringProperty(  # type: ignore
        name="Skeleton Name",
        description="Name of the skeleton root bone. Empty uses the armature name",
    )
    root_matrix: FloatVectorProperty(  # type: ignore
        name="Root Matrix",
        size=16,
        default=IDENTITY_MATRIX,
    )
    nsk_root_name: StringProperty(name="NSK Root Bone")  # type: ignore
    nsk_name: StringProperty(name="NSK Name")  # type: ignore
    emo_version: IntProperty(name="EMO Version", default=XV2_VERSION)  # type: ignore
    emo_i24: IntProperty(name="I_24", default=0)  # type: ignore
    ema_version: IntProperty(name="EMA Version", default=XV2_VERSION)  # type: ignore
    ema_i20: IntProperty(name="I_20", default=0)  # type: ignore
    ema_i24: IntProperty(name="I_24", default=0)  # type: ignore
    ema_i28: IntProperty(name="I_28", default=0)  # type: ignore
    ean_template_path: StringProperty(  # type: ignore
        name="EAN Template",
        description="EAN file. Export reuses its skeleton layout",
        subtype="FILE_PATH",
    )
    ean_version: IntProperty(name="EAN Version", default=XV2_VERSION)  # type: ignore
    ean_i17: IntProperty(name="I_17", default=4, min=0, max=255)  # type: ignore
    scd_target: PointerProperty(  # type: ignore
        name="SCD Target",
        description="Armature this SCD armature follows",
        type=bpy.types.Object,
        poll=armature_poll,
    )
    bcs_part: IntProperty(  # type: ignore
        name="BCS Part",
        description="BCS part slot of this physics armature",
        default=-1,
    )
    eye_move_scale: FloatVectorProperty(  # type: ignore
        name="Eye Move Scale",
        description="Horizontal and vertical eye aim scale. Load it from the BCS eye part",
        size=2,
        default=(1.0, 1.0),
        min=0.0,
    )


def _rebuild_bcs_part(self, context) -> None:
    from .BCS import scene

    if not scene._loading:
        index = int(re.search(r"parts\[(\d+)\]", self.path_from_id()).group(1))
        scene.rebuild_part(context, self.id_data, index)


def _when_bcs_idle(run):
    def update(self, context) -> None:
        from .BCS import scene

        if not scene._loading:
            run(scene, context, self.id_data)

    return update


_select_bcs_part_set = _when_bcs_idle(
    lambda scene, context, obj: scene.select_part_set(context, obj)
)
_rebuild_bcs_parts = _when_bcs_idle(lambda scene, context, obj: scene.rebuild_parts(context, obj))
_apply_bcs_body = _when_bcs_idle(lambda scene, _context, obj: scene.apply_body(obj))
_build_bcs_colliders = _when_bcs_idle(lambda scene, _context, obj: scene.build_colliders(obj))


def _bcs_name(name: str, description: str):
    return StringProperty(name=name, description=description, update=_rebuild_bcs_part)


def _bcs_int(name: str, description: str, default: int = 0):
    return IntProperty(
        name=name, description=description, default=default, update=_rebuild_bcs_part
    )


class XV2BCSPhysicsPart(bpy.types.PropertyGroup):
    chara_code: _bcs_name("Character", "Folder code of the files")  # type: ignore
    emd_path: _bcs_name("EMD", "Model name. Its ESK has the same name")  # type: ignore
    emm_path: _bcs_name("EMM", "Material name. Empty uses the EMD name")  # type: ignore
    emb_path: _bcs_name("EMB", "Texture name. Empty uses the EMD name")  # type: ignore
    scd_path: StringProperty(name="SCD", description="Physics file name. Not read yet")  # type: ignore
    ean_path: StringProperty(name="EAN", description="Animation name. Not read yet")  # type: ignore
    bone_to_attach: StringProperty(name="Bone", description="Character bone it hangs from")  # type: ignore
    texture: _bcs_int("Dyt Index", "DYT entry for the toon colors, like DATA002 for 2")  # type: ignore
    flags: _bcs_int("Flags", "0x1 uses the parent DYT, 0x2 builds the DYT name from the EMB")  # type: ignore


class XV2BCSPart(bpy.types.PropertyGroup):
    part_type: IntProperty(name="Part Type")  # type: ignore
    show: BoolProperty(name="Show", default=True, update=_rebuild_bcs_part)  # type: ignore
    model: _bcs_int("Model", "Number of the default EMD and EMM names. -1 is none", -1)  # type: ignore
    model2: _bcs_int("Model 2", "Number of the default EMB and DYT names. -1 is none", -1)  # type: ignore
    texture: _bcs_int("Dyt Index", "DYT entry for the toon colors, like DATA002 for 2")  # type: ignore
    flags: _bcs_int("Flags", "0x2 builds the DYT name from the EMB")  # type: ignore
    chara_code: _bcs_name("Character", "Folder code of the files")  # type: ignore
    emd_path: _bcs_name("EMD", "Model name. Empty uses the model number")  # type: ignore
    emm_path: _bcs_name("EMM", "Material name. Empty uses the model number")  # type: ignore
    emb_path: _bcs_name("EMB", "Texture name. Empty uses Model 2")  # type: ignore
    # Kept for export and for the part visibility and the eye scale when the partset changes.
    hide_flags: IntProperty(name="Hide Flags")  # type: ignore
    eye_move_x: FloatProperty(name="Eye Move X")  # type: ignore
    eye_move_y: FloatProperty(name="Eye Move Y")  # type: ignore
    physics_parts: CollectionProperty(type=XV2BCSPhysicsPart)  # type: ignore


class XV2BCSPartSet(bpy.types.PropertyGroup):
    set_id: IntProperty(name="Partset")  # type: ignore
    parts: CollectionProperty(type=XV2BCSPart)  # type: ignore


def _reload_bcs(self, context) -> None:
    from .BCS import scene

    if scene._loading:
        return
    try:
        scene.reload_bcs(context, self.id_data)
    except (OSError, ValueError) as error:
        print(f"Warning: {error}")


class XV2BCSBoneScale(bpy.types.PropertyGroup):
    bone_name: StringProperty(name="Bone", update=_apply_bcs_body)  # type: ignore
    scale: FloatVectorProperty(  # type: ignore
        name="Scale",
        description="Multiplies the local scale of the bone",
        size=3,
        default=(1.0, 1.0, 1.0),
        update=_apply_bcs_body,
    )


class XV2BCSBody(bpy.types.PropertyGroup):
    body_id: IntProperty(name="Body")  # type: ignore
    bone_scales: CollectionProperty(type=XV2BCSBoneScale)  # type: ignore


COLLIDER_SHAPES = [(shape.name.upper(), shape.name, "", shape.value) for shape in ColliderShape]


class XV2BCSCollider(bpy.types.PropertyGroup):
    bone_name: StringProperty(name="Bone", update=_build_bcs_colliders)  # type: ignore
    shape: EnumProperty(  # type: ignore
        name="Shape", items=COLLIDER_SHAPES, update=_build_bcs_colliders
    )
    collision_filter: IntProperty(  # type: ignore
        name="Collision Filter", description="Physics collision layer. The game uses 18"
    )
    offset: FloatVectorProperty(  # type: ignore
        name="Offset", size=3, subtype="TRANSLATION", update=_build_bcs_colliders
    )
    rotation: FloatVectorProperty(  # type: ignore
        name="Rotation", size=3, subtype="EULER", update=_build_bcs_colliders
    )
    size: FloatVectorProperty(  # type: ignore
        name="Size",
        description=(
            "Box: width, height and depth. Sphere: radius. Cylinder and capsule: radius and length"
        ),
        size=3,
        min=0.0,
        update=_build_bcs_colliders,
    )


TRIS_TO_QUADS_PROPERTY = BoolProperty(name="Convert tris to quads", default=False)
MERGE_BY_DISTANCE_PROPERTY = BoolProperty(
    name="Auto Merge by Distance",
    description="Merge nearby vertices after import",
    default=True,
)
MERGE_DISTANCE_PROPERTY = FloatProperty(
    name="Merge Distance",
    description="Distance threshold used by Auto Merge by Distance",
    default=0.0001,
    min=0.0,
    soft_max=0.01,
    precision=4,
    subtype="DISTANCE",
    unit="LENGTH",
)
REUSE_MATERIALS_PROPERTY = BoolProperty(
    name="Reuse Materials",
    description="Reuse existing materials by name when the shader template matches",
    default=True,
)


class XV2BCSProperties(bpy.types.PropertyGroup):
    bcs_path: StringProperty(  # type: ignore
        name="BCS File", subtype="FILE_PATH", update=_reload_bcs
    )
    use_cpk: BoolProperty(  # type: ignore
        name=USE_CPK_LABEL,
        description=BCS_USE_CPK_DESCRIPTION,
        default=True,
        update=_rebuild_bcs_parts,
    )
    part_set: IntProperty(name="Partset", min=0, update=_select_bcs_part_set)  # type: ignore
    # The partset that the parts show. Changing Partset steps from it to the next partset.
    shown_part_set: IntProperty(default=-1)  # type: ignore
    tris_to_quads: TRIS_TO_QUADS_PROPERTY  # type: ignore
    auto_merge_by_distance: MERGE_BY_DISTANCE_PROPERTY  # type: ignore
    merge_distance: MERGE_DISTANCE_PROPERTY  # type: ignore
    reuse_materials: REUSE_MATERIALS_PROPERTY  # type: ignore
    part_sets: CollectionProperty(type=XV2BCSPartSet)  # type: ignore
    active_part: IntProperty(name="Active Part")  # type: ignore
    bodies: CollectionProperty(type=XV2BCSBody)  # type: ignore
    use_body: BoolProperty(  # type: ignore
        name="Body Scale",
        description="Scale the bones by the bone scales of the active body",
        update=_apply_bcs_body,
    )
    active_body: IntProperty(name="Body", update=_apply_bcs_body)  # type: ignore
    body_target: PointerProperty(  # type: ignore
        name="Body Target",
        description="Fixed target of the body scale constraints",
        type=bpy.types.Object,
    )
    skeleton1: CollectionProperty(type=XV2BCSCollider)  # type: ignore
    skeleton2: CollectionProperty(type=XV2BCSCollider)  # type: ignore
    show_skeleton1: BoolProperty(  # type: ignore
        name="Skeleton Data 1",
        description="Show the physics colliders that the game builds on the bones",
        update=_build_bcs_colliders,
    )
    show_skeleton2: BoolProperty(  # type: ignore
        name="Skeleton Data 2",
        description="Show the second collider list. The game does not read it",
        update=_build_bcs_colliders,
    )
    active_collider1: IntProperty(name="Active Collider")  # type: ignore
    active_collider2: IntProperty(name="Active Collider")  # type: ignore

    @property
    def active_part_set(self):
        # Partset ids mostly equal their index, so try that before the search.
        if self.part_set < len(self.part_sets):
            item = self.part_sets[self.part_set]
            if item.set_id == self.part_set:
                return item
        return next((item for item in self.part_sets if item.set_id == self.part_set), None)

    @property
    def parts(self):
        part_set = self.active_part_set
        return part_set.parts if part_set else ()


CONTROL_RIG_IMPORT_PROPERTY = BoolProperty(
    name="Control Rig",
    description="Add IK controls with IK/FK switches and sort the bones into collections",
    default=False,
)
GAME_VIEW_IMPORT_PROPERTY = BoolProperty(
    name="Unmirror", description=GAME_VIEW_DESCRIPTION, default=False
)
IMPORT_NORMALS_PROPERTY = BoolProperty(
    name="Import custom split normals",
    description="Use the normals stored in the file",
    default=True,
)
SPLIT_SUBMESHES_PROPERTY = BoolProperty(name="Split into submeshes", default=True)
DUMMY_KEYS_PROPERTY = BoolProperty(
    name="Add Dummy Keyframes",
    description="Add a rest pose keyframe at frame 0 for bones with no keyframes",
    default=False,
)


class MeshImportOptions:
    files: CollectionProperty(type=bpy.types.OperatorFileListElement)  # type: ignore
    directory: StringProperty(subtype="DIR_PATH")  # type: ignore
    import_custom_normals: IMPORT_NORMALS_PROPERTY  # type: ignore
    tris_to_quads: TRIS_TO_QUADS_PROPERTY  # type: ignore
    auto_merge_by_distance: MERGE_BY_DISTANCE_PROPERTY  # type: ignore
    merge_distance: MERGE_DISTANCE_PROPERTY  # type: ignore

    def draw_mesh_options(self, layout) -> None:
        layout.prop(self, "import_custom_normals")
        layout.prop(self, "tris_to_quads")
        layout.prop(self, "auto_merge_by_distance")
        layout.prop(self, "reuse_materials")
        if self.auto_merge_by_distance:
            layout.prop(self, "merge_distance")


# Blender cannot key a property group on a pose bone, so these sit on the pose bone itself.
HOLD_RIGHT_PROPERTY = _switch("Right Hand", "1 puts the accessory in its right hand control")
HOLD_LEFT_PROPERTY = _switch("Left Hand", "1 puts the accessory in its left hand control")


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
    emd_version: IntProperty(name="EMD Version", default=XV2_VERSION)  # type: ignore
    bcs_part: IntProperty(name="BCS Part", description="BCS part slot of this mesh", default=-1)  # type: ignore
    bind_bones: CollectionProperty(  # type: ignore
        name="Bind Bones",
        description="Bones with a tiny source scale. Import grows their mesh and export shrinks it",
        type=XV2BindBone,
    )


def _update_emm_params(self, context) -> None:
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


def _flag_enum(
    int_name: str, items, name: str = "Known Flags", description: str = ""
) -> EnumProperty:
    known_bits = sum(item[3] for item in items)

    def get_flags(self) -> int:
        return getattr(self, int_name) & known_bits

    def set_flags(self, value: int) -> None:
        # Keep bits that have no checkbox.
        setattr(self, int_name, (getattr(self, int_name) & ~known_bits) | value)

    return EnumProperty(
        name=name,
        description=description,
        items=items,
        options={"ENUM_FLAG"},
        get=get_flags,
        set=set_flags,
    )


class XV2MaterialProperties(bpy.types.PropertyGroup):
    vertex_flags: IntProperty(  # type: ignore
        name="Vertex Flags",
        description="EMD vertex format. 0 picks the format from the mesh data on export",
        default=0,
        min=0,
    )
    vertex_format: _flag_enum(  # type: ignore
        "vertex_flags",
        VERTEX_FORMAT_ITEMS,
        "Vertex Format",
        "EMD vertex data. Leave all off to pick the format from the mesh on export",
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
    emm_version: IntProperty(name="EMM Version", default=XV2_VERSION)  # type: ignore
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


class XV2HavokEntry(bpy.types.PropertyGroup):
    fragment_group: IntProperty(name="Fragment Group")  # type: ignore


MOTION_TYPE_ITEMS = tuple(
    (name, name.title(), description)
    for name, description in zip(
        MOTION_TYPES,
        ("Does not move", "Moved by animation, not by physics", "Moved by physics"),
        strict=True,
    )
)


class XV2PhysicsDescriptor(bpy.types.PropertyGroup):
    enabled: BoolProperty(name="Enabled")  # type: ignore
    physics_material_index: IntProperty(  # type: ignore
        name="Physics Material", description="-1 uses no physics material", min=-1, max=0x7FFF
    )
    motion_preset_index: IntProperty(  # type: ignore
        name="Motion Preset", description="-1 uses no motion preset", min=-1, max=0x7FFF
    )
    i_04: IntProperty(name="I_04", min=0, max=0xFFFF)  # type: ignore
    motion_type: EnumProperty(name="Motion Type", items=MOTION_TYPE_ITEMS)  # type: ignore
    collision_layer: IntProperty(  # type: ignore
        name="Collision Layer", description="The low 6 bits are the layer (0 to 63)"
    )
    mass: FloatProperty(name="Mass")  # type: ignore
    initial_linear_velocity: FloatVectorProperty(  # type: ignore
        name="Linear Velocity", description="Start linear velocity (name not confirmed)", size=3
    )
    initial_angular_velocity: FloatVectorProperty(  # type: ignore
        name="Angular Velocity", description="Start angular velocity (name not confirmed)", size=3
    )
    center_of_mass: FloatVectorProperty(name="Center of Mass", size=3)  # type: ignore
    volume: FloatProperty(name="Volume")  # type: ignore
    inertia: FloatVectorProperty(name="Inertia", description="Inertia for unit mass", size=3)  # type: ignore
    quaternion: FloatVectorProperty(name="Rotation", size=4, default=(0.0, 0.0, 0.0, 1.0))  # type: ignore


MAP_FLAG_ITEMS = (
    ("USE_HAVOK", "Use Havok", "", 0x10),
    ("USE_COMPRESSED_HAVOK", "Use Compressed Havok", "", 0x20),
)
OBJECT_FLAG_ITEMS = (
    ("ENABLED", "Enabled", "", 0x1),
    ("CAST_SHADOW", "Cast Shadow", "", 0x2),
    ("PER_SUBMESH_CULLING", "Per Submesh Culling", "Cull each part of the model on its own", 0x4),
    ("INSTANCING", "Instancing", "Needed for Instanced Draw", 0x8),
    ("STATIC_COLLISION", "Static Collision", "", 0x10),
    (
        "INSTANCED_DRAW",
        "Instanced Draw",
        "Draw as instanced geometry. The game sets this when the object has instance data",
        0x40,
    ),
)


class XV2MapProperties(bpy.types.PropertyGroup):
    role: EnumProperty(name="Map Role", items=MAP_ROLES, default="NONE")  # type: ignore

    source_path: StringProperty(  # type: ignore
        name="Source MAP",
        description="MAP file. Export reuses its layout",
        subtype="FILE_PATH",
    )
    version: IntProperty(name="Version", default=0x20900)  # type: ignore
    map_flags: IntProperty(name="Flags", description="All flag bits", default=0x12)  # type: ignore
    known_map_flags: _flag_enum("map_flags", MAP_FLAG_ITEMS)  # type: ignore
    i_12: IntProperty(name="I_12", default=0)  # type: ignore
    stage_width: FloatVectorProperty(name="Stage Size", default=(1000.0, 1000.0, 1000.0))  # type: ignore
    stage_center: FloatVectorProperty(name="Stage Center")  # type: ignore
    near_distance: FloatProperty(name="Near Distance", default=0.1)  # type: ignore
    far_distance: FloatProperty(name="Far Distance", default=10000.0)  # type: ignore
    default_fov: FloatProperty(  # type: ignore
        name="Default FOV", subtype="ANGLE", default=math.radians(45.0)
    )

    object_index: IntProperty(  # type: ignore
        name="Object Index",
        description="Index of the object in the MAP file. -1 adds it as a new object",
        default=-1,
        min=-1,
    )
    object_name: StringProperty(name="Object Name")  # type: ignore
    object_i04: IntProperty(name="I_04", min=0, max=0xFFFF)  # type: ignore
    flags: IntProperty(name="Flags", description="All flag bits", min=0, max=0xFFFF)  # type: ignore
    known_flags: _flag_enum("flags", OBJECT_FLAG_ITEMS)  # type: ignore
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
    animation_update_rate: FloatProperty(  # type: ignore
        name="Animation Rate", description="EMA updates per second", default=60.0
    )
    material_animation_update_rate: FloatProperty(  # type: ignore
        name="Material Animation Rate",
        description="Material EMA updates per second",
        default=60.0,
    )
    emb_file: StringProperty(name="EMB File")  # type: ignore
    ema_file: StringProperty(name="EMA File")  # type: ignore
    material_ema_file: StringProperty(name="Material EMA File")  # type: ignore
    shadow_nsk_file: StringProperty(name="Shadow NSK File")  # type: ignore
    lod_index: IntProperty(name="Active LOD", min=0)  # type: ignore
    lods: CollectionProperty(name="LODs", type=XV2MapLod)  # type: ignore
    nsk_file: StringProperty(name="NSK File")  # type: ignore
    emm_file: StringProperty(name="EMM File")  # type: ignore
    lod_distance: FloatProperty(name="LOD Distance", default=10000.0)  # type: ignore

    collider_index: IntProperty(name="Collider Index", default=-1, min=-1)  # type: ignore
    collider_i20: IntProperty(name="I_20", min=0, max=0xFFFF)  # type: ignore
    collider_i22: IntProperty(name="I_22", default=0xFFFF, min=0, max=0xFFFF)  # type: ignore
    collider_f24: FloatProperty(name="F_24")  # type: ignore
    breakable_state_delay: FloatProperty(  # type: ignore
        name="Breakable State Delay", description="Seconds"
    )
    action_offset: IntProperty(name="Action Offset")  # type: ignore
    havok_params: CollectionProperty(name="Havok Parameters", type=XV2HavokParameter)  # type: ignore
    physics_descriptor: PointerProperty(name="Physics", type=XV2PhysicsDescriptor)  # type: ignore
    breakable_state_descriptor: PointerProperty(  # type: ignore
        name="Breakable State", type=XV2PhysicsDescriptor
    )

    havok_entries: CollectionProperty(name="Havok Entries", type=XV2HavokEntry)  # type: ignore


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
    XV2HavokEntry,
    XV2PhysicsDescriptor,
    XV2MapProperties,
    XV2BCSPhysicsPart,
    XV2BCSPart,
    XV2BCSPartSet,
    XV2BCSBoneScale,
    XV2BCSBody,
    XV2BCSCollider,
    XV2BCSProperties,
]
