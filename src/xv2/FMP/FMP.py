from __future__ import annotations

import math
import os
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path

import mathutils

from ...utils import read_cstring
from ...utils.binary import f32, i32, is_valid_offset
from ..consts import AXIS_BLENDER_TO_XV2, AXIS_XV2_TO_BLENDER, FMP_SIGNATURE

HAVOK_ENTRY_ATTRIBUTE = "havok_entry"
PHYSICS_DESCRIPTOR_FORMAT = "<2h2Hi18f"
PHYSICS_DESCRIPTOR_SIZE = struct.calcsize(PHYSICS_DESCRIPTOR_FORMAT)
# Indexed by the value in the file.
MOTION_TYPES = ("STATIC", "KINEMATIC", "DYNAMIC")

HEADER_SIZE = 112
# Count and offset pairs in the header: objects, then collision groups, then depots 1 to 4.
OBJECT_TABLE_FIELD = 48
DEPOT_TABLE_FIELD = 64
SETTINGS_SIZE = 140
OBJECT_SIZE = 84
ENTITY_SIZE = 56
VISUAL_SIZE = 52
TRANSFORM_FORMAT = "<12f"
INSTANCE_DATA_FORMAT = "<5i"
INSTANCE_DATA_SIZE = struct.calcsize(INSTANCE_DATA_FORMAT)
INSTANCE_GROUP_FORMAT = "<10f2i"
INSTANCE_GROUP_SIZE = struct.calcsize(INSTANCE_GROUP_FORMAT)
INSTANCE_TRANSFORM_FORMAT = "<9f"
INSTANCE_TRANSFORM_SIZE = struct.calcsize(INSTANCE_TRANSFORM_FORMAT)
BVH_BRANCH_FORMAT = "<BB2x3f8i"
BVH_BRANCH_SIZE = struct.calcsize(BVH_BRANCH_FORMAT)
COLLIDER_INSTANCE_SIZE = 80
HAVOK_PARAMS_FORMAT = "<2i"
HAVOK_PARAMS_SIZE = struct.calcsize(HAVOK_PARAMS_FORMAT)
COLLISION_GROUP_FORMAT = "<3i"
COLLISION_GROUP_SIZE = struct.calcsize(COLLISION_GROUP_FORMAT)
COLLIDER_SIZE = 40
HAVOK_ENTRY_LIST_FORMAT = "<2i"
HAVOK_ENTRY_LIST_SIZE = struct.calcsize(HAVOK_ENTRY_LIST_FORMAT)
HAVOK_ENTRY_SIZE = 40
COLLISION_VERTEX_FORMAT = "<6f"
COLLISION_VERTEX_SIZE = struct.calcsize(COLLISION_VERTEX_FORMAT)


@dataclass(slots=True)
class FMPLOD:
    distance: float = 0.0
    nsk_file: str = ""
    emm_file: str = ""


@dataclass(slots=True)
class FMPVisual:
    name: str = ""
    i_04: int = 0
    lods: list[FMPLOD] = field(default_factory=list)
    emb_file: str = ""
    ema_file: str = ""
    shadow_nsk_file: str = ""
    material_ema_file: str = ""
    animation_update_rate: float = 60.0
    material_animation_update_rate: float = 60.0


@dataclass(slots=True)
class FMPEntity:
    i_04: int = 0
    visual: FMPVisual | None = None
    transform: mathutils.Matrix = field(default_factory=lambda: mathutils.Matrix.Identity(4))


@dataclass(slots=True)
class FMPInstanceTransform:
    matrix: mathutils.Matrix = field(default_factory=lambda: mathutils.Matrix.Identity(4))
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)


@dataclass(slots=True)
class FMPInstanceGroup:
    index: int = 0
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    max_distance: float = 0.0
    min_bounds: tuple[float, float, float] = (0.0, 0.0, 0.0)
    max_bounds: tuple[float, float, float] = (0.0, 0.0, 0.0)
    transforms: list[FMPInstanceTransform] = field(default_factory=list)


@dataclass(slots=True)
class FMPInstanceBVHNode:
    index: int = 0
    flags: int = 0
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    group_indices: list[int] = field(default_factory=list)
    children: list[FMPInstanceBVHNode] = field(default_factory=list)


@dataclass(slots=True)
class FMPInstanceData:
    groups: list[FMPInstanceGroup] = field(default_factory=list)
    bvh_root: FMPInstanceBVHNode | None = None


@dataclass(slots=True)
class FMPHavokGroupParameters:
    param1: int = 0
    param2: int = 0


@dataclass(slots=True)
class FMPPhysicsDescriptor:
    physics_material_index: int = -1
    motion_preset_index: int = -1
    i_04: int = 0
    motion_type: str = "STATIC"
    collision_layer: int = -1
    mass: float = 0.0
    initial_linear_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    initial_angular_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    center_of_mass: tuple[float, float, float] = (0.0, 0.0, 0.0)
    volume: float = 0.0
    inertia: tuple[float, float, float] = (0.0, 0.0, 0.0)
    quaternion: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)

    def pack(self) -> bytes:
        return struct.pack(
            PHYSICS_DESCRIPTOR_FORMAT,
            self.physics_material_index,
            self.motion_preset_index,
            self.i_04,
            MOTION_TYPES.index(self.motion_type),
            self.collision_layer,
            self.mass,
            *self.initial_linear_velocity,
            *self.initial_angular_velocity,
            *self.center_of_mass,
            self.volume,
            *self.inertia,
            *self.quaternion,
        )


@dataclass(slots=True)
class FMPColliderInstance:
    i_20: int = 0
    i_22: int = 0xFFFF
    f_24: float = 0.0
    breakable_state_delay: float = 0.0
    matrix: mathutils.Matrix = field(default_factory=lambda: mathutils.Matrix.Identity(4))
    havok_group_parameters: list[FMPHavokGroupParameters] = field(default_factory=list)
    physics_descriptor: FMPPhysicsDescriptor | None = None
    breakable_state_descriptor: FMPPhysicsDescriptor | None = None
    action_offset: int = 0


@dataclass(slots=True)
class FMPCollisionVertexData:
    faces: list[int] = field(default_factory=list)
    vertices: list[tuple[float, float, float]] = field(default_factory=list)


@dataclass(slots=True)
class FMPHavokEntry:
    fragment_group: int = 0
    offset: int = 0
    hvk_size: int = 0
    hvk_offset: int = 0
    # The entry owns face indices [I_28, I_28 + 3 * I_32) of the collider vertex data.
    i_28: int = 0
    i_32: int = 0


@dataclass(slots=True)
class FMPCollider:
    name: str = ""
    havok_entries: list[FMPHavokEntry] = field(default_factory=list)
    collision_vertex_data: FMPCollisionVertexData | None = None


@dataclass(slots=True)
class FMPCollisionGroup:
    collider_count: int = 0
    collider_offset: int = 0
    colliders: list[FMPCollider] = field(default_factory=list)


@dataclass(slots=True)
class FMPObject:
    idx: int = -1
    name: str = ""
    i_04: int = 0
    initial_entity_index: int = 0
    hitbox_group_index: int = 65535
    hitbox_instances_offset: int = 0
    action_offset: int = 0
    flags: int = 0
    f_32: float = 0.0
    entities: list[FMPEntity] = field(default_factory=list)
    transform: mathutils.Matrix = field(default_factory=lambda: mathutils.Matrix.Identity(4))
    instance_data: FMPInstanceData | None = None
    collider_instances: list[FMPColliderInstance] = field(default_factory=list)


@dataclass(slots=True)
class FMPSettings:
    width: tuple[float, float, float] = (1000.0, 1000.0, 1000.0)
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    near_distance: float = 0.1
    far_distance: float = 10000.0
    default_fov: float = math.radians(45.0)


@dataclass(slots=True)
class FMPFile:
    version: int = 0
    flags: int = 0x12
    i_12: int = 0
    settings: FMPSettings = field(default_factory=FMPSettings)
    objects: list[FMPObject] = field(default_factory=list)
    collision_groups: list[FMPCollisionGroup] = field(default_factory=list)


def sanitize_name(value: str, fallback: str) -> str:
    cleaned = (value or "").strip()
    if not cleaned:
        return fallback
    return cleaned.replace("\\", "_").replace("/", "_")


def to_blender_axis(matrix: mathutils.Matrix) -> mathutils.Matrix:
    return AXIS_XV2_TO_BLENDER @ matrix @ AXIS_BLENDER_TO_XV2


def to_xv2_axis(matrix: mathutils.Matrix) -> mathutils.Matrix:
    return AXIS_BLENDER_TO_XV2 @ matrix @ AXIS_XV2_TO_BLENDER


def pick_entity_lod(entity: FMPEntity) -> tuple[int, FMPLOD] | None:
    if entity.visual is None:
        return None
    for lod_index, lod in enumerate(entity.visual.lods):
        if lod.nsk_file:
            return lod_index, lod
    return None


def to_os_path(value: str) -> str:
    return value.replace("\\", os.sep).replace("/", os.sep)


def is_old_version(version: int) -> bool:
    return (version & 0xFFF00) == 0


def collider_vertex_fields_offset(collider_offset: int, old_version: bool) -> int:
    # New versions have a Havok geometry offset at +20 before the vertex data fields.
    return collider_offset + (20 if old_version else 24)


def resolve_nsk_path(base_dir: Path, nsk_value: str) -> Path:
    rel_path = to_os_path(nsk_value)
    candidate = (base_dir / rel_path).resolve()
    if candidate.exists():
        return candidate
    return base_dir / rel_path


def iter_object_instance_matrices(object_data: FMPObject) -> list[mathutils.Matrix]:
    base = object_data.transform
    instance_data = object_data.instance_data
    if instance_data is None:
        return [base]
    matrices = [base @ t.matrix for group in instance_data.groups for t in group.transforms]
    return matrices or [base]


def _floats(values) -> list[float]:
    return [float(value) for value in values]


def serialize_instance_data(instance_data: FMPInstanceData | None) -> dict | None:
    if instance_data is None:
        return None
    groups = [
        {
            "index": int(group.index),
            "center": _floats(group.center),
            "max_distance": float(group.max_distance),
            "min_bounds": _floats(group.min_bounds),
            "max_bounds": _floats(group.max_bounds),
            "transforms": [
                {
                    "position": _floats(transform.position),
                    "rotation": _floats(transform.rotation),
                    "scale": _floats(transform.scale),
                }
                for transform in group.transforms
            ],
        }
        for group in instance_data.groups
    ]
    bvh_root = instance_data.bvh_root
    return {"groups": groups, "bvh_root": asdict(bvh_root) if bvh_root is not None else None}


def normalize_cache_path(path_value: str) -> str:
    if not path_value:
        return ""
    return os.path.normcase(os.path.normpath(os.path.abspath(path_value)))


def _read_depot_strings(data: bytes, depot_offset: int, depot_count: int) -> list[str]:
    if depot_count <= 0 or not is_valid_offset(data, depot_offset, depot_count * 4):
        return []

    values: list[str] = []
    for index in range(depot_count):
        value_offset = i32(data, depot_offset + (index * 4))
        if is_valid_offset(data, value_offset):
            values.append(read_cstring(data, value_offset))
        else:
            values.append("")
    return values


def _depot_value(values: list[str], index: int) -> str:
    if 0 <= index < len(values):
        return values[index]
    return ""


def read_table_fields(data: bytes) -> tuple[int, int, int, int]:
    # Object count, object offset, collision group count, collision group offset.
    return struct.unpack_from("<4i", data, OBJECT_TABLE_FIELD)


def _read_transform(data: bytes, offset: int) -> mathutils.Matrix:
    values = struct.unpack_from(TRANSFORM_FORMAT, data, offset)
    row_matrix = mathutils.Matrix(
        (
            (values[0], values[1], values[2], 0.0),
            (values[3], values[4], values[5], 0.0),
            (values[6], values[7], values[8], 0.0),
            (values[9], values[10], values[11], 1.0),
        )
    )

    return row_matrix.transposed()


def pack_transform(matrix: mathutils.Matrix) -> bytes:
    row = matrix.transposed()
    return struct.pack(
        TRANSFORM_FORMAT, *(row[row_index][col] for row_index in range(4) for col in range(3))
    )


def _read_instance_transform(data: bytes, offset: int) -> FMPInstanceTransform:
    values = struct.unpack_from(INSTANCE_TRANSFORM_FORMAT, data, offset)
    position, rotation, scale = values[0:3], values[3:6], values[6:9]
    return FMPInstanceTransform(
        matrix=mathutils.Matrix.LocRotScale(position, mathutils.Euler(rotation, "XYZ"), scale),
        position=position,
        rotation=tuple(math.degrees(value) for value in rotation),
        scale=scale,
    )


def pack_instance_transform(transform: FMPInstanceTransform) -> bytes:
    return struct.pack(
        INSTANCE_TRANSFORM_FORMAT,
        *transform.position,
        *(math.radians(value) for value in transform.rotation),
        *transform.scale,
    )


def _read_instance_group(
    data: bytes,
    offset: int,
    index: int,
    node_transform_offset: int,
    node_transform_count: int,
) -> FMPInstanceGroup:
    group = FMPInstanceGroup(index=index)
    values = struct.unpack_from(INSTANCE_GROUP_FORMAT, data, offset)
    group.center = values[0:3]
    group.max_distance = values[3]
    group.min_bounds = values[4:7]
    group.max_bounds = values[7:10]
    transform_count, node_transform_index = values[10:12]

    if (
        transform_count <= 0
        or node_transform_index < 0
        or node_transform_count <= 0
        or node_transform_offset <= 0
    ):
        return group

    read_count = min(transform_count, max(0, node_transform_count - node_transform_index))
    first_transform_offset = node_transform_offset + (
        node_transform_index * INSTANCE_TRANSFORM_SIZE
    )
    if read_count <= 0 or not is_valid_offset(
        data, first_transform_offset, read_count * INSTANCE_TRANSFORM_SIZE
    ):
        return group

    for transform_index in range(read_count):
        transform_offset = first_transform_offset + (transform_index * INSTANCE_TRANSFORM_SIZE)
        group.transforms.append(_read_instance_transform(data, transform_offset))

    return group


def pack_instance_group(group: FMPInstanceGroup, transform_count: int, first_index: int) -> bytes:
    return struct.pack(
        INSTANCE_GROUP_FORMAT,
        *group.center,
        group.max_distance,
        *group.min_bounds,
        *group.max_bounds,
        transform_count,
        first_index,
    )


def _read_instance_bvh_node(
    data: bytes,
    offset: int,
    index: int = 0,
    depth: int = 0,
) -> FMPInstanceBVHNode | None:
    if depth > 64 or not is_valid_offset(data, offset, 4):
        return None

    is_leaf, flags, indices_count = struct.unpack_from("<BBH", data, offset)
    node = FMPInstanceBVHNode(index=index, flags=flags)
    if is_leaf == 0:
        if not is_valid_offset(data, offset, BVH_BRANCH_SIZE):
            return node
        values = struct.unpack_from(BVH_BRANCH_FORMAT, data, offset)
        node.center = values[2:5]
        for child_index, child_offset in enumerate(values[5:]):
            if child_offset <= 0 or child_offset == offset:
                continue
            child_node = _read_instance_bvh_node(
                data, child_offset, index=child_index, depth=depth + 1
            )
            if child_node is not None:
                node.children.append(child_node)
    elif is_leaf == 1 and is_valid_offset(data, offset + 4, indices_count * 2):
        node.group_indices = list(struct.unpack_from(f"<{indices_count}H", data, offset + 4))
    return node


def _read_instance_data(data: bytes, offset: int) -> FMPInstanceData | None:
    if not is_valid_offset(data, offset, INSTANCE_DATA_SIZE):
        return None

    (
        node_transform_count,
        node_count,
        node_offset,
        hierarchy_node_offset,
        node_transform_offset,
    ) = struct.unpack_from(INSTANCE_DATA_FORMAT, data, offset)

    if node_count <= 0 and hierarchy_node_offset <= 0:
        return None

    instance_data = FMPInstanceData()

    if node_count > 0 and is_valid_offset(data, node_offset, node_count * INSTANCE_GROUP_SIZE):
        instance_data.groups = [
            _read_instance_group(
                data,
                node_offset + (node_index * INSTANCE_GROUP_SIZE),
                node_index,
                node_transform_offset,
                node_transform_count,
            )
            for node_index in range(node_count)
        ]

    if hierarchy_node_offset > 0:
        instance_data.bvh_root = _read_instance_bvh_node(data, hierarchy_node_offset)

    return instance_data if (instance_data.groups or instance_data.bvh_root is not None) else None


def _read_havok_group_parameters(
    data: bytes,
    offset: int,
    count: int,
) -> list[FMPHavokGroupParameters]:
    size = count * HAVOK_PARAMS_SIZE
    if count <= 0 or offset <= 0 or not is_valid_offset(data, offset, size):
        return []
    return [
        FMPHavokGroupParameters(*values)
        for values in struct.iter_unpack(HAVOK_PARAMS_FORMAT, data[offset : offset + size])
    ]


def _read_physics_descriptor(data: bytes, offset: int) -> FMPPhysicsDescriptor | None:
    if offset <= 0 or not is_valid_offset(data, offset, PHYSICS_DESCRIPTOR_SIZE):
        return None

    values = struct.unpack_from(PHYSICS_DESCRIPTOR_FORMAT, data, offset)
    if values[3] >= len(MOTION_TYPES):
        raise ValueError(
            f"Physics descriptor at offset {offset} has unknown motion type {values[3]}."
        )
    return FMPPhysicsDescriptor(
        *values[:3],
        MOTION_TYPES[values[3]],
        *values[4:6],
        initial_linear_velocity=values[6:9],
        initial_angular_velocity=values[9:12],
        center_of_mass=values[12:15],
        volume=values[15],
        inertia=values[16:19],
        quaternion=values[19:23],
    )


def _read_settings(data: bytes, offset: int) -> FMPSettings:
    if not is_valid_offset(data, offset, SETTINGS_SIZE):
        return FMPSettings()
    values = struct.unpack_from("<6f", data, offset)
    near_distance, far_distance, default_fov = struct.unpack_from("<3f", data, offset + 128)
    return FMPSettings(values[0:3], values[3:6], near_distance, far_distance, default_fov)


def pack_settings_into(buffer: bytearray, offset: int, settings: FMPSettings) -> None:
    struct.pack_into("<6f", buffer, offset, *settings.width, *settings.center)
    struct.pack_into(
        "<3f",
        buffer,
        offset + 128,
        settings.near_distance,
        settings.far_distance,
        settings.default_fov,
    )


def _read_collider_instance(data: bytes, offset: int) -> FMPColliderInstance:
    instance = FMPColliderInstance()
    (
        params_count,
        params_offset,
        physics_descriptor_offset,
        breakable_state_descriptor_offset,
        instance.action_offset,
        instance.i_20,
        instance.i_22,
        instance.f_24,
        instance.breakable_state_delay,
    ) = struct.unpack_from("<5i2H2f", data, offset)
    instance.matrix = _read_transform(data, offset + 32)
    instance.havok_group_parameters = _read_havok_group_parameters(
        data, params_offset, params_count
    )
    instance.physics_descriptor = _read_physics_descriptor(data, physics_descriptor_offset)
    instance.breakable_state_descriptor = _read_physics_descriptor(
        data, breakable_state_descriptor_offset
    )
    return instance


def pack_collider_instance_fields_into(
    buffer: bytearray, offset: int, collider: FMPColliderInstance
) -> None:
    if collider.action_offset > 0:
        struct.pack_into("<i", buffer, offset + 16, collider.action_offset)
    struct.pack_into(
        "<2H2f",
        buffer,
        offset + 20,
        collider.i_20 & 0xFFFF,
        collider.i_22 & 0xFFFF,
        collider.f_24,
        collider.breakable_state_delay,
    )
    buffer[offset + 32 : offset + COLLIDER_INSTANCE_SIZE] = pack_transform(collider.matrix)


def _read_collider_instances(
    data: bytes,
    offset: int,
    count: int,
) -> list[FMPColliderInstance]:
    if (
        count <= 0
        or offset <= 0
        or not is_valid_offset(data, offset, count * COLLIDER_INSTANCE_SIZE)
    ):
        return []

    return [
        _read_collider_instance(data, offset + (index * COLLIDER_INSTANCE_SIZE))
        for index in range(count)
    ]


def _read_collision_vertex_data(
    data: bytes,
    vertex_offset: int,
    vertex_count: int,
    face_indices_offset: int,
    face_indices_count: int,
) -> FMPCollisionVertexData | None:
    if vertex_count <= 0 or face_indices_count <= 0:
        return None
    if vertex_offset <= 0 or face_indices_offset <= 0:
        return None
    vertex_size = vertex_count * COLLISION_VERTEX_SIZE
    if not is_valid_offset(data, vertex_offset, vertex_size):
        return None
    if not is_valid_offset(data, face_indices_offset, face_indices_count * 2):
        return None

    vertex_bytes = data[vertex_offset : vertex_offset + vertex_size]
    return FMPCollisionVertexData(
        faces=list(struct.unpack_from(f"<{face_indices_count}H", data, face_indices_offset)),
        vertices=[
            values[0:3] for values in struct.iter_unpack(COLLISION_VERTEX_FORMAT, vertex_bytes)
        ],
    )


def _read_havok_entries(
    data: bytes,
    list_offset: int,
    list_count: int,
) -> list[FMPHavokEntry]:
    if (
        list_count <= 0
        or list_offset <= 0
        or not is_valid_offset(data, list_offset, list_count * HAVOK_ENTRY_LIST_SIZE)
    ):
        return []

    entries: list[FMPHavokEntry] = []
    for group_index in range(list_count):
        group_entry_count, group_entries_offset = struct.unpack_from(
            HAVOK_ENTRY_LIST_FORMAT, data, list_offset + (group_index * HAVOK_ENTRY_LIST_SIZE)
        )
        if (
            group_entry_count <= 0
            or group_entries_offset <= 0
            or not is_valid_offset(data, group_entries_offset, group_entry_count * HAVOK_ENTRY_SIZE)
        ):
            continue

        for entry_index in range(group_entry_count):
            entry_offset = group_entries_offset + (entry_index * HAVOK_ENTRY_SIZE)
            entries.append(
                FMPHavokEntry(
                    fragment_group=i32(data, entry_offset + 0),
                    offset=entry_offset,
                    hvk_size=i32(data, entry_offset + 16),
                    hvk_offset=i32(data, entry_offset + 20),
                    i_28=i32(data, entry_offset + 28),
                    i_32=i32(data, entry_offset + 32),
                )
            )

    return entries


def pack_havok_mesh_entry_into(
    buffer: bytearray,
    entry_offset: int,
    hvk_size: int,
    hvk_offset: int,
    first_face_index: int,
    triangle_count: int,
) -> None:
    # I_08 = face index count, I_28 = first face index, I_32 = triangle count.
    struct.pack_into("<i", buffer, entry_offset + 8, triangle_count * 3)
    struct.pack_into("<2i", buffer, entry_offset + 16, hvk_size, hvk_offset)
    struct.pack_into("<2i", buffer, entry_offset + 28, first_face_index, triangle_count)


def read_collider_havok_entries(data: bytes, collider_offset: int) -> list[FMPHavokEntry]:
    if not is_valid_offset(data, collider_offset, COLLIDER_SIZE):
        return []
    return _read_havok_entries(
        data, i32(data, collider_offset + 16), i32(data, collider_offset + 12)
    )


def collision_face_entries(entries: list[FMPHavokEntry], face_index_count: int) -> list[int]:
    triangle_count = face_index_count // 3
    # A single entry owns every face, also where its I_28/I_08 range does not cover them.
    if len(entries) == 1:
        return [0] * triangle_count
    # Mesh entries also store their face index count in Flags. Convex entries store 0 there.
    face_entries = [-1] * triangle_count
    for entry_index, entry in enumerate(entries):
        if entry.i_32 <= 0 or entry.i_28 < 0:
            continue
        first = entry.i_28 // 3
        for triangle_index in range(first, min(triangle_count, first + entry.i_32)):
            face_entries[triangle_index] = entry_index
    return face_entries


def collision_triangles(
    vertex_count: int,
    face_indices: list[int],
) -> list[tuple[int, tuple[int, int, int]]]:
    triangles: list[tuple[int, tuple[int, int, int]]] = []
    for triangle_index in range(len(face_indices) // 3):
        index0, index1, index2 = face_indices[triangle_index * 3 : triangle_index * 3 + 3]
        if index0 in (index1, index2) or index1 == index2:
            continue
        if max(index0, index1, index2) >= vertex_count:
            continue
        triangles.append((triangle_index, (index0, index1, index2)))
    return triangles


def _read_collision_group_collider(data: bytes, offset: int, old_version: bool) -> FMPCollider:
    collider = FMPCollider()
    name_offset = i32(data, offset + 0)
    if name_offset != -1 and is_valid_offset(data, name_offset):
        collider.name = read_cstring(data, name_offset)
    collider.havok_entries = read_collider_havok_entries(data, offset)
    vertex_count, vertex_offset, face_count, face_offset = struct.unpack_from(
        "<4i", data, collider_vertex_fields_offset(offset, old_version)
    )
    collider.collision_vertex_data = _read_collision_vertex_data(
        data, vertex_offset, max(0, vertex_count), face_offset, max(0, face_count)
    )
    return collider


def _read_collision_groups(
    data: bytes,
    offset: int,
    count: int,
    old_version: bool,
) -> list[FMPCollisionGroup]:
    if count <= 0 or offset <= 0 or not is_valid_offset(data, offset, count * COLLISION_GROUP_SIZE):
        return []

    groups: list[FMPCollisionGroup] = []
    for index in range(count):
        _name_offset, collider_count, collider_offset = struct.unpack_from(
            COLLISION_GROUP_FORMAT, data, offset + (index * COLLISION_GROUP_SIZE)
        )
        group = FMPCollisionGroup(
            collider_count=max(collider_count, 0),
            collider_offset=collider_offset,
        )
        groups.append(group)
        if (
            group.collider_count <= 0
            or group.collider_offset <= 0
            or not is_valid_offset(
                data, group.collider_offset, group.collider_count * COLLIDER_SIZE
            )
        ):
            continue
        group.colliders = [
            _read_collision_group_collider(
                data,
                group.collider_offset + (collider_index * COLLIDER_SIZE),
                old_version,
            )
            for collider_index in range(group.collider_count)
        ]

    return groups


def _read_visual(data: bytes, offset: int, depots: tuple[list[str], ...]) -> FMPVisual:
    nsk_depot, emb_depot, emm_depot, ema_depot = depots
    visual = FMPVisual()
    (
        name_offset,
        visual.i_04,
        lod_count,
        nsk_field,
        emb_index,
        emm_field,
        shadow_nsk_index,
        _depot5_index,
        ema_index,
        material_ema_index,
        visual.animation_update_rate,
        visual.material_animation_update_rate,
    ) = struct.unpack_from("<10i2f", data, offset)
    if is_valid_offset(data, name_offset):
        visual.name = read_cstring(data, name_offset)
    visual.emb_file = _depot_value(emb_depot, emb_index)
    visual.ema_file = _depot_value(ema_depot, ema_index)
    visual.shadow_nsk_file = _depot_value(nsk_depot, shadow_nsk_index)
    visual.material_ema_file = _depot_value(ema_depot, material_ema_index)

    # One LOD stores its depot indices and distance inline, more LODs store table offsets.
    lod_count = max(lod_count, 0)
    if lod_count <= 1:
        visual.lods.append(
            FMPLOD(
                distance=f32(data, offset + 48),
                nsk_file=_depot_value(nsk_depot, nsk_field),
                emm_file=_depot_value(emm_depot, emm_field),
            )
        )
        return visual

    distance_field = i32(data, offset + 48)

    def read_table(table_offset: int, read, default):
        if table_offset == 0 or not is_valid_offset(data, table_offset, lod_count * 4):
            return [default] * lod_count
        return [read(data, table_offset + (lod_index * 4)) for lod_index in range(lod_count)]

    for nsk_index, emm_index, distance in zip(
        read_table(nsk_field, i32, -1),
        read_table(emm_field, i32, -1),
        read_table(distance_field, f32, 0.0),
        strict=True,
    ):
        visual.lods.append(
            FMPLOD(
                distance=distance,
                nsk_file=_depot_value(nsk_depot, nsk_index),
                emm_file=_depot_value(emm_depot, emm_index),
            )
        )

    return visual


def pack_visual_fields_into(buffer: bytearray, offset: int, visual: FMPVisual) -> None:
    struct.pack_into("<i", buffer, offset + 4, visual.i_04)
    struct.pack_into(
        "<2f",
        buffer,
        offset + 40,
        visual.animation_update_rate,
        visual.material_animation_update_rate,
    )
    if len(visual.lods) == 1:
        struct.pack_into("<f", buffer, offset + 48, visual.lods[0].distance)


def _read_entity(data: bytes, offset: int, depots: tuple[list[str], ...]) -> FMPEntity:
    entity = FMPEntity()
    visual_offset, entity.i_04 = struct.unpack_from("<2i", data, offset)
    entity.transform = _read_transform(data, offset + 8)
    if is_valid_offset(data, visual_offset, VISUAL_SIZE):
        entity.visual = _read_visual(data, visual_offset, depots)
    return entity


def pack_entity_fields_into(buffer: bytearray, offset: int, entity: FMPEntity) -> None:
    struct.pack_into("<i", buffer, offset + 4, entity.i_04)
    buffer[offset + 8 : offset + ENTITY_SIZE] = pack_transform(entity.transform)


def _read_object(
    data: bytes,
    object_index: int,
    offset: int,
    depots: tuple[list[str], ...],
    collision_groups: list[FMPCollisionGroup],
) -> FMPObject:
    obj = FMPObject(idx=object_index)
    (
        name_offset,
        obj.i_04,
        obj.initial_entity_index,
        obj.hitbox_group_index,
        obj.flags,
        obj.hitbox_instances_offset,
        obj.action_offset,
        entity_count,
        entity_offset,
        hierarchy_offset,
        obj.f_32,
    ) = struct.unpack_from("<i4H5if", data, offset)
    if is_valid_offset(data, name_offset):
        obj.name = read_cstring(data, name_offset)
    obj.transform = _read_transform(data, offset + 36)

    if entity_count > 0 and is_valid_offset(data, entity_offset, entity_count * ENTITY_SIZE):
        obj.entities = [
            _read_entity(data, entity_offset + (entity_index * ENTITY_SIZE), depots)
            for entity_index in range(entity_count)
        ]

    if hierarchy_offset > 0:
        obj.instance_data = _read_instance_data(data, hierarchy_offset)

    if (
        0 <= obj.hitbox_group_index < len(collision_groups)
        and obj.hitbox_group_index != 0xFFFF
        and obj.hitbox_instances_offset > 0
    ):
        obj.collider_instances = _read_collider_instances(
            data,
            obj.hitbox_instances_offset,
            collision_groups[obj.hitbox_group_index].collider_count,
        )

    return obj


def pack_object_fields_into(buffer: bytearray, offset: int, obj: FMPObject) -> None:
    struct.pack_into(
        "<2H", buffer, offset + 4, obj.i_04 & 0xFFFF, obj.initial_entity_index & 0xFFFF
    )
    struct.pack_into("<H", buffer, offset + 10, obj.flags & 0xFFFF)
    struct.pack_into("<f", buffer, offset + 32, obj.f_32)
    buffer[offset + 36 : offset + OBJECT_SIZE] = pack_transform(obj.transform)


def parse_fmp_bytes(data: bytes) -> FMPFile:
    if len(data) < HEADER_SIZE:
        raise ValueError("FMP file is too small.")

    if i32(data, 0) != FMP_SIGNATURE:
        raise ValueError("Invalid FMP signature. This is not a .map file.")

    version = i32(data, 4)
    object_count, object_offset, collision_group_count, collision_group_offset = read_table_fields(
        data
    )
    depot_fields = struct.unpack_from("<8i", data, DEPOT_TABLE_FIELD)
    depots = tuple(
        _read_depot_strings(data, depot_fields[index + 1], depot_fields[index])
        for index in range(0, 8, 2)
    )
    collision_groups = _read_collision_groups(
        data, collision_group_offset, collision_group_count, is_old_version(version)
    )

    fmp = FMPFile(
        version=version,
        flags=i32(data, 8),
        i_12=i32(data, 12),
        settings=_read_settings(data, i32(data, 16)),
        collision_groups=collision_groups,
    )
    if object_count <= 0:
        return fmp

    if not is_valid_offset(data, object_offset, object_count * OBJECT_SIZE):
        raise ValueError("The FMP object table points outside the file.")

    fmp.objects = [
        _read_object(data, index, object_offset + (index * OBJECT_SIZE), depots, collision_groups)
        for index in range(object_count)
    ]
    return fmp


def parse_fmp(path: str | Path) -> FMPFile:
    return parse_fmp_bytes(Path(path).read_bytes())
