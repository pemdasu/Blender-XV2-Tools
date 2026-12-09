from __future__ import annotations

import copy
import json
import math
import os
import struct
from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, fields
from pathlib import Path

import bpy
import mathutils

from ...utils.binary import i32, is_valid_offset, pad_to
from ..consts import (
    AXIS3_BLENDER_TO_XV2,
    FMP_ENTITY_NAME_RE,
    FMP_OBJECT_NAME_RE,
    strip_blender_duplicate_suffix,
)
from .FMP import (
    BVH_BRANCH_FORMAT,
    COLLIDER_INSTANCE_SIZE,
    COLLIDER_SIZE,
    COLLISION_GROUP_FORMAT,
    COLLISION_GROUP_SIZE,
    COLLISION_VERTEX_FORMAT,
    COLLISION_VERTEX_SIZE,
    DEPOT_TABLE_FIELD,
    ENTITY_SIZE,
    FMP_SIGNATURE,
    FMPLOD,
    HAVOK_ENTRY_ATTRIBUTE,
    HAVOK_PARAMS_FORMAT,
    HAVOK_PARAMS_SIZE,
    HEADER_SIZE,
    INSTANCE_DATA_FORMAT,
    INSTANCE_DATA_SIZE,
    INSTANCE_GROUP_SIZE,
    INSTANCE_TRANSFORM_SIZE,
    OBJECT_SIZE,
    OBJECT_TABLE_FIELD,
    PHYSICS_DESCRIPTOR_SIZE,
    SETTINGS_SIZE,
    VISUAL_SIZE,
    FMPColliderInstance,
    FMPEntity,
    FMPFile,
    FMPHavokEntry,
    FMPHavokGroupParameters,
    FMPInstanceBVHNode,
    FMPInstanceData,
    FMPInstanceGroup,
    FMPInstanceTransform,
    FMPObject,
    FMPPhysicsDescriptor,
    FMPSettings,
    FMPVisual,
    collider_vertex_fields_offset,
    collision_face_entries,
    collision_triangles,
    is_old_version,
    normalize_cache_path,
    pack_collider_instance_fields_into,
    pack_entity_fields_into,
    pack_havok_mesh_entry_into,
    pack_instance_group,
    pack_instance_transform,
    pack_object_fields_into,
    pack_settings_into,
    pack_visual_fields_into,
    parse_fmp_bytes,
    read_collider_havok_entries,
    read_table_fields,
    to_os_path,
    to_xv2_axis,
)

HVK_EXTERN_MESH_SHAPE = "hknpExternMeshShape"
HVK_SIMD_NODE_SIZE = 112
EMPTY_LAYER_MATRIX_SIZE = 508
COLLISION_POSITION_TOLERANCE = 1e-4


@dataclass(slots=True)
class CollisionMeshData:
    name: str
    vertices: list[tuple[float, float, float]]
    faces: list[int]
    face_entries: list[int] | None
    fragment_groups: list[int]


@dataclass(slots=True)
class FMPExportInstance:
    index: int
    transform_matrix: mathutils.Matrix = field(default_factory=lambda: mathutils.Matrix.Identity(4))


@dataclass(slots=True)
class FMPExportObject:
    index: int | None
    name: str
    i_04: int
    initial_entity_index: int
    flags: int
    f_32: float
    instance_data_json: str
    instances: list[FMPExportInstance] = field(default_factory=list)
    # Each entity keeps its source entity index, or None for a new entity.
    entities: list[tuple[int | None, FMPEntity]] = field(default_factory=list)
    collider_instances: list[FMPColliderInstance] = field(default_factory=list)
    collision_meshes: dict[int, CollisionMeshData] = field(default_factory=dict)


@dataclass(slots=True)
class FMPExportPlan:
    source_path: str
    version: int
    flags: int
    i_12: int
    settings: FMPSettings
    objects: list[FMPExportObject] = field(default_factory=list)


def _is_map_object(obj: bpy.types.Object) -> bool:
    if obj.type != "EMPTY":
        return False
    if obj.xv2_map.role == "OBJECT" or FMP_OBJECT_NAME_RE.match(obj.name) is not None:
        return True
    return any(
        child.type == "ARMATURE" or _is_entity(child) or _is_collider(child)
        for child in obj.children
    )


def _is_entity(obj: bpy.types.Object) -> bool:
    return obj.type == "EMPTY" and (obj.xv2_map.role == "ENTITY" or "_entity" in obj.name)


def _get_map_root() -> bpy.types.Object | None:
    active_obj = bpy.context.active_object
    if active_obj and active_obj.xv2_map.role == "MAP":
        return active_obj
    parent = active_obj.parent if active_obj else None
    if parent and parent.xv2_map.role == "MAP":
        return parent
    return None


def _is_collider(obj: bpy.types.Object) -> bool:
    return obj.type == "EMPTY" and obj.xv2_map.role == "COLLIDER"


def _object_name(obj: bpy.types.Object) -> str:
    match = FMP_OBJECT_NAME_RE.match(obj.name)
    if match is not None:
        return match.group("base")
    stripped_name = strip_blender_duplicate_suffix(obj.name).strip()
    if stripped_name:
        return stripped_name
    return obj.xv2_map.object_name or obj.name


def _instance_index(obj: bpy.types.Object, default_index: int) -> int:
    if obj.xv2_map.instance_index >= 0:
        return obj.xv2_map.instance_index
    match = FMP_OBJECT_NAME_RE.match(obj.name)
    if match is None:
        return default_index
    inst_token = match.group("instance")
    return int(inst_token) if inst_token else default_index


def _get_entity_lods(entity_obj: bpy.types.Object) -> list[FMPLOD]:
    props = entity_obj.xv2_map
    lods = [
        FMPLOD(distance=item.distance, nsk_file=item.nsk_file, emm_file=item.emm_file)
        for item in sorted(props.lods, key=lambda item: (item.index, item.distance))
    ]
    if not lods and (props.nsk_file or props.emm_file):
        lods.append(
            FMPLOD(distance=props.lod_distance, nsk_file=props.nsk_file, emm_file=props.emm_file)
        )

    if not lods:
        arm_child = next((child for child in entity_obj.children if child.type == "ARMATURE"), None)
        if arm_child is not None:
            lods.append(_armature_lod(arm_child))

    return lods


def _armature_lod(arm_obj: bpy.types.Object) -> FMPLOD:
    nsk_name = arm_obj.xv2_armature.nsk_name or arm_obj.name
    nsk_file = f"{nsk_name}.nsk" if nsk_name and not nsk_name.lower().endswith(".nsk") else nsk_name
    emm_file = f"{nsk_file[:-4]}.emm" if nsk_file.lower().endswith(".nsk") else ""
    return FMPLOD(distance=10000.0, nsk_file=nsk_file, emm_file=emm_file)


def _entity_name(entity_obj: bpy.types.Object, fallback: str) -> str:
    if entity_obj.xv2_map.has_visual:
        return entity_obj.xv2_map.visual_name
    match = FMP_ENTITY_NAME_RE.match(entity_obj.name)
    if match is not None:
        return match.group("entity")
    return fallback


def _build_entity_from_empty(
    entity_obj: bpy.types.Object, fallback_index: int
) -> tuple[int | None, FMPEntity]:
    props = entity_obj.xv2_map
    visual = FMPVisual(
        name=_entity_name(entity_obj, f"entity_{fallback_index:03d}"),
        i_04=props.visual_i04,
        lods=_get_entity_lods(entity_obj),
        emb_file=props.emb_file,
        ema_file=props.ema_file,
        shadow_nsk_file=props.shadow_nsk_file,
        material_ema_file=props.material_ema_file,
        animation_update_rate=props.animation_update_rate,
        material_animation_update_rate=props.material_animation_update_rate,
    )
    entity = FMPEntity(
        i_04=props.entity_i04,
        visual=visual,
        transform=to_xv2_axis(entity_obj.matrix_local.copy()),
    )
    return (props.entity_index if props.entity_index >= 0 else None), entity


def _build_entity_from_armature(arm_obj: bpy.types.Object) -> tuple[int | None, FMPEntity]:
    visual = FMPVisual(name=arm_obj.name, lods=[_armature_lod(arm_obj)])
    return None, FMPEntity(visual=visual, transform=to_xv2_axis(arm_obj.matrix_local.copy()))


def _collect_entities(obj_empty: bpy.types.Object) -> list[tuple[int | None, FMPEntity]]:
    entity_children = [child for child in obj_empty.children if _is_entity(child)]
    if entity_children:
        return [
            _build_entity_from_empty(entity_obj, fallback_index)
            for fallback_index, entity_obj in enumerate(entity_children)
        ]

    armatures = [child for child in obj_empty.children if child.type == "ARMATURE"]
    return [_build_entity_from_armature(armature_obj) for armature_obj in armatures]


def _iter_descendants(root_obj: bpy.types.Object) -> Iterator[bpy.types.Object]:
    stack = list(root_obj.children)
    while stack:
        current = stack.pop()
        yield current
        stack.extend(current.children)


def _resolve_entity_nsk_path(entity_obj: bpy.types.Object) -> str:
    props = entity_obj.xv2_map
    direct_nsk = props.nsk_file.strip()
    if direct_nsk:
        return direct_nsk

    for item in props.lods:
        if item.index == props.lod_index:
            return item.nsk_file.strip()
    return next((item.nsk_file.strip() for item in props.lods if item.nsk_file.strip()), "")


def _find_entity_armature(entity_obj: bpy.types.Object) -> bpy.types.Object | None:
    for child in entity_obj.children:
        if child.type == "ARMATURE":
            return child

    for child in entity_obj.children:
        if child.instance_type != "COLLECTION" or child.instance_collection is None:
            continue
        for collection_obj in child.instance_collection.all_objects:
            if collection_obj.type == "ARMATURE":
                return collection_obj

    for descendant in _iter_descendants(entity_obj):
        if descendant.type == "ARMATURE":
            return descendant

    return None


def _export_linked_nsk_files(
    map_output_path: str,
    map_root: bpy.types.Object,
    warn: Callable[[str], None],
) -> tuple[int, int]:
    from ..NSK.exporter import export_nsk

    map_output = Path(map_output_path).resolve()
    output_base = map_output.parent
    map_stem = map_output.stem.strip()
    stage_folder_name = map_stem.split("_", 1)[0].strip() if map_stem else ""
    stage_output_base = output_base / stage_folder_name if stage_folder_name else output_base
    entity_objects = [obj for obj in _iter_descendants(map_root) if _is_entity(obj)]
    active_obj = bpy.context.active_object
    active_entity: bpy.types.Object | None = None
    while active_obj is not None:
        if _is_entity(active_obj):
            active_entity = active_obj
            break
        active_obj = active_obj.parent
    if active_entity is not None:
        entity_objects.sort(key=lambda obj: 0 if obj is active_entity else 1)
    exported_paths: set[str] = set()
    export_success = 0
    export_failed = 0

    for entity_obj in entity_objects:
        nsk_relative = _resolve_entity_nsk_path(entity_obj)
        if not nsk_relative:
            continue

        nsk_armature = _find_entity_armature(entity_obj)
        if nsk_armature is None:
            warn(f"NSK export skipped '{entity_obj.name}': no armature found.")
            continue

        nsk_target_path = Path(to_os_path(nsk_relative))
        if nsk_target_path.is_absolute():
            output_path = nsk_target_path
        else:
            first_part = nsk_target_path.parts[0] if nsk_target_path.parts else ""
            if stage_folder_name and first_part.lower() == stage_folder_name.lower():
                output_path = output_base / nsk_target_path
            else:
                output_path = stage_output_base / nsk_target_path

        dedupe_key = normalize_cache_path(str(output_path))
        if dedupe_key in exported_paths:
            continue

        output_path.parent.mkdir(parents=True, exist_ok=True)
        ok, error = export_nsk(str(output_path), nsk_armature)
        if ok:
            exported_paths.add(dedupe_key)
            export_success += 1
        else:
            export_failed += 1
            warn(
                f"Could not export NSK '{output_path.name}' for '{entity_obj.name}': "
                f"{error or 'unknown error'}"
            )

    return export_success, export_failed


def _physics_descriptor_from_props(props) -> FMPPhysicsDescriptor | None:
    if not props.enabled:
        return None
    values = {}
    for item in fields(FMPPhysicsDescriptor):
        value = getattr(props, item.name)
        values[item.name] = value if isinstance(value, (int, float, str)) else tuple(value)
    return FMPPhysicsDescriptor(**values)


def _collect_colliders(obj_empty: bpy.types.Object) -> list[FMPColliderInstance]:
    collider_empties = [child for child in obj_empty.children if _is_collider(child)]
    collider_empties.sort(
        key=lambda obj: (
            obj.xv2_map.collider_index if obj.xv2_map.collider_index >= 0 else 10_000_000,
            obj.name,
        )
    )

    colliders: list[FMPColliderInstance] = []
    for collider_empty in collider_empties:
        props = collider_empty.xv2_map
        collider = FMPColliderInstance(
            i_20=props.collider_i20,
            i_22=props.collider_i22,
            f_24=props.collider_f24,
            breakable_state_delay=props.breakable_state_delay,
            matrix=to_xv2_axis(collider_empty.matrix_local.copy()),
            action_offset=props.action_offset,
        )
        collider.havok_group_parameters = [
            FMPHavokGroupParameters(param1=item.param1, param2=item.param2)
            for item in props.havok_params
        ]
        collider.physics_descriptor = _physics_descriptor_from_props(props.physics_descriptor)
        collider.breakable_state_descriptor = _physics_descriptor_from_props(
            props.breakable_state_descriptor
        )
        colliders.append(collider)

    return colliders


def _to_xv2_point(position: mathutils.Vector) -> tuple[float, float, float]:
    vec = AXIS3_BLENDER_TO_XV2 @ position
    return (float(vec.x), float(vec.y), float(vec.z))


def _read_face_entries(mesh_data: bpy.types.Mesh) -> list[int] | None:
    attribute = mesh_data.attributes.get(HAVOK_ENTRY_ATTRIBUTE)
    if attribute is None or attribute.domain != "FACE" or attribute.data_type != "INT":
        return None
    values = [0] * len(attribute.data)
    attribute.data.foreach_get("value", values)
    return values


def _collect_collision_meshes(
    obj_empty: bpy.types.Object,
    collision_meshes: dict[int, CollisionMeshData],
) -> None:
    collider_empties = [child for child in obj_empty.children if _is_collider(child)]
    for collider_empty in collider_empties:
        collider_index = collider_empty.xv2_map.collider_index
        if collider_index < 0 or collider_index in collision_meshes:
            continue

        meshes = [child for child in collider_empty.children if child.type == "MESH"]
        mesh_obj = next(
            (child for child in meshes if child.xv2_map.role == "COLLISION_MESH"),
            meshes[0] if meshes else None,
        )
        if mesh_obj is None:
            continue

        mesh_data = mesh_obj.data
        mesh_local = mesh_obj.matrix_local
        flip_winding = mesh_local.to_3x3().determinant() < 0.0

        vertices = [
            _to_xv2_point((mesh_local @ vertex.co.to_4d()).to_3d()) for vertex in mesh_data.vertices
        ]
        if not vertices:
            continue

        polygon_entries = _read_face_entries(mesh_data)
        face_entries: list[int] | None = [] if polygon_entries is not None else None
        faces: list[int] = []
        mesh_data.calc_loop_triangles()
        for triangle in mesh_data.loop_triangles:
            v0, v1, v2 = triangle.vertices
            if v0 in (v1, v2) or v1 == v2:
                continue
            faces.extend((v0, v2, v1) if flip_winding else (v0, v1, v2))
            if face_entries is not None:
                face_entries.append(polygon_entries[triangle.polygon_index])

        if not faces:
            continue

        collision_meshes[collider_index] = CollisionMeshData(
            name=mesh_obj.name,
            vertices=vertices,
            faces=faces,
            face_entries=face_entries,
            fragment_groups=[int(item.fragment_group) for item in mesh_obj.xv2_map.havok_entries],
        )


def _group_objects(map_root: bpy.types.Object) -> list[list[bpy.types.Object]]:
    grouped: dict[tuple[int | None, str], list[bpy.types.Object]] = defaultdict(list)
    for child in map_root.children:
        if _is_map_object(child):
            object_index = child.xv2_map.object_index
            key = (object_index if object_index >= 0 else None, _object_name(child))
            grouped[key].append(child)
    return [
        sorted(group, key=lambda obj: (_instance_index(obj, 0), obj.name))
        for group in grouped.values()
    ]


def _object_group_order(group: list[bpy.types.Object]) -> tuple[int, int, str, str]:
    base_props = group[0].xv2_map
    object_name = _object_name(group[0])
    source_name_matches = base_props.role == "OBJECT" and base_props.object_name == object_name
    return (
        base_props.object_index if base_props.object_index >= 0 else 10_000_000,
        0 if source_name_matches else 1,
        object_name,
        group[0].name,
    )


def collect_map_export_plan(
    map_root: bpy.types.Object,
    warn: Callable[[str], None],
    include_collision_meshes: bool = False,
) -> FMPExportPlan:
    root_props = map_root.xv2_map
    plan = FMPExportPlan(
        source_path=root_props.source_path,
        version=root_props.version,
        flags=root_props.map_flags,
        i_12=root_props.i_12,
        settings=FMPSettings(
            width=tuple(root_props.stage_width),
            center=tuple(root_props.stage_center),
            near_distance=root_props.near_distance,
            far_distance=root_props.far_distance,
            default_fov=root_props.default_fov,
        ),
    )

    used_object_indices: set[int] = set()
    for object_group_sorted in sorted(_group_objects(map_root), key=_object_group_order):
        base_obj = object_group_sorted[0]
        object_name = _object_name(base_obj)
        export_index = base_obj.xv2_map.object_index
        if export_index < 0:
            export_index = None
        elif export_index in used_object_indices:
            warn(
                f"Object '{object_name}' reuses object index {export_index}. "
                "The export adds it as a new MAP object."
            )
            export_index = None
        else:
            used_object_indices.add(export_index)

        base_props = base_obj.xv2_map
        export_object = FMPExportObject(
            index=export_index,
            name=object_name,
            i_04=base_props.object_i04,
            initial_entity_index=base_props.initial_entity_index,
            flags=base_props.flags,
            f_32=base_props.f_32,
            instance_data_json=base_props.instance_data_json,
        )

        for fallback_idx, object_instance in enumerate(object_group_sorted):
            export_object.instances.append(
                FMPExportInstance(
                    index=_instance_index(object_instance, fallback_idx),
                    transform_matrix=to_xv2_axis(object_instance.matrix_local.copy()),
                )
            )

        export_object.entities = _collect_entities(base_obj)
        export_object.collider_instances = _collect_colliders(base_obj)
        if include_collision_meshes:
            for object_instance in object_group_sorted:
                _collect_collision_meshes(object_instance, export_object.collision_meshes)
        if not export_object.entities:
            warn(f"Object '{object_name}' has no entity empties or armatures; exporting it empty.")

        plan.objects.append(export_object)

    return plan


def _matrix_to_instance_transform(
    matrix: mathutils.Matrix,
    rotation_compat: tuple[float, float, float] | None = None,
) -> FMPInstanceTransform:
    loc, rot, scale = matrix.decompose()
    compat_euler = None
    if rotation_compat is not None:
        compat_euler = mathutils.Euler([math.radians(value) for value in rotation_compat], "XYZ")
    euler = rot.to_euler("XYZ", compat_euler)
    return FMPInstanceTransform(
        matrix=matrix.copy(),
        position=tuple(loc),
        rotation=tuple(math.degrees(value) for value in euler),
        scale=tuple(scale),
    )


def _bvh_from_json(node_json: dict, group_count: int) -> FMPInstanceBVHNode:
    return FMPInstanceBVHNode(
        index=node_json["index"],
        flags=node_json["flags"],
        center=tuple(node_json["center"]),
        group_indices=[index for index in node_json["group_indices"] if 0 <= index < group_count],
        children=[_bvh_from_json(child, group_count) for child in node_json["children"]],
    )


def _make_leaf_bvh(group_count: int) -> FMPInstanceBVHNode | None:
    if group_count <= 0:
        return None
    return FMPInstanceBVHNode(group_indices=list(range(group_count)))


def _transform_from_json(transform_json: dict) -> FMPInstanceTransform:
    return FMPInstanceTransform(
        position=tuple(transform_json["position"]),
        rotation=tuple(transform_json["rotation"]),
        scale=tuple(transform_json["scale"]),
    )


def _place_instance_transforms(
    instance_transforms: list[tuple[int, FMPInstanceTransform]],
    source_transforms: list[FMPInstanceTransform],
) -> list[FMPInstanceTransform]:
    # Each instance goes back to its source slot. Instances without a free slot fill the
    # empty slots in order, and slots nobody fills keep the source transform.
    slot_count = max(len(source_transforms), len(instance_transforms))
    slots: list[FMPInstanceTransform | None] = [None] * slot_count
    extra_transforms: list[FMPInstanceTransform] = []
    for source_index, transform in instance_transforms:
        if 0 <= source_index < slot_count and slots[source_index] is None:
            slots[source_index] = transform
        else:
            extra_transforms.append(transform)

    extra_iter = iter(extra_transforms)
    for slot_index in range(slot_count):
        if slots[slot_index] is not None:
            continue
        transform = next(extra_iter, None)
        if slot_index >= len(source_transforms):
            slots[slot_index] = transform if transform is not None else FMPInstanceTransform()
        elif transform is None:
            slots[slot_index] = source_transforms[slot_index]
        else:
            slots[slot_index] = _matrix_to_instance_transform(
                transform.matrix, source_transforms[slot_index].rotation
            )
    return slots


def _build_instance_data_for_object(
    plan_object: FMPExportObject,
    object_base_matrix: mathutils.Matrix,
    has_instance_data: bool,
) -> FMPInstanceData | None:
    if not plan_object.instances:
        return None
    if len(plan_object.instances) <= 1 and not has_instance_data:
        return None

    instance_json_text = plan_object.instance_data_json.strip()
    instance_json = json.loads(instance_json_text) if instance_json_text else {}
    source_groups = instance_json.get("groups", [])
    source_transforms = [
        _transform_from_json(transform_json)
        for group_json in source_groups
        for transform_json in group_json["transforms"]
    ]

    inv_base = object_base_matrix.inverted_safe()
    instance_transforms: list[tuple[int, FMPInstanceTransform]] = []
    for instance in plan_object.instances:
        rotation_compat = None
        if 0 <= instance.index < len(source_transforms):
            rotation_compat = source_transforms[instance.index].rotation
        instance_transforms.append(
            (
                instance.index,
                _matrix_to_instance_transform(
                    inv_base @ instance.transform_matrix, rotation_compat
                ),
            )
        )

    if source_transforms:
        relative_transforms = _place_instance_transforms(instance_transforms, source_transforms)
    else:
        relative_transforms = [transform for _index, transform in instance_transforms]

    groups: list[FMPInstanceGroup] = []
    next_transform_index = 0
    for group_json in source_groups:
        end_index = min(
            next_transform_index + len(group_json["transforms"]), len(relative_transforms)
        )
        groups.append(
            FMPInstanceGroup(
                index=group_json["index"],
                center=tuple(group_json["center"]),
                max_distance=group_json["max_distance"],
                min_bounds=tuple(group_json["min_bounds"]),
                max_bounds=tuple(group_json["max_bounds"]),
                transforms=relative_transforms[next_transform_index:end_index],
            )
        )
        next_transform_index = end_index

    for transform in relative_transforms[next_transform_index:]:
        groups.append(
            FMPInstanceGroup(
                index=len(groups),
                center=transform.position,
                min_bounds=transform.position,
                max_bounds=transform.position,
                transforms=[transform],
            )
        )

    bvh_json = instance_json.get("bvh_root")
    if bvh_json is None:
        bvh_root = _make_leaf_bvh(len(groups))
    else:
        bvh_root = _bvh_from_json(bvh_json, len(groups))
    return FMPInstanceData(groups=groups, bvh_root=bvh_root)


def _object_from_plan(plan_object: FMPExportObject, fallback: FMPObject | None = None) -> FMPObject:
    out_object = copy.deepcopy(fallback) if fallback is not None else FMPObject()
    out_object.name = plan_object.name
    out_object.i_04 = int(plan_object.i_04)
    out_object.initial_entity_index = int(plan_object.initial_entity_index)
    out_object.flags = int(plan_object.flags)
    out_object.f_32 = float(plan_object.f_32)

    has_instance_data = (fallback is not None and fallback.instance_data is not None) or bool(
        plan_object.instance_data_json.strip()
    )

    if plan_object.instances:
        if has_instance_data and fallback is not None:
            out_object.transform = fallback.transform.copy()
        else:
            out_object.transform = plan_object.instances[0].transform_matrix.copy()

    out_object.instance_data = _build_instance_data_for_object(
        plan_object, out_object.transform, has_instance_data
    )

    out_entities: list[FMPEntity] = copy.deepcopy(fallback.entities) if fallback is not None else []

    ordered_entities = sorted(
        plan_object.entities,
        key=lambda item: item[0] if item[0] is not None else 10_000_000,
    )
    for target_index, entity in ordered_entities:
        if target_index is not None and 0 <= target_index < len(out_entities):
            out_entities[target_index] = entity
        else:
            out_entities.append(entity)

    out_object.entities = out_entities
    if plan_object.collider_instances:
        out_object.collider_instances = copy.deepcopy(plan_object.collider_instances)
    return out_object


def _merge_plan_into_source(plan: FMPExportPlan, source_fmp: FMPFile) -> FMPFile:
    merged = copy.deepcopy(source_fmp)
    if plan.version > 0:
        merged.version = int(plan.version)
    merged.flags = plan.flags
    merged.i_12 = plan.i_12
    merged.settings = plan.settings
    # collect_map_export_plan already gives each object a unique index or None.
    for plan_object in plan.objects:
        target_index = plan_object.index
        if target_index is not None and 0 <= target_index < len(merged.objects):
            merged.objects[target_index] = _object_from_plan(
                plan_object, merged.objects[target_index]
            )
            continue
        merged.objects.append(_object_from_plan(plan_object, None))

    for object_index, obj in enumerate(merged.objects):
        obj.idx = object_index
    return merged


def _append_blob(buffer: bytearray, blob: bytes, alignment: int = 4) -> int:
    pad_to(buffer, alignment)
    offset = len(buffer)
    buffer.extend(blob)
    return offset


def _write_collision_vertex_data(
    out: bytearray,
    vertex_fields_offset: int,
    source_counts: tuple[int, int, int, int],
    source_valid: bool,
    vertices: list[tuple[float, float, float]],
    faces: list[int],
) -> None:
    vertex_count, vertex_offset, face_count, face_offset = source_counts
    normals = _flat_vertex_normals(vertices, faces)
    vertex_blob = b"".join(
        struct.pack(COLLISION_VERTEX_FORMAT, *vertex, *normal)
        for vertex, normal in zip(vertices, normals, strict=True)
    )
    face_blob = struct.pack(f"<{len(faces)}H", *faces)
    if source_valid and vertex_count == len(vertices) and face_count == len(faces):
        out[vertex_offset : vertex_offset + len(vertex_blob)] = vertex_blob
        out[face_offset : face_offset + len(face_blob)] = face_blob
        return
    vertex_offset = _append_blob(out, vertex_blob, 4)
    face_offset = _append_blob(out, face_blob, 2)
    struct.pack_into(
        "<4i", out, vertex_fields_offset, len(vertices), vertex_offset, len(faces), face_offset
    )


def _hvk_read_packed(data: bytearray, offset: int) -> tuple[int, int]:
    value = data[offset]
    if (value & 0x80) == 0:
        return int(value), offset + 1
    if (value & 0x40) == 0:
        return int(((value << 8) | data[offset + 1]) & 0x3FFF), offset + 2
    if (value & 0x20) == 0:
        return int(
            ((value << 16) | (data[offset + 1] << 8) | data[offset + 2]) & 0x1FFFFF
        ), offset + 3
    return int(
        ((value << 24) | (data[offset + 1] << 16) | (data[offset + 2] << 8) | data[offset + 3])
        & 0x1FFFFFFF
    ), offset + 4


def _hvk_parse_part(
    data: bytearray,
    offset: int,
) -> dict[str, object] | None:
    if offset < 0 or (offset + 8) > len(data):
        return None

    size_and_flags = struct.unpack_from(">I", data, offset)[0]
    size = int(size_and_flags & 0x3FFFFFFF)
    flags = int(size_and_flags & 0xC0000000)
    if size < 8 or (offset + size) > len(data):
        return None

    signature = bytes(data[offset + 4 : offset + 8]).decode("ascii", "ignore")
    children: list[dict[str, object]] = []
    if signature in {"TAG0", "TYPE", "INDX"}:
        child_offset = offset + 8
        end_offset = offset + size
        while child_offset < end_offset:
            child = _hvk_parse_part(data, child_offset)
            if child is None:
                return None
            children.append(child)
            child_size = int(child["size"])
            if child_size <= 0:
                return None
            child_offset += child_size
        if child_offset != end_offset:
            return None

    return {
        "offset": int(offset),
        "size": int(size),
        "flags": flags,
        "signature": signature,
        "children": children,
    }


def _hvk_body(data: bytearray, part: dict[str, object]) -> bytearray:
    # _hvk_parse_part checked that the part is inside the data.
    return data[part["offset"] + 8 : part["offset"] + part["size"]]


def _hvk_find_part(part: dict[str, object], signature: str) -> dict[str, object] | None:
    if part["signature"] == signature:
        return part
    for child in part["children"]:
        found = _hvk_find_part(child, signature)
        if found is not None:
            return found
    return None


def _hvk_rebuild_part(
    source_data: bytearray,
    part: dict[str, object],
    replacement_body_by_offset: dict[int, bytes],
) -> bytes:
    signature = part["signature"]
    if signature in {"TAG0", "TYPE", "INDX"}:
        body = b"".join(
            _hvk_rebuild_part(source_data, child, replacement_body_by_offset)
            for child in part["children"]
        )
    elif part["offset"] in replacement_body_by_offset:
        body = replacement_body_by_offset[part["offset"]]
    else:
        body = bytes(_hvk_body(source_data, part))

    packed_size = (len(body) + 8) | (part["flags"] & 0xC0000000)
    header = struct.pack(">I", int(packed_size)) + signature.encode("ascii", "ignore")[:4].ljust(
        4, b"\x00"
    )
    return header + body


def _hvk_parse_type_names(
    data: bytearray,
    tstr_part: dict[str, object] | None,
    tnam_part: dict[str, object] | None,
) -> list[str]:
    if tstr_part is None or tnam_part is None:
        return []

    # Each string ends with a null byte. Text after the last null is not a string.
    tstr_list = [
        text.decode("utf-8", "ignore") for text in _hvk_body(data, tstr_part).split(b"\0")[:-1]
    ]
    if not tstr_list:
        return []

    tnam_offset = tnam_part["offset"] + 8
    tnam_end = tnam_part["offset"] + tnam_part["size"]
    if tnam_offset >= tnam_end:
        return []

    type_count, tnam_offset = _hvk_read_packed(data, tnam_offset)
    if type_count <= 0:
        return []

    type_names = ["None"] * type_count
    for type_id in range(1, type_count):
        if tnam_offset >= tnam_end:
            break
        name_index, tnam_offset = _hvk_read_packed(data, tnam_offset)
        template_count, tnam_offset = _hvk_read_packed(data, tnam_offset)
        if 0 <= name_index < len(tstr_list):
            type_names[type_id] = tstr_list[name_index]
        for _ in range(template_count):
            if tnam_offset >= tnam_end:
                break
            _, tnam_offset = _hvk_read_packed(data, tnam_offset)
            _, tnam_offset = _hvk_read_packed(data, tnam_offset)
    return type_names


def _hvk_parse_item_records(
    data: bytearray,
    item_part: dict[str, object] | None,
) -> list[dict[str, int]]:
    if item_part is None:
        return []

    body = _hvk_body(data, item_part)
    return [
        {
            "type_id": flag & 0xFFFFFF,
            "kind": (flag >> 28) & 0xF,
            "data_offset": data_offset,
            "count": count,
        }
        for flag, data_offset, count in struct.iter_unpack("<III", body[: len(body) // 12 * 12])
    ]


def _hvk_triangle_bounds(
    vertices: list[tuple[float, float, float]],
    triangle: tuple[int, int, int],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    axes = list(zip(*(vertices[index] for index in triangle), strict=True))
    return tuple(min(axis) for axis in axes), tuple(max(axis) for axis in axes)


def _hvk_bounds_centroid(
    min_v: tuple[float, float, float],
    max_v: tuple[float, float, float],
) -> tuple[float, float, float]:
    return tuple((low + high) * 0.5 for low, high in zip(min_v, max_v, strict=True))


def _hvk_average(points: list[tuple[float, float, float]]) -> tuple[float, float, float]:
    return tuple(sum(axis) / len(points) for axis in zip(*points, strict=True))


def _hvk_used_slots(node: dict[str, object]) -> list[int]:
    return [
        slot_index
        for slot_index in range(4)
        if node["indices"][slot_index] != -1 or node["children"][slot_index] is not None
    ]


def _hvk_node_overall_bounds(
    node: dict[str, object],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    slots = _hvk_used_slots(node)
    mins = [node["mins"][slot_index] for slot_index in slots]
    maxs = [node["maxs"][slot_index] for slot_index in slots]
    return (
        tuple(min(point[axis] for point in mins) for axis in range(3)),
        tuple(max(point[axis] for point in maxs) for axis in range(3)),
    )


def _hvk_make_empty_node(is_leaf: bool) -> dict[str, object]:
    inf = float("inf")
    ninf = float("-inf")
    return {
        "mins": [(inf, inf, inf)] * 4,
        "maxs": [(ninf, ninf, ninf)] * 4,
        "indices": [-1, -1, -1, -1],
        "children": [None, None, None, None],
        "centroid": (0.0, 0.0, 0.0),
        "is_leaf": is_leaf,
    }


def _hvk_nearest_groups(nodes: list[dict[str, object]]) -> list[list[int]]:
    # Each node not yet grouped takes its 3 nearest ungrouped neighbors, as Xv2CoreLib does.
    grouped: set[int] = set()
    groups: list[list[int]] = []
    for index, node in enumerate(nodes):
        if index in grouped:
            continue
        distances = [
            (math.dist(node["centroid"], other["centroid"]), other_index)
            for other_index, other in enumerate(nodes)
            if other_index != index and other_index not in grouped
        ]
        distances.sort(key=lambda item: item[0])
        group = [index] + [other_index for _distance, other_index in distances[:3]]
        grouped.update(group)
        groups.append(group)
    return groups


def _hvk_group_triangle_nodes(
    triangle_bounds: list[tuple[tuple[float, float, float], tuple[float, float, float]]],
    centroids: list[tuple[float, float, float]],
) -> list[dict[str, object]]:
    nodes = [{"centroid": centroid} for centroid in centroids]
    out_nodes: list[dict[str, object]] = []
    for group in _hvk_nearest_groups(nodes):
        node = _hvk_make_empty_node(is_leaf=True)
        for slot_index, triangle_index in enumerate(group):
            node["mins"][slot_index], node["maxs"][slot_index] = triangle_bounds[triangle_index]
            node["indices"][slot_index] = triangle_index
        node["centroid"] = _hvk_average([centroids[triangle_index] for triangle_index in group])
        out_nodes.append(node)
    return out_nodes


def _hvk_group_internal_nodes(
    input_nodes: list[dict[str, object]],
) -> list[dict[str, object]]:
    out_nodes: list[dict[str, object]] = []
    for group in _hvk_nearest_groups(input_nodes):
        node = _hvk_make_empty_node(is_leaf=False)
        child_centroids: list[tuple[float, float, float]] = []
        for slot_index, child_index in enumerate(group):
            child_node = input_nodes[child_index]
            child_min, child_max = _hvk_node_overall_bounds(child_node)
            node["mins"][slot_index] = child_min
            node["maxs"][slot_index] = child_max
            node["children"][slot_index] = child_node
            child_centroids.append(_hvk_bounds_centroid(child_min, child_max))
        node["centroid"] = _hvk_average(child_centroids)
        out_nodes.append(node)
    return out_nodes


def _hvk_flatten_nodes(root: dict[str, object]) -> list[dict[str, object]]:
    flat: list[dict[str, object]] = []

    def visit(node: dict[str, object]) -> None:
        flat.append(node)
        children = node["children"]
        indices = node["indices"]
        for slot_index in range(3, -1, -1):
            child = children[slot_index]
            if child is None:
                continue
            indices[slot_index] = len(flat)
            visit(child)

    visit(root)
    return flat


def _hvk_build_simd_tree_blob(
    vertices: list[tuple[float, float, float]],
    triangles: list[tuple[int, int, int]],
    template_node_bytes: bytes,
) -> tuple[bytes, int]:
    triangle_bounds = [_hvk_triangle_bounds(vertices, triangle) for triangle in triangles]
    centroids = [_hvk_bounds_centroid(min_v, max_v) for min_v, max_v in triangle_bounds]
    grouped_nodes = _hvk_group_triangle_nodes(triangle_bounds, centroids)
    while len(grouped_nodes) > 1:
        grouped_nodes = _hvk_group_internal_nodes(grouped_nodes)
    flat_nodes = _hvk_flatten_nodes(grouped_nodes[0])

    if len(template_node_bytes) < HVK_SIMD_NODE_SIZE:
        template_node_bytes = bytes(HVK_SIMD_NODE_SIZE)

    blob = bytearray(template_node_bytes)
    for node in flat_nodes:
        node_blob = bytearray(template_node_bytes)
        for slot_index in _hvk_used_slots(node):
            # Per axis the node holds 4 min floats, then 4 max floats.
            for axis in range(3):
                axis_offset = (axis * 32) + (slot_index * 4)
                struct.pack_into("<f", node_blob, axis_offset, node["mins"][slot_index][axis])
                struct.pack_into("<f", node_blob, axis_offset + 16, node["maxs"][slot_index][axis])
            index = node["indices"][slot_index]
            code = (index * 2) + 1 if node["is_leaf"] else (index + 1) * 2
            struct.pack_into("<i", node_blob, 96 + (slot_index * 4), code)
        blob.extend(node_blob)

    return bytes(blob), len(flat_nodes) + 1


@dataclass(slots=True)
class HvkFile:
    data: bytearray
    root_part: dict[str, object]
    data_part: dict[str, object]
    item_part: dict[str, object]
    payload: bytearray
    records: list[dict]

    @property
    def root_type(self) -> str:
        return str(self.records[1]["type_name"])


def _hvk_parse(hvk_data: bytes) -> HvkFile | None:
    data = bytearray(hvk_data)
    root_part = _hvk_parse_part(data, 0)
    if root_part is None or root_part["signature"] != "TAG0":
        return None

    data_part = _hvk_find_part(root_part, "DATA")
    item_part = _hvk_find_part(root_part, "ITEM")
    if data_part is None or item_part is None:
        return None

    payload = _hvk_body(data, data_part)
    if not payload:
        return None

    type_names = _hvk_parse_type_names(
        data, _hvk_find_part(root_part, "TSTR"), _hvk_find_part(root_part, "TNAM")
    )
    records = _hvk_parse_item_records(data, item_part)
    if len(records) < 2:
        return None
    for index, record in enumerate(records):
        record["index"] = index
        type_id = int(record["type_id"])
        record["type_name"] = type_names[type_id] if 0 <= type_id < len(type_names) else ""

    return HvkFile(
        data=data,
        root_part=root_part,
        data_part=data_part,
        item_part=item_part,
        payload=payload,
        records=records,
    )


def _hvk_largest_record(records: list[dict], type_name: str) -> dict | None:
    matches = [record for record in records if record["type_name"] == type_name]
    if not matches:
        return None
    return max(matches, key=lambda record: int(record["count"]))


def _hvk_relayout_payload(
    records: list[dict],
    payload: bytearray,
    replacements: dict[int, tuple[bytes, int]],
) -> bytearray | None:
    records_by_offset: dict[int, list[dict]] = defaultdict(list)
    for record in records:
        records_by_offset[int(record["data_offset"])].append(record)
    starts = sorted(offset for offset in records_by_offset if offset >= 0)
    if not starts or starts[-1] > len(payload):
        return None

    new_payload = bytearray()
    for start_index, old_offset in enumerate(starts):
        old_end = starts[start_index + 1] if start_index + 1 < len(starts) else len(payload)
        group = records_by_offset[old_offset]
        replaced = [record for record in group if int(record["index"]) in replacements]
        if len(replaced) > 1:
            return None
        if replaced:
            blob, count = replacements[int(replaced[0]["index"])]
            replaced[0]["count"] = int(count)
        else:
            blob = bytes(payload[old_offset:old_end])

        while (len(new_payload) % 16) != (old_offset % 16):
            new_payload.append(0)
        new_offset = len(new_payload)
        new_payload.extend(blob)
        for record in group:
            record["data_offset"] = new_offset
    return new_payload


def _hvk_item_body(records: list[dict]) -> bytes:
    return b"".join(
        struct.pack(
            "<III",
            ((int(record["kind"]) & 0xF) << 28) | (int(record["type_id"]) & 0xFFFFFF),
            int(record["data_offset"]),
            int(record["count"]),
        )
        for record in records
    )


def _patch_hvk_mesh_data(
    hvk: HvkFile,
    vertices: list[tuple[float, float, float]],
    triangles: list[tuple[int, int, int]],
) -> bytes | None:
    records = hvk.records
    vertex_record = _hvk_largest_record(records, "hkVector4")
    triangle_record = _hvk_largest_record(records, "hkGeometry::Triangle")
    simd_record = _hvk_largest_record(records, "hkcdSimdTree::Node")
    mesh_data_record = _hvk_largest_record(records, "hknpExternMeshShapeData")
    aabb_tree_record = _hvk_largest_record(records, "hkcdStaticTree::Codec3Axis6")
    if None in (vertex_record, triangle_record, simd_record, mesh_data_record):
        return None

    shape_key_bits = (len(triangles) - 1).bit_length()
    if shape_key_bits > 24:
        return None

    simd_offset = int(simd_record["data_offset"])
    simd_template = bytes(hvk.payload[simd_offset : simd_offset + HVK_SIMD_NODE_SIZE])
    simd_blob, simd_node_count = _hvk_build_simd_tree_blob(vertices, triangles, simd_template)

    replacements = {
        int(vertex_record["index"]): (
            b"".join(struct.pack("<4f", x, y, z, 0.0) for x, y, z in vertices),
            len(vertices),
        ),
        int(triangle_record["index"]): (
            b"".join(struct.pack("<4i", i0, i1, i2, 0) for i0, i1, i2 in triangles),
            len(triangles),
        ),
        int(simd_record["index"]): (simd_blob, simd_node_count),
    }
    # Xv2CoreLib empties the aabbTree. Havok queries the SIMD tree and reads only the domain.
    if aabb_tree_record is not None:
        replacements[int(aabb_tree_record["index"])] = (b"", 0)

    new_payload = _hvk_relayout_payload(records, hvk.payload, replacements)
    if new_payload is None:
        return None

    # numShapeKeyBits is byte 3 of the serialized hknpExternMeshShape.
    new_payload[int(records[1]["data_offset"]) + 3] = shape_key_bits
    min_v = tuple(min(vertex[axis] for vertex in vertices) for axis in range(3))
    max_v = tuple(max(vertex[axis] for vertex in vertices) for axis in range(3))
    # The aabbTree domain min/max are at +16/+32 of hknpExternMeshShapeData.
    mesh_data_offset = int(mesh_data_record["data_offset"])
    struct.pack_into("<4f", new_payload, mesh_data_offset + 16, *min_v, 0.0)
    struct.pack_into("<4f", new_payload, mesh_data_offset + 32, *max_v, 0.0)

    replacement_body_by_offset = {
        int(hvk.data_part["offset"]): bytes(new_payload),
        int(hvk.item_part["offset"]): _hvk_item_body(records),
    }
    return _hvk_rebuild_part(hvk.data, hvk.root_part, replacement_body_by_offset)


def _flat_vertex_normals(
    vertices: list[tuple[float, float, float]],
    faces: list[int],
) -> list[tuple[float, float, float]]:
    normals: list[tuple[float, float, float] | None] = [None] * len(vertices)
    for face_offset in range(0, len(faces), 3):
        corners = faces[face_offset : face_offset + 3]
        if all(normals[index] is not None for index in corners):
            continue
        normal = tuple(mathutils.geometry.normal(*(vertices[index] for index in corners)))
        for index in corners:
            if normals[index] is None:
                normals[index] = normal
    return [normal or (0.0, 0.0, 0.0) for normal in normals]


def _write_fragment_groups(
    out: bytearray,
    entries: list[FMPHavokEntry],
    mesh: CollisionMeshData,
    warn: Callable[[str], None],
) -> None:
    if not mesh.fragment_groups:
        return
    if len(mesh.fragment_groups) != len(entries):
        warn(
            f"Collision mesh '{mesh.name}' has {len(mesh.fragment_groups)} fragment groups "
            f"but its collider has {len(entries)} Havok entries. "
            "The fragment groups were not written."
        )
        return
    for entry, fragment_group in zip(entries, mesh.fragment_groups, strict=True):
        struct.pack_into("<i", out, entry.offset, int(fragment_group))


def _source_collision_matches(
    out: bytearray,
    source_counts: tuple[int, int, int, int],
    entries: list[FMPHavokEntry],
    mesh: CollisionMeshData,
) -> bool:
    vertex_count, vertex_offset, face_count, face_offset = source_counts
    if len(mesh.vertices) != vertex_count or len(mesh.faces) > face_count:
        return False

    source_triangles = collision_triangles(
        vertex_count, list(struct.unpack_from(f"<{face_count}H", out, face_offset))
    )
    source_faces = [index for _triangle_index, triangle in source_triangles for index in triangle]
    if mesh.faces != source_faces:
        return False

    if len(entries) > 1 and mesh.face_entries is not None:
        face_entries = collision_face_entries(entries, face_count)
        source_entries = [face_entries[index] for index, _triangle in source_triangles]
        if mesh.face_entries != source_entries:
            return False

    source = struct.unpack_from(f"<{vertex_count * 6}f", out, vertex_offset)
    return all(
        abs(value - source[vertex_index * 6 + axis]) <= COLLISION_POSITION_TOLERANCE
        for vertex_index, vertex in enumerate(mesh.vertices)
        for axis, value in enumerate(vertex)
    )


def _mesh_triangle_entries(mesh: CollisionMeshData, entry_count: int) -> list[int]:
    if entry_count <= 1:
        return [0] * (len(mesh.faces) // 3)
    if mesh.face_entries is None:
        raise ValueError(
            f"its collider has {entry_count} Havok entries but the mesh has no "
            f"'{HAVOK_ENTRY_ATTRIBUTE}' face attribute. Re-import the map."
        )
    if any(entry < 0 or entry >= entry_count for entry in mesh.face_entries):
        raise ValueError(f"'{HAVOK_ENTRY_ATTRIBUTE}' values must be 0 to {entry_count - 1}.")
    return mesh.face_entries


def _mesh_shape_template(out: bytearray, collision_group_table: tuple[int, int]) -> bytes | None:
    group_count, group_table_offset = collision_group_table
    for group_index in range(group_count):
        _name_offset, collider_count, collider_table_offset = struct.unpack_from(
            COLLISION_GROUP_FORMAT, out, group_table_offset + (group_index * COLLISION_GROUP_SIZE)
        )
        for collider_index in range(collider_count):
            collider_offset = collider_table_offset + (collider_index * COLLIDER_SIZE)
            for entry in read_collider_havok_entries(out, collider_offset):
                blob = bytes(out[entry.hvk_offset : entry.hvk_offset + entry.hvk_size])
                hvk = _hvk_parse(blob)
                if hvk is not None and hvk.root_type == HVK_EXTERN_MESH_SHAPE:
                    return blob
    return None


def _build_entry_hvk_blobs(
    out: bytearray,
    entries: list[FMPHavokEntry],
    mesh: CollisionMeshData,
    collision_group_table: tuple[int, int],
) -> tuple[list[tuple[bytes, int, int]], list[int]]:
    if not entries:
        return [], list(mesh.faces)

    hvk_files = [
        _hvk_parse(out[entry.hvk_offset : entry.hvk_offset + entry.hvk_size]) for entry in entries
    ]
    # Convex and other shapes become triangle mesh shapes, like Xv2CoreLib does for concave meshes.
    if any(hvk is None or hvk.root_type != HVK_EXTERN_MESH_SHAPE for hvk in hvk_files):
        template = _mesh_shape_template(out, collision_group_table)
        if template is None:
            raise ValueError(
                f"its collider has no {HVK_EXTERN_MESH_SHAPE}, and no other collider in the map "
                "has one to copy."
            )
        # Each entry parses its own copy, because the rebuild changes the parsed records.
        hvk_files = [
            hvk
            if hvk is not None and hvk.root_type == HVK_EXTERN_MESH_SHAPE
            else _hvk_parse(template)
            for hvk in hvk_files
        ]

    triangles_by_entry: list[list[tuple[int, int, int]]] = [[] for _entry in entries]
    for face_offset, entry_index in zip(
        range(0, len(mesh.faces), 3), _mesh_triangle_entries(mesh, len(entries)), strict=True
    ):
        triangles_by_entry[entry_index].append(tuple(mesh.faces[face_offset : face_offset + 3]))

    ordered_faces: list[int] = []
    entry_blobs: list[tuple[bytes, int, int]] = []
    for entry_index, (hvk, entry_triangles) in enumerate(
        zip(hvk_files, triangles_by_entry, strict=True)
    ):
        if not entry_triangles:
            raise ValueError(f"Havok entry {entry_index} has no faces.")

        local_index: dict[int, int] = {}
        for triangle in entry_triangles:
            for index in triangle:
                local_index.setdefault(index, len(local_index))
        hvk_blob = _patch_hvk_mesh_data(
            hvk,
            [mesh.vertices[index] for index in local_index],
            [tuple(local_index[index] for index in triangle) for triangle in entry_triangles],
        )
        if hvk_blob is None:
            raise ValueError(f"Havok data of entry {entry_index} could not be rebuilt.")

        entry_blobs.append((hvk_blob, len(ordered_faces), len(entry_triangles)))
        for triangle in entry_triangles:
            ordered_faces.extend(triangle)
    return entry_blobs, ordered_faces


def _write_collider_collision(
    out: bytearray,
    collider_offset: int,
    old_version: bool,
    mesh: CollisionMeshData,
    collision_group_table: tuple[int, int],
    warn: Callable[[str], None],
) -> None:
    vertex_fields_offset = collider_vertex_fields_offset(collider_offset, old_version)
    source_counts = struct.unpack_from("<4i", out, vertex_fields_offset)
    vertex_count, vertex_offset, face_count, face_offset = source_counts
    source_valid = (
        vertex_count > 0
        and face_count > 0
        and is_valid_offset(out, vertex_offset, vertex_count * COLLISION_VERTEX_SIZE)
        and is_valid_offset(out, face_offset, face_count * 2)
    )
    entries = read_collider_havok_entries(out, collider_offset)

    if source_valid and _source_collision_matches(out, source_counts, entries, mesh):
        _write_fragment_groups(out, entries, mesh, warn)
        return

    try:
        if len(mesh.vertices) > 0x10000:
            raise ValueError("it has more than 65536 vertices.")
        entry_blobs, ordered_faces = _build_entry_hvk_blobs(
            out, entries, mesh, collision_group_table
        )
    except ValueError as exc:
        warn(f"Collision mesh '{mesh.name}' was not exported: {exc}")
        return

    _write_collision_vertex_data(
        out, vertex_fields_offset, source_counts, source_valid, mesh.vertices, ordered_faces
    )
    for entry, (hvk_blob, first_face_index, triangle_count) in zip(
        entries, entry_blobs, strict=True
    ):
        hvk_offset = _append_blob(out, hvk_blob, 16)
        pack_havok_mesh_entry_into(
            out, entry.offset, len(hvk_blob), hvk_offset, first_face_index, triangle_count
        )

    _write_fragment_groups(out, entries, mesh, warn)


def _flatten_instance_transforms(
    instance_data: FMPInstanceData | None,
) -> list[FMPInstanceTransform]:
    if instance_data is None:
        return []
    return [transform for group in instance_data.groups for transform in group.transforms]


def _write_physics_descriptor_at(
    buffer: bytearray, offset: int, descriptor: FMPPhysicsDescriptor | None
) -> None:
    if descriptor is None or offset <= 0:
        return
    if is_valid_offset(buffer, offset, PHYSICS_DESCRIPTOR_SIZE):
        buffer[offset : offset + PHYSICS_DESCRIPTOR_SIZE] = descriptor.pack()


def _write_header(buffer: bytearray, fmp: FMPFile) -> None:
    struct.pack_into("<4i", buffer, 0, FMP_SIGNATURE, fmp.version, fmp.flags, fmp.i_12)
    pack_settings_into(buffer, i32(buffer, 16), fmp.settings)


def _can_reuse_source_layout(source_fmp: FMPFile, merged_fmp: FMPFile) -> bool:
    if len(source_fmp.objects) != len(merged_fmp.objects):
        return False

    for source_obj, merged_obj in zip(source_fmp.objects, merged_fmp.objects, strict=True):
        if len(source_obj.entities) != len(merged_obj.entities):
            return False
        if len(source_obj.collider_instances) != len(merged_obj.collider_instances):
            return False

        source_instance = source_obj.instance_data
        merged_instance = merged_obj.instance_data
        if (source_instance is None) != (merged_instance is None):
            return False

        if source_instance is not None and merged_instance is not None:
            if len(source_instance.groups) != len(merged_instance.groups):
                return False
            if len(_flatten_instance_transforms(source_instance)) != len(
                _flatten_instance_transforms(merged_instance)
            ):
                return False

        for source_entity, merged_entity in zip(
            source_obj.entities, merged_obj.entities, strict=True
        ):
            source_visual = source_entity.visual
            merged_visual = merged_entity.visual
            if (source_visual is None) != (merged_visual is None):
                return False
            if source_visual is None or merged_visual is None:
                continue
            if list(_visual_refs(source_visual)) != list(_visual_refs(merged_visual)):
                return False

    return True


def _require_inside(out: bytearray, offset: int, size: int, what: str) -> None:
    if not is_valid_offset(out, offset, size):
        raise ValueError(f"{what} points outside the source MAP.")


def _patch_visual(out: bytearray, visual_offset: int, visual: FMPVisual) -> None:
    if visual_offset <= 0:
        raise ValueError("Visual table points outside the source MAP.")
    _require_inside(out, visual_offset, VISUAL_SIZE, "Visual table")
    lod_count = i32(out, visual_offset + 8)
    if lod_count != len(visual.lods):
        raise ValueError("LOD count differs from the source MAP.")
    pack_visual_fields_into(out, visual_offset, visual)
    if lod_count <= 1:
        return
    distance_table_offset = i32(out, visual_offset + 48)
    if distance_table_offset <= 0:
        raise ValueError("LOD distance table points outside the source MAP.")
    _require_inside(out, distance_table_offset, 4 * lod_count, "LOD distance table")
    struct.pack_into(
        f"<{lod_count}f", out, distance_table_offset, *(lod.distance for lod in visual.lods)
    )


def _patch_entities(out: bytearray, record_offset: int, obj: FMPObject) -> None:
    entity_count, entity_table_offset = struct.unpack_from("<2i", out, record_offset + 20)
    if entity_count != len(obj.entities):
        raise ValueError("Entity count differs from the source MAP.")
    for entity_index, entity in enumerate(obj.entities):
        entity_offset = entity_table_offset + (ENTITY_SIZE * entity_index)
        _require_inside(out, entity_offset, ENTITY_SIZE, "Entity table")
        pack_entity_fields_into(out, entity_offset, entity)
        visual_offset = i32(out, entity_offset)
        if entity.visual is not None:
            _patch_visual(out, visual_offset, entity.visual)
        elif visual_offset != 0:
            raise ValueError("Visual differs from the source MAP.")


def _patch_instance_data(
    out: bytearray, hierarchy_offset: int, instance_data: FMPInstanceData | None
) -> None:
    if instance_data is None:
        if hierarchy_offset != 0:
            raise ValueError("Instance data differs from the source MAP.")
        return
    if hierarchy_offset <= 0:
        raise ValueError("Instance data points outside the source MAP.")
    _require_inside(out, hierarchy_offset, INSTANCE_DATA_SIZE, "Instance data")

    transform_count, group_count, group_table_offset, _bvh_offset, transform_table_offset = (
        struct.unpack_from(INSTANCE_DATA_FORMAT, out, hierarchy_offset)
    )
    if group_count != len(instance_data.groups):
        raise ValueError("Instance group count differs from the source MAP.")
    flat_transforms = _flatten_instance_transforms(instance_data)
    if transform_count != len(flat_transforms):
        raise ValueError("Instance transform count differs from the source MAP.")

    first_index = 0
    for group_index, group in enumerate(instance_data.groups):
        group_offset = group_table_offset + (INSTANCE_GROUP_SIZE * group_index)
        _require_inside(out, group_offset, INSTANCE_GROUP_SIZE, "Instance group table")
        out[group_offset : group_offset + INSTANCE_GROUP_SIZE] = pack_instance_group(
            group, len(group.transforms), first_index
        )
        first_index += len(group.transforms)

    for transform_index, transform in enumerate(flat_transforms):
        transform_offset = transform_table_offset + (INSTANCE_TRANSFORM_SIZE * transform_index)
        _require_inside(out, transform_offset, INSTANCE_TRANSFORM_SIZE, "Instance transform table")
        out[transform_offset : transform_offset + INSTANCE_TRANSFORM_SIZE] = (
            pack_instance_transform(transform)
        )


def _patch_collider_instances(
    out: bytearray, record_offset: int, colliders: list[FMPColliderInstance]
) -> None:
    instances_offset = i32(out, record_offset + 12)
    if not colliders or instances_offset <= 0:
        return
    for collider_index, collider in enumerate(colliders):
        collider_offset = instances_offset + (COLLIDER_INSTANCE_SIZE * collider_index)
        if not is_valid_offset(out, collider_offset, COLLIDER_INSTANCE_SIZE):
            break
        params_count, params_offset, physics_offset, breakable_offset = struct.unpack_from(
            "<4i", out, collider_offset
        )
        pack_collider_instance_fields_into(out, collider_offset, collider)

        params = collider.havok_group_parameters
        params_size = params_count * HAVOK_PARAMS_SIZE
        if (
            params
            and params_offset > 0
            and params_count == len(params)
            and is_valid_offset(out, params_offset, params_size)
        ):
            out[params_offset : params_offset + params_size] = b"".join(
                struct.pack(HAVOK_PARAMS_FORMAT, param.param1, param.param2) for param in params
            )

        _write_physics_descriptor_at(out, physics_offset, collider.physics_descriptor)
        _write_physics_descriptor_at(out, breakable_offset, collider.breakable_state_descriptor)


def _patch_collision_meshes(
    out: bytearray,
    record_offset: int,
    collision_group_table: tuple[int, int],
    old_version: bool,
    meshes: dict[int, CollisionMeshData],
    written_colliders: set[int],
    warn: Callable[[str], None],
) -> None:
    group_count, group_table_offset = collision_group_table
    group_index = struct.unpack_from("<H", out, record_offset + 8)[0]
    if group_index == 0xFFFF or group_index >= group_count:
        return
    _name_offset, collider_count, collider_table_offset = struct.unpack_from(
        COLLISION_GROUP_FORMAT, out, group_table_offset + (group_index * COLLISION_GROUP_SIZE)
    )
    for collider_index, mesh in meshes.items():
        if collider_index < 0 or collider_index >= collider_count:
            continue
        collider_offset = collider_table_offset + (collider_index * COLLIDER_SIZE)
        if collider_offset in written_colliders or not is_valid_offset(
            out, collider_offset, COLLIDER_SIZE
        ):
            continue
        written_colliders.add(collider_offset)
        _write_collider_collision(
            out, collider_offset, old_version, mesh, collision_group_table, warn
        )


def _write_into_source_layout(
    source_bytes: bytes,
    merged_fmp: FMPFile,
    collision_meshes_by_object: dict[int, dict[int, CollisionMeshData]],
    warn: Callable[[str], None],
) -> bytes:
    out = bytearray(source_bytes)
    _write_header(out, merged_fmp)
    written_colliders: set[int] = set()

    object_count, object_table_offset, group_count, group_table_offset = read_table_fields(out)
    old_version = is_old_version(i32(out, 4))
    if object_count != len(merged_fmp.objects):
        raise ValueError("Object count differs from the source MAP.")
    if object_table_offset <= 0:
        raise ValueError("Object table points outside the source MAP.")

    for object_index, obj in enumerate(merged_fmp.objects):
        record_offset = object_table_offset + (OBJECT_SIZE * object_index)
        _require_inside(out, record_offset, OBJECT_SIZE, "Object table")
        pack_object_fields_into(out, record_offset, obj)
        _patch_entities(out, record_offset, obj)
        _patch_instance_data(out, i32(out, record_offset + 28), obj.instance_data)
        _patch_collider_instances(out, record_offset, obj.collider_instances)
        object_meshes = collision_meshes_by_object.get(object_index)
        if object_meshes:
            _patch_collision_meshes(
                out,
                record_offset,
                (group_count, group_table_offset),
                old_version,
                object_meshes,
                written_colliders,
                warn,
            )

    return bytes(out)


def _visual_refs(visual: FMPVisual) -> Iterator[tuple[int, str]]:
    # Depot numbers: 1 NSK, 2 EMB, 3 EMM, 4 EMA.
    yield 2, visual.emb_file
    yield 4, visual.ema_file
    yield 4, visual.material_ema_file
    for lod in visual.lods:
        yield 1, lod.nsk_file
        yield 3, lod.emm_file
    yield 1, visual.shadow_nsk_file


def _build_depots(fmp: FMPFile) -> dict[int, dict[str, int]]:
    depots: dict[int, dict[str, int]] = {1: {}, 2: {}, 3: {}, 4: {}}
    for obj in fmp.objects:
        for entity in obj.entities:
            if entity.visual is None:
                continue
            for depot_id, value in _visual_refs(entity.visual):
                text = (value or "").strip()
                if text:
                    depots[depot_id].setdefault(text, len(depots[depot_id]))
    return depots


def _append_bvh_node(base: bytearray, node: FMPInstanceBVHNode) -> int:
    if not node.children:
        group_indices = [index & 0xFFFF for index in node.group_indices if index >= 0]
        leaf = struct.pack(
            f"<BBH{len(group_indices)}H",
            1,
            node.flags & 0xFF,
            len(group_indices),
            *group_indices,
        )
        return _append_blob(base, leaf)

    child_offsets = [0] * 8
    used_slots: set[int] = set()
    for child in node.children:
        child_offset = _append_bvh_node(base, child)
        slot = child.index if 0 <= child.index < 8 else -1
        if slot < 0 or slot in used_slots:
            slot = next((free for free in range(8) if free not in used_slots), slot)
        if slot < 0:
            continue
        child_offsets[slot] = child_offset
        used_slots.add(slot)
    branch = struct.pack(BVH_BRANCH_FORMAT, 0, node.flags & 0xFF, *node.center, *child_offsets)
    return _append_blob(base, branch)


def _append_instance_data(base: bytearray, instance_data: FMPInstanceData | None) -> int:
    if instance_data is None:
        return 0

    transform_chunks: list[bytes] = []
    group_chunks: list[bytes] = []
    for group in instance_data.groups:
        transforms = group.transforms or [FMPInstanceTransform()]
        group_chunks.append(pack_instance_group(group, len(transforms), len(transform_chunks)))
        transform_chunks.extend(pack_instance_transform(transform) for transform in transforms)

    transform_table_offset = (
        _append_blob(base, b"".join(transform_chunks)) if transform_chunks else 0
    )
    group_table_offset = _append_blob(base, b"".join(group_chunks)) if group_chunks else 0
    bvh_root = instance_data.bvh_root or _make_leaf_bvh(len(instance_data.groups))
    bvh_offset = _append_bvh_node(base, bvh_root) if bvh_root is not None else 0
    header = struct.pack(
        INSTANCE_DATA_FORMAT,
        len(transform_chunks),
        len(group_chunks),
        group_table_offset,
        bvh_offset,
        transform_table_offset,
    )
    return _append_blob(base, header)


def _build_map_bytes(fmp: FMPFile, source_bytes: bytes | None = None) -> bytes:
    has_source_bytes = bool(source_bytes)
    if has_source_bytes:
        base = bytearray(source_bytes)
    else:
        # Header, settings, then zeroes where the collision layer matrix goes (+20).
        base = bytearray(HEADER_SIZE)
        struct.pack_into("<2i", base, 16, HEADER_SIZE, HEADER_SIZE + SETTINGS_SIZE)
        base.extend(bytes(SETTINGS_SIZE + EMPTY_LAYER_MATRIX_SIZE))
    _write_header(base, fmp)

    string_offsets: dict[str, int] = {}

    def append_string(value: str) -> int:
        text = value or ""
        if text not in string_offsets:
            encoded = text.encode("utf-8", errors="ignore") + b"\x00"
            string_offsets[text] = _append_blob(base, encoded)
        return string_offsets[text]

    depots = _build_depots(fmp)
    nsk_depot, emb_depot, emm_depot, ema_depot = depots.values()

    def append_visual(visual: FMPVisual | None) -> int:
        if visual is None:
            return 0
        lods = visual.lods
        name_offset = append_string(visual.name)
        nsk_field = emm_field = -1
        distance_table_offset = 0
        if len(lods) == 1:
            nsk_field = nsk_depot.get(lods[0].nsk_file, -1)
            emm_field = emm_depot.get(lods[0].emm_file, -1)
        elif len(lods) > 1:
            lod_format = f"<{len(lods)}i"
            nsk_table = struct.pack(lod_format, *(nsk_depot.get(lod.nsk_file, -1) for lod in lods))
            emm_table = struct.pack(lod_format, *(emm_depot.get(lod.emm_file, -1) for lod in lods))
            distance_table = struct.pack(f"<{len(lods)}f", *(lod.distance for lod in lods))
            nsk_field = _append_blob(base, nsk_table)
            emm_field = _append_blob(base, emm_table)
            distance_table_offset = _append_blob(base, distance_table)

        record = bytearray(VISUAL_SIZE)
        struct.pack_into("<i", record, 0, name_offset)
        struct.pack_into(
            "<8i",
            record,
            8,
            len(lods),
            nsk_field,
            emb_depot.get(visual.emb_file, -1),
            emm_field,
            nsk_depot.get(visual.shadow_nsk_file, -1),
            # Index into depot 5, which the game does not use.
            -1,
            ema_depot.get(visual.ema_file, -1),
            ema_depot.get(visual.material_ema_file, -1),
        )
        pack_visual_fields_into(record, 0, visual)
        if len(lods) > 1:
            struct.pack_into("<i", record, 48, distance_table_offset)
        return _append_blob(base, bytes(record))

    object_records: list[bytes] = []
    for obj in fmp.objects:
        visual_offsets = [append_visual(entity.visual) for entity in obj.entities]
        entity_blob = bytearray(ENTITY_SIZE * len(obj.entities))
        for entity_index, (entity, visual_offset) in enumerate(
            zip(obj.entities, visual_offsets, strict=True)
        ):
            struct.pack_into("<i", entity_blob, entity_index * ENTITY_SIZE, visual_offset)
            pack_entity_fields_into(entity_blob, entity_index * ENTITY_SIZE, entity)

        entity_table_offset = _append_blob(base, bytes(entity_blob)) if entity_blob else 0
        hierarchy_offset = _append_instance_data(base, obj.instance_data)
        record = bytearray(OBJECT_SIZE)
        struct.pack_into("<i", record, 0, append_string(obj.name))
        # A new MAP has no collision groups, colliders or actions.
        struct.pack_into("<H", record, 8, obj.hitbox_group_index if has_source_bytes else 0xFFFF)
        struct.pack_into(
            "<5i",
            record,
            12,
            obj.hitbox_instances_offset if has_source_bytes else 0,
            obj.action_offset if has_source_bytes else 0,
            len(obj.entities),
            entity_table_offset,
            hierarchy_offset,
        )
        pack_object_fields_into(record, 0, obj)
        object_records.append(bytes(record))

    object_table_offset = _append_blob(base, b"".join(object_records)) if object_records else 0

    depot_fields: list[int] = []
    for depot in depots.values():
        table_offset = 0
        if depot:
            table = struct.pack(f"<{len(depot)}i", *(append_string(value) for value in depot))
            table_offset = _append_blob(base, table)
        depot_fields.extend((len(depot), table_offset))

    struct.pack_into("<2i", base, OBJECT_TABLE_FIELD, len(fmp.objects), object_table_offset)
    struct.pack_into("<8i", base, DEPOT_TABLE_FIELD, *depot_fields)
    return bytes(base)


def export_map(
    filepath: str,
    warn: Callable[[str], None],
    export_collision_meshes: bool = False,
    export_linked_nsk: bool = False,
) -> tuple[bool, str | None]:
    map_root = _get_map_root()
    if map_root is None:
        return False, "Select the root empty of an imported MAP."
    plan = collect_map_export_plan(
        map_root, warn=warn, include_collision_meshes=export_collision_meshes
    )

    source_bytes = b""
    source_fmp = FMPFile(version=max(plan.version, 0))
    source_path = (plan.source_path or "").strip()
    if source_path and os.path.isfile(source_path):
        source_bytes = Path(source_path).read_bytes()
        try:
            source_fmp = parse_fmp_bytes(source_bytes)
        except ValueError as exc:
            source_bytes = b""
            warn(f"Could not read the source MAP ({exc}). Writing a new MAP from the scene.")
    elif source_path:
        warn(f"Source MAP file not found: {source_path}. Writing a new MAP layout.")

    merged_fmp = _merge_plan_into_source(plan, source_fmp)
    collision_meshes_by_object: dict[int, dict[int, CollisionMeshData]] = {}
    if export_collision_meshes:
        for plan_object in plan.objects:
            # A new object has no collision group, so only source objects can take meshes.
            object_index = plan_object.index
            if not plan_object.collision_meshes or object_index is None:
                continue
            if not 0 <= object_index < len(merged_fmp.objects):
                continue
            object_meshes = collision_meshes_by_object.setdefault(object_index, {})
            for collider_index, mesh in plan_object.collision_meshes.items():
                object_meshes.setdefault(collider_index, mesh)

        if not any(plan_object.collision_meshes for plan_object in plan.objects):
            warn(
                "Collision mesh export is on, but the map has no collision mesh objects. "
                "Set the Map Role of each collision mesh to Collision Mesh."
            )

    write_errors = (RuntimeError, OSError, ValueError, TypeError, struct.error)
    out_bytes: bytes | None = None
    if source_bytes and _can_reuse_source_layout(source_fmp, merged_fmp):
        try:
            out_bytes = _write_into_source_layout(
                source_bytes, merged_fmp, collision_meshes_by_object, warn
            )
        except write_errors as exc:
            warn(f"Could not update the source MAP in place ({exc}). Writing a new MAP layout.")
    elif collision_meshes_by_object:
        warn(
            "The source MAP layout cannot be reused. "
            "Writing a new layout, then the collision meshes."
        )

    if out_bytes is None:
        out_bytes = _build_map_bytes(merged_fmp, source_bytes=source_bytes)
        if collision_meshes_by_object:
            try:
                out_bytes = _write_into_source_layout(
                    out_bytes, merged_fmp, collision_meshes_by_object, warn
                )
            except write_errors as exc:
                warn(f"Could not write the collision meshes to the new MAP: {exc}")

    output_path = Path(filepath)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(out_bytes)

    if export_linked_nsk:
        exported_count, failed_count = _export_linked_nsk_files(
            str(output_path),
            map_root,
            warn=warn,
        )
        warn(f"Exported {exported_count} linked NSK files. {failed_count} failed.")

    return True, None
