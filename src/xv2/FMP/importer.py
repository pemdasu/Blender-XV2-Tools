from __future__ import annotations

import functools
import json
import posixpath
from collections.abc import Callable, Iterator
from dataclasses import fields
from pathlib import Path

import bpy
import mathutils

from ..consts import AXIS3_XV2_TO_BLENDER
from ..CPK import extract_with_siblings, game_key, is_cpk_copy
from ..NSK.importer import import_nsk
from .FMP import (
    HAVOK_ENTRY_ATTRIBUTE,
    FMPHavokEntry,
    collision_face_entries,
    collision_triangles,
    iter_object_instance_matrices,
    normalize_cache_path,
    parse_fmp,
    pick_entity_lod,
    resolve_nsk_path,
    sanitize_name,
    serialize_instance_data,
    to_blender_axis,
)


def _copy_object_tree(root_object: bpy.types.Object) -> bpy.types.Object:
    sources: dict[int, bpy.types.Object] = {}
    source_to_copy: dict[int, bpy.types.Object] = {}
    stack: list[bpy.types.Object] = [root_object]

    while stack:
        source_object = stack.pop()
        source_ptr = source_object.as_pointer()
        if source_ptr in source_to_copy:
            continue
        sources[source_ptr] = source_object
        source_to_copy[source_ptr] = source_object.copy()
        stack.extend(source_object.children)

    link_object = bpy.context.collection.objects.link
    for source_ptr, copied_object in source_to_copy.items():
        source_object = sources[source_ptr]
        link_object(copied_object)
        source_parent = source_object.parent
        source_parent_ptr = source_parent.as_pointer() if source_parent is not None else 0
        if source_parent_ptr in source_to_copy:
            copied_object.parent = source_to_copy[source_parent_ptr]
            copied_object.matrix_parent_inverse = source_object.matrix_parent_inverse.copy()
        else:
            copied_object.parent = None
            copied_object.matrix_local = source_object.matrix_local.copy()

    for copied_object in source_to_copy.values():
        if copied_object.type != "MESH":
            continue
        for modifier in copied_object.modifiers:
            if modifier.type != "ARMATURE":
                continue
            source_modifier_object = modifier.object
            if source_modifier_object is None:
                continue
            source_modifier_ptr = source_modifier_object.as_pointer()
            if source_modifier_ptr in source_to_copy:
                modifier.object = source_to_copy[source_modifier_ptr]

    return source_to_copy[root_object.as_pointer()]


def _move_object_tree_to_collection(
    root_object: bpy.types.Object,
    target_collection: bpy.types.Collection,
) -> None:
    for obj in (root_object, *root_object.children_recursive):
        for source_collection in tuple(obj.users_collection):
            source_collection.objects.unlink(obj)
        target_collection.objects.link(obj)


def _set_physics_descriptor_props(target, descriptor) -> None:
    target.enabled = True
    for descriptor_field in fields(descriptor):
        setattr(target, descriptor_field.name, getattr(descriptor, descriptor_field.name))


def _to_blender_point(position: tuple[float, float, float]) -> tuple[float, float, float]:
    vec = AXIS3_XV2_TO_BLENDER @ mathutils.Vector(position)
    return (float(vec.x), float(vec.y), float(vec.z))


def _build_collision_mesh_data(
    mesh_name: str,
    vertex_data,
    havok_entries: list[FMPHavokEntry],
) -> bpy.types.Mesh | None:
    if vertex_data is None:
        return None
    if not vertex_data.vertices or not vertex_data.faces:
        return None

    vertices = [_to_blender_point(position) for position in vertex_data.vertices]
    triangles = collision_triangles(len(vertices), vertex_data.faces)
    if not triangles:
        return None

    mesh_data = bpy.data.meshes.new(mesh_name)
    mesh_data.from_pydata(vertices, [], [triangle for _index, triangle in triangles])
    if havok_entries:
        face_entries = collision_face_entries(havok_entries, len(vertex_data.faces))
        attribute = mesh_data.attributes.new(HAVOK_ENTRY_ATTRIBUTE, "INT", "FACE")
        attribute.data.foreach_set("value", [face_entries[index] for index, _triangle in triangles])
    mesh_data.update()
    return mesh_data


def _create_collision_mesh_object(
    collider_empty: bpy.types.Object,
    mesh_name: str,
    mesh_data: bpy.types.Mesh,
    collection: bpy.types.Collection,
) -> bpy.types.Object:
    mesh_obj = bpy.data.objects.new(mesh_name, mesh_data)
    collection.objects.link(mesh_obj)
    mesh_obj.parent = collider_empty
    mesh_obj.display_type = "WIRE"
    return mesh_obj


def import_map_in_steps(
    path: str,
    warn: Callable[[str], None],
    import_normals: bool = True,
    merge_by_distance: bool = True,
    merge_distance: float = 0.0001,
    tris_to_quads: bool = False,
    split_submeshes: bool = True,
    import_colliders: bool = True,
    import_collision_meshes: bool = True,
    use_collection_instances: bool = True,
    reuse_materials: bool = True,
    cpk_dir: str = "",
) -> Iterator[tuple[int, int, str]]:
    fmp = parse_fmp(path)
    map_name = Path(path).stem or "XV2_MAP"
    collection = bpy.context.collection
    link_object = collection.objects.link
    object_count = len(fmp.objects)
    object_instances = [iter_object_instance_matrices(obj) for obj in fmp.objects]
    total_steps = max(1, sum(len(instances) for instances in object_instances))
    done_steps = 0
    yield (0, total_steps, f"[MAP] Loading {map_name} ({object_count} objects)")

    map_root = bpy.data.objects.new(f"{map_name}_map", None)
    link_object(map_root)
    root_props = map_root.xv2_map
    root_props.role = "MAP"
    root_props.source_path = str(path)
    root_props.version = fmp.version
    root_props.map_flags = fmp.flags
    root_props.i_12 = fmp.i_12
    root_props.stage_width = fmp.settings.width
    root_props.stage_center = fmp.settings.center
    root_props.near_distance = fmp.settings.near_distance
    root_props.far_distance = fmp.settings.far_distance
    root_props.default_fov = fmp.settings.default_fov

    base_dir = Path(path).parent
    imported_any = False
    nsk_import_cache: dict[
        tuple,
        tuple[bpy.types.Object, mathutils.Matrix, bpy.types.Collection | None],
    ] = {}
    nsk_import_failures: set[tuple] = set()

    @functools.cache
    def find_map_file(value: str) -> Path:
        file_path = resolve_nsk_path(base_dir, value)
        if file_path.exists() or not cpk_dir:
            return file_path
        # The game keeps maps in data/stage, and map file paths are relative to that folder.
        name = posixpath.normpath(f"data/stage/{game_key(value)}")
        copy = extract_with_siblings(cpk_dir, name, is_cpk_copy(path))
        return Path(copy) if copy else file_path

    def find_asset_path(value: str) -> Path | None:
        value = (value or "").strip()
        if not value:
            return None
        file_path = find_map_file(value)
        return file_path if file_path.exists() else None

    collision_mesh_data_cache: dict[tuple[int, int], bpy.types.Mesh | None] = {}
    missing_nsk_warned: set[str] = set()
    nsk_source_collection = (
        bpy.data.collections.new(f"{map_name}_nsk_sources") if use_collection_instances else None
    )

    for object_index, object_data in enumerate(fmp.objects):
        object_name = sanitize_name(object_data.name, f"object_{object_index:03d}")
        instance_matrices = object_instances[object_index]
        instance_count = len(instance_matrices)
        multiple_instances = instance_count > 1
        instance_data_json = serialize_instance_data(object_data.instance_data)
        instance_data_json_str = (
            json.dumps(instance_data_json, separators=(",", ":"), ensure_ascii=False)
            if instance_data_json is not None
            else None
        )
        collision_group = None
        collision_group_index = int(object_data.hitbox_group_index)
        if collision_group_index != 0xFFFF and 0 <= collision_group_index < len(
            fmp.collision_groups
        ):
            collision_group = fmp.collision_groups[collision_group_index]

        entity_entries: list[tuple] = []
        for entity_index, entity in enumerate(object_data.entities):
            lod_entry = pick_entity_lod(entity)
            if lod_entry is None:
                continue
            lod_index, lod = lod_entry

            nsk_path = find_map_file(lod.nsk_file)
            if not nsk_path.exists():
                nsk_warning_path = str(nsk_path)
                if nsk_warning_path not in missing_nsk_warned:
                    warn(f"Missing NSK for map entity: {nsk_path}")
                    missing_nsk_warned.add(nsk_warning_path)
                continue

            emb_override = find_asset_path(
                entity.visual.emb_file if entity.visual is not None else ""
            )
            emm_override = find_asset_path(lod.emm_file)
            emb_override_str = str(emb_override) if emb_override is not None else ""
            emm_override_str = str(emm_override) if emm_override is not None else ""
            import_key = (
                normalize_cache_path(str(nsk_path)),
                normalize_cache_path(emb_override_str),
                normalize_cache_path(emm_override_str),
            )
            entity_entries.append(
                (
                    entity_index,
                    entity,
                    lod_index,
                    lod,
                    str(nsk_path),
                    emb_override_str,
                    emm_override_str,
                    import_key,
                    sanitize_name(
                        entity.visual.name if entity.visual is not None else "",
                        f"entity_{entity_index:03d}",
                    ),
                    to_blender_axis(entity.transform),
                )
            )

        collider_entries: list[tuple[int, object, object | None, str, mathutils.Matrix]] = []
        if import_colliders:
            for collider_index, collider in enumerate(object_data.collider_instances):
                group_collider = None
                if collision_group is not None and 0 <= collider_index < len(
                    collision_group.colliders
                ):
                    group_collider = collision_group.colliders[collider_index]
                base_collider_name = (
                    sanitize_name(group_collider.name, "") if group_collider is not None else ""
                )
                if not base_collider_name:
                    base_collider_name = f"{object_name}_collider_{collider_index:03d}"
                collider_entries.append(
                    (
                        collider_index,
                        collider,
                        group_collider,
                        base_collider_name,
                        to_blender_axis(collider.matrix),
                    )
                )

        for instance_index, object_matrix in enumerate(instance_matrices):
            object_empty_name = (
                f"{object_name}_object_{instance_index:03d}"
                if multiple_instances
                else f"{object_name}_object"
            )
            object_empty = bpy.data.objects.new(object_empty_name, None)
            link_object(object_empty)
            object_empty.parent = map_root
            object_empty.matrix_local = to_blender_axis(object_matrix)
            object_props = object_empty.xv2_map
            object_props.role = "OBJECT"
            object_props.object_index = object_data.idx
            object_props.object_name = object_data.name
            object_props.object_i04 = object_data.i_04
            object_props.flags = object_data.flags
            object_props.instance_index = instance_index
            object_props.initial_entity_index = object_data.initial_entity_index
            object_props.f_32 = object_data.f_32
            if instance_data_json_str is not None:
                object_props.instance_data_json = instance_data_json_str
            if collider_entries:
                imported_any = True

            for (
                collider_index,
                collider,
                group_collider,
                base_collider_name,
                collider_matrix_local,
            ) in collider_entries:
                collider_name = (
                    f"{base_collider_name}_{instance_index:03d}"
                    if multiple_instances
                    else base_collider_name
                )
                collider_empty = bpy.data.objects.new(collider_name, None)
                link_object(collider_empty)
                collider_empty.parent = object_empty
                collider_empty.matrix_local = collider_matrix_local
                collider_props = collider_empty.xv2_map
                collider_props.role = "COLLIDER"
                collider_props.collider_index = collider_index
                collider_props.collider_i20 = collider.i_20
                collider_props.collider_i22 = collider.i_22
                collider_props.collider_f24 = collider.f_24
                collider_props.breakable_state_delay = collider.breakable_state_delay
                collider_props.action_offset = collider.action_offset
                for param in collider.havok_group_parameters:
                    item = collider_props.havok_params.add()
                    item.param1 = param.param1
                    item.param2 = param.param2
                if collider.physics_descriptor is not None:
                    _set_physics_descriptor_props(
                        collider_props.physics_descriptor, collider.physics_descriptor
                    )
                if collider.breakable_state_descriptor is not None:
                    _set_physics_descriptor_props(
                        collider_props.breakable_state_descriptor,
                        collider.breakable_state_descriptor,
                    )
                if import_collision_meshes and group_collider is not None:
                    collision_mesh_name = f"{base_collider_name}_collision"
                    havok_entries = group_collider.havok_entries
                    mesh_cache_key = (collision_group_index, collider_index)
                    if mesh_cache_key not in collision_mesh_data_cache:
                        collision_mesh_data_cache[mesh_cache_key] = _build_collision_mesh_data(
                            collision_mesh_name,
                            group_collider.collision_vertex_data,
                            havok_entries,
                        )
                    collision_mesh_data = collision_mesh_data_cache[mesh_cache_key]
                    if collision_mesh_data is not None:
                        collision_mesh_obj = _create_collision_mesh_object(
                            collider_empty,
                            collision_mesh_name,
                            collection=collection,
                            mesh_data=collision_mesh_data,
                        )
                        collision_mesh_obj.xv2_map.role = "COLLISION_MESH"
                        for havok_entry in havok_entries:
                            item = collision_mesh_obj.xv2_map.havok_entries.add()
                            item.fragment_group = havok_entry.fragment_group

            for (
                entity_index,
                entity,
                lod_index,
                lod,
                nsk_path_str,
                emb_override_str,
                emm_override_str,
                import_key,
                entity_name,
                entity_matrix_local,
            ) in entity_entries:
                entity_empty_name = (
                    f"{object_name}_{entity_name}_entity_{entity_index:02d}_{instance_index:03d}"
                    if multiple_instances
                    else f"{object_name}_{entity_name}_entity_{entity_index:02d}"
                )
                entity_empty = bpy.data.objects.new(entity_empty_name, None)
                link_object(entity_empty)
                entity_empty.parent = object_empty
                entity_empty.matrix_local = entity_matrix_local
                entity_props = entity_empty.xv2_map
                entity_props.role = "ENTITY"
                entity_props.entity_index = entity_index
                entity_props.entity_i04 = entity.i_04
                entity_props.lod_distance = lod.distance
                entity_props.lod_index = lod_index
                entity_props.nsk_file = lod.nsk_file
                entity_props.emm_file = lod.emm_file
                visual = entity.visual
                if visual is not None:
                    entity_props.has_visual = True
                    entity_props.visual_name = visual.name
                    entity_props.visual_i04 = visual.i_04
                    entity_props.emb_file = visual.emb_file
                    entity_props.ema_file = visual.ema_file
                    entity_props.shadow_nsk_file = visual.shadow_nsk_file
                    entity_props.material_ema_file = visual.material_ema_file
                    entity_props.animation_update_rate = visual.animation_update_rate
                    entity_props.material_animation_update_rate = (
                        visual.material_animation_update_rate
                    )
                    for visual_lod_index, visual_lod in enumerate(visual.lods):
                        item = entity_props.lods.add()
                        item.index = visual_lod_index
                        item.distance = visual_lod.distance
                        item.nsk_file = visual_lod.nsk_file
                        item.emm_file = visual_lod.emm_file
                if import_key in nsk_import_failures:
                    continue

                template = nsk_import_cache.get(import_key)
                if template is None:
                    arm_obj, _ = import_nsk(
                        nsk_path_str,
                        import_normals=import_normals,
                        merge_by_distance=merge_by_distance,
                        merge_distance=merge_distance,
                        tris_to_quads=tris_to_quads,
                        split_submeshes=split_submeshes,
                        return_armature=True,
                        reuse_materials=reuse_materials,
                        warn=warn,
                        emb_override=emb_override_str,
                        emm_override=emm_override_str,
                    )
                    if arm_obj is None:
                        nsk_import_failures.add(import_key)
                        continue
                    new_template_collection = None
                    if use_collection_instances:
                        new_template_collection = bpy.data.collections.new(f"{arm_obj.name}_src")
                        nsk_source_collection.children.link(new_template_collection)
                        _move_object_tree_to_collection(arm_obj, new_template_collection)
                    template = (arm_obj, arm_obj.matrix_local.copy(), new_template_collection)
                    nsk_import_cache[import_key] = template
                elif template[2] is None:
                    arm_obj = _copy_object_tree(template[0])
                    arm_obj.matrix_local = template[1].copy()

                template_arm_obj, _template_local, template_collection = template
                if template_collection is not None:
                    arm_obj = bpy.data.objects.new(f"{template_arm_obj.name}_instance", None)
                    link_object(arm_obj)
                    arm_obj.instance_type = "COLLECTION"
                    arm_obj.instance_collection = template_collection

                arm_obj.parent = entity_empty
                arm_obj.matrix_parent_inverse = mathutils.Matrix.Identity(4)
                imported_any = True

            done_steps += 1
            yield (
                done_steps,
                total_steps,
                f"[MAP] {map_name}: object {object_index + 1}/{object_count}, "
                f"instance {instance_index + 1}/{instance_count}",
            )

    if done_steps < total_steps:
        yield (total_steps, total_steps, f"[MAP] Finished {map_name}")

    return map_root if imported_any else None
