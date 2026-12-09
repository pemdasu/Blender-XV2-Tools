from __future__ import annotations

import math
import struct
from pathlib import Path

import bpy
import mathutils

from ...utils import is_armature, remove_unused_vertex_groups
from ...utils.binary import pad_to, u32
from ..consts import (
    ESK_SIGNATURE,
    NSK_EMD_OFFSET_ADDRESS,
    XV2_VERSION,
    strip_blender_duplicate_suffix,
)
from ..EMD import EMD_File, EMD_Mesh, EMD_Model, aabb
from ..EMD.exporter import _build_emd_bytes, _build_submeshes_from_object
from ..ESK import DEFAULT_BONE_EXTRA_BYTES, ESK_Bone
from ..ESK.ESK import (
    bone_chain,
    bone_world_matrix,
    build_skeleton_bytes,
    pack_esk_header,
    patch_skeleton_template,
    set_child_sibling_indices,
)
from ..ESK.exporter import build_skeleton_from_armature, get_or_create_skeleton_id
from .NSK import nsk_emd_offset


def _parse_empty_name(name: str) -> tuple[str | None, str]:
    normalized_name = strip_blender_duplicate_suffix(name)
    for kind in ("model", "mesh"):
        if normalized_name.endswith(f"_{kind}"):
            return kind, normalized_name.removesuffix(f"_{kind}").strip()
    return None, ""


def _matrix_in_armature_space(obj: bpy.types.Object, arm_obj: bpy.types.Object) -> mathutils.Matrix:
    return arm_obj.matrix_world.inverted_safe() @ obj.matrix_world


def _matrix_in_model_space(obj: bpy.types.Object, arm_obj: bpy.types.Object) -> mathutils.Matrix:
    # The *_model empty becomes the part bone, so the vertices keep every transform below it.
    parent = obj.parent
    while parent is not None and parent is not arm_obj:
        if parent.type == "EMPTY" and _parse_empty_name(parent.name)[0] == "model":
            return parent.matrix_world.inverted_safe() @ obj.matrix_world
        parent = parent.parent
    return obj.matrix_local.copy()


def _direct_mesh_matrix_in_nsk_space(
    obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
) -> mathutils.Matrix:
    matrix = _matrix_in_armature_space(obj, arm_obj)

    # Without structure empties, undo the +90 degree X rotation the armature gets on import.
    rx, ry, rz = arm_obj.rotation_euler
    if abs(rx - math.radians(90.0)) < 1e-4 and abs(ry) < 1e-4 and abs(rz) < 1e-4:
        axis_fix = mathutils.Matrix.Rotation(math.radians(90.0), 4, "X")
        return axis_fix @ matrix

    return matrix


def _named_empties(arm_obj: bpy.types.Object):
    for child in arm_obj.children_recursive:
        if child.type == "EMPTY":
            empty_kind, bone_name = _parse_empty_name(child.name)
            if empty_kind is not None and bone_name:
                yield child, empty_kind, bone_name


def _collect_empty_bone_specs(
    arm_obj: bpy.types.Object,
) -> list[tuple[str, str | None, mathutils.Matrix]]:
    specs_with_depth: list[tuple[int, int, str, str | None, mathutils.Matrix]] = []
    for child, empty_kind, bone_name in _named_empties(arm_obj):
        depth = 0
        parent_bone_name: str | None = None
        parent = child.parent
        while parent is not None and parent is not arm_obj:
            depth += 1
            if parent.type == "EMPTY":
                empty_parent_bone_name = _parse_empty_name(parent.name)[1]
                if empty_parent_bone_name:
                    parent_bone_name = empty_parent_bone_name
                    break
            parent = parent.parent

        kind_priority = 0 if empty_kind == "model" else 1
        specs_with_depth.append(
            (
                depth,
                kind_priority,
                bone_name,
                parent_bone_name,
                _matrix_in_armature_space(child, arm_obj),
            )
        )

    specs_with_depth.sort(key=lambda item: (item[0], item[1], item[2]))

    # If a *_model and a *_mesh have the same stripped name, use the *_model.
    deduped: list[tuple[str, str | None, mathutils.Matrix]] = []
    seen_names: set[str] = set()
    for _depth, _priority, bone_name, parent_name, matrix in specs_with_depth:
        if bone_name in seen_names:
            continue
        seen_names.add(bone_name)
        deduped.append((bone_name, parent_name, matrix))
    return deduped


def _add_missing_bones_from_specs(
    esk,
    specs: list[tuple[str, str | None, mathutils.Matrix]],
) -> None:
    if not specs:
        return

    index_by_name = esk.index_by_name()
    world_cache: dict[int, mathutils.Matrix] = {}

    for bone_name, parent_name, target_world in specs:
        if bone_name in index_by_name:
            continue

        parent_index = index_by_name.get(parent_name or "", 0 if esk.bones else -1)
        if parent_index >= 0 and parent_index < len(esk.bones):
            parent_world = bone_world_matrix(esk.bones, parent_index, world_cache)
            local_matrix = parent_world.inverted_safe() @ target_world
        else:
            parent_index = -1
            local_matrix = target_world.copy()

        bone_index = len(esk.bones)
        esk.bones.append(
            ESK_Bone(
                bone_name,
                bone_index,
                local_matrix,
                parent_index,
                -1,
                -1,
            )
        )
        index_by_name[bone_name] = bone_index
        world_cache.clear()

    for bone in esk.bones[1:]:
        if not 0 <= bone.parent_index < len(esk.bones):
            bone.parent_index = 0
    set_child_sibling_indices(esk.bones)


def _collect_direct_mesh_bone_specs(
    arm_obj: bpy.types.Object,
) -> list[tuple[str, str | None, mathutils.Matrix]]:
    specs: list[tuple[str, str | None, mathutils.Matrix]] = []
    seen_names: set[str] = set()

    mesh_sources = [child for child in arm_obj.children_recursive if child.type == "MESH"]

    for mesh_obj in mesh_sources:
        bone_name = mesh_obj.name.strip()
        if not bone_name or bone_name in seen_names:
            continue
        seen_names.add(bone_name)
        specs.append((bone_name, None, _direct_mesh_matrix_in_nsk_space(mesh_obj, arm_obj)))

    return specs


def _has_structure_empties(arm_obj: bpy.types.Object) -> bool:
    return any(
        child.type == "EMPTY" and _parse_empty_name(child.name)[0] is not None
        for child in arm_obj.children_recursive
    )


def _collect_model_empty_targets(arm_obj: bpy.types.Object) -> dict[str, mathutils.Matrix]:
    targets: dict[str, mathutils.Matrix] = {}
    for child, empty_kind, bone_name in _named_empties(arm_obj):
        # A *_model empty wins over a *_mesh empty with the same name.
        if empty_kind == "model" or bone_name not in targets:
            targets[bone_name] = _matrix_in_armature_space(child, arm_obj)
    return targets


def _collect_direct_mesh_targets(arm_obj: bpy.types.Object) -> dict[str, mathutils.Matrix]:
    targets: dict[str, mathutils.Matrix] = {}
    for child in arm_obj.children:
        if child.type != "MESH":
            continue
        bone_name = child.name.strip()
        if not bone_name:
            continue
        targets[bone_name] = _direct_mesh_matrix_in_nsk_space(child, arm_obj)
    return targets


def _apply_model_empty_transforms_to_skeleton(
    esk, arm_obj: bpy.types.Object, use_empty_scale: bool = False
) -> None:
    target_world_by_name = _collect_model_empty_targets(arm_obj)
    if not target_world_by_name:
        # If there are no structure empties, the mesh transforms drive the matching bone transforms.
        target_world_by_name = _collect_direct_mesh_targets(arm_obj)
    if not target_world_by_name:
        return

    index_by_name = esk.index_by_name()
    target_world_by_index = {
        index_by_name[name]: matrix
        for name, matrix in target_world_by_name.items()
        if name in index_by_name
    }
    if not target_world_by_index:
        return

    depth_cache: dict[int, int] = {}

    def bone_depth(index: int) -> int:
        if index in depth_cache:
            return depth_cache[index]
        depth_cache[index] = len(bone_chain(esk.bones, index)) - 1
        return depth_cache[index]

    world_cache: dict[int, mathutils.Matrix] = {}

    for bone_index in sorted(target_world_by_index.keys(), key=bone_depth):
        bone = esk.bones[bone_index]
        parent_index = bone.parent_index
        parent_world = (
            bone_world_matrix(esk.bones, parent_index, world_cache)
            if 0 <= parent_index < len(esk.bones)
            else mathutils.Matrix.Identity(4)
        )
        local_scale = bone.matrix.decompose()[2]
        target_world = target_world_by_index[bone_index]
        target_local = parent_world.inverted_safe() @ target_world
        loc, rot, scale = target_local.decompose()
        bone.matrix = mathutils.Matrix.LocRotScale(
            loc, rot, scale if use_empty_scale else local_scale
        )
        world_cache.clear()


def _build_mesh_from_objects(
    model_name: str,
    mesh_name: str,
    mesh_objects: list[bpy.types.Object],
    arm_obj: bpy.types.Object,
    synthetic_model_bone_names: set[str],
    use_bind_bones: bool,
) -> EMD_Mesh | None:
    mesh = EMD_Mesh()
    mesh.name = mesh_name
    arm_bone_names = {bone.name for bone in arm_obj.data.bones}
    model_has_matching_bone = (
        model_name in arm_bone_names or model_name in synthetic_model_bone_names
    )

    for mesh_obj in mesh_objects:
        remove_unused_vertex_groups(mesh_obj)
        local_matrix = _matrix_in_model_space(mesh_obj, arm_obj)
        has_local_transform = not local_matrix.is_identity
        is_direct_armature_child = mesh_obj.parent is arm_obj
        is_structure_child = bool(mesh_obj.parent and mesh_obj.parent.type == "EMPTY")
        bake_local_transform = has_local_transform and (
            (is_direct_armature_child and not model_has_matching_bone) or is_structure_child
        )
        if bake_local_transform:
            temp_mesh = mesh_obj.data.copy()
            try:
                temp_mesh.transform(local_matrix)
                mesh.submeshes.extend(
                    _build_submeshes_from_object(mesh_obj, arm_obj, temp_mesh, use_bind_bones)
                )
            finally:
                bpy.data.meshes.remove(temp_mesh)
        else:
            mesh.submeshes.extend(
                _build_submeshes_from_object(mesh_obj, arm_obj, use_bind_bones=use_bind_bones)
            )
    if not mesh.submeshes:
        return None
    mesh.aabb_center, mesh.aabb_min, mesh.aabb_max = aabb(
        [v.pos for sub in mesh.submeshes for v in sub.vertices]
    )
    return mesh


def _build_emd_from_armature_hierarchy(arm_obj: bpy.types.Object, use_bind_bones: bool) -> EMD_File:
    emd = EMD_File()
    emd.version = XV2_VERSION
    has_structure_empties = _has_structure_empties(arm_obj)

    used_mesh_ptrs: set[int] = set()
    model_entries: list[tuple[str, list[tuple[str, list[bpy.types.Object]]]]] = []
    synthetic_model_bone_names: set[str] = set()

    for child in arm_obj.children:
        if child.type != "EMPTY":
            continue

        model_name = child.name.removesuffix("_model") or child.name
        mesh_entries: list[tuple[str, list[bpy.types.Object]]] = []

        for model_child in child.children:
            if model_child.type == "EMPTY":
                mesh_name = model_child.name.removesuffix("_mesh") or model_child.name
                mesh_objects = [obj for obj in model_child.children if obj.type == "MESH"]
                if mesh_objects:
                    mesh_entries.append((mesh_name, mesh_objects))
                    used_mesh_ptrs.update(obj.as_pointer() for obj in mesh_objects)
            elif model_child.type == "MESH":
                mesh_entries.append((model_child.name, [model_child]))
                used_mesh_ptrs.add(model_child.as_pointer())

        if mesh_entries:
            model_entries.append((model_name, mesh_entries))

    def loose_meshes(objects) -> list[bpy.types.Object]:
        return [
            obj for obj in objects if obj.type == "MESH" and obj.as_pointer() not in used_mesh_ptrs
        ]

    # Meshes outside the structure empties become their own models. With no structure at all,
    # look at every mesh below the armature.
    meshes = loose_meshes(arm_obj.children)
    if not model_entries and not meshes:
        meshes = loose_meshes(arm_obj.children_recursive)
    for child in meshes:
        model_entries.append((child.name, [(child.name, [child])]))
        if not has_structure_empties and child.name:
            synthetic_model_bone_names.add(child.name)

    first_mesh_obj = next(
        (objs[0] for _, mesh_entries in model_entries for _, objs in mesh_entries if objs), None
    )
    if first_mesh_obj is not None:
        emd.version = first_mesh_obj.xv2_mesh.emd_version

    for model_name, mesh_entries in model_entries:
        model = EMD_Model()
        model.name = model_name
        for mesh_name, mesh_objects in mesh_entries:
            built_mesh = _build_mesh_from_objects(
                model_name,
                mesh_name,
                mesh_objects,
                arm_obj,
                synthetic_model_bone_names,
                use_bind_bones,
            )
            if built_mesh is not None:
                model.meshes.append(built_mesh)
        if model.meshes:
            emd.models.append(model)

    return emd


def _build_esk_bytes_from_armature(arm_obj: bpy.types.Object) -> bytes:
    esk = build_skeleton_from_armature(arm_obj)

    props = arm_obj.xv2_armature
    root_name_original = props.nsk_root_name.strip()
    if root_name_original and esk.bones:
        esk.bones[0].name = root_name_original

    _add_missing_bones_from_specs(esk, _collect_empty_bone_specs(arm_obj))
    if not _has_structure_empties(arm_obj):
        _add_missing_bones_from_specs(esk, _collect_direct_mesh_bone_specs(arm_obj))
    _apply_model_empty_transforms_to_skeleton(esk, arm_obj)

    source_path = props.esk_template_path.strip()
    source_esk_data = _read_source_esk_blob(source_path)
    if source_esk_data:
        templated = patch_skeleton_template(source_esk_data, esk.bones, absolute=False)
        if templated is not None:
            return bytes(templated)

    # NSK keeps extra values for each bone. The default is (0, 0, 65535, 0).
    skeleton_bytes = build_skeleton_bytes(
        esk.bones,
        props.skeleton_flag,
        get_or_create_skeleton_id(arm_obj),
        alignment=16,
        extra_bytes=DEFAULT_BONE_EXTRA_BYTES * len(esk.bones),
    )
    return pack_esk_header(props) + skeleton_bytes


def _read_source_esk_blob(source_path: str) -> bytes | None:
    if not source_path:
        return None
    src = Path(source_path)
    if not src.is_file():
        return None

    data = src.read_bytes()
    if len(data) < 32 or u32(data, 0) != ESK_SIGNATURE:
        return None

    # The source is an .esk or an .nsk file. For .nsk, keep only the ESK part.
    emd_offset = nsk_emd_offset(data)
    return data if emd_offset is None else data[:emd_offset]


def export_nsk(filepath: str, arm_obj: bpy.types.Object) -> tuple[bool, str | None]:
    if not is_armature(arm_obj):
        return False, "Select an armature to export."

    try:
        emd = _build_emd_from_armature_hierarchy(arm_obj, use_bind_bones=True)
        if not emd.models:
            return False, "No mesh models found under this armature."

        esk_bytes = _build_esk_bytes_from_armature(arm_obj)
        emd_bytes = _build_emd_bytes(emd)

        out = bytearray(esk_bytes)
        pad_to(out, 16)
        emd_offset = len(out)
        out.extend(emd_bytes)
        struct.pack_into("<I", out, NSK_EMD_OFFSET_ADDRESS, emd_offset)

        Path(filepath).write_bytes(out)
        return True, None
    except (RuntimeError, OSError, ValueError, TypeError, struct.error) as exc:
        import traceback

        traceback.print_exc()
        return False, f"Could not export NSK: {exc}"


__all__ = ["export_nsk"]
