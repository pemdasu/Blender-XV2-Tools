import os
import struct
from pathlib import Path

import bpy
import mathutils

from ...utils import remove_unused_vertex_groups
from ...utils.binary import pad_to
from ...utils.blender_compat import calc_split_normals
from ..consts import ENDIAN_MARKER, MAX_BONES_PER_TRIANGLE_GROUP, XV2_VERSION
from .EMD import (
    EMD_SIGNATURE,
    VERTEX_BLENDWEIGHT,
    VERTEX_COLOR,
    VERTEX_NORMAL,
    VERTEX_POSITION,
    VERTEX_TANGENT,
    VERTEX_TEX2UV,
    VERTEX_TEXUV,
    EMD_File,
    EMD_Mesh,
    EMD_Model,
    EMD_Submesh,
    EMD_TextureSamplerDef,
    EMD_Triangles,
    EMD_Vertex,
    aabb,
    get_vertex_size_from_flags,
    pack_texture_sampler_defs,
    pack_vertices,
    triangles,
)
from .material_sync import collection_to_sampler_defs


def _create_palette_index(
    bone_name: str,
    palette_map: dict[str, int],
    palette_list: list[str],
) -> int:
    if bone_name in palette_map:
        return palette_map[bone_name]
    index = len(palette_list)
    palette_map[bone_name] = index
    palette_list.append(bone_name)
    return index


def _get_or_create_triangle_group(
    required_bones: list[str],
    triangle_groups: list[EMD_Triangles],
) -> EMD_Triangles:
    for tri_group in triangle_groups:
        palette_map = tri_group.bone_palette_lookup
        current_count = len(palette_map)
        new_bones = [name for name in required_bones if name not in palette_map]
        if current_count + len(new_bones) <= MAX_BONES_PER_TRIANGLE_GROUP:
            for name in new_bones:
                _create_palette_index(name, palette_map, tri_group.bone_names)
            return tri_group

    tri_group = EMD_Triangles()
    tri_group.bone_palette_lookup = {}

    for name in required_bones[:MAX_BONES_PER_TRIANGLE_GROUP]:
        _create_palette_index(name, tri_group.bone_palette_lookup, tri_group.bone_names)

    triangle_groups.append(tri_group)
    return tri_group


def _collect_vertex_data_for_material(
    obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
    mesh: bpy.types.Mesh,
    material_index: int | None,
    use_bind_bones: bool,
) -> tuple[list[EMD_Vertex], list[EMD_Triangles]]:
    mesh.calc_loop_triangles()
    calc_split_normals(mesh)

    # Use the slot order, not the active UV map. If you select UVMap_2 to edit it, its coordinates
    # must not go to the first channel.
    uv_layer = mesh.uv_layers[0] if mesh.uv_layers else None
    uv2_layer = mesh.uv_layers[1] if len(mesh.uv_layers) > 1 else None
    color_layer = mesh.color_attributes[0] if mesh.color_attributes else None

    vertices: list[EMD_Vertex] = []
    triangle_groups: list[EMD_Triangles] = []
    vertex_lookup: dict[tuple, int] = {}
    shrunk_positions: dict[int, tuple] = {}

    shrink: dict[str, tuple[mathutils.Vector, float]] = {
        item.name: (mathutils.Vector(item.pivot), item.scale)
        for item in (obj.xv2_mesh.bind_bones if obj and use_bind_bones else [])
        if item.scale > 0.0
    }

    def shrink_vert(vert: bpy.types.MeshVertex) -> tuple:
        if not shrink:
            return tuple(vert.co)
        top_weight = 0.0
        top = None
        for element in vert.groups:
            if element.weight <= top_weight or element.group >= len(obj.vertex_groups):
                continue
            info = shrink.get(obj.vertex_groups[element.group].name)
            if info is None:
                continue
            top_weight = element.weight
            top = info
        if top is None:
            return tuple(vert.co)
        pivot, bind = top
        return tuple(pivot + (vert.co - pivot) * bind)

    def gather_influences(vert: bpy.types.MeshVertex) -> list[tuple[str, float]]:
        influences: list[tuple[str, float]] = []
        for group_element in vert.groups:
            if group_element.group >= len(obj.vertex_groups):
                continue
            vertex_group = obj.vertex_groups[group_element.group]
            bone_name = vertex_group.name
            if arm_obj and arm_obj.data and bone_name not in arm_obj.data.bones:
                continue
            influences.append((bone_name, group_element.weight))

        influences.sort(key=lambda item: item[1], reverse=True)
        influences = influences[:4]

        total_weight = sum(weight_value for _bone, weight_value in influences)
        if total_weight > 1e-6:
            influences = [(bone, weight_value / total_weight) for bone, weight_value in influences]

        while len(influences) < 4:
            influences.append(("", 0.0))

        return influences

    for tri in mesh.loop_triangles:
        if material_index is not None and tri.material_index != material_index:
            continue

        tri_vertices: list[tuple[EMD_Vertex, list[tuple[str, float]]]] = []
        tri_bones_ordered: list[str] = []
        for loop_idx in tri.loops:
            loop = mesh.loops[loop_idx]
            v_idx = loop.vertex_index
            vert = mesh.vertices[v_idx]
            vtx = EMD_Vertex()
            if v_idx not in shrunk_positions:
                shrunk_positions[v_idx] = shrink_vert(vert)
            vtx.pos = shrunk_positions[v_idx]
            # Use the split normal of each loop, so sharp edges stay sharp.
            vtx.normal = (
                tuple(loop.normal)
                if hasattr(loop, "normal") and loop.normal.length > 0
                else tuple(vert.normal)
            )

            if uv_layer:
                uv_val = uv_layer.data[loop_idx].uv
                vtx.uv = (uv_val.x, 1.0 - uv_val.y)
            if uv2_layer:
                uv_val = uv2_layer.data[loop_idx].uv
                vtx.uv2 = (uv_val.x, 1.0 - uv_val.y)
            if color_layer:
                col = color_layer.data[loop_idx].color
                vtx.color = (
                    col[0],
                    col[1],
                    col[2],
                    col[3] if len(col) > 3 else 1.0,
                )

            influences = gather_influences(vert)
            tri_vertices.append((vtx, influences))

            for bone_name, weight_value in influences:
                if weight_value <= 0.0 or not bone_name:
                    continue
                if bone_name not in tri_bones_ordered:
                    tri_bones_ordered.append(bone_name)

        tri_group = _get_or_create_triangle_group(tri_bones_ordered, triangle_groups)
        palette_map = tri_group.bone_palette_lookup

        for vtx, influences in tri_vertices:
            bone_ids: list[int] = []
            bone_weights: list[float] = []

            for bone_name, weight_value in influences:
                bone_weights.append(float(weight_value))
                if bone_name:
                    palette_index = _create_palette_index(
                        bone_name,
                        palette_map,
                        tri_group.bone_names,
                    )
                else:
                    palette_index = 0
                bone_ids.append(int(palette_index))

            if sum(bone_weights) <= 1e-6:
                bone_ids = [bone_ids[0] if bone_ids else 0, 0, 0, 0]
                bone_weights = [0.0, 0.0, 0.0, 1.0]
            else:
                bone_ids = list(reversed(bone_ids))
                bone_weights = list(reversed(bone_weights))

            vtx.bone_ids = bone_ids
            vtx.bone_weights = bone_weights

            key = (
                tuple(vtx.pos),
                tuple(vtx.normal),
                tuple(vtx.uv),
                tuple(vtx.uv2),
                tuple(vtx.bone_ids),
                tuple(vtx.bone_weights),
            )
            if key in vertex_lookup:
                new_index = vertex_lookup[key]
            else:
                new_index = len(vertices)
                vertices.append(vtx)
                vertex_lookup[key] = new_index
            tri_group.indices.append(new_index)

    return vertices, triangle_groups


def _default_texture_samplers() -> list[EMD_TextureSamplerDef]:
    samplers: list[EMD_TextureSamplerDef] = []
    for idx in range(2):
        sampler = EMD_TextureSamplerDef()
        sampler.texture_index = idx
        sampler.filtering_min = 2  # Linear
        sampler.filtering_mag = 2  # Linear
        samplers.append(sampler)
    return samplers


def _build_submeshes_from_object(
    obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
    mesh_data: bpy.types.Mesh | None = None,
    use_bind_bones: bool = True,
) -> list[EMD_Submesh]:
    mesh = mesh_data or obj.data
    submeshes: list[EMD_Submesh] = []

    material_indices = list(range(len(mesh.materials))) if mesh.materials else [None]

    for mat_index in material_indices:
        mat = (
            mesh.materials[mat_index]
            if mat_index is not None and mat_index < len(mesh.materials)
            else None
        )

        vertices, triangle_groups = _collect_vertex_data_for_material(
            obj, arm_obj, mesh, mat_index, use_bind_bones
        )
        if not triangle_groups:
            continue

        sub = EMD_Submesh()
        sub.name = mat.name if mat else obj.name
        sub.vertices = vertices

        sub.faces = [face for group in triangle_groups for face in triangles(group.indices)]
        sub.triangle_groups = triangle_groups

        flags = mat.xv2_material.vertex_flags if mat else 0
        if flags == 0:
            flags = VERTEX_POSITION
            if vertices and any(v.normal != (0.0, 0.0, 0.0) for v in vertices):
                flags |= VERTEX_NORMAL
            if vertices and any(v.uv != (0.0, 0.0) for v in vertices):
                flags |= VERTEX_TEXUV
            if vertices and any(v.uv2 != (0.0, 0.0) for v in vertices):
                flags |= VERTEX_TEX2UV
            if vertices and any(v.tangent != (0.0, 0.0, 0.0) for v in vertices):
                flags |= VERTEX_TANGENT
            if vertices and any(v.color != (1.0, 1.0, 1.0, 1.0) for v in vertices):
                flags |= VERTEX_COLOR
            if arm_obj and vertices:
                flags |= VERTEX_BLENDWEIGHT

        sub.vertex_flags = flags

        sub.aabb_center, sub.aabb_min, sub.aabb_max = aabb([v.pos for v in sub.vertices])

        sub.texture_sampler_defs = (
            collection_to_sampler_defs(mat) if mat else []
        ) or _default_texture_samplers()

        submeshes.append(sub)

    return submeshes


def _build_emd_from_object(
    obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
) -> EMD_File:
    emd = EMD_File()
    emd.version = obj.xv2_mesh.emd_version

    model = EMD_Model()
    model.name = obj.name
    mesh = EMD_Mesh()
    mesh.name = obj.name
    # A mesh that you parent while Unmirror mirrors the armature keeps that mirror in its own
    # transform.
    to_armature = (
        obj.matrix_local
        if obj.parent is arm_obj
        else arm_obj.matrix_world.inverted_safe() @ obj.matrix_world
    )
    if to_armature.is_identity:
        mesh.submeshes.extend(_build_submeshes_from_object(obj, arm_obj))
    else:
        temp_mesh = obj.data.copy()
        try:
            temp_mesh.transform(to_armature)
            if to_armature.determinant() < 0.0:
                temp_mesh.flip_normals()
            mesh.submeshes.extend(_build_submeshes_from_object(obj, arm_obj, temp_mesh))
        finally:
            bpy.data.meshes.remove(temp_mesh)
    model.meshes.append(mesh)
    emd.models.append(model)

    mesh.aabb_center, mesh.aabb_min, mesh.aabb_max = aabb(
        [v.pos for sub in mesh.submeshes for v in sub.vertices]
    )
    return emd


def _build_emd_bytes(emd: EMD_File) -> bytes:
    data = bytearray()

    header_size = 28
    data.extend(b"\0" * header_size)

    model_count = len(emd.models)
    model_table_offset = len(data)
    data += bytes(4 * model_count)

    pad_to(data, 16)

    model_offsets: list[int] = []

    for model in emd.models:
        pad_to(data, 16)
        model_off = len(data)
        model_offsets.append(model_off)

        mesh_count = len(model.meshes)
        # The mesh table follows the 8-byte model header.
        data += struct.pack("<HHI", 0, mesh_count & 0xFFFF, 8)
        mesh_table = len(data)
        data += bytes(4 * mesh_count)

        pad_to(data, 16)

        for mesh_idx, mesh in enumerate(model.meshes):
            pad_to(data, 16)
            mesh_off = len(data)

            submesh_count = len(mesh.submeshes)

            # The name offset (48) and submesh table offset (56) are set below.
            data += struct.pack(
                "<12fIHHI",
                *mesh.aabb_center,
                *mesh.aabb_min,
                *mesh.aabb_max,
                0,
                0,
                submesh_count & 0xFFFF,
                0,
            )

            name_rel = len(data) - mesh_off
            struct.pack_into("<I", data, mesh_off + 48, name_rel)
            data.extend(mesh.name.encode("utf8") + b"\0")
            pad_to(data, 4)

            submesh_table_rel = len(data) - mesh_off
            struct.pack_into("<I", data, mesh_off + 56, submesh_table_rel)
            submesh_table = len(data)
            data += bytes(4 * submesh_count)

            pad_to(data, 16)

            for sub_idx, sub in enumerate(mesh.submeshes):
                pad_to(data, 16)
                struct.pack_into("<I", data, submesh_table + 4 * sub_idx, len(data) - mesh_off)

                sub_off = len(data)
                vertex_size = get_vertex_size_from_flags(sub.vertex_flags)
                triangle_count = len(sub.triangle_groups)
                tex_def_count = len(sub.texture_sampler_defs)

                # The vertex (60), name (64), texture definition (72) and triangle (76) offsets
                # are set below.
                data += struct.pack(
                    "<12fIIIIIBBHII",
                    *sub.aabb_center,
                    *sub.aabb_min,
                    *sub.aabb_max,
                    sub.vertex_flags,
                    vertex_size,
                    len(sub.vertices),
                    0,
                    0,
                    0,
                    tex_def_count & 0xFF,
                    triangle_count & 0xFFFF,
                    0,
                    0,
                )

                name_rel_sub = len(data) - sub_off
                struct.pack_into("<I", data, sub_off + 64, name_rel_sub)
                data.extend(sub.name.encode("utf8") + b"\0")
                pad_to(data, 4)

                tex_def_rel = len(data) - sub_off
                struct.pack_into("<I", data, sub_off + 72, tex_def_rel)
                data.extend(pack_texture_sampler_defs(sub.texture_sampler_defs))

                tri_table_rel = len(data) - sub_off
                struct.pack_into("<I", data, sub_off + 76, tri_table_rel)
                tri_table = len(data)
                data += bytes(4 * triangle_count)

                for tri_idx, tri_group in enumerate(sub.triangle_groups):
                    struct.pack_into("<I", data, tri_table + 4 * tri_idx, len(data) - sub_off)
                    tri_start = len(data)

                    face_count = len(tri_group.indices)
                    bones_count = len(tri_group.bone_names)
                    index_type = "I" if face_count > 0xFFFF else "H"

                    # The bone table offset (12) is set below.
                    data += struct.pack(
                        "<IIII", face_count, bones_count, 16 if face_count > 0 else 0, 0
                    )
                    data += struct.pack(
                        f"<{face_count}{index_type}", *(int(index) for index in tri_group.indices)
                    )

                    pad_to(data, 4)

                    if bones_count > 0:
                        struct.pack_into(
                            "<I",
                            data,
                            tri_start + 12,
                            len(data) - tri_start,
                        )

                    bone_table_pos = len(data)
                    data += bytes(4 * bones_count)

                    for bone_name in tri_group.bone_names:
                        if bone_name != "NULL":
                            struct.pack_into(
                                "<I",
                                data,
                                bone_table_pos,
                                len(data) - tri_start,
                            )
                            data.extend(bone_name.encode("utf8") + b"\0")
                        bone_table_pos += 4

                    pad_to(data, 4)

                struct.pack_into("<I", data, sub_off + 60, len(data) - sub_off)
                # The EMD writer always writes the position, even without the flag.
                data.extend(
                    pack_vertices(
                        sub.vertices, sub.vertex_flags | VERTEX_POSITION, round_colors=False
                    )
                )

            struct.pack_into("<I", data, mesh_table + 4 * mesh_idx, mesh_off - model_off)

    pad_to(data, 4)
    model_name_table_offset = len(data)
    data += bytes(4 * model_count)

    for idx, model in enumerate(emd.models):
        struct.pack_into("<I", data, model_name_table_offset + 4 * idx, len(data))
        data.extend(model.name.encode("utf8") + b"\0")

    for idx, model_off in enumerate(model_offsets):
        struct.pack_into("<I", data, model_table_offset + 4 * idx, model_off)

    struct.pack_into("<I", data, 0, EMD_SIGNATURE)
    struct.pack_into("<H", data, 4, ENDIAN_MARKER)
    struct.pack_into("<H", data, 6, header_size)
    struct.pack_into(
        "<I",
        data,
        8,
        emd.version or XV2_VERSION,
    )
    struct.pack_into("<H", data, 18, model_count)
    struct.pack_into("<I", data, 20, model_table_offset)
    struct.pack_into("<I", data, 24, model_name_table_offset)

    return bytes(data)


def _find_export_armature(obj: bpy.types.Object) -> bpy.types.Object | None:
    for modifier in obj.modifiers:
        if modifier.type == "ARMATURE" and modifier.object is not None:
            return modifier.object

    parent = obj.parent
    while parent is not None:
        if parent.type == "ARMATURE":
            return parent
        parent = parent.parent

    return None


def export_selected(
    context: bpy.types.Context,
    output_dir: str,
) -> list[str]:
    written: list[str] = []
    for obj in context.selected_objects:
        if obj.type != "MESH":
            continue
        arm = _find_export_armature(obj)
        if arm is None:
            print(f"Skipping {obj.name}: requires an armature parent or modifier.")
            continue
        remove_unused_vertex_groups(obj)

        emd = _build_emd_from_object(obj, arm)

        safe_name = bpy.path.clean_name(obj.name)
        out_path = os.path.join(output_dir, f"{safe_name}.emd")
        try:
            Path(out_path).write_bytes(_build_emd_bytes(emd))
            written.append(out_path)
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            print(f"Failed to export {obj.name}: {error}")
    return written
