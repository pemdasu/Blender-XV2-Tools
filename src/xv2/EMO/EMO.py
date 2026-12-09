from __future__ import annotations

import copy
import struct
from dataclasses import dataclass, field
from pathlib import Path

from ...utils import read_cstring
from ...utils.binary import pad_to, read_fixed_cstring, u16, u32, u64
from ..consts import EMG_SIGNATURE, EMO_SIGNATURE, ENDIAN_MARKER
from ..EMA.skeleton import build_ema_skeleton_bytes, parse_ema_skeleton_as_esk
from ..EMD import (
    VERTEX_BLENDWEIGHT,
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
    read_texture_sampler_defs,
    read_vertices,
    triangles,
)
from ..ESK import ESK_File
from ..ESK.ESK import bone_chain


@dataclass
class EMGSubmesh:
    material_name: str
    texture_list_index: int
    faces: list[int] = field(default_factory=list)
    bones: list[int] = field(default_factory=list)


@dataclass
class EMGMesh:
    vertex_flags: int
    vertices: list[EMD_Vertex] = field(default_factory=list)
    texture_lists: list[list[EMD_TextureSamplerDef]] = field(default_factory=list)
    submeshes: list[EMGSubmesh] = field(default_factory=list)


@dataclass
class EMGFile:
    linked_bone_index: int
    meshes: list[EMGMesh] = field(default_factory=list)


@dataclass
class EMOPart:
    name: str
    linked_bone_name: str
    emg_files: list[EMGFile] = field(default_factory=list)


@dataclass
class EMOFile:
    version: int
    i_24: int
    skeleton: ESK_File
    parts: list[EMOPart] = field(default_factory=list)
    emd_file: EMD_File | None = None


# (mesh offset, vertex bytes) of a mesh whose vertex offset is written after the skeleton.
PendingVertices = tuple[int, bytes]
EMG_MESH_VERTEX_OFFSET_FIELD = 20


def parse_emo(path: str) -> EMOFile:
    data = Path(path).read_bytes()
    if u32(data, 0) != EMO_SIGNATURE:
        raise ValueError('EMO signature "#EMO" not found at offset 0.')

    version = u32(data, 8)
    parts_header_offset = u32(data, 12)
    skeleton_offset = u32(data, 16)
    i_24 = u64(data, 24)

    if parts_header_offset <= 0 or parts_header_offset + 8 > len(data):
        raise ValueError("EMO parts header offset is invalid.")
    if skeleton_offset <= 0:
        raise ValueError("EMO file has no skeleton offset.")

    part_count = u16(data, parts_header_offset + 0)
    names_offset_rel = u32(data, parts_header_offset + 4)
    names_offset = parts_header_offset + names_offset_rel if names_offset_rel else 0
    part_ptr_offset = parts_header_offset + 8

    skeleton, part_indices = parse_ema_skeleton_as_esk(data, skeleton_offset)
    part_to_bone_name = _build_part_to_bone_map(part_count, part_indices, skeleton)

    parts: list[EMOPart] = []
    for part_index in range(part_count):
        part_offset = parts_header_offset + u32(data, part_ptr_offset + (part_index * 4))
        name = f"part_{part_index:02d}"
        if names_offset:
            name_rel = u32(data, names_offset + (part_index * 4))
            if name_rel:
                parsed_name = read_cstring(data, parts_header_offset + name_rel)
                if parsed_name:
                    name = parsed_name

        linked_bone_name = part_to_bone_name.get(part_index, "")
        emg_files = _parse_part_emgs(data, part_offset)
        parts.append(EMOPart(name=name, linked_bone_name=linked_bone_name, emg_files=emg_files))

    emd_file = convert_emo_to_emd(parts, skeleton, version=version)
    return EMOFile(
        version=version,
        i_24=i_24,
        skeleton=skeleton,
        parts=parts,
        emd_file=emd_file,
    )


def _build_part_to_bone_map(
    part_count: int,
    part_indices: list[int],
    skeleton: ESK_File,
) -> dict[int, str]:
    part_to_bone_name: dict[int, str] = {}
    for bone, part_index in zip(skeleton.bones, part_indices, strict=True):
        if 0 <= part_index < part_count and part_index not in part_to_bone_name and bone.name:
            part_to_bone_name[part_index] = bone.name
    return part_to_bone_name


def _parse_part_emgs(data: bytes, part_offset: int) -> list[EMGFile]:
    emg_count = u32(data, part_offset + 0)
    emg_files: list[EMGFile] = []
    for emg_index in range(emg_count):
        emg_offset = part_offset + u32(data, part_offset + 4 + (emg_index * 4))
        emg_files.append(_parse_emg(data, emg_offset))
    return emg_files


def _parse_emg(data: bytes, emg_offset: int) -> EMGFile:
    if u32(data, emg_offset) != EMG_SIGNATURE:
        raise ValueError(f'EMG signature "#EMG" not found at offset {emg_offset}.')

    linked_bone_index = u16(data, emg_offset + 4)
    mesh_count = u16(data, emg_offset + 6)
    meshes: list[EMGMesh] = []
    for mesh_index in range(mesh_count):
        mesh_offset = emg_offset + u32(data, emg_offset + 8 + (mesh_index * 4))
        meshes.append(_parse_emg_mesh(data, mesh_offset))
    return EMGFile(linked_bone_index=linked_bone_index, meshes=meshes)


def _parse_emg_mesh(data: bytes, mesh_offset: int) -> EMGMesh:
    vertex_flags = u32(data, mesh_offset + 0)
    texture_lists_count = u32(data, mesh_offset + 4)
    texture_lists_offset_rel = u32(data, mesh_offset + 12)
    vertex_count = u16(data, mesh_offset + 16)
    vertex_size = u16(data, mesh_offset + 18)
    vertex_offset = mesh_offset + u32(data, mesh_offset + 20)
    submesh_count = u16(data, mesh_offset + 26)
    submesh_list_offset = mesh_offset + u32(data, mesh_offset + 28)

    texture_lists: list[list[EMD_TextureSamplerDef]] = []
    if texture_lists_count > 0 and texture_lists_offset_rel > 0:
        texture_ptr_offset = mesh_offset + texture_lists_offset_rel
        for texture_index in range(texture_lists_count):
            texture_offset = mesh_offset + u32(data, texture_ptr_offset + (texture_index * 4))
            sampler_count = u32(data, texture_offset + 0)
            texture_lists.append(read_texture_sampler_defs(data, texture_offset + 4, sampler_count))

    submeshes: list[EMGSubmesh] = []
    for submesh_index in range(submesh_count):
        submesh_offset = mesh_offset + u32(data, submesh_list_offset + (submesh_index * 4))
        submeshes.append(_parse_emg_submesh(data, submesh_offset))

    vertices = read_vertices(vertex_flags, data, vertex_offset, vertex_count, vertex_size)
    return EMGMesh(
        vertex_flags=vertex_flags,
        vertices=vertices,
        texture_lists=texture_lists,
        submeshes=submeshes,
    )


def _parse_emg_submesh(data: bytes, submesh_offset: int) -> EMGSubmesh:
    texture_list_index = u16(data, submesh_offset + 16)
    face_count = u16(data, submesh_offset + 18)
    bone_count = u16(data, submesh_offset + 20)
    material_name = read_fixed_cstring(data, submesh_offset + 22, 32, "utf8")

    face_offset = submesh_offset + 54
    faces = list(struct.unpack_from(f"<{face_count}h", data, face_offset))
    bones = list(struct.unpack_from(f"<{bone_count}H", data, face_offset + face_count * 2))

    return EMGSubmesh(
        material_name=material_name,
        texture_list_index=texture_list_index,
        faces=faces,
        bones=bones,
    )


def convert_emo_to_emd(parts: list[EMOPart], skeleton: ESK_File, *, version: int) -> EMD_File:
    emd = EMD_File()
    emd.version = version

    for part_index, part in enumerate(parts):
        model = EMD_Model()
        model.name = part.linked_bone_name or part.name or f"part_{part_index:02d}"

        for emg_file in part.emg_files:
            for emg_mesh_index, emg_mesh in enumerate(emg_file.meshes):
                mesh_name = part.name or f"emg_mesh_{emg_mesh_index:02d}"
                model.meshes.extend(
                    _convert_emg_mesh_to_emd_meshes(
                        emg_mesh,
                        skeleton=skeleton,
                        part_bone_name=part.linked_bone_name,
                        mesh_name=mesh_name,
                    )
                )

        if model.meshes:
            emd.models.append(model)

    return emd


def _convert_emg_mesh_to_emd_meshes(
    emg_mesh: EMGMesh,
    *,
    skeleton: ESK_File,
    part_bone_name: str,
    mesh_name: str,
) -> list[EMD_Mesh]:
    emd_meshes: list[EMD_Mesh] = []
    for submesh_index, emg_submesh in enumerate(emg_mesh.submeshes):
        vertex_lookup: dict[int, int] = {}
        submesh_vertices: list[EMD_Vertex] = []
        mapped_indices: list[int] = []
        for source_index in emg_submesh.faces:
            if source_index < 0 or source_index >= len(emg_mesh.vertices):
                continue
            mapped_index = vertex_lookup.get(source_index)
            if mapped_index is None:
                mapped_index = len(submesh_vertices)
                vertex_lookup[source_index] = mapped_index
                submesh_vertices.append(copy.copy(emg_mesh.vertices[source_index]))
            mapped_indices.append(mapped_index)

        if len(mapped_indices) < 3:
            continue

        triangle_group = EMD_Triangles()
        triangle_group.indices = mapped_indices
        triangle_group.bone_names = _resolve_bone_names(emg_submesh.bones, skeleton)

        submesh = EMD_Submesh()
        submesh.name = emg_submesh.material_name or f"{mesh_name}_submesh_{submesh_index:02d}"
        submesh.vertex_flags = emg_mesh.vertex_flags
        submesh.vertices = submesh_vertices
        submesh.triangle_groups = [triangle_group]
        submesh.faces = triangles(mapped_indices)
        if 0 <= emg_submesh.texture_list_index < len(emg_mesh.texture_lists):
            submesh.texture_sampler_defs = list(
                emg_mesh.texture_lists[emg_submesh.texture_list_index]
            )

        if not (submesh.vertex_flags & VERTEX_BLENDWEIGHT):
            rigid_bone_name = part_bone_name or (
                triangle_group.bone_names[0] if len(triangle_group.bone_names) == 1 else ""
            )
            if rigid_bone_name:
                # Rigid EMO pieces still need a weight channel to follow the skeleton animation.
                submesh.vertex_flags |= VERTEX_BLENDWEIGHT
                triangle_group.bone_names = [rigid_bone_name]
                for vertex in submesh.vertices:
                    vertex.bone_ids = [0, 0, 0, 0]
                    vertex.bone_weights = [1.0, 0.0, 0.0, 0.0]

        mesh = EMD_Mesh()
        mesh.name = mesh_name
        mesh.submeshes = [submesh]
        emd_meshes.append(mesh)

    return emd_meshes


def _resolve_bone_names(indices: list[int], skeleton: ESK_File) -> list[str]:
    bones = skeleton.bones
    return [bones[index].name for index in indices if 0 <= index < len(bones) and bones[index].name]


def _find_common_bone_ancestor(
    skeleton: ESK_File, bone_names: set[str], bone_index_by_name: dict[str, int]
) -> str:
    chains: list[list[int]] = []
    for bone_name in bone_names:
        bone_index = bone_index_by_name.get(bone_name)
        if bone_index is None:
            continue
        chains.append(list(reversed(bone_chain(skeleton.bones, bone_index))))

    common_index = None
    for level in zip(*chains, strict=False):
        if len(set(level)) != 1:
            break
        common_index = level[0]
    return skeleton.bones[common_index].name if common_index is not None else ""


def _is_rigid_to_bone(
    vertex_flags: int,
    vertices: list[EMD_Vertex],
    bone_names: list[str],
    linked_bone_name: str,
) -> bool:
    # Import gives rigid EMO parts one full weight to the part bone. Export those as rigid parts.
    if not (vertex_flags & VERTEX_BLENDWEIGHT) or not linked_bone_name:
        return False
    if bone_names != [linked_bone_name]:
        return False
    return all(
        sum(
            weight
            for bone_id, weight in zip(vertex.bone_ids, vertex.bone_weights, strict=False)
            if bone_id == 0
        )
        >= 0.999
        for vertex in vertices
    )


def convert_emd_to_emo_parts(emd: EMD_File, skeleton: ESK_File) -> list[EMOPart]:
    bone_index_by_name = skeleton.index_by_name()
    parts: list[EMOPart] = []

    for model_index, model in enumerate(emd.models):
        part_name = (model.name or f"part_{model_index:02d}").strip() or f"part_{model_index:02d}"
        if part_name in bone_index_by_name:
            linked_bone_name = part_name
        else:
            weighted_bone_names = {
                bone_name
                for mesh in model.meshes
                for submesh in mesh.submeshes
                for triangle_group in submesh.triangle_groups
                for bone_name in triangle_group.bone_names
            }
            linked_bone_name = _find_common_bone_ancestor(
                skeleton, weighted_bone_names, bone_index_by_name
            )
        linked_bone_index = bone_index_by_name[linked_bone_name] if linked_bone_name else 0xFFFF

        emg = EMGFile(linked_bone_index=linked_bone_index, meshes=[])
        for mesh in model.meshes:
            for submesh in mesh.submeshes:
                tri_groups = [group for group in submesh.triangle_groups if group.indices]
                if not tri_groups and submesh.faces:
                    fallback = EMD_Triangles()
                    fallback.indices = [index for face in submesh.faces for index in face]
                    tri_groups = [fallback]

                for tri_group in tri_groups:
                    indices = tri_group.indices
                    if not indices:
                        continue
                    if any(index < 0 or index > 0x7FFF for index in indices):
                        raise ValueError(
                            "EMO export only supports submesh indices in signed 16-bit range."
                        )

                    texture_samplers = list(submesh.texture_sampler_defs)
                    material_name = (submesh.name or "EMO_Submesh").strip() or "EMO_Submesh"
                    material_name = material_name[:32]

                    vertex_flags = submesh.vertex_flags
                    bones = [
                        bone_index_by_name[name]
                        for name in tri_group.bone_names
                        if name in bone_index_by_name
                    ]
                    if _is_rigid_to_bone(
                        vertex_flags,
                        submesh.vertices,
                        tri_group.bone_names,
                        linked_bone_name,
                    ):
                        vertex_flags &= ~VERTEX_BLENDWEIGHT
                        bones = []

                    emg_submesh = EMGSubmesh(
                        material_name=material_name,
                        texture_list_index=0,
                        faces=indices,
                        bones=bones,
                    )

                    emg_mesh = EMGMesh(
                        vertex_flags=vertex_flags,
                        vertices=list(submesh.vertices),
                        texture_lists=[texture_samplers],
                        submeshes=[emg_submesh],
                    )
                    emg.meshes.append(emg_mesh)

        if emg.meshes:
            parts.append(
                EMOPart(
                    name=part_name,
                    linked_bone_name=linked_bone_name,
                    emg_files=[emg],
                )
            )

    return parts


def _compute_submesh_barycenter(
    submesh: EMGSubmesh,
    vertices: list[EMD_Vertex],
) -> tuple[float, float, float, float]:
    positions = [vertices[index].pos for index in submesh.faces if 0 <= index < len(vertices)]
    if not positions:
        return 0.0, 0.0, 0.0, 1.0
    count = float(len(positions))
    x, y, z = (sum(axis) / count for axis in zip(*positions, strict=True))
    return x, y, z, 1.0


def _build_emg_submesh_bytes(submesh: EMGSubmesh, vertices: list[EMD_Vertex]) -> bytes:
    material_name = (submesh.material_name or "").encode("utf8", errors="ignore")
    if len(material_name) > 32:
        raise ValueError("EMO export material names must be at most 32 bytes.")
    face_count = len(submesh.faces)
    bone_count = len(submesh.bones)
    return struct.pack(
        f"<4fHHH32s{face_count}h{bone_count}H",
        *_compute_submesh_barycenter(submesh, vertices),
        submesh.texture_list_index & 0xFFFF,
        face_count & 0xFFFF,
        bone_count & 0xFFFF,
        material_name,
        *submesh.faces,
        *(bone_index & 0xFFFF for bone_index in submesh.bones),
    )


def _shift_patches(patches: list[PendingVertices], offset: int) -> list[PendingVertices]:
    return [(offset + mesh_offset, vertex_blob) for mesh_offset, vertex_blob in patches]


def _build_emg_mesh_bytes(mesh: EMGMesh) -> tuple[bytes, list[PendingVertices]]:
    texture_lists_count = len(mesh.texture_lists)
    submesh_count = len(mesh.submeshes)
    vertex_size = get_vertex_size_from_flags(mesh.vertex_flags)
    aabb_center, aabb_min, aabb_max = aabb([vertex.pos for vertex in mesh.vertices])

    # The vertex offset (20) is set after the skeleton and the submesh table offset (28) below.
    # I_08 and the strip count stay 0.
    mesh_bytes = bytearray(
        struct.pack(
            "<iiiiHHIHHI12f",
            mesh.vertex_flags,
            texture_lists_count,
            0,
            80 if texture_lists_count > 0 else 0,
            len(mesh.vertices) & 0xFFFF,
            vertex_size & 0xFFFF,
            0,
            0,
            submesh_count & 0xFFFF,
            0,
            *aabb_center,
            *aabb_min,
            *aabb_max,
        )
    )
    submesh_offset_field = 28

    texture_ptrs_start = len(mesh_bytes)
    mesh_bytes.extend(b"\x00" * (4 * texture_lists_count))
    for texture_list_index, texture_list in enumerate(mesh.texture_lists):
        texture_offset = len(mesh_bytes)
        struct.pack_into(
            "<I",
            mesh_bytes,
            texture_ptrs_start + (texture_list_index * 4),
            texture_offset,
        )
        mesh_bytes.extend(struct.pack("<i", len(texture_list)))
        mesh_bytes.extend(pack_texture_sampler_defs(texture_list))

    if submesh_count > 0:
        submesh_ptrs_start = len(mesh_bytes)
        struct.pack_into("<I", mesh_bytes, submesh_offset_field, submesh_ptrs_start)
        mesh_bytes.extend(b"\x00" * (4 * submesh_count))
        for submesh_index, submesh in enumerate(mesh.submeshes):
            pad_to(mesh_bytes, 16)
            submesh_offset = len(mesh_bytes)
            struct.pack_into(
                "<I",
                mesh_bytes,
                submesh_ptrs_start + (submesh_index * 4),
                submesh_offset,
            )
            mesh_bytes.extend(_build_emg_submesh_bytes(submesh, mesh.vertices))

    vertex_blob = pack_vertices(mesh.vertices, mesh.vertex_flags, round_colors=True)
    return bytes(mesh_bytes), [(0, vertex_blob)]


def _build_emg_bytes(emg: EMGFile) -> tuple[bytes, list[PendingVertices]]:
    mesh_count = len(emg.meshes)
    emg_bytes = bytearray(
        struct.pack("<IHH", EMG_SIGNATURE, emg.linked_bone_index & 0xFFFF, mesh_count & 0xFFFF)
    )
    mesh_ptrs_start = len(emg_bytes)
    emg_bytes.extend(b"\x00" * (4 * mesh_count))

    pending: list[PendingVertices] = []
    for mesh_index, mesh in enumerate(emg.meshes):
        pad_to(emg_bytes, 16)
        mesh_start = len(emg_bytes)
        struct.pack_into("<I", emg_bytes, mesh_ptrs_start + (mesh_index * 4), mesh_start)
        mesh_blob, mesh_pending = _build_emg_mesh_bytes(mesh)
        emg_bytes.extend(mesh_blob)
        pending.extend(_shift_patches(mesh_pending, mesh_start))

    return bytes(emg_bytes), pending


def _build_emo_part_bytes(part: EMOPart) -> tuple[bytes, list[PendingVertices]]:
    emg_count = len(part.emg_files)
    part_bytes = bytearray(struct.pack("<i", emg_count))
    emg_ptrs_start = len(part_bytes)
    part_bytes.extend(b"\x00" * (4 * emg_count))
    pad_to(part_bytes, 16)

    pending: list[PendingVertices] = []
    for emg_index, emg_file in enumerate(part.emg_files):
        emg_start = len(part_bytes)
        struct.pack_into("<I", part_bytes, emg_ptrs_start + (emg_index * 4), emg_start)
        emg_blob, emg_pending = _build_emg_bytes(emg_file)
        part_bytes.extend(emg_blob)
        pending.extend(_shift_patches(emg_pending, emg_start))

    return bytes(part_bytes), pending


def build_emo_bytes(emo_file: EMOFile) -> bytes:
    parts = list(emo_file.parts)
    part_count = len(parts)
    materials_count = sum(len(emg.meshes) for part in parts for emg in part.emg_files)

    part_index_by_bone_name: dict[str, int] = {}
    for part_index, part in enumerate(parts):
        if part.linked_bone_name:
            part_index_by_bone_name[part.linked_bone_name] = part_index

    # The 32-byte header with the parts offset 32, then the parts header. The skeleton offset (16),
    # vertices offset (20) and part names offset (36) are set below.
    out = bytearray(
        struct.pack(
            "<IHHIIIIQHHI",
            EMO_SIGNATURE,
            ENDIAN_MARKER,
            32,
            emo_file.version,
            32,
            0,
            0,
            emo_file.i_24 & 0xFFFFFFFFFFFFFFFF,
            part_count & 0xFFFF,
            materials_count & 0xFFFF,
            0,
        )
    )
    skeleton_offset_field = 16
    vertices_offset_field = 20
    parts_header_start = 32
    names_offset_field = 36
    part_ptrs_start = len(out)
    out.extend(b"\x00" * (4 * part_count))
    pad_to(out, 16)

    pending_vertices: list[PendingVertices] = []
    for part_index, part in enumerate(parts):
        part_start = len(out)
        part_blob, part_pending = _build_emo_part_bytes(part)
        struct.pack_into(
            "<I",
            out,
            part_ptrs_start + (part_index * 4),
            part_start - parts_header_start,
        )
        out.extend(part_blob)
        pending_vertices.extend(_shift_patches(part_pending, part_start))
        pad_to(out, 16)

    names_start = len(out)
    struct.pack_into("<I", out, names_offset_field, names_start - parts_header_start)
    name_ptrs_start = len(out)
    out.extend(b"\x00" * (4 * part_count))
    for part_index, part in enumerate(parts):
        part_name = part.linked_bone_name or part.name or f"part_{part_index:02d}"
        name_offset = len(out)
        struct.pack_into(
            "<I",
            out,
            name_ptrs_start + (part_index * 4),
            name_offset - parts_header_start,
        )
        out.extend(part_name.encode("utf8", errors="ignore") + b"\x00")

    pad_to(out, 64)
    skeleton_offset = len(out)
    struct.pack_into("<I", out, skeleton_offset_field, skeleton_offset)
    out.extend(build_ema_skeleton_bytes(emo_file.skeleton, part_index_by_bone_name))

    if pending_vertices:
        struct.pack_into("<I", out, vertices_offset_field, len(out))
        for mesh_offset, vertex_blob in pending_vertices:
            struct.pack_into(
                "<I", out, mesh_offset + EMG_MESH_VERTEX_OFFSET_FIELD, len(out) - mesh_offset
            )
            out.extend(vertex_blob)
            pad_to(out, 16)

    return bytes(out)
