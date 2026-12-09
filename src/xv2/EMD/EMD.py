import struct
from itertools import islice

from ...utils import read_cstring
from ...utils.binary import u16, u32
from ..consts import (
    EMD_SIGNATURE,
    VERTEX_BLENDWEIGHT,
    VERTEX_COLOR,
    VERTEX_COMPRESSED,
    VERTEX_NORMAL,
    VERTEX_POSITION,
    VERTEX_TANGENT,
    VERTEX_TEX2UV,
    VERTEX_TEXUV,
)


class EMD_Vertex:
    def __init__(self):
        self.pos = (0.0, 0.0, 0.0)
        self.normal = (0.0, 0.0, 0.0)
        self.uv = (0.0, 0.0)
        self.uv2 = (0.0, 0.0)
        self.tangent = (0.0, 0.0, 0.0)
        self.color = (1.0, 1.0, 1.0, 1.0)
        self.bone_ids = [0, 0, 0, 0]
        self.bone_weights = [0.0, 0.0, 0.0, 0.0]


class EMD_Triangles:
    def __init__(self):
        self.indices: list[int] = []
        self.bone_names: list[str] = []
        self.bone_palette_lookup: dict[str, int] | None = None


class EMD_TextureSamplerDef:
    def __init__(self):
        self.flag0 = 0
        self.texture_index = 0
        self.address_mode_u = 0
        self.address_mode_v = 0
        self.filtering_min = 0
        self.filtering_mag = 0
        self.scale_u = 1.0
        self.scale_v = 1.0


class EMD_Submesh:
    def __init__(self):
        self.name = ""
        self.vertex_flags = 0
        self.vertices: list[EMD_Vertex] = []
        self.faces: list[tuple[int, int, int]] = []
        self.triangle_groups: list[EMD_Triangles] = []
        self.texture_sampler_defs: list[EMD_TextureSamplerDef] = []
        self.aabb_center = (0.0, 0.0, 0.0, 0.0)
        self.aabb_min = (0.0, 0.0, 0.0, 0.0)
        self.aabb_max = (0.0, 0.0, 0.0, 0.0)


class EMD_Mesh:
    def __init__(self):
        self.name = ""
        self.aabb_center = (0.0, 0.0, 0.0, 0.0)
        self.aabb_min = (0.0, 0.0, 0.0, 0.0)
        self.aabb_max = (0.0, 0.0, 0.0, 0.0)
        self.submeshes: list[EMD_Submesh] = []


class EMD_Model:
    def __init__(self):
        self.name = ""
        self.meshes: list[EMD_Mesh] = []


class EMD_File:
    def __init__(self):
        self.version = 0
        self.models: list[EMD_Model] = []


def vertex_format(flags: int) -> str:
    vec3, vec2 = ("3e2x", "2e") if flags & VERTEX_COMPRESSED else ("3f", "2f")
    parts = (
        (VERTEX_POSITION, "3f"),
        (VERTEX_NORMAL, vec3),
        (VERTEX_TEXUV, vec2),
        (VERTEX_TEX2UV, vec2),
        (VERTEX_TANGENT, vec3),
        (VERTEX_COLOR, "4B"),
        (VERTEX_BLENDWEIGHT, "4B" + vec3),
    )
    return "<" + "".join(fmt for bit, fmt in parts if flags & bit)


def get_vertex_size_from_flags(flags: int) -> int:
    return struct.calcsize(vertex_format(flags))


def triangles(indices: list[int]) -> list[tuple[int, int, int]]:
    return list(zip(indices[0::3], indices[1::3], indices[2::3], strict=False))


def aabb(
    positions: list[tuple[float, float, float]],
) -> tuple[tuple[float, float, float, float], ...]:
    if not positions:
        zero = (0.0, 0.0, 0.0, 0.0)
        return zero, zero, zero
    axes = list(zip(*positions, strict=True))
    low = [min(axis) for axis in axes]
    high = [max(axis) for axis in axes]
    size = [top - bottom for bottom, top in zip(low, high, strict=True)]
    center = [(bottom + top) / 2.0 for bottom, top in zip(low, high, strict=True)]
    return (*center, size[0]), (*low, size[1]), (*high, size[2])


def read_texture_sampler_defs(data: bytes, offset: int, count: int) -> list[EMD_TextureSamplerDef]:
    sampler_defs: list[EMD_TextureSamplerDef] = []
    for index in range(count):
        sampler = EMD_TextureSamplerDef()
        (
            sampler.flag0,
            sampler.texture_index,
            address,
            filtering,
            sampler.scale_u,
            sampler.scale_v,
        ) = struct.unpack_from("<BBBBff", data, offset + 12 * index)
        sampler.address_mode_u = address & 0x0F
        sampler.address_mode_v = address >> 4
        sampler.filtering_min = filtering & 0x0F
        sampler.filtering_mag = filtering >> 4
        sampler_defs.append(sampler)
    return sampler_defs


def read_vertices(
    flags: int, data: bytes, offset: int, vertex_count: int, vertex_size: int
) -> list[EMD_Vertex]:
    layout = struct.Struct(vertex_format(flags))
    if vertex_count and layout.size != vertex_size:
        raise ValueError(f"VertexSize mismatch: expected {vertex_size}, got {layout.size}")

    vertices: list[EMD_Vertex] = []
    for vertex_index in range(vertex_count):
        values = iter(layout.unpack_from(data, offset + vertex_index * vertex_size))
        vertex = EMD_Vertex()
        if flags & VERTEX_POSITION:
            vertex.pos = tuple(islice(values, 3))
        if flags & VERTEX_NORMAL:
            vertex.normal = tuple(islice(values, 3))
        if flags & VERTEX_TEXUV:
            u, v = islice(values, 2)
            vertex.uv = (u, 1.0 - v)
        if flags & VERTEX_TEX2UV:
            u, v = islice(values, 2)
            vertex.uv2 = (u, 1.0 - v)
        if flags & VERTEX_TANGENT:
            vertex.tangent = tuple(islice(values, 3))
        if flags & VERTEX_COLOR:
            vertex.color = tuple(channel / 255.0 for channel in islice(values, 4))
        if flags & VERTEX_BLENDWEIGHT:
            vertex.bone_ids = list(islice(values, 4))
            weights = list(islice(values, 3))
            vertex.bone_weights = [*weights, 1.0 - sum(weights)]
        vertices.append(vertex)

    return vertices


def pack_vertices(vertices: list[EMD_Vertex], flags: int, round_colors: bool) -> bytes:
    # EMD truncates colors to bytes. EMO rounds and clamps them.
    layout = struct.Struct(vertex_format(flags))
    blob = bytearray()
    for vertex in vertices:
        values: list = []
        if flags & VERTEX_POSITION:
            values += vertex.pos
        if flags & VERTEX_NORMAL:
            values += vertex.normal
        if flags & VERTEX_TEXUV:
            values += vertex.uv
        if flags & VERTEX_TEX2UV:
            values += vertex.uv2
        if flags & VERTEX_TANGENT:
            values += vertex.tangent
        if flags & VERTEX_COLOR:
            if round_colors:
                values += [max(0, min(255, round(float(c) * 255.0))) for c in vertex.color]
            else:
                r, g, b, a = vertex.color
                values += [int(r * 255), int(g * 255), int(b * 255), int(a * 255)]
        if flags & VERTEX_BLENDWEIGHT:
            values += [int(bone_id) & 0xFF for bone_id in vertex.bone_ids]
            values += vertex.bone_weights[:3]
        blob += layout.pack(*values)
    return bytes(blob)


def pack_texture_sampler_defs(samplers: list[EMD_TextureSamplerDef]) -> bytes:
    blob = bytearray()
    for sampler in samplers:
        address_byte = (int(sampler.address_mode_v) << 4) | (int(sampler.address_mode_u) & 0x0F)
        filtering_byte = (int(sampler.filtering_mag) << 4) | (int(sampler.filtering_min) & 0x0F)
        blob += struct.pack(
            "<BBBBff",
            int(sampler.flag0) & 0xFF,
            int(sampler.texture_index) & 0xFF,
            address_byte & 0xFF,
            filtering_byte & 0xFF,
            float(sampler.scale_u),
            float(sampler.scale_v),
        )
    return bytes(blob)


def parse_emd_bytes(data: bytes) -> EMD_File:
    if u32(data, 0) != EMD_SIGNATURE:
        raise ValueError('EMD signature "#EMD" not found at offset 0.')

    emd = EMD_File()
    emd.version = u32(data, 8)

    model_table_count = u16(data, 18)
    model_table_offset = u32(data, 20)
    model_name_table_offset = u32(data, 24)

    model_ptr = model_table_offset
    name_ptr = model_name_table_offset

    for _ in range(model_table_count):
        model_off_rel = u32(data, model_ptr)
        name_off = u32(data, name_ptr)

        if model_off_rel != 0:
            model_off = model_off_rel
            model = EMD_Model()
            if name_off:
                model.name = read_cstring(data, name_off)

            mesh_count = u16(data, model_off + 2)
            mesh_table_offset = model_off + u32(data, model_off + 4)
            mesh_ptr = mesh_table_offset

            for _m in range(mesh_count):
                mesh_off_rel = u32(data, mesh_ptr)
                mesh_ptr += 4
                mesh_off = model_off + mesh_off_rel

                mesh = EMD_Mesh()

                name_rel = u32(data, mesh_off + 48)
                if name_rel:
                    mesh.name = read_cstring(data, mesh_off + name_rel)

                submesh_count = u16(data, mesh_off + 54)
                submesh_table_offset = mesh_off + u32(data, mesh_off + 56)
                sub_ptr = submesh_table_offset

                for _s in range(submesh_count):
                    sub_off_rel = u32(data, sub_ptr)
                    sub_ptr += 4
                    sub_off = mesh_off + sub_off_rel

                    sub = EMD_Submesh()

                    sub.vertex_flags = u32(data, sub_off + 48)
                    vertex_size = u32(data, sub_off + 52)
                    vertex_count = u32(data, sub_off + 56)
                    vertex_rel = u32(data, sub_off + 60)
                    vertex_off = sub_off + vertex_rel

                    sub.vertices = read_vertices(
                        sub.vertex_flags, data, vertex_off, vertex_count, vertex_size
                    )

                    sub_name_rel = u32(data, sub_off + 64)
                    if sub_name_rel:
                        sub.name = read_cstring(data, sub_off + sub_name_rel)

                    texture_definition_count = data[sub_off + 69]
                    texture_definition_rel = u32(data, sub_off + 72)
                    if texture_definition_count > 0 and texture_definition_rel != 0:
                        texture_definition_off = sub_off + texture_definition_rel
                        sub.texture_sampler_defs = read_texture_sampler_defs(
                            data,
                            texture_definition_off,
                            texture_definition_count,
                        )

                    triangle_count = u16(data, sub_off + 70)
                    triangles_table_offset = sub_off + u32(data, sub_off + 76)
                    tri_ptr = triangles_table_offset

                    for _t in range(triangle_count):
                        tri_rel = u32(data, tri_ptr)
                        tri_ptr += 4
                        tri_off = sub_off + tri_rel

                        tri = EMD_Triangles()

                        face_count = u32(data, tri_off + 0)
                        bone_name_count = u32(data, tri_off + 4)
                        face_table_rel = u32(data, tri_off + 8)
                        bone_name_table_rel = u32(data, tri_off + 12)

                        face_ptr = tri_off + face_table_rel if face_table_rel != 0 else tri_off + 16

                        index_type = "I" if face_count > 65535 else "H"
                        indices = list(
                            struct.unpack_from(f"<{face_count}{index_type}", data, face_ptr)
                        )
                        tri.indices = indices
                        sub.faces.extend(triangles(indices))

                        bone_names: list[str] = []
                        if bone_name_count > 0 and bone_name_table_rel != 0:
                            bone_name_table_off = tri_off + bone_name_table_rel
                            for bi in range(bone_name_count):
                                name_rel = u32(data, bone_name_table_off + 4 * bi)
                                if name_rel != 0:
                                    name_off = tri_off + name_rel
                                    bone_names.append(read_cstring(data, name_off))
                                else:
                                    bone_names.append("")
                        tri.bone_names = bone_names

                        sub.triangle_groups.append(tri)

                    mesh.submeshes.append(sub)

                model.meshes.append(mesh)

            emd.models.append(model)

        model_ptr += 4
        name_ptr += 4

    return emd


def parse_emd(path: str) -> EMD_File:
    with open(path, "rb") as file_handle:
        data = file_handle.read()
    return parse_emd_bytes(data)
