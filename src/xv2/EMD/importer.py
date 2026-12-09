import contextlib
import math
import os
from collections.abc import Callable
from functools import cache

import bpy
import mathutils

from ...utils import remove_unused_vertex_groups, set_standard_view
from ...utils.blender_compat import (
    clear_custom_split_normals,
    set_custom_split_normals,
)
from ..consts import AUTO_SMOOTH_ANGLE_DEGREES
from ..EMB import (
    default_entry_name,
    dyt_emb_paths,
    emb_stem_from_path,
    extract_dyt_lines,
    load_emb_image,
    locate_emb_files,
    read_emb,
    stem_and_chara_code,
)
from ..EMM import locate_emm, parse_emm
from ..ESK import (
    ESK_File,
    build_armature,
    esk_armature_name,
    finish_esk_armature,
    parse_esk,
)
from ..ESK.ESK import bone_world_matrix
from .EMD import VERTEX_BLENDWEIGHT, EMD_File, EMD_Submesh, parse_emd
from .eye_iris import add_iris_drivers
from .material_sync import (
    COLOR_LAYER,
    DUAL_SAMPLER_NODE,
    DYT_DUAL_NODE,
    DYT_MAIN_NODE,
    DYT_OWR_NODE,
    DYT_RIM_NODE,
    DYT_SPEC_NODE,
    EMB_SAMPLER_NODE,
    MSK_SAMPLER_NODE,
    SCROLL_SHADER,
    UV_MAP,
    UV_MAP_2,
    VFX_SAMPLER1_NODE,
    apply_emm_params,
    apply_sampler_settings,
    is_vfx_shader,
    main_sampler_slot,
    sampler_defs_to_collection,
    sync_paused,
    uses_light_mask,
)
from .shader_blend import (
    apply_nsk_placeholder_material,
    load_cached_template,
    load_from_shader_blend,
    to_float,
)
from .vfx_shader import VFX_TEMPLATE, build_vfx_material

_BIND_SCALE_EPS = 1e-3


def _esk_world_matrix(esk: ESK_File | None, bone_name: str) -> mathutils.Matrix | None:
    if esk is None or not bone_name:
        return None
    bone_index = esk.index_by_name().get(bone_name)
    if bone_index is None:
        return None
    return bone_world_matrix(esk.bones, bone_index, {})


def _emd_has_any_triangle_bones(emd: EMD_File) -> bool:
    return any(
        tri_group.bone_names
        for model in emd.models
        for mesh in model.meshes
        for sub in mesh.submeshes
        for tri_group in sub.triangle_groups
    )


def _grow_tiny_mesh(obj: bpy.types.Object, arm_obj: bpy.types.Object, esk: ESK_File) -> None:
    if arm_obj is None or arm_obj.data is None:
        return

    def bone_scale(index: int) -> mathutils.Vector:
        bone = esk.bones[index]
        if bone.matrix is None:
            return mathutils.Vector((1.0, 1.0, 1.0))
        return bone.matrix.decompose()[2]

    def is_scaled(scale: mathutils.Vector) -> bool:
        return (
            abs(scale.x - 1.0) > _BIND_SCALE_EPS
            or abs(scale.y - 1.0) > _BIND_SCALE_EPS
            or abs(scale.z - 1.0) > _BIND_SCALE_EPS
        )

    total_cache: dict[int, mathutils.Vector] = {}

    def total_scale(index: int) -> mathutils.Vector:
        if index in total_cache:
            return total_cache[index]
        scale = bone_scale(index)
        parent = esk.bones[index].parent_index
        if 0 <= parent < len(esk.bones) and esk.bones[parent] is not esk.bones[index]:
            parent_scale = total_scale(parent)
            scale = mathutils.Vector(
                (scale.x * parent_scale.x, scale.y * parent_scale.y, scale.z * parent_scale.z)
            )
        total_cache[index] = scale
        return scale

    def scaled_parent(index: int) -> int | None:
        current = index
        while current >= 0:
            if is_scaled(bone_scale(current)):
                return current
            parent = esk.bones[current].parent_index
            if not (0 <= parent < len(esk.bones)) or esk.bones[parent] is esk.bones[current]:
                return None
            current = parent
        return None

    pivots: dict[str, tuple[mathutils.Vector, float]] = {}
    for index, bone in enumerate(esk.bones):
        scale = total_scale(index)
        bind = min(scale.x, scale.y, scale.z)
        if not is_scaled(scale) or bind <= 0.0:
            continue
        parent = scaled_parent(index)
        if parent is None:
            continue
        parent_bone = arm_obj.data.bones.get(esk.bones[parent].name)
        if parent_bone is None:
            continue
        pivots[bone.name] = (parent_bone.head_local.copy(), bind)
    if not pivots:
        return

    group_pivots: dict[int, tuple[mathutils.Vector, float]] = {}
    for group in obj.vertex_groups:
        info = pivots.get(group.name)
        if info is not None:
            group_pivots[group.index] = info
    if not group_pivots:
        return

    mesh = obj.data
    used: dict[str, tuple[mathutils.Vector, float]] = {}
    for vertex in mesh.vertices:
        top_weight = 0.0
        top: tuple[mathutils.Vector, float] | None = None
        top_name = ""
        for element in vertex.groups:
            info = group_pivots.get(element.group)
            if info is None or element.weight <= top_weight:
                continue
            top_weight = element.weight
            top = info
            top_name = obj.vertex_groups[element.group].name
        if top is None:
            continue
        pivot, bind = top
        vertex.co = pivot + (vertex.co - pivot) / bind
        used[top_name] = top

    if not used:
        return

    bind_bones = obj.xv2_mesh.bind_bones
    bind_bones.clear()
    for name in sorted(used):
        pivot, bind = used[name]
        item = bind_bones.add()
        item.name = name
        item.pivot = pivot
        item.scale = bind


def _bone_vertex_groups(obj: bpy.types.Object, esk: ESK_File) -> dict[str, bpy.types.VertexGroup]:
    groups: dict[str, bpy.types.VertexGroup] = {}
    for bone in esk.bones[1:]:
        if not bone.name:
            continue
        vertex_group = obj.vertex_groups.get(bone.name)
        if vertex_group is None:
            vertex_group = obj.vertex_groups.new(name=bone.name)
        groups[bone.name] = vertex_group
    return groups


def _normalized_weights(vertex) -> list[float]:
    total_weight = sum(vertex.bone_weights)
    if total_weight > 1e-6:
        return [weight_value / total_weight for weight_value in vertex.bone_weights]
    return list(vertex.bone_weights)


def _add_armature_modifier(obj: bpy.types.Object, arm_obj: bpy.types.Object) -> None:
    modifier = obj.modifiers.new(name="Armature", type="ARMATURE")
    modifier.object = arm_obj
    modifier.show_in_editmode = True
    modifier.show_on_cage = True


def bind_weights(
    obj: bpy.types.Object,
    sub: EMD_Submesh,
    arm_obj: bpy.types.Object,
    esk: ESK_File,
):
    vgroups_by_name = _bone_vertex_groups(obj, esk)

    has_palettes = bool(getattr(sub, "triangle_groups", None)) and any(
        triangle_group.bone_names for triangle_group in sub.triangle_groups
    )

    if has_palettes:
        for triangle_group in sub.triangle_groups:
            if not triangle_group.bone_names:
                continue

            palette_to_vertex_group: list[bpy.types.VertexGroup | None] = [
                vgroups_by_name.get(bname) for bname in triangle_group.bone_names
            ]

            for vertex_index in triangle_group.indices:
                vertex = sub.vertices[vertex_index]
                weights = _normalized_weights(vertex)

                for weight_index in range(4):
                    weight_value = weights[weight_index]
                    if weight_value <= 0.0:
                        continue

                    palette_index = vertex.bone_ids[weight_index]
                    if 0 <= palette_index < len(palette_to_vertex_group):
                        vertex_group = palette_to_vertex_group[palette_index]
                        if vertex_group is not None:
                            vertex_group.add(
                                [vertex_index],
                                float(weight_value),
                                "REPLACE",
                            )
    else:
        for vertex_index, vertex in enumerate(sub.vertices):
            weights = _normalized_weights(vertex)

            for weight_index in range(4):
                weight_value = weights[weight_index]
                if weight_value <= 0.0:
                    continue

                bone_index = vertex.bone_ids[weight_index]
                if not (0 <= bone_index < len(esk.bones)):
                    continue

                bone_name = esk.bones[bone_index].name
                if not bone_name:
                    continue

                vertex_group = vgroups_by_name.get(bone_name)
                if vertex_group is not None:
                    vertex_group.add(
                        [vertex_index],
                        float(weight_value),
                        "REPLACE",
                    )

    _add_armature_modifier(obj, arm_obj)


@cache
def _get_shader_template(template_name: str) -> bpy.types.Material | None:
    return load_from_shader_blend("shader.blend", "materials", template_name)


def _make_shader_material(
    name: str,
    template_name: str,
    reuse_materials: bool,
) -> bpy.types.Material:
    material_name = name or "EMD_Material"

    # If enabled, reuse an existing material, so Blender adds no name suffix.
    existing = bpy.data.materials.get(material_name)
    if (
        reuse_materials
        and existing is not None
        and existing.xv2_material.shader_template == template_name
    ):
        return existing

    if template_name == VFX_TEMPLATE:
        mat = bpy.data.materials.new(name=material_name)
        build_vfx_material(mat)
        mat.xv2_material.shader_template = template_name
        return mat

    template = load_cached_template(_get_shader_template, template_name, bpy.data.materials)
    if template:
        try:
            mat = template.copy()
        except ReferenceError:
            _get_shader_template.cache_clear()
            template = _get_shader_template(template_name)
            mat = template.copy() if template else None
        if mat:
            mat.name = material_name
            mat.use_fake_user = False
            mat.xv2_material.shader_template = template_name
            return mat
    material = bpy.data.materials.new(name=material_name)
    material.use_nodes = True
    material.xv2_material.shader_template = template_name
    if material.node_tree:
        material.node_tree.nodes.clear()
        material.node_tree.links.clear()
    return material


def _resolve_shader_template(
    submesh_name: str,
    emm_shader: str | None = None,
    force_shader_template: str | None = None,
) -> str:
    shader_name = (emm_shader or "").strip().upper()
    if shader_name.startswith("TOON_UNIF") and shader_name.endswith("_OWR"):
        return "unif_env_owr_shader" if "UNIF_ENV" in shader_name else "owr_shader"
    if shader_name == SCROLL_SHADER:
        return "scroll_shader"
    if force_shader_template:
        return force_shader_template
    if "UNIF_ENV" in shader_name:
        return "unif_env_shader"
    if is_vfx_shader(shader_name):
        return VFX_TEMPLATE
    return "eye_shader" if submesh_name and submesh_name.lower().startswith("eye_") else "shader"


def bind_weights_built(
    obj: bpy.types.Object,
    sub: EMD_Submesh,
    arm_obj: bpy.types.Object,
    esk: ESK_File,
    built_source_indices: list[int],
    built_palette_groups: list[object | None],
):
    vgroups_by_name = _bone_vertex_groups(obj, esk)

    for v_idx, src_idx in enumerate(built_source_indices):
        if src_idx < 0 or src_idx >= len(sub.vertices):
            continue
        vertex = sub.vertices[src_idx]
        weights = _normalized_weights(vertex)

        tri_group = built_palette_groups[v_idx]
        palette_names = tri_group.bone_names if tri_group else None

        for w_idx in range(4):
            weight_value = weights[w_idx]
            if weight_value <= 0.0:
                continue

            if palette_names:
                palette_index = vertex.bone_ids[w_idx]
                if not (0 <= palette_index < len(palette_names)):
                    continue
                bone_name = palette_names[palette_index]
            else:
                bone_index = vertex.bone_ids[w_idx]
                if not (0 <= bone_index < len(esk.bones)):
                    continue
                bone_name = esk.bones[bone_index].name

            if not bone_name:
                continue
            vg = vgroups_by_name.get(bone_name)
            if vg is None:
                vg = obj.vertex_groups.new(name=bone_name)
                vgroups_by_name[bone_name] = vg
            vg.add([v_idx], float(weight_value), "REPLACE")

    _add_armature_modifier(obj, arm_obj)


def create_material(
    submesh_name: str,
    emm_shader: str | None = None,
    force_shader_template: str | None = None,
    reuse_materials: bool = True,
) -> bpy.types.Material:
    template_name = _resolve_shader_template(
        submesh_name=submesh_name,
        emm_shader=emm_shader,
        force_shader_template=force_shader_template,
    )
    return _make_shader_material(
        submesh_name,
        template_name=template_name,
        reuse_materials=reuse_materials,
    )


def _image_from_sampler(
    sampler_defs,
    sampler_index: int,
    emb_main,
    warn: Callable[[str], None] | None = None,
) -> bpy.types.Image | None:
    if not sampler_defs or emb_main is None:
        return None
    if not (0 <= sampler_index < len(sampler_defs)):
        return None
    tex_index = int(sampler_defs[sampler_index].texture_index)
    if tex_index < 0 or tex_index >= len(emb_main.entries):
        return None
    entry = emb_main.entries[tex_index]
    entry_name = (entry.name or "").lower()
    if entry_name.endswith(".dyt") or ".dyt." in entry_name:
        if warn:
            warn(
                f"Skipping DYT source texture '{entry.name or default_entry_name(entry.index)}' "
                f"from '{os.path.basename(emb_main.path)}'."
            )
        return None
    return load_emb_image(
        entry,
        emb_main.path,
        warn=warn,
    )


def _apply_shader_material(
    mat: bpy.types.Material,
    sampler_defs,
    emb_main,
    emb_dyt,
    emm_info,
    dyt_entry_index: int = 0,
    warn: Callable[[str], None] | None = None,
) -> None:
    if not mat or not mat.node_tree:
        return

    def _remove_image(image: bpy.types.Image | None) -> None:
        if image is None:
            return
        with contextlib.suppress(RuntimeError):
            bpy.data.images.remove(image, do_unlink=True)

    nodes = mat.node_tree.nodes

    emb_node = nodes.get(EMB_SAMPLER_NODE)
    dual_node = nodes.get(DUAL_SAMPLER_NODE)
    msk_node = nodes.get(MSK_SAMPLER_NODE)
    dual_toggle = nodes.get("XV2_DUAL_EMB_TOGGLE")
    msk_toggle = nodes.get("XV2_MSK_EMB_TOGGLE")
    shader_name = (getattr(emm_info, "shader", "") or "").upper()
    params = {param.name: param.value for param in emm_info.params} if emm_info else {}
    use_unif_env = "UNIF_ENV" in shader_name
    use_toon_uniffx = "TOON_UNIFFX" in shader_name
    toon_uniffx_dyt_entry = None

    main_sampler_index = main_sampler_slot(shader_name, sampler_defs)
    # TOON_UNIFfx keeps its DYT texture in sampler slot 0.
    if use_toon_uniffx and sampler_defs and emb_main is not None:
        dyt_tex_index = int(sampler_defs[0].texture_index)
        if 0 <= dyt_tex_index < len(emb_main.entries):
            toon_uniffx_dyt_entry = emb_main.entries[dyt_tex_index]
        elif warn:
            warn(
                f"TOON_UNIFfx DYT sampler index {dyt_tex_index} is out of range for "
                f"'{os.path.basename(emb_main.path)}'."
            )

    main_img = _image_from_sampler(sampler_defs, main_sampler_index, emb_main, warn=warn)
    dual_img = _image_from_sampler(sampler_defs, 2, emb_main, warn=warn)

    def _configure_image(tex_node: bpy.types.Node, img: bpy.types.Image, is_dyt: bool) -> None:
        tex_node.image = img
        try:
            tex_node.interpolation = "Closest" if is_dyt else "Linear"
            tex_node.projection = "FLAT"
            tex_node.extension = "EXTEND" if is_dyt else "REPEAT"
            if not is_dyt and img and hasattr(img, "colorspace_settings"):
                img.colorspace_settings.name = "Non-Color" if not use_unif_env else "sRGB"
        except (AttributeError, TypeError, ValueError):
            pass

    if emb_node and main_img:
        _configure_image(emb_node, main_img, is_dyt=False)
        if use_unif_env:
            with contextlib.suppress(AttributeError, TypeError, ValueError):
                emb_node.extension = "EXTEND"
    sampler1_node = nodes.get(VFX_SAMPLER1_NODE)
    if sampler1_node is not None:
        sampler1_img = _image_from_sampler(sampler_defs, 1, emb_main, warn=warn)
        if sampler1_img:
            _configure_image(sampler1_node, sampler1_img, is_dyt=False)
    use_dual = dual_img is not None and emm_info and "d2_" in (emm_info.shader or "")
    if dual_node and dual_img and use_dual:
        _configure_image(dual_node, dual_img, is_dyt=False)
    if dual_toggle and hasattr(dual_toggle, "inputs"):
        with contextlib.suppress(TypeError, ValueError, AttributeError, KeyError):
            dual_toggle.inputs[0].default_value = 1.0 if use_dual else 0.0
    use_msk = dual_img is not None and uses_light_mask(shader_name)
    if msk_node and dual_img and use_msk:
        _configure_image(msk_node, dual_img, is_dyt=False)
    if msk_toggle and hasattr(msk_toggle, "inputs"):
        with contextlib.suppress(TypeError, ValueError, AttributeError, KeyError):
            msk_toggle.inputs[0].default_value = 1.0 if use_msk else 0.0

    # MatScale1X picks the DYT block. The game uses (1, 1, 1, 1) for a missing MatScale1.
    mat_scale = int(round(to_float(params.get("MatScale1X", "1"))))

    def _apply_dyt_entry(dyt_entry, source_emb_path: str) -> None:
        base_name = os.path.splitext(dyt_entry.name or default_entry_name(dyt_entry.index))[0]
        dyt_image = load_emb_image(
            dyt_entry,
            source_emb_path,
            base_override=f"{base_name}.dyt.dds",
            warn=warn,
        )
        if dyt_image is None:
            return

        block_idx = max(0, mat_scale)
        lines = extract_dyt_lines(
            dyt_image,
            f"{emb_stem_from_path(source_emb_path)}_toon",
            block_index=block_idx,
            source_token=dyt_image.xv2_image.source_token,
            entry_index=dyt_entry.index,
        )
        primary = lines.get("p") or next(iter(lines.values()), None)
        rim = lines.get("r")
        spec = lines.get("s")
        secondary = lines.get("d")

        assign_map = {
            DYT_MAIN_NODE: primary,
            DYT_RIM_NODE: rim,
            DYT_SPEC_NODE: spec,
            DYT_DUAL_NODE: secondary,
            DYT_OWR_NODE: secondary,
        }
        for node_name, img_obj in assign_map.items():
            node = nodes.get(node_name)
            if node and img_obj:
                _configure_image(node, img_obj, is_dyt=True)

        # Keep only the extracted DYT line images in the blend file.
        _remove_image(dyt_image)

    if use_toon_uniffx and toon_uniffx_dyt_entry is not None and emb_main is not None:
        _apply_dyt_entry(toon_uniffx_dyt_entry, emb_main.path)
    elif emb_dyt:
        dyt_entries = emb_dyt.entries or []
        requested_idx = max(0, int(dyt_entry_index))
        selected_idx = requested_idx
        emb_name = os.path.basename(emb_dyt.path) or "dyt.emb"

        if selected_idx >= len(dyt_entries):
            if warn and requested_idx != 0:
                warn(
                    f"DYT entry DATA{selected_idx:03d} was not found in '{emb_name}'. "
                    "Falling back to DATA000."
                )
            selected_idx = 0

        if selected_idx >= len(dyt_entries):
            if warn:
                warn(f"DYT entry DATA000 was not found in '{emb_name}'. Skipping DYT import.")
        else:
            _apply_dyt_entry(dyt_entries[selected_idx], emb_dyt.path)

    # The eye variants read the DYT lines, so set the params after the images.
    apply_emm_params(mat, shader_name, params, sampler_defs, warn=warn)


def _validate_face_indices(
    i0: int,
    i1: int,
    i2: int,
    *,
    strict_face_indices: bool,
    max_index: int,
) -> list[int] | None:
    face_indices = [i0, i1, i2]
    if strict_face_indices:
        if any(not 0 <= index <= max_index for index in face_indices):
            return None
    else:
        face_indices = [max(0, min(index, max_index)) for index in face_indices]
    return face_indices if len(set(face_indices)) == 3 else None


def _iter_faces(sub: EMD_Submesh):
    if sub.triangle_groups:
        for tri_group in sub.triangle_groups:
            index_iter = iter(tri_group.indices)
            for face in zip(index_iter, index_iter, index_iter, strict=False):
                yield face, tri_group
    else:
        for face in sub.faces:
            if len(face) >= 3:
                yield face[:3], None


def _fill_corner_layer(mesh: bpy.types.Mesh, layer_data, attr: str, values: list) -> None:
    if len(values) == len(mesh.loops):
        for loop_index, value in enumerate(values):
            setattr(layer_data[loop_index], attr, value)
        return
    for loop in mesh.loops:
        if 0 <= loop.vertex_index < len(values):
            setattr(layer_data[loop.index], attr, values[loop.vertex_index])


def _merge_and_quad(
    mesh: bpy.types.Mesh, merge_by_distance: bool, merge_distance: float, tris_to_quads: bool
) -> None:
    if merge_by_distance:
        effective_distance = _clamp_merge_distance(mesh, merge_distance)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.remove_doubles(threshold=effective_distance, use_sharp_edge_from_normals=True)
        bpy.ops.object.mode_set(mode="OBJECT")

    if tris_to_quads:
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.tris_convert_to_quads(
            uvs=True,
            vcols=True,
            materials=True,
            seam=True,
            sharp=True,
        )
        bpy.ops.object.mode_set(mode="OBJECT")


def _setup_esk_armature(
    arm_obj: bpy.types.Object | None,
    esk: ESK_File,
    header_path: str,
    stem: str,
    is_nsk: bool,
    preserve_bone_axes: bool,
) -> bpy.types.Object:
    arm_name = esk_armature_name(esk)
    if not arm_obj:
        arm_obj = build_armature(esk, arm_name, preserve_bone_axes=preserve_bone_axes)
    if is_nsk:
        arm_obj.name = stem or arm_name
        arm_obj.xv2_armature.nsk_root_name = arm_name
        arm_obj.xv2_armature.nsk_name = stem or ""
    else:
        arm_obj.name = arm_name
    finish_esk_armature(arm_obj, esk, header_path)
    return arm_obj


MERGE_DISTANCE_MIN_EDGE_RATIO = 0.5


def _clamp_merge_distance(mesh: bpy.types.Mesh, requested: float) -> float:
    if requested <= 0.0:
        return requested
    vertices = mesh.vertices
    shortest_edge = None
    for edge in mesh.edges:
        first_co = vertices[edge.vertices[0]].co
        second_co = vertices[edge.vertices[1]].co
        length = (first_co - second_co).length
        if length > 1e-12 and (shortest_edge is None or length < shortest_edge):
            shortest_edge = length
    if shortest_edge is None:
        return requested
    return min(requested, shortest_edge * MERGE_DISTANCE_MIN_EDGE_RATIO)


@sync_paused()
def import_emd(
    path: str,
    esk_override: str = "",
    import_normals: bool = False,
    merge_by_distance: bool = False,
    merge_distance: float = 0.0001,
    tris_to_quads: bool = False,
    split_submeshes: bool = True,
    shared_armature=None,
    return_armature: bool = False,
    preserve_structure: bool = False,
    dyt_entry_index: int = 0,
    warn: Callable[[str], None] | None = None,
    preloaded_emd: EMD_File | None = None,
    preloaded_esk: ESK_File | None = None,
    source_format: str = "EMD",
    preserve_bone_axes: bool = False,
    force_shader_template: str | None = None,
    reuse_materials: bool = True,
    emb_override: str = "",
    emm_override: str = "",
    dyt_override: str = "",
):
    warned_messages: set[str] = set()

    def _warn_once(message: str) -> None:
        if not message or message in warned_messages:
            return
        warned_messages.add(message)
        if warn:
            warn(message)
        else:
            print("Warning:", message)

    is_nsk = source_format == "NSK"
    disable_dyt = is_nsk
    if is_nsk:
        preserve_structure = True

    emd: EMD_File = preloaded_emd if preloaded_emd is not None else parse_emd(path)
    nsk_has_bones_entries = is_nsk and _emd_has_any_triangle_bones(emd)
    nsk_use_rigid_model_placement = is_nsk and not nsk_has_bones_entries
    is_emo = source_format == "EMO"
    emb_main = None
    emb_dyt = None
    emb_override_path = (emb_override or "").strip()
    if emb_override_path:
        if os.path.isfile(emb_override_path):
            emb_main = read_emb(emb_override_path)
            if emb_main is None:
                _warn_once(
                    f"Failed to parse EMB override '{os.path.basename(emb_override_path)}'. "
                    "Falling back to default EMB lookup."
                )
            elif not disable_dyt:
                dyt_paths = dyt_emb_paths(os.path.splitext(emb_override_path)[0])
                emb_dyt = next(filter(None, map(read_emb, dyt_paths)), None)
        else:
            _warn_once(
                f"EMB override was not found: '{emb_override_path}'. "
                "Falling back to default EMB lookup."
            )

    if emb_main is None:
        emb_main, emb_dyt = locate_emb_files(path)
    if dyt_override and not disable_dyt:
        if os.path.isfile(dyt_override):
            emb_dyt = read_emb(dyt_override)
        else:
            _warn_once(f"DYT override was not found: '{dyt_override}'.")

    if disable_dyt and emb_dyt is not None:
        _warn_once("DYT textures are disabled for this import format; skipping DYT lookup.")
        emb_dyt = None

    emm_override_path = (emm_override or "").strip()
    emm_path = ""
    if emm_override_path:
        if os.path.isfile(emm_override_path):
            emm_path = emm_override_path
        else:
            _warn_once(
                f"EMM override was not found: '{emm_override_path}'. "
                "Falling back to default EMM lookup."
            )

    if not emm_path:
        emm_path = locate_emm(path) or ""

    emm_file = parse_emm(emm_path) if emm_path else None
    emm_materials = emm_file.materials if emm_file else []
    emm_by_name = {mat.name.lower(): mat for mat in emm_materials}
    emm_index_by_name = {mat.name.lower(): index for index, mat in enumerate(emm_materials)}

    folder = os.path.dirname(path)
    stem, char_code = stem_and_chara_code(path)

    stem_esk = os.path.join(folder, f"{stem}.esk")
    preferred_esk = os.path.join(folder, f"{char_code}_000.esk")
    alt_esk = os.path.join(folder, f"{char_code}.esk")

    esk_path = ""
    esk_candidates = [stem_esk, preferred_esk, alt_esk]

    esk: ESK_File | None = preloaded_esk
    arm_obj = shared_armature

    if esk is not None:
        arm_obj = _setup_esk_armature(arm_obj, esk, path, stem, is_nsk, preserve_bone_axes)
    else:
        if esk_override and os.path.exists(esk_override):
            esk_path = esk_override
        else:
            for candidate in esk_candidates:
                if candidate and os.path.exists(candidate):
                    esk_path = candidate
                    break

        if os.path.exists(esk_path):
            try:
                esk = parse_esk(esk_path)
                arm_obj = _setup_esk_armature(
                    arm_obj, esk, esk_path, stem, is_nsk, preserve_bone_axes
                )
            except (OSError, ValueError, RuntimeError, TypeError) as error:
                print("Failed to load ESK:", error)

    imported_objects: list[bpy.types.Object] = []
    structure_parents: dict[object, bpy.types.Object] = {}

    for model in emd.models:
        model_bone_name = (model.name or "").strip()
        model_bone = (
            arm_obj.data.bones.get(model_bone_name)
            if (is_nsk or is_emo) and arm_obj and model_bone_name
            else None
        )
        model_has_named_bone = bool(model_bone_name and model_bone is not None)
        model_world_matrix = (
            _esk_world_matrix(esk, model_bone_name) if model_has_named_bone else None
        )
        model_parent = None
        if preserve_structure:
            model_empty_name = f"{model.name}_model" if model.name else "EMD_Model"
            model_parent = bpy.data.objects.new(model_empty_name, None)
            bpy.context.collection.objects.link(model_parent)
            if (nsk_use_rigid_model_placement or is_emo) and model_has_named_bone:
                if arm_obj:
                    model_parent.parent = arm_obj
                if model_world_matrix is not None:
                    # Use the raw skeleton placement, so linked rigid parts match the source data.
                    model_parent.matrix_local = model_world_matrix
                else:
                    model_parent.location = model_bone.head_local.copy()
            elif arm_obj:
                model_parent.parent = arm_obj
            structure_parents[model] = model_parent

        for mesh in model.meshes:
            mesh_parent = None
            if preserve_structure:
                mesh_empty_name = f"{mesh.name}_mesh" if mesh.name else "EMD_Mesh"
                mesh_parent = bpy.data.objects.new(mesh_empty_name, None)
                bpy.context.collection.objects.link(mesh_parent)
                if model_parent:
                    mesh_parent.parent = model_parent
                elif arm_obj:
                    mesh_parent.parent = arm_obj
                structure_parents[mesh] = mesh_parent

            for sub_index, sub in enumerate(mesh.submeshes):
                if preserve_structure:
                    submesh_name_base = (mesh.name or sub.name or "EMD_Mesh").strip() or "EMD_Mesh"
                    if len(mesh.submeshes) > 1:
                        submesh_object_name = f"{submesh_name_base}_submesh_{sub_index:02d}"
                    else:
                        submesh_object_name = f"{submesh_name_base}_submesh"
                else:
                    submesh_object_name = sub.name or "EMD_Mesh"

                me = bpy.data.meshes.new(submesh_object_name)
                obj = bpy.data.objects.new(submesh_object_name, me)
                bpy.context.collection.objects.link(obj)

                if preserve_structure and mesh in structure_parents:
                    obj.parent = structure_parents[mesh]
                elif arm_obj:
                    obj.parent = arm_obj
                    if is_emo and model_world_matrix is not None:
                        obj.matrix_local = model_world_matrix

                max_index = len(sub.vertices) - 1
                built_faces: list[tuple[int, int, int]] = []
                built_source_indices: list[int] = []
                built_palette_groups: list[object | None] = []
                has_blend_weights = bool(sub.vertex_flags & VERTEX_BLENDWEIGHT)
                use_emd_weight_logic_for_submesh = nsk_has_bones_entries and has_blend_weights
                use_indexed_geometry_for_submesh = is_nsk and not use_emd_weight_logic_for_submesh
                per_vertex_palette_groups: list[object | None] = [None] * len(sub.vertices)

                if use_indexed_geometry_for_submesh:
                    built_source_indices = list(range(len(sub.vertices)))
                for face, tri_group in _iter_faces(sub):
                    face_idxs = _validate_face_indices(
                        *face,
                        strict_face_indices=is_nsk,
                        max_index=max_index,
                    )
                    if face_idxs is None:
                        continue
                    if use_indexed_geometry_for_submesh:
                        built_faces.append(tuple(face_idxs))
                        for src_idx in face_idxs:
                            if per_vertex_palette_groups[src_idx] is None:
                                per_vertex_palette_groups[src_idx] = tri_group
                    else:
                        start = len(built_source_indices)
                        built_source_indices.extend(face_idxs)
                        built_palette_groups += (tri_group,) * 3
                        built_faces.append((start, start + 1, start + 2))
                if use_indexed_geometry_for_submesh:
                    built_palette_groups = per_vertex_palette_groups

                source_vertices = (
                    sub.vertices
                    if use_indexed_geometry_for_submesh
                    else [sub.vertices[index] for index in built_source_indices]
                )
                built_positions = [vertex.pos for vertex in source_vertices]
                built_normals = [mathutils.Vector(vertex.normal) for vertex in source_vertices]
                built_uvs = [vertex.uv for vertex in source_vertices]
                built_uv2s = [vertex.uv2 for vertex in source_vertices]
                built_colors = [vertex.color for vertex in source_vertices]

                if not built_faces:
                    print("No usable faces after rebuild, skipping:", sub.name)
                    continue

                me.from_pydata(built_positions, [], built_faces)
                me.update()

                if built_normals:
                    loop_normals = [
                        built_normals[loop.vertex_index].normalized() for loop in me.loops
                    ]
                    set_custom_split_normals(me, loop_normals)

                for poly in me.polygons:
                    poly.use_smooth = True
                if hasattr(me, "use_auto_smooth"):
                    me.use_auto_smooth = True
                if hasattr(me, "auto_smooth_angle"):
                    me.auto_smooth_angle = math.radians(AUTO_SMOOTH_ANGLE_DEGREES)

                if any(uv != (0.0, 0.0) for uv in built_uvs):
                    uv_layer = me.uv_layers.new(name=UV_MAP)
                    _fill_corner_layer(me, uv_layer.data, "uv", built_uvs)

                has_uv2_data = any(uv2 != (0.0, 0.0) for uv2 in built_uv2s)
                if has_uv2_data:
                    uv2_layer = me.uv_layers.new(name=UV_MAP_2)
                    _fill_corner_layer(me, uv2_layer.data, "uv", built_uv2s)

                # VFX materials read the Col layer, so EMO meshes always get one.
                if built_positions and (
                    is_emo or any(color != (1.0, 1.0, 1.0, 1.0) for color in built_colors)
                ):
                    col_layer = me.color_attributes.new(
                        name=COLOR_LAYER,
                        domain="CORNER",
                        type="FLOAT_COLOR",
                    )
                    _fill_corner_layer(me, col_layer.data, "color", built_colors)

                bpy.context.view_layer.objects.active = obj

                if arm_obj is not None and esk is not None and has_blend_weights:
                    if use_indexed_geometry_for_submesh:
                        # Indexed source meshes, like NSK meshes, must bind on the source indices
                        # directly.
                        bind_weights(obj, sub, arm_obj, esk)
                    else:
                        bind_weights_built(
                            obj, sub, arm_obj, esk, built_source_indices, built_palette_groups
                        )
                    # The game draws EMO parts as bone world @ vertex, with no bind shrink.
                    if not is_emo:
                        _grow_tiny_mesh(obj, arm_obj, esk)
                    remove_unused_vertex_groups(obj)

                if split_submeshes:
                    if not import_normals:
                        clear_custom_split_normals(me)

                    with contextlib.suppress(RuntimeError):
                        me.calc_tangents()

                    _merge_and_quad(me, merge_by_distance, merge_distance, tris_to_quads)

                emm_info = emm_by_name.get(sub.name.lower())
                shared_material = None
                if source_format == "EMD" and stem.lower().endswith("_scd") and not emm_path:
                    existing = bpy.data.materials.get(sub.name)
                    if existing is not None and existing.xv2_material.emm_shader:
                        shared_material = existing if reuse_materials else existing.copy()
                    else:
                        _warn_once(
                            f"Material '{sub.name}' is missing. "
                            "Import the main model before this SCD."
                        )

                material = (
                    shared_material
                    if shared_material is not None
                    else create_material(
                        sub.name,
                        emm_shader=getattr(emm_info, "shader", None),
                        force_shader_template=force_shader_template,
                        reuse_materials=reuse_materials,
                    )
                )
                if me.materials:
                    me.materials[0] = material
                else:
                    me.materials.append(material)

                if emm_info:
                    material_props = material.xv2_material
                    material_props.emm_name = emm_info.name
                    material_props.emm_shader = emm_info.shader
                    material_props.emm_params.clear()
                    for param in emm_info.params:
                        item = material_props.emm_params.add()
                        item.name = param.name
                        item.type = param.type
                        item.value = param.value
                    material_props.emm_index = emm_index_by_name[emm_info.name.lower()]
                    material_props.emm_i66 = emm_info.i_66
                    material_props.emm_version = emm_file.version
                    material_props.emm_header_size = emm_file.header_size
                    material_props.has_emm_extra_data = emm_file.extra_data is not None
                    if emm_file.extra_data is not None:
                        material_props.emm_extra_data = emm_file.extra_data
                if shared_material is None and is_nsk:
                    apply_nsk_placeholder_material(
                        material,
                        sub.texture_sampler_defs,
                        emb_main,
                        image_from_sampler=_image_from_sampler,
                        emm_info=emm_info,
                        has_uv2=has_uv2_data,
                        warn=_warn_once,
                    )
                elif shared_material is None:
                    _apply_shader_material(
                        material,
                        sub.texture_sampler_defs,
                        emb_main,
                        emb_dyt,
                        emm_info,
                        dyt_entry_index=dyt_entry_index,
                        warn=_warn_once,
                    )

                if shared_material is None and sub.texture_sampler_defs:
                    sampler_defs_to_collection(material, sub.texture_sampler_defs)
                    apply_sampler_settings(
                        material, material.xv2_material.emm_shader, sub.texture_sampler_defs
                    )
                material.xv2_material.vertex_flags = sub.vertex_flags
                if shared_material is None:
                    add_iris_drivers(material, arm_obj)
                obj.xv2_mesh.emd_version = emd.version

                imported_objects.append(obj)

    if not split_submeshes and imported_objects:
        ctx = bpy.context
        with contextlib.suppress(RuntimeError):
            bpy.ops.object.mode_set(mode="OBJECT")

        bpy.ops.object.select_all(action="DESELECT")
        for imported_object in imported_objects:
            imported_object.select_set(True)
        ctx.view_layer.objects.active = imported_objects[0]

        parent_before = imported_objects[0].parent

        bpy.ops.object.join()

        merged = ctx.view_layer.objects.active
        merged.name = os.path.splitext(os.path.basename(path))[0]

        if parent_before:
            merged.parent = parent_before

        mesh_data = merged.data

        with contextlib.suppress(RuntimeError):
            mesh_data.calc_tangents()

        _merge_and_quad(mesh_data, merge_by_distance, merge_distance, tris_to_quads)

    set_standard_view(bpy.context.scene)
    if return_armature:
        return arm_obj, esk
