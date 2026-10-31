import contextlib
from collections.abc import Callable, Iterator

import bpy

from ..EMB import load_emb_image, read_emb
from ..NSK.importer import _set_group_input_value, _to_float
from .vfx_shader import (
    VFX_GROUP_NODE,
    VFX_UV_NODE,
    add_time_driver,
    apply_vfx_settings,
    is_vfx_shader,
)

PARAM_GROUP_NODES = (
    "XV2_BASIC_SHADER",
    "XV2_BASIC_EYE_SHADER",
    "TOON_UNIF_ENV",
    VFX_GROUP_NODE,
    VFX_UV_NODE,
)
ADDRESS_MODE_EXTENSIONS = {0: "REPEAT", 1: "MIRROR", 2: "EXTEND"}
FILTER_POINT = 1

_pause_depth = 0


@contextlib.contextmanager
def sync_paused() -> Iterator[None]:
    # Property updates also fire when Python fills the values, such as during import.
    global _pause_depth
    _pause_depth += 1
    try:
        yield
    finally:
        _pause_depth -= 1


def _configure_uv_scroll(mat: bpy.types.Material, params: dict, sampler_defs) -> None:
    mapping = mat.node_tree.nodes["XV2_SCROLL_UV"]
    scale_u = sampler_defs[0].scale_u if sampler_defs else 1.0
    scale_v = sampler_defs[0].scale_v if sampler_defs else 1.0
    mapping.inputs["Scale"].default_value = (scale_u, scale_v, 1.0)
    # EMD import flips V, so Blender uses a positive V scroll and a tile offset.
    for index, name in enumerate(("TexScrl0U", "TexScrl0V")):
        speed = _to_float(params.get(name))
        offset = 0.0 if index == 0 else 1.0 - scale_v
        add_time_driver(
            mapping.inputs["Location"],
            "default_value",
            index,
            f"{offset!r} + frame * fps_base / fps * {speed!r}",
        )


def apply_emm_params(
    mat: bpy.types.Material,
    shader_name: str,
    params: dict[str, str],
    sampler_defs,
    warn: Callable[[str], None] | None = None,
) -> None:
    nodes = mat.node_tree.nodes
    shader_name = shader_name.upper()
    if shader_name == "TOON_UNIF_SCROLL" and "XV2_SCROLL_UV" in nodes:
        _configure_uv_scroll(mat, params, sampler_defs)
    float_params = {name: _to_float(value) for name, value in params.items()}
    if is_vfx_shader(shader_name):
        apply_vfx_settings(mat, shader_name, float_params, sampler_defs)

    alpha_node = nodes.get("XV2_ALPHA_BLEND")
    if alpha_node:
        alpha_enabled = _to_float(params.get("AlphaBlend")) == 1.0
        blend_type = int(_to_float(params.get("AlphaBlendType")))
        supported = shader_name.startswith("TOON_UNIF") and blend_type == 0
        alpha_node.inputs["Enabled"].default_value = float(alpha_enabled and supported)
        if alpha_enabled and not supported and warn:
            warn(
                f"Alpha blending for '{shader_name}' with blend type {blend_type} is not supported."
            )
        if bpy.app.version >= (4, 2, 0):
            mat.surface_render_method = "BLENDED" if alpha_enabled and supported else "DITHERED"
        else:
            mat.blend_method = "BLEND" if alpha_enabled and supported else "OPAQUE"

    # UNIF_ENV and TOON_UNIFfx shaders take their color from textures, not MatCol.
    skip_matcol = "UNIF_ENV" in shader_name or "TOON_UNIFFX" in shader_name
    for group_name in PARAM_GROUP_NODES:
        group_node = nodes.get(group_name)
        if group_node is None:
            continue
        for name, value in float_params.items():
            if "ON/OFF" in name or (skip_matcol and name.startswith("MatCol")):
                continue
            _set_group_input_value(group_node, name, value)
        if skip_matcol:
            for input_name in ("MatCol0R", "MatCol0G", "MatCol0B"):
                _set_group_input_value(group_node, input_name, 0.0)


def _swap_texture(node: bpy.types.Node, texture_index: int) -> None:
    image = node.image
    if image is None or image.xv2_image.entry_index == texture_index:
        return
    emb_path = image.xv2_image.emb_path
    emb = read_emb(emb_path) if emb_path else None
    if emb is None or not 0 <= texture_index < len(emb.entries):
        return
    new_image = load_emb_image(emb.entries[texture_index], emb_path)
    if new_image is not None:
        new_image.colorspace_settings.name = image.colorspace_settings.name
        node.image = new_image


def _apply_sampler_to_node(node: bpy.types.Node | None, sampler, keep_extension: bool) -> None:
    if node is None:
        return
    _swap_texture(node, int(sampler.texture_index))
    if not keep_extension:
        node.extension = ADDRESS_MODE_EXTENSIONS.get(int(sampler.address_mode_u), "REPEAT")
    node.interpolation = "Closest" if int(sampler.filtering_mag) == FILTER_POINT else "Linear"


def apply_sampler_settings(mat: bpy.types.Material, shader_name: str, sampler_defs) -> None:
    nodes = mat.node_tree.nodes
    shader_name = shader_name.upper()

    for sampler_index, sampler in enumerate(sampler_defs):
        node = nodes.get(f"NSK_Sampler_{sampler_index:02d}")
        if node is None:
            continue
        _apply_sampler_to_node(node, sampler, keep_extension=False)
        vector_links = node.inputs["Vector"].links
        if vector_links:
            uv_node = vector_links[0].from_node
            for socket_name, value in (("U", sampler.scale_u), ("V", sampler.scale_v)):
                if socket_name in uv_node.inputs:
                    uv_node.inputs[socket_name].default_value = float(value)

    # TOON_UNIFfx keeps its DYT texture in slot 0 and the diffuse texture in slot 1.
    main_slot = 1 if "TOON_UNIFFX" in shader_name and len(sampler_defs) > 1 else 0
    if main_slot < len(sampler_defs):
        _apply_sampler_to_node(
            nodes.get("XV2_EMB_SAMPLER"),
            sampler_defs[main_slot],
            keep_extension="UNIF_ENV" in shader_name,
        )
    if len(sampler_defs) > 2:
        for node_name in ("XV2_DUAL_EMB_SAMPLER", "XV2_MSK_EMB_SAMPLER"):
            _apply_sampler_to_node(nodes.get(node_name), sampler_defs[2], keep_extension=False)


def update_emm_params(self, _context) -> None:
    mat = self.id_data
    if _pause_depth or mat.node_tree is None:
        return
    props = mat.xv2_material
    params = {param.name: param.value for param in props.emm_params}
    apply_emm_params(mat, props.emm_shader, params, list(mat.emd_texture_samplers))


def update_samplers(self, _context) -> None:
    mat = self.id_data
    if _pause_depth or mat.node_tree is None:
        return
    props = mat.xv2_material
    samplers = list(mat.emd_texture_samplers)
    apply_sampler_settings(mat, props.emm_shader, samplers)
    if props.emm_shader.upper() == "TOON_UNIF_SCROLL" and "XV2_SCROLL_UV" in mat.node_tree.nodes:
        # The scroll mapping uses the UV scale of sampler 0.
        params = {param.name: param.value for param in props.emm_params}
        _configure_uv_scroll(mat, params, samplers)
