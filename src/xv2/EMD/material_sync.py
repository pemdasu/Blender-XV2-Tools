import contextlib
from collections.abc import Callable, Iterator

import bpy

from ..EMB import load_emb_image, read_emb
from .EMD import EMD_TextureSamplerDef
from .shader_blend import set_group_input_value, to_float

# In panel order. The enum fields are strings on the material property group.
SAMPLER_ENUM_FIELDS = ("address_mode_u", "address_mode_v", "filtering_min", "filtering_mag")
SAMPLER_FIELDS = ("texture_index", "flag0", *SAMPLER_ENUM_FIELDS, "scale_u", "scale_v")

SCROLL_SHADER = "TOON_UNIF_SCROLL"
UV_MAP = "UVMap"
UV_MAP_2 = "UVMap_2"
COLOR_LAYER = "Col"

BASIC_SHADER_NODE = "XV2_BASIC_SHADER"
EYE_SHADER_NODE = "XV2_BASIC_EYE_SHADER"
EMB_SAMPLER_NODE = "XV2_EMB_SAMPLER"
DUAL_SAMPLER_NODE = "XV2_DUAL_EMB_SAMPLER"
MSK_SAMPLER_NODE = "XV2_MSK_EMB_SAMPLER"
SCROLL_UV_NODE = "XV2_SCROLL_UV"
DYT_MAIN_NODE = "XV2_DYT_MAIN"
DYT_RIM_NODE = "XV2_DYT_RIM"
DYT_SPEC_NODE = "XV2_DYT_SPEC"
DYT_DUAL_NODE = "XV2_DYT_DUAL"
DYT_OWR_NODE = "XV2_DYT_OWR"
DYT_HIGHLIGHT_NODE = "XV2_DYT_HIGHLIGHT"
EYE_IRIS_U_NODE = "XV2_EYE_IRIS_U"
EYE_HIGHLIGHT_U_NODE = "XV2_EYE_HIGHLIGHT_U"
EYE_HIGHLIGHT_MASK_NODE = "XV2_EYE_HIGHLIGHT_MASK"
EYE_HIGHLIGHT_NODE = "XV2_EYE_HIGHLIGHT"
EYE_COLOR_NODE = "XV2_EYE_COLOR"
VFX_GROUP_NODE = "XV2_VFX"
VFX_UV_NODE = "XV2_VFX_UV"
VFX_SAMPLER1_NODE = "XV2_VFX_SAMPLER1"

PARAM_GROUP_NODES = (
    BASIC_SHADER_NODE,
    EYE_SHADER_NODE,
    "TOON_UNIF_ENV",
    VFX_GROUP_NODE,
    VFX_UV_NODE,
)
TOON_GROUP_NODES = (BASIC_SHADER_NODE, EYE_SHADER_NODE)
# The game uses (0, 0, 0, 1) for a MatCol the EMM leaves out. Alpha 1 turns its mask off.
MISSING_MATCOL_VALUES = {
    f"MatCol{index}{channel}": 1.0 if channel == "A" else 0.0
    for index in range(4)
    for channel in "RGBA"
}
# Texture channels each game eye shader reads (TOON_UNIF_EYE_*_PS). A masks
# the lines (MatCol0), R and G tint with MatCol1 and MatCol2, and B picks the iris DYT line.
EYE_CHANNELS = {
    "MUT0": "B",
    "MUT1": "BA",
    "MUT2": "RBA",
    "MUT3": "RGBA",
    "MUT1D3": "GBA",
    "MUT2D3": "RGBA",
}
EYE_MASK_INPUTS = {"A": "MatCol0A", "R": "MatCol1A", "G": "MatCol2A", "B": "MatCol3A"}
# These game shaders use the DYT rim line as the rim color, faded by 1 - N.V. The other toon shaders
# use it as rim strength for the stage light. STN2d2_XVM_DFD_NRP is not one of them.
COLOR_RIM_SHADERS = {
    "TOON_UNIF_STATUE",
    "TOON_UNIF_STN1D2_DFD_NRP",
    "TOON_UNIF_STN1D2_XVM_DFD_NRP",
    "TOON_UNIF_STN2D2_DFD_NRP",
    "TOON_UNIF_STN3D2_DFD_NRP",
    "TOON_UNIF_STN3D2_XVM_DFD_NRP",
}
EYE_MASK_OFF = 2.0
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


def is_vfx_shader(shader_name: str) -> bool:
    name = shader_name.upper()
    return name.startswith(("T1_VFX", "T2_VFX"))


def uses_light_mask(shader_name: str) -> bool:
    # These game shaders scale diffuse, rim and specular by texture slot 2 (R, G, B). Without this
    # mask, specular covers the whole mesh, like the flat patches on hair shine meshes.
    name = shader_name.upper()
    return any(part in name for part in ("MSK", "HAIR", "_MM_"))


def set_blend_mode(mat: bpy.types.Material, blended: bool, legacy_opaque: str) -> None:
    if bpy.app.version >= (4, 2, 0):
        mat.surface_render_method = "BLENDED" if blended else "DITHERED"
    else:
        mat.blend_method = "BLEND" if blended else legacy_opaque


def new_scripted_driver(owner, path: str, index: int) -> bpy.types.Driver:
    driver = owner.driver_add(path, index).driver
    driver.type = "SCRIPTED"
    while driver.variables:
        driver.variables.remove(driver.variables[0])
    return driver


def add_time_driver(owner, path: str, index: int, expression: str) -> None:
    # The expression can use frame, fps and fps_base.
    driver = new_scripted_driver(owner, path, index)
    for variable_name, data_path in (("fps", "render.fps"), ("fps_base", "render.fps_base")):
        variable = driver.variables.new()
        variable.name = variable_name
        variable.targets[0].id_type = "SCENE"
        variable.targets[0].id = bpy.context.scene
        variable.targets[0].data_path = data_path
    driver.expression = expression


def apply_vfx_settings(
    mat: bpy.types.Material,
    shader_name: str,
    params: dict[str, float],
    sampler_defs,
) -> None:
    nodes = mat.node_tree.nodes
    shader = nodes.get(VFX_GROUP_NODE)
    uv_group = nodes.get(VFX_UV_NODE)
    if shader is None or uv_group is None:
        return
    name = shader_name.upper()

    for slot, sampler in enumerate(sampler_defs[:2]):
        uv_group.inputs[f"Tile{slot}U"].default_value = float(sampler.scale_u)
        uv_group.inputs[f"Tile{slot}V"].default_value = float(sampler.scale_v)

    # Non-MTN shaders scroll by speed * effect time. MTN shaders use TexScrl as an offset.
    time_socket = uv_group.inputs["ScrollTime"]
    if "_MTN" in name:
        if mat.node_tree.animation_data and mat.node_tree.animation_data.drivers:
            time_socket.driver_remove("default_value")
        time_socket.default_value = 1.0
    else:
        add_time_driver(time_socket, "default_value", -1, "frame * fps_base / fps")

    shader.inputs["UseTex1"].default_value = float(name.startswith("T2_VFX"))
    alpha_blend = params.get("AlphaBlend", 0.0) == 1.0
    blend_type = int(params.get("AlphaBlendType", 0.0)) if alpha_blend else 0
    shader.inputs["BlendType"].default_value = float(blend_type)

    set_blend_mode(mat, alpha_blend, "HASHED")
    two_sided = params.get("BackFace", 0.0) == 1.0 or params.get("TwoSidedRender", 0.0) == 1.0
    mat.use_backface_culling = not two_sided


def _configure_uv_scroll(mat: bpy.types.Material, params: dict, sampler_defs) -> None:
    mapping = mat.node_tree.nodes[SCROLL_UV_NODE]
    scale_u = sampler_defs[0].scale_u if sampler_defs else 1.0
    scale_v = sampler_defs[0].scale_v if sampler_defs else 1.0
    mapping.inputs["Scale"].default_value = (scale_u, scale_v, 1.0)
    # EMD import flips V, so Blender uses a positive V scroll and a tile offset.
    for index, name in enumerate(("TexScrl0U", "TexScrl0V")):
        speed = to_float(params.get(name))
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
    if shader_name == SCROLL_SHADER and SCROLL_UV_NODE in nodes:
        _configure_uv_scroll(mat, params, sampler_defs)
    float_params = {name: to_float(value) for name, value in params.items()}
    if is_vfx_shader(shader_name):
        apply_vfx_settings(mat, shader_name, float_params, sampler_defs)

    alpha_node = nodes.get("XV2_ALPHA_BLEND")
    if alpha_node:
        alpha_enabled = to_float(params.get("AlphaBlend")) == 1.0
        blend_type = int(to_float(params.get("AlphaBlendType")))
        supported = shader_name.startswith("TOON_UNIF") and blend_type == 0
        alpha_node.inputs["Enabled"].default_value = float(alpha_enabled and supported)
        if alpha_enabled and not supported and warn:
            warn(
                f"Alpha blending for '{shader_name}' with blend type {blend_type} is not supported."
            )
        set_blend_mode(mat, alpha_enabled and supported, "OPAQUE")

    # ZWriteMask 1 draws without depth writes, so the game blends every layer in draw order. Without
    # this, Blender hides the layers behind the front surface of the mesh.
    mat.show_transparent_back = (
        float_params.get("AlphaBlend") == 1.0 and float_params.get("ZWriteMask") == 1.0
    )

    # UNIF_ENV and TOON_UNIFfx shaders take their color from textures, not MatCol.
    skip_matcol = "UNIF_ENV" in shader_name or "TOON_UNIFFX" in shader_name
    for group_name in PARAM_GROUP_NODES:
        group_node = nodes.get(group_name)
        if group_node is None:
            continue
        values = float_params
        if group_name in TOON_GROUP_NODES:
            values = {**MISSING_MATCOL_VALUES, **float_params}
        for name, value in values.items():
            if "ON/OFF" in name or (skip_matcol and name.startswith("MatCol")):
                continue
            set_group_input_value(group_node, name, value)
        if skip_matcol:
            for input_name in ("MatCol0R", "MatCol0G", "MatCol0B"):
                set_group_input_value(group_node, input_name, 0.0)

    basic_group = nodes.get(BASIC_SHADER_NODE)
    if basic_group is not None:
        set_group_input_value(basic_group, "Color Rim", float(shader_name in COLOR_RIM_SHADERS))

    eye_group = nodes.get(EYE_SHADER_NODE)
    if eye_group is not None:
        _apply_eye_variant(mat, shader_name, eye_group, float_params)


def _apply_eye_variant(mat: bpy.types.Material, shader_name: str, group, params) -> None:
    variant = shader_name.removeprefix("TOON_UNIF_EYE").removeprefix("_").split("_")[0]
    if variant == "":
        _add_eye_color_texture(mat)
        channels = ""
    elif variant in EYE_CHANNELS:
        channels = EYE_CHANNELS[variant]
    else:
        return
    for channel, input_name in EYE_MASK_INPUTS.items():
        if channel not in channels:
            set_group_input_value(group, input_name, EYE_MASK_OFF)
    if variant.endswith("D3"):
        _add_eye_d3_lookups(mat, group, params.get("MatCol2A", 1.0))


def _add_eye_node(nodes, name: str, node_type: str, location) -> tuple[bpy.types.Node, bool]:
    node = nodes.get(name)
    if node is not None:
        return node, False
    node = nodes.new(node_type)
    node.name = node.label = name
    node.location = location
    return node, True


# d3 eye shaders read the iris (B mask) from the DYT d line at u = 0.5 - 0.5 * L. They read the
# highlight (G mask) at u = 0.5 + 0.5 * L. L is the light angle of the DYT lookup.
def _add_eye_d3_lookups(mat: bpy.types.Material, group, highlight_threshold: float) -> None:
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    dual, texture = nodes.get(DYT_DUAL_NODE), nodes.get(EMB_SAMPLER_NODE)
    main = nodes.get(DYT_MAIN_NODE)
    output = next((n for n in nodes if n.type == "OUTPUT_MATERIAL"), None)
    if dual is None or texture is None or main is None or output is None:
        return
    if not main.inputs["Vector"].links:
        return
    # The main DYT line is read at the light angle L.
    light = main.inputs["Vector"].links[0].from_socket
    # The group mixes the G mask toward MatCol2, so add the highlight after the group.
    set_group_input_value(group, "MatCol2A", EYE_MASK_OFF)
    x, y = dual.location
    for name, sign, offset in ((EYE_IRIS_U_NODE, -0.5, 0.0), (EYE_HIGHLIGHT_U_NODE, 0.5, -300.0)):
        u, created = _add_eye_node(nodes, name, "ShaderNodeMath", (x - 400, y + offset))
        if created:
            u.operation = "MULTIPLY_ADD"
            links.new(light, u.inputs[0])
            u.inputs[1].default_value = sign
            u.inputs[2].default_value = 0.5
    iris_u = nodes[EYE_IRIS_U_NODE].outputs[0]
    links.new(iris_u, dual.inputs["Vector"])

    highlight, created = _add_eye_node(
        nodes, DYT_HIGHLIGHT_NODE, "ShaderNodeTexImage", (x, y - 300)
    )
    if created:
        highlight.interpolation, highlight.extension = dual.interpolation, dual.extension
        links.new(nodes[EYE_HIGHLIGHT_U_NODE].outputs[0], highlight.inputs["Vector"])
    highlight.image = dual.image

    mask, created = _add_eye_node(nodes, EYE_HIGHLIGHT_MASK_NODE, "ShaderNodeMath", (x, y - 550))
    if created:
        mask.operation = "GREATER_THAN"
        channels = nodes.new("ShaderNodeSeparateColor")
        channels.location = x - 200, y - 550
        links.new(texture.outputs["Color"], channels.inputs[0])
        links.new(channels.outputs["Green"], mask.inputs[0])
    mask.inputs[1].default_value = highlight_threshold

    mix, created = _add_eye_node(nodes, EYE_HIGHLIGHT_NODE, "ShaderNodeMix", (x + 900, y))
    if created:
        mix.data_type = "RGBA"
        links.new(group.outputs["Result"], mix.inputs[6])
        links.new(highlight.outputs["Color"], mix.inputs[7])
        links.new(mask.outputs[0], mix.inputs[0])
        links.new(mix.outputs[2], output.inputs["Surface"])


# TOON_UNIF_EYE has no masks. Its color is the DYT color times lerp(1, texture RGB, alpha).
def _add_eye_color_texture(mat: bpy.types.Material) -> None:
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    texture, dyt = nodes.get(EMB_SAMPLER_NODE), nodes.get(DYT_MAIN_NODE)
    group = nodes[EYE_SHADER_NODE]
    if texture is None or dyt is None or EYE_COLOR_NODE in nodes:
        return
    mix = nodes.new("ShaderNodeMix")
    mix.name = mix.label = EYE_COLOR_NODE
    mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
    mix.location = dyt.location.x + 200, dyt.location.y
    links.new(texture.outputs["Alpha"], mix.inputs[0])
    links.new(dyt.outputs["Color"], mix.inputs[6])
    links.new(texture.outputs["Color"], mix.inputs[7])
    links.new(mix.outputs[2], group.inputs["DYT_DIF"])
    if texture.image is not None:
        texture.image.colorspace_settings.name = "sRGB"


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


# The toon shaders read their main texture from t1, which is EMD sampler 1. XenoKit binds sampler i
# to t_i. Sampler 0 can have another address mode, like clamp.
def main_sampler_slot(shader_name: str, sampler_defs) -> int:
    return 1 if len(sampler_defs) > 1 and not is_vfx_shader(shader_name) else 0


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

    main_slot = main_sampler_slot(shader_name, sampler_defs)
    if main_slot < len(sampler_defs):
        _apply_sampler_to_node(
            nodes.get(EMB_SAMPLER_NODE),
            sampler_defs[main_slot],
            keep_extension="UNIF_ENV" in shader_name,
        )
    if len(sampler_defs) > 2:
        for node_name in (DUAL_SAMPLER_NODE, MSK_SAMPLER_NODE):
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
    if props.emm_shader.upper() == SCROLL_SHADER and SCROLL_UV_NODE in mat.node_tree.nodes:
        # The scroll mapping uses the UV scale of sampler 0.
        params = {param.name: param.value for param in props.emm_params}
        _configure_uv_scroll(mat, params, samplers)


def _sampler_value(name: str, value):
    return float(value) if name.startswith("scale") else int(value)


# A field missing from values keeps the property default.
def set_sampler_item(item, values) -> None:
    for name in SAMPLER_FIELDS:
        value = _sampler_value(name, values.get(name, getattr(item, name)))
        setattr(item, name, str(value) if name in SAMPLER_ENUM_FIELDS else value)


def sampler_defs_to_collection(material, samplers: list[EMD_TextureSamplerDef]) -> None:
    material.emd_texture_samplers.clear()
    for sampler in samplers:
        set_sampler_item(material.emd_texture_samplers.add(), vars(sampler))


def collection_to_sampler_defs(material) -> list[EMD_TextureSamplerDef]:
    samplers = []
    for item in material.emd_texture_samplers:
        sampler = EMD_TextureSamplerDef()
        for name in SAMPLER_FIELDS:
            setattr(sampler, name, _sampler_value(name, getattr(item, name)))
        samplers.append(sampler)
    return samplers
