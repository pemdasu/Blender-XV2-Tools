import contextlib
from collections.abc import Callable
from functools import cache
from pathlib import Path

import bpy


def to_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


SPECIAL_SHADER_RULES: dict[str, dict[str, object]] = {
    "U3_BM_FAMILY": {
        "includes": "U3_BM",
        "alias": "U3_MUV_SM_BLEND_S",
    },
    "U2_MUV_FAMILY": {
        "includes": "U2_MUV",
        "alias": "U2_MUV_C_L_SM",
    },
    "U2_SUV_SM_BLEND_MOD_S": {
        "profile": "stage_blend_mod",
        "roles": ["BaseA", "BaseB"],
    },
    "U3SPUA_BM_BUMP_SM_S": {
        "profile": "stage_bump_blend",
        "roles": ["BaseA", "ShadowUV2", "BaseB", "Normal"],
    },
}


def _find_special_shader_rule(shader_name: str) -> dict[str, object] | None:
    exact_rule = SPECIAL_SHADER_RULES.get(shader_name)
    if exact_rule is not None:
        return exact_rule

    for rule in SPECIAL_SHADER_RULES.values():
        includes_value = rule.get("includes")
        if includes_value and includes_value.upper() in shader_name:
            return rule

    return None


def load_from_shader_blend(file_name: str, collection: str, name: str):
    blend_path = Path(__file__).resolve().parents[2] / "shader" / file_name
    if not blend_path.is_file():
        return None
    try:
        loaded = []
        with bpy.data.libraries.load(str(blend_path), link=False) as (data_from, data_to):
            if name in getattr(data_from, collection):
                setattr(data_to, collection, [name])
                loaded = list(getattr(data_to, collection))
        if loaded:
            item = loaded[0]
            # Inside the load block the list holds names, not datablocks.
            return getattr(bpy.data, collection).get(item) if isinstance(item, str) else item
    except (OSError, RuntimeError, ReferenceError, ValueError) as exc:
        print(f"Failed to load {name} from {file_name}:", exc)
    return None


def load_cached_template(getter, name: str, collection):
    # If the cached datablock is gone, refresh the cache and load it again.
    template = getter(name)
    try:
        missing = template is None or template.name not in collection
    except ReferenceError:
        missing = True
    if missing:
        getter.cache_clear()
        template = getter(name)
    return template


@cache
def _get_stage_node_group_template(group_name: str) -> bpy.types.NodeTree | None:
    return load_from_shader_blend("stage_shader_nodes.blend", "node_groups", group_name)


def _create_stage_group_node(
    nodes: bpy.types.Nodes,
    group_name: str,
    location: tuple[float, float],
) -> bpy.types.Node | None:
    group_template = load_cached_template(
        _get_stage_node_group_template, group_name, bpy.data.node_groups
    )
    if group_template is None:
        return None
    node = nodes.new("ShaderNodeGroup")
    node.location = location
    node.name = f"XV2_{group_name}"
    node.label = group_name
    node.node_tree = group_template
    return node


def set_group_input_value(node: bpy.types.Node | None, socket_name: str, value: float) -> None:
    if node is None or not hasattr(node, "inputs"):
        return
    if socket_name not in node.inputs:
        return
    with contextlib.suppress(AttributeError, TypeError, ValueError):
        node.inputs[socket_name].default_value = value


def _get_group_socket(
    node: bpy.types.Node | None,
    socket_name: str,
    *,
    output: bool,
    allow_fallback: bool = True,
) -> bpy.types.NodeSocket | None:
    if node is None:
        return None
    sockets = node.outputs if output else node.inputs
    if socket_name in sockets:
        return sockets[socket_name]
    if allow_fallback and sockets:
        return sockets[0]
    return None


def _get_stage_shader_roles(
    emm_shader: str | None,
    sampler_count: int,
    has_uv2: bool,
) -> tuple[str, list[str]]:
    shader_name = (emm_shader or "").strip().upper()
    special_rule = _find_special_shader_rule(shader_name)
    if special_rule is not None:
        shader_name = special_rule.get("alias", shader_name)
        if "profile" in special_rule:
            roles = special_rule["roles"][:sampler_count]
            return special_rule["profile"], roles + ["Unknown"] * (sampler_count - len(roles))

    roles = ["Unknown"] * sampler_count
    if sampler_count > 0:
        roles[0] = "BaseA"

    has_sm = "_SM" in shader_name
    has_bump = "BUMP" in shader_name
    has_blend = "BLEND" in shader_name
    has_blendmap = "BLENDMAP" in shader_name
    has_mod = "_MOD_" in shader_name

    if has_bump:
        profile = "stage_bump"
    elif has_mod:
        profile = "stage_mod"
    elif has_blendmap:
        profile = "stage_blendmap"
    elif has_blend:
        profile = "stage_blend"
    elif has_sm:
        profile = "stage_shadow"
    elif shader_name.startswith("T1"):
        profile = "stage_single"
    else:
        profile = "stage_basic"

    if sampler_count > 1:
        if has_mod:
            roles[1] = "BaseB"
        elif has_blendmap:
            roles[1] = "BlendMaskAlpha"
        elif has_sm:
            roles[1] = "ShadowUV2" if has_uv2 else "ShadowOrControl"
        elif has_blend:
            roles[1] = "BlendControl"

    if has_blend and sampler_count > 2:
        roles[2] = "BaseB"
    if has_bump and sampler_count > 2:
        roles[3 if shader_name.startswith("U3") and sampler_count > 3 else 2] = "Normal"

    return profile, roles


def _read_emm_float_param(emm_info, param_name: str, default_value: float) -> float:
    if emm_info is None:
        return default_value
    for param in getattr(emm_info, "params", []) or []:
        if getattr(param, "name", "") != param_name:
            continue
        return to_float(getattr(param, "value", default_value), default_value)
    return default_value


def _get_alpha_blend_setup(emm_info) -> tuple[bool, float]:
    if emm_info is None:
        return False, 0.0

    alpha_blend_enabled = False
    alpha_blend_type_value: float | None = None
    has_alpha_blend_type_param = False

    for param in getattr(emm_info, "params", []) or []:
        param_name = str(getattr(param, "name", ""))
        param_name_lower = param_name.lower()
        param_value = getattr(param, "value", 0.0)

        if param_name_lower == "alphablend":
            alpha_blend_enabled = to_float(param_value, 0.0) == 1.0
        elif param_name_lower.startswith("alphablendtype"):
            has_alpha_blend_type_param = True
            if alpha_blend_type_value is None:
                alpha_blend_type_value = to_float(param_value, 0.0)

    return alpha_blend_enabled or has_alpha_blend_type_param, alpha_blend_type_value or 0.0


def apply_nsk_placeholder_material(
    mat: bpy.types.Material,
    sampler_defs,
    emb_main,
    image_from_sampler: Callable[
        [object, int, object, Callable[[str], None] | None], bpy.types.Image | None
    ],
    emm_info=None,
    has_uv2: bool = False,
    warn: Callable[[str], None] | None = None,
) -> None:
    if not mat:
        return
    mat.use_nodes = True
    if not mat.node_tree:
        return

    emm_shader = getattr(emm_info, "shader", "") if emm_info is not None else ""
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    links.clear()

    out_node = nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (760, 0)

    if not sampler_defs:
        return

    profile_name, slot_roles = _get_stage_shader_roles(
        emm_shader=emm_shader,
        sampler_count=len(sampler_defs),
        has_uv2=has_uv2,
    )
    use_alpha_blend, alpha_blend_type_value = _get_alpha_blend_setup(emm_info)

    texture_nodes: list[bpy.types.Node] = []
    for sampler_index, sampler in enumerate(sampler_defs):
        image = image_from_sampler(sampler_defs, sampler_index, emb_main, warn=warn)
        role_name = slot_roles[sampler_index] if sampler_index < len(slot_roles) else "Unknown"
        tex_index = int(sampler.texture_index)

        y_offset = -220 * sampler_index
        tex_node = nodes.new("ShaderNodeTexImage")
        tex_node.location = (-640, y_offset)
        tex_node.name = f"NSK_Sampler_{sampler_index:02d}"
        tex_node.label = f"S{sampler_index} [{role_name}] -> EMB[{tex_index}]"
        tex_node.image = image

        if image is not None:
            with contextlib.suppress(AttributeError, ValueError):
                image.colorspace_settings.name = "Non-Color" if role_name == "Normal" else "sRGB"
            with contextlib.suppress(AttributeError, ValueError):
                image.alpha_mode = "CHANNEL_PACKED"

        use_uv2_sampler = has_uv2 and (
            role_name in {"ShadowUV2", "BlendMaskAlpha"}
            or (role_name == "BaseB" and profile_name != "stage_blend_mod")
        )
        uv_group_name = "UV2Scale" if use_uv2_sampler else "UVScale"
        uv_node = _create_stage_group_node(
            nodes,
            uv_group_name,
            (-920, y_offset),
        )
        if uv_node is not None:
            set_group_input_value(uv_node, "U", float(getattr(sampler, "scale_u", 1.0)))
            set_group_input_value(uv_node, "V", float(getattr(sampler, "scale_v", 1.0)))
            uv_out = _get_group_socket(uv_node, "UV", output=True)
            if uv_out is not None:
                with contextlib.suppress(KeyError, RuntimeError, TypeError, ValueError):
                    links.new(uv_out, tex_node.inputs["Vector"])

        texture_nodes.append(tex_node)

    def _valid_texture_node(slot_index: int) -> bpy.types.Node | None:
        if slot_index < 0 or slot_index >= len(texture_nodes):
            return None
        node = texture_nodes[slot_index]
        if getattr(node, "image", None) is None:
            return None
        return node

    def _slot_output(slot_index: int, name: str) -> bpy.types.NodeSocket | None:
        node = _valid_texture_node(slot_index)
        return node.outputs.get(name) if node is not None else None

    def _find_slot_index_for_roles(*roles: str) -> int:
        return next((index for index, role in enumerate(slot_roles) if role in roles), -1)

    def _link_if(
        output_socket: bpy.types.NodeSocket | None,
        input_socket: bpy.types.NodeSocket | None,
    ) -> None:
        if output_socket is None or input_socket is None:
            return
        with contextlib.suppress(RuntimeError, TypeError, ValueError):
            links.new(output_socket, input_socket)

    def link_to(source, node, socket_name: str) -> None:
        _link_if(source, _get_group_socket(node, socket_name, output=False, allow_fallback=False))

    def group_out(node, *socket_names: str) -> bpy.types.NodeSocket | None:
        for socket_name in socket_names:
            socket = _get_group_socket(node, socket_name, output=True)
            if socket is not None:
                return socket
        return None

    def wire_bump(bump_group) -> bpy.types.NodeSocket | None:
        link_to(_slot_output(base_slot, "Color"), bump_group, "Tex0Col")
        link_to(_slot_output(base_slot, "Alpha"), bump_group, "Tex0Alp")
        link_to(_slot_output(normal_slot, "Color"), bump_group, "Tex2Col")
        set_spec(bump_group)
        return group_out(bump_group, "Color", "Result")

    def set_spec(node) -> None:
        for channel in "RGB":
            param = f"MatSpc{channel}"
            set_group_input_value(node, param, _read_emm_float_param(emm_info, param, 0.8))

    def mix_colors(factor) -> bpy.types.NodeSocket | None:
        mix_node = nodes.new("ShaderNodeMixRGB")
        mix_node.location = (-220, 80)
        mix_node.blend_type = "MIX"
        mix_node.inputs["Fac"].default_value = 0.5
        _link_if(factor, mix_node.inputs.get("Fac"))
        _link_if(_slot_output(base_slot, "Color"), mix_node.inputs.get("Color1"))
        _link_if(_slot_output(blend_slot, "Color"), mix_node.inputs.get("Color2"))
        return mix_node.outputs.get("Color")

    def _set_alpha_blend_material_settings() -> None:
        if hasattr(mat, "blend_method"):
            mat.blend_method = "BLEND"
        if hasattr(mat, "shadow_method"):
            mat.shadow_method = "HASHED"
        if hasattr(mat, "alpha_threshold"):
            mat.alpha_threshold = 0.5

    base_slot = _find_slot_index_for_roles("BaseA")
    if base_slot < 0:
        base_slot = 0
    blend_slot = _find_slot_index_for_roles("BaseB")
    control_slot = _find_slot_index_for_roles(
        "BlendControl",
        "BlendMaskAlpha",
        "ShadowUV2",
        "ShadowOrControl",
    )
    normal_slot = _find_slot_index_for_roles("Normal")

    surface_color = _slot_output(base_slot, "Color")
    skip_post_chain = False
    skip_multiply = False

    if profile_name == "stage_single":
        _set_alpha_blend_material_settings()

    match profile_name:
        case "stage_blend" | "stage_mod":
            if blend_slot < 0 and len(texture_nodes) > 1:
                blend_slot = 1
            blend_group = _create_stage_group_node(nodes, "BLEND", (-260, 80))
            if blend_group is not None and blend_slot >= 0:
                link_to(_slot_output(base_slot, "Color"), blend_group, "Tex0Col")
                link_to(_slot_output(blend_slot, "Color"), blend_group, "Tex2Col")
                surface_color = group_out(blend_group, "Result", "Color")
            elif blend_slot >= 0:
                surface_color = mix_colors(None)
        case "stage_blendmap":
            if blend_slot < 0 and len(texture_nodes) > 2:
                blend_slot = 2
            if control_slot < 0 and len(texture_nodes) > 1:
                control_slot = 1
            blendmap_group = _create_stage_group_node(nodes, "BLENDmap", (-260, 80))
            if blendmap_group is not None and blend_slot >= 0 and control_slot >= 0:
                link_to(_slot_output(base_slot, "Color"), blendmap_group, "Tex0Col")
                link_to(_slot_output(blend_slot, "Color"), blendmap_group, "Tex2Col")
                link_to(_slot_output(base_slot, "Alpha"), blendmap_group, "Tex0Alp")
                link_to(_slot_output(control_slot, "Alpha"), blendmap_group, "Tex1Alp")
                surface_color = group_out(blendmap_group, "Result", "Color")
            elif blend_slot >= 0 and control_slot >= 0:
                surface_color = mix_colors(_slot_output(control_slot, "Alpha"))
        case "stage_bump":
            if normal_slot < 0 and len(texture_nodes) > 2:
                normal_slot = 2
            bump_group = _create_stage_group_node(nodes, "BUMP", (-260, 80))
            if bump_group is not None:
                surface_color = wire_bump(bump_group)
        case "stage_bump_blend":
            if normal_slot < 0:
                if len(texture_nodes) > 3:
                    normal_slot = 3
                elif len(texture_nodes) > 2:
                    normal_slot = 2
            if blend_slot < 0 and len(texture_nodes) > 2:
                blend_slot = 2

            bump_output = None
            bump_group = _create_stage_group_node(nodes, "BUMP", (-420, 80))
            if bump_group is not None:
                bump_output = wire_bump(bump_group)

            surface_color = bump_output
            if bump_output is not None and blend_slot >= 0:
                blend_group = _create_stage_group_node(nodes, "BLEND", (-220, 80))
                if blend_group is not None:
                    link_to(bump_output, blend_group, "Tex0Col")
                    link_to(_slot_output(blend_slot, "Color"), blend_group, "Tex2Col")
                    surface_color = group_out(blend_group, "Result", "Color")
        case "stage_blend_mod":
            if blend_slot < 0 and len(texture_nodes) > 2:
                blend_slot = 2
            elif blend_slot < 0 and len(texture_nodes) > 1:
                blend_slot = 1

            blend_mod_group = _create_stage_group_node(nodes, "BLEND_MOD", (-260, 80))
            if blend_mod_group is not None and blend_slot >= 0:
                link_to(_slot_output(base_slot, "Color"), blend_mod_group, "Tex0Col")
                link_to(_slot_output(blend_slot, "Color"), blend_mod_group, "Tex2Col")
                link_to(_slot_output(blend_slot, "Alpha"), blend_mod_group, "Tex2Alp")
                set_spec(blend_mod_group)
                surface_color = group_out(blend_mod_group, "Result", "Color")
                skip_multiply = True
        case "stage_single":
            shadow_group = _create_stage_group_node(nodes, "ShadowCast", (-420, 80))
            shadow_output = _slot_output(base_slot, "Color")
            if shadow_group is not None:
                link_to(_slot_output(base_slot, "Color"), shadow_group, "MatInput")
                shadow_output = group_out(shadow_group, "Result", "Color")

            alpha_group = _create_stage_group_node(nodes, "AlphaBlend", (-220, 80))
            if alpha_group is not None:
                link_to(shadow_output, alpha_group, "Tex0Col")
                link_to(_slot_output(base_slot, "Alpha"), alpha_group, "Tex0Alp")
                set_group_input_value(alpha_group, "AlphaBlendType", alpha_blend_type_value)
                surface_color = group_out(alpha_group, "Shader", "Result", "Color")
                skip_post_chain = True

    if not skip_post_chain and (
        control_slot < 0
        and len(texture_nodes) > 1
        and profile_name != "stage_blend_mod"
        and ("_SM" in emm_shader.upper() or profile_name == "stage_shadow")
    ):
        control_slot = 1

    if (
        not skip_post_chain
        and not skip_multiply
        and control_slot >= 0
        and _valid_texture_node(control_slot) is not None
    ):
        multiply_group = _create_stage_group_node(nodes, "Multiply", (20, 80))
        if multiply_group is not None and surface_color is not None:
            link_to(surface_color, multiply_group, "MatInput")
            link_to(_slot_output(control_slot, "Color"), multiply_group, "Tex1Col")
            surface_color = group_out(multiply_group, "Result", "Color")

    if not skip_post_chain and (
        "_SM" in emm_shader.upper()
        or profile_name in {"stage_blend", "stage_blendmap", "stage_shadow"}
    ):
        shadow_group = _create_stage_group_node(nodes, "ShadowCast", (280, 80))
        if shadow_group is not None and surface_color is not None:
            link_to(surface_color, shadow_group, "MatInput")
            if control_slot >= 0:
                link_to(_slot_output(control_slot, "Color"), shadow_group, "Tex1Col")
            surface_color = group_out(shadow_group, "Result", "Color")

    if profile_name != "stage_single" and use_alpha_blend and surface_color is not None:
        alpha_group = _create_stage_group_node(nodes, "AlphaBlend", (540, 80))
        if alpha_group is not None:
            link_to(surface_color, alpha_group, "Tex0Col")
            link_to(_slot_output(base_slot, "Alpha"), alpha_group, "Tex0Alp")
            set_group_input_value(alpha_group, "AlphaBlendType", alpha_blend_type_value)
            surface_color = group_out(alpha_group, "Shader", "Result", "Color")
            _set_alpha_blend_material_settings()

    _link_if(surface_color, out_node.inputs.get("Surface"))
