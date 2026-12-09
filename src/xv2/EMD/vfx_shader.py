import bpy

from .material_sync import (
    COLOR_LAYER,
    EMB_SAMPLER_NODE,
    UV_MAP,
    UV_MAP_2,
    VFX_GROUP_NODE,
    VFX_SAMPLER1_NODE,
    VFX_UV_NODE,
)

VFX_TEMPLATE = "vfx_shader"
_SHADER_GROUP = "XV2_VFX_SHADER"
_UV_GROUP = "XV2_VFX_UV"

# Defaults match the values most game EMM files use for these shaders.
_SHADER_INPUTS = (
    ("EMB_COL", (1.0, 1.0, 1.0, 1.0)),
    ("EMB_A", 1.0),
    ("EMB1_COL", (1.0, 1.0, 1.0, 1.0)),
    ("EMB1_A", 1.0),
    ("VertexColor", (1.0, 1.0, 1.0, 1.0)),
    ("VertexAlpha", 1.0),
    ("UseTex1", 0.0),
    ("MatCol0R", 1.0),
    ("MatCol0G", 1.0),
    ("MatCol0B", 1.0),
    ("MatCol0A", 1.0),
    # MTN shaders only read MatCol1 alpha. The RGB sockets hold mat.ema data for export.
    ("MatCol1R", 1.0),
    ("MatCol1G", 1.0),
    ("MatCol1B", 1.0),
    ("MatCol1A", 1.0),
    ("MatCol2R", 0.0),
    ("MatCol2G", 0.0),
    ("MatCol2B", 0.0),
    ("MatCol3R", 0.0),
    ("MatCol3G", 0.0),
    ("MatCol3B", 0.0),
    ("VsFlag0", 1.0),
    ("VsFlag1", 0.0),
    ("VsFlag2", 0.0),
    ("IncidencePower", 1.0),
    ("IncidenceAlphaBias", 1.0),
    ("DissolveAlpha", 1.0),
    ("BlendType", 0.0),
)
_UV_INPUTS = (
    ("TexScrl0U", 0.0),
    ("TexScrl0V", 0.0),
    ("TexScrl1U", 0.0),
    ("TexScrl1V", 0.0),
    ("Tile0U", 1.0),
    ("Tile0V", 1.0),
    ("Tile1U", 1.0),
    ("Tile1V", 1.0),
    ("ScrollTime", 1.0),
)


class _Builder:
    def __init__(self, tree: bpy.types.NodeTree):
        self.tree = tree

    def node(self, node_type: str, **settings) -> bpy.types.Node:
        node = self.tree.nodes.new(node_type)
        for key, value in settings.items():
            setattr(node, key, value)
        return node

    def _feed(self, socket: bpy.types.NodeSocket, value) -> None:
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        else:
            socket.default_value = value

    def math(self, operation: str, a, b=0.0, clamp: bool = False) -> bpy.types.NodeSocket:
        node = self.node("ShaderNodeMath", operation=operation, use_clamp=clamp)
        self._feed(node.inputs[0], a)
        self._feed(node.inputs[1], b)
        return node.outputs[0]

    def vec(self, operation: str, a, b=(0.0, 0.0, 0.0)) -> bpy.types.NodeSocket:
        node = self.node("ShaderNodeVectorMath", operation=operation)
        self._feed(node.inputs[0], a)
        self._feed(node.inputs[1], b)
        return node.outputs[0]

    def scale(self, a, factor) -> bpy.types.NodeSocket:
        node = self.node("ShaderNodeVectorMath", operation="SCALE")
        self._feed(node.inputs[0], a)
        self._feed(node.inputs["Scale"], factor)
        return node.outputs[0]

    def lerp(self, a, b, factor) -> bpy.types.NodeSocket:
        return self.vec("ADD", a, self.scale(self.vec("SUBTRACT", b, a), factor))

    def lerp_float(self, a, b, factor) -> bpy.types.NodeSocket:
        return self.math("ADD", a, self.math("MULTIPLY", self.math("SUBTRACT", b, a), factor))

    def combine(self, x, y, z=0.0) -> bpy.types.NodeSocket:
        node = self.node("ShaderNodeCombineXYZ")
        for socket, value in zip(node.inputs, (x, y, z), strict=True):
            self._feed(socket, value)
        return node.outputs[0]

    def split(self, vector) -> bpy.types.NodeSocketVector:
        node = self.node("ShaderNodeSeparateXYZ")
        self._feed(node.inputs[0], vector)
        return node.outputs

    def shader(self, node_type: str, inputs: dict) -> bpy.types.NodeSocket:
        node = self.node(node_type)
        for name, value in inputs.items():
            self._feed(node.inputs[name], value)
        return node.outputs[0]

    def mix_shader(self, factor, a, b) -> bpy.types.NodeSocket:
        return self.shader("ShaderNodeMixShader", {0: factor, 1: a, 2: b})


def _new_group(name: str) -> tuple[bpy.types.NodeTree, bpy.types.Node, bpy.types.Node]:
    group = bpy.data.node_groups.new(name, "ShaderNodeTree")
    return group, group.nodes.new("NodeGroupInput"), group.nodes.new("NodeGroupOutput")


def _build_shader_group() -> bpy.types.NodeTree:
    group, gin, gout = _new_group(_SHADER_GROUP)
    for name, default in _SHADER_INPUTS:
        socket_type = "NodeSocketColor" if isinstance(default, tuple) else "NodeSocketFloat"
        group.interface.new_socket(
            name, in_out="INPUT", socket_type=socket_type
        ).default_value = default
    group.interface.new_socket("Shader", in_out="OUTPUT", socket_type="NodeSocketShader")
    inp = gin.outputs
    b = _Builder(group)

    tex = inp["EMB_COL"]
    vc = inp["VertexColor"]
    vc_r = b.split(vc)[0]
    mat_col0 = b.combine(inp["MatCol0R"], inp["MatCol0G"], inp["MatCol0B"])
    tinted = b.vec("MULTIPLY", vc, mat_col0)

    # VsFlag0 picks multiply (1) or add (0) for the vertex color tint.
    color_a = b.lerp(b.vec("ADD", tex, tinted), b.vec("MULTIPLY", tex, tinted), inp["VsFlag0"])
    # T2 shaders blend the second texture in with VsFlag2 the same way.
    tex1 = inp["EMB1_COL"]
    color_t2 = b.lerp(b.vec("ADD", color_a, tex1), b.vec("MULTIPLY", color_a, tex1), inp["VsFlag2"])
    color_a = b.lerp(color_a, color_t2, inp["UseTex1"])
    color_b = b.lerp(tex, color_a, vc_r)

    # Incidence uses the view-facing term c = |N.V|.
    layer_weight = b.node("ShaderNodeLayerWeight")
    facing = b.math("SUBTRACT", 1.0, layer_weight.outputs["Facing"])
    power = inp["IncidencePower"]
    k = b.math("SUBTRACT", b.math("MULTIPLY", facing, power), b.math("SUBTRACT", power, 1.0), True)
    col2 = b.combine(inp["MatCol2R"], inp["MatCol2G"], inp["MatCol2B"])
    col3 = b.combine(inp["MatCol3R"], inp["MatCol3G"], inp["MatCol3B"])
    incidence_color = b.lerp(col3, col2, k)
    incidence_alpha = b.math("POWER", b.math("ADD", facing, inp["IncidenceAlphaBias"], True), 8.0)
    rgb = b.lerp(
        b.vec("ADD", color_b, incidence_color),
        b.vec("MULTIPLY", color_b, incidence_color),
        inp["VsFlag1"],
    )

    alpha_a = b.lerp_float(1.0, inp["MatCol0A"], vc_r)
    tex1_alpha = b.lerp_float(1.0, inp["EMB1_A"], inp["UseTex1"])
    alpha = inp["EMB_A"]
    for factor in (
        alpha_a,
        inp["VertexAlpha"],
        inp["MatCol1A"],
        incidence_alpha,
        tex1_alpha,
        inp["DissolveAlpha"],
    ):
        alpha = b.math("MULTIPLY", alpha, factor)
    alpha = b.math("MINIMUM", b.math("MAXIMUM", alpha, 0.0), 1.0)

    transparent = b.shader("ShaderNodeBsdfTransparent", {})
    emission = b.shader("ShaderNodeEmission", {"Color": rgb})
    normal = b.mix_shader(alpha, transparent, emission)
    # Additive draws add rgb * alpha on top of the scene.
    additive = b.shader(
        "ShaderNodeAddShader",
        {0: transparent, 1: b.shader("ShaderNodeEmission", {"Color": b.scale(rgb, alpha)})},
    )
    # Blender shows subtractive draws as a darkening filter over the scene.
    subtractive = b.shader(
        "ShaderNodeBsdfTransparent",
        {"Color": b.vec("SUBTRACT", (1.0, 1.0, 1.0), b.scale(rgb, alpha))},
    )
    blend_type = inp["BlendType"]
    is_additive = b.math("COMPARE", blend_type, 1.0)
    is_subtractive = b.math("COMPARE", blend_type, 2.0)
    out = b.mix_shader(is_additive, normal, additive)
    out = b.mix_shader(is_subtractive, out, subtractive)
    group.links.new(out, gout.inputs["Shader"])
    return group


def _build_uv_group() -> bpy.types.NodeTree:
    group, gin, gout = _new_group(_UV_GROUP)
    for name in ("UV0", "UV1"):
        group.interface.new_socket(name, in_out="INPUT", socket_type="NodeSocketVector")
    for name, default in _UV_INPUTS:
        group.interface.new_socket(
            name, in_out="INPUT", socket_type="NodeSocketFloat"
        ).default_value = default
    for name in ("UV0", "UV1"):
        group.interface.new_socket(name, in_out="OUTPUT", socket_type="NodeSocketVector")
    inp = gin.outputs
    b = _Builder(group)
    time = inp["ScrollTime"]

    for slot in (0, 1):
        u, v, _ = b.split(inp[f"UV{slot}"])
        scroll_u = b.math("MULTIPLY", inp[f"TexScrl{slot}U"], time)
        scroll_v = b.math("MULTIPLY", inp[f"TexScrl{slot}V"], time)
        # Game UV = (u * tile + scroll, v * tile - scroll). Blender V is 1 - game V.
        out_u = b.math("ADD", b.math("MULTIPLY", u, inp[f"Tile{slot}U"]), scroll_u)
        game_v = b.math("SUBTRACT", 1.0, v)
        out_v = b.math(
            "ADD",
            b.math("SUBTRACT", 1.0, b.math("MULTIPLY", game_v, inp[f"Tile{slot}V"])),
            scroll_v,
        )
        group.links.new(b.combine(out_u, out_v), gout.inputs[f"UV{slot}"])
    return group


def build_vfx_material(mat: bpy.types.Material) -> None:
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    nodes, links = tree.nodes, tree.links

    uv_group = nodes.new("ShaderNodeGroup")
    uv_group.name = VFX_UV_NODE
    uv_group.node_tree = bpy.data.node_groups.get(_UV_GROUP) or _build_uv_group()
    uv_group.location = (-700, 0)
    for slot, uv_name in enumerate((UV_MAP, UV_MAP_2)):
        uv_map = nodes.new("ShaderNodeUVMap")
        uv_map.uv_map = uv_name
        uv_map.location = (-950, -200 * slot)
        links.new(uv_map.outputs["UV"], uv_group.inputs[f"UV{slot}"])

    shader = nodes.new("ShaderNodeGroup")
    shader.name = VFX_GROUP_NODE
    shader.node_tree = bpy.data.node_groups.get(_SHADER_GROUP) or _build_shader_group()
    shader.location = (0, 0)

    samplers = ((EMB_SAMPLER_NODE, "EMB"), (VFX_SAMPLER1_NODE, "EMB1"))
    for slot, (node_name, prefix) in enumerate(samplers):
        tex = nodes.new("ShaderNodeTexImage")
        tex.name = node_name
        tex.location = (-400, 150 - 300 * slot)
        links.new(uv_group.outputs[f"UV{slot}"], tex.inputs["Vector"])
        links.new(tex.outputs["Color"], shader.inputs[f"{prefix}_COL"])
        links.new(tex.outputs["Alpha"], shader.inputs[f"{prefix}_A"])

    vertex_color = nodes.new("ShaderNodeVertexColor")
    vertex_color.layer_name = COLOR_LAYER
    vertex_color.location = (-400, -500)
    links.new(vertex_color.outputs["Color"], shader.inputs["VertexColor"])
    links.new(vertex_color.outputs["Alpha"], shader.inputs["VertexAlpha"])

    output = nodes.new("ShaderNodeOutputMaterial")
    output.location = (300, 0)
    links.new(shader.outputs["Shader"], output.inputs["Surface"])
