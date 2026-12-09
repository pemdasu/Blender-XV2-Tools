import bpy

OUTLINE_GROUP = "XV2 Outline"
OUTLINE_NODE = "XV2_OUTLINE"
FACING_AOV = "xv2_facing"
# Game outline: alpha = clamp(smoothstep(10 * |dN|^2 - 1.5) * 9 * facing^3 / 0.7)^10,
# with facing = 1 - N.V and normals sampled 1.5 pixels apart at 4K.
SAMPLE_DISTANCE = 1.5 / 2160
EDGE_SCALE = 10.0
EDGE_OFFSET = 1.5
LINE_STRENGTH = 9.0 / 0.7
LINE_SHARPNESS = 10.0
# Blender 5.0 replaced these compositor nodes with the shared Math and Mix nodes.
_OLD_NODES = hasattr(bpy.types, "CompositorNodeMath")


class _Group:
    def __init__(self, tree: bpy.types.NodeTree):
        self.tree = tree
        self.pixels = None

    def math(self, operation: str, a, b, clamp: bool = False) -> bpy.types.NodeSocket:
        node = self.tree.nodes.new("CompositorNodeMath" if _OLD_NODES else "ShaderNodeMath")
        node.operation = operation
        node.use_clamp = clamp
        self._feed(node.inputs[0], a)
        self._feed(node.inputs[1], b)
        return node.outputs[0]

    def mix(self, blend_type: str, a, b, factor=1.0) -> bpy.types.NodeSocket:
        if _OLD_NODES:
            node = self.tree.nodes.new("CompositorNodeMixRGB")
            factor_in, a_in, b_in, out = node.inputs[0], node.inputs[1], node.inputs[2], 0
        else:
            node = self.tree.nodes.new("ShaderNodeMix")
            node.data_type = "RGBA"
            factor_in, a_in, b_in, out = node.inputs[0], node.inputs[6], node.inputs[7], 2
        node.blend_type = blend_type
        self._feed(factor_in, factor)
        self._feed(a_in, a)
        self._feed(b_in, b)
        return node.outputs[out]

    def translate(self, image, x: int, y: int) -> bpy.types.NodeSocket:
        node = self.tree.nodes.new("CompositorNodeTranslate")
        self._feed(node.inputs["Image"], image)
        if _OLD_NODES:
            # Relative offsets are fractions of width and height. The game frame is 16:9.
            node.use_relative = True
            node.interpolation = "Bilinear"
            self._feed(node.inputs["X"], x * SAMPLE_DISTANCE * 9 / 16)
            self._feed(node.inputs["Y"], y * SAMPLE_DISTANCE)
            return node.outputs[0]
        if self.pixels is None:
            pixels = self.tree.nodes.new("CompositorNodeRelativeToPixel")
            pixels.reference_dimension = "Y"
            pixels.inputs[1].default_value = SAMPLE_DISTANCE
            self._feed(pixels.inputs["Image"], image)
            self.pixels = pixels.outputs[0]
        self._feed(node.inputs["X"], self.math("MULTIPLY", self.pixels, x))
        self._feed(node.inputs["Y"], self.math("MULTIPLY", self.pixels, y))
        return node.outputs[0]

    def channel_sum(self, color) -> bpy.types.NodeSocket:
        split = self.tree.nodes.new("CompositorNodeSeparateColor")
        self._feed(split.inputs[0], color)
        total = self.math("ADD", split.outputs[0], split.outputs[1])
        return self.math("ADD", total, split.outputs[2])

    def _feed(self, socket, value) -> None:
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        else:
            socket.default_value = value


def _build_group() -> bpy.types.NodeTree:
    tree = bpy.data.node_groups.new(OUTLINE_GROUP, "CompositorNodeTree")
    tree.interface.new_socket("Image", in_out="INPUT", socket_type="NodeSocketColor")
    tree.interface.new_socket("Normal", in_out="INPUT", socket_type="NodeSocketColor")
    tree.interface.new_socket("Facing", in_out="INPUT", socket_type="NodeSocketFloat")
    tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    inputs = tree.nodes.new("NodeGroupInput").outputs
    image, normal, facing = inputs[0], inputs[1], inputs[2]
    group = _Group(tree)

    # |dN|^2 does not change with the camera, so the world space normal pass works.
    edge = None
    for (ax, ay), (bx, by) in (((1, 1), (-1, -1)), ((-1, 1), (1, -1))):
        diff = group.mix(
            "SUBTRACT", group.translate(normal, ax, ay), group.translate(normal, bx, by)
        )
        square = group.mix("MULTIPLY", diff, diff)
        edge = square if edge is None else group.mix("ADD", edge, square)
    step = group.math("MULTIPLY", group.channel_sum(edge), EDGE_SCALE)
    step = group.math("SUBTRACT", step, EDGE_OFFSET, clamp=True)
    smooth = group.math(
        "MULTIPLY",
        group.math("MULTIPLY", step, step),
        group.math("ADD", group.math("MULTIPLY", step, -2.0), 3.0),
    )
    # The facing AOV is 0 on the background, so the line stays on the mesh side.
    weight = group.math("POWER", group.math("MINIMUM", facing, 1.0), 3.0)
    line = group.math("MULTIPLY", smooth, weight)
    line = group.math("MULTIPLY", line, LINE_STRENGTH, clamp=True)
    line = group.math("POWER", line, LINE_SHARPNESS)

    result = group.mix("MIX", image, (0.0, 0.0, 0.0, 1.0), line)
    tree.links.new(result, tree.nodes.new("NodeGroupOutput").inputs[0])
    return tree


def _scene_tree(scene: bpy.types.Scene) -> bpy.types.NodeTree:
    if not hasattr(scene, "compositing_node_group"):
        scene.use_nodes = True
        return scene.node_tree
    if scene.compositing_node_group is None:
        tree = bpy.data.node_groups.new("Compositor", "CompositorNodeTree")
        tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        layers = tree.nodes.new("CompositorNodeRLayers")
        tree.links.new(layers.outputs["Image"], tree.nodes.new("NodeGroupOutput").inputs[0])
        scene.compositing_node_group = tree
    return scene.compositing_node_group


def _output_node(tree: bpy.types.NodeTree) -> bpy.types.Node | None:
    output_type = "COMPOSITE" if hasattr(bpy.types, "CompositorNodeComposite") else "GROUP_OUTPUT"
    return next((node for node in tree.nodes if node.type == output_type), None)


def _add_outline(scene: bpy.types.Scene, view_layer: bpy.types.ViewLayer) -> None:
    view_layer.use_pass_normal = True
    if FACING_AOV not in view_layer.aovs:
        aov = view_layer.aovs.add()
        aov.name = FACING_AOV
        aov.type = "VALUE"
    tree = _scene_tree(scene)
    output = _output_node(tree)
    if output is None or tree.nodes.get(OUTLINE_NODE) is not None:
        return
    layers = next((node for node in tree.nodes if node.type == "R_LAYERS"), None)
    layers = layers or tree.nodes.new("CompositorNodeRLayers")
    links = output.inputs[0].links
    source = links[0].from_socket if links else layers.outputs["Image"]
    node = tree.nodes.new("CompositorNodeGroup")
    node.name = node.label = OUTLINE_NODE
    old_group = bpy.data.node_groups.get(OUTLINE_GROUP)
    if old_group is not None:
        bpy.data.node_groups.remove(old_group)
    node.node_tree = _build_group()
    node.location = output.location.x - 200, output.location.y
    tree.links.new(source, node.inputs[0])
    tree.links.new(layers.outputs["Normal"], node.inputs[1])
    tree.links.new(layers.outputs[FACING_AOV], node.inputs[2])
    tree.links.new(node.outputs[0], output.inputs[0])


def _remove_outline(scene: bpy.types.Scene) -> None:
    tree = (
        scene.compositing_node_group
        if hasattr(scene, "compositing_node_group")
        else scene.node_tree
    )
    node = tree.nodes.get(OUTLINE_NODE) if tree else None
    if node is None:
        return
    source = node.inputs[0].links[0].from_socket if node.inputs[0].links else None
    targets = [link.to_socket for link in node.outputs[0].links]
    tree.nodes.remove(node)
    if source is not None:
        for socket in targets:
            tree.links.new(source, socket)


def update_outline(scene, context) -> None:
    if scene.xv2_outline:
        _add_outline(scene, context.view_layer)
    else:
        _remove_outline(scene)
    # The viewport only runs the compositor when the shading setting asks for it.
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.shading.use_compositor = (
                    "ALWAYS" if scene.xv2_outline else "DISABLED"
                )


OUTLINE_PROPERTY = bpy.props.BoolProperty(
    name="Game Outline",
    description=(
        "Draw the game's black character outline with the compositor and the EEVEE normal "
        "pass. Blender 4.2 shows it only in final renders"
    ),
    default=False,
    update=update_outline,
)


class VIEW3D_PT_xv2_display(bpy.types.Panel):
    bl_label = "XV2 Display"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "XV2"

    def draw(self, context):
        self.layout.prop(context.scene, "xv2_outline")
