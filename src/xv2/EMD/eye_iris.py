import bpy

from .material_sync import EMB_SAMPLER_NODE, new_scripted_driver

EYE_IRIS_NODE = "XV2_EYE_IRIS_UV"
_IRIS_BONES = {"eye_l": "f_L_EyeIris", "eye_r": "f_R_EyeIris"}
# The game scrolls the eye texture by -10 * iris bone X/Y. The rig turns the iris instead, so a
# turn counts as the iris moving on an eye of this radius (90 degrees gives the BAC max of 0.15).
IRIS_RADIUS = 0.015


def _add_driver(socket, index: int, arm_obj: bpy.types.Object, bone: str, expression: str):
    driver = new_scripted_driver(socket, "default_value", index)
    for name in ("loc_x", "rot_y") if index == 0 else ("loc_y", "rot_x"):
        variable = driver.variables.new()
        variable.name = name
        variable.type = "TRANSFORMS"
        target = variable.targets[0]
        target.id = arm_obj
        target.bone_target = bone
        target.transform_type = name.upper()
        # Local space includes the rig constraints that aim the iris.
        target.transform_space = "LOCAL_SPACE"
    driver.expression = expression


def _iris_bone(material_name: str) -> str | None:
    # The game moves eye_L and its variants like eye_L_sub. eye_lash is not one of them.
    name = material_name.lower().split(".")[0]
    for prefix, bone in _IRIS_BONES.items():
        if name == prefix or name.startswith(f"{prefix}_"):
            return bone
    return None


def add_iris_drivers(mat: bpy.types.Material, arm_obj: bpy.types.Object | None) -> None:
    bone = _iris_bone(mat.name)
    if arm_obj is None or bone is None or bone not in arm_obj.data.bones or not mat.node_tree:
        return
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    sampler = nodes.get(EMB_SAMPLER_NODE)
    if sampler is None:
        return
    mapping = nodes.get(EYE_IRIS_NODE)
    if mapping is None:
        vector_links = sampler.inputs["Vector"].links
        if vector_links:
            uv = vector_links[0].from_socket
        else:
            uv_map = nodes.new("ShaderNodeUVMap")
            uv_map.location = sampler.location.x - 400, sampler.location.y
            uv = uv_map.outputs["UV"]
        mapping = nodes.new("ShaderNodeMapping")
        mapping.name = mapping.label = EYE_IRIS_NODE
        mapping.location = sampler.location.x - 200, sampler.location.y
        links.new(uv, mapping.inputs["Vector"])
        links.new(mapping.outputs["Vector"], sampler.inputs["Vector"])
    # Game UV = (u + scroll_u, v - scroll_v). Import flips V, so both offsets add in Blender. The
    # iris looks down -Z, so a turn about Y moves it along -X.
    location = mapping.inputs["Location"]
    _add_driver(location, 0, arm_obj, bone, f"-10 * (loc_x - {IRIS_RADIUS} * sin(rot_y))")
    _add_driver(location, 1, arm_obj, bone, f"-10 * (loc_y + {IRIS_RADIUS} * sin(rot_x))")
