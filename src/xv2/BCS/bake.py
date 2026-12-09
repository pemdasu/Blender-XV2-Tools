import bpy
import mathutils

from ...utils.blender_compat import set_custom_split_normals
from ..ESK.rig import is_rig_bone

IDENTITY = mathutils.Matrix.Identity(4)


def bake_body(context, arm_obj: bpy.types.Object) -> None:
    props = arm_obj.xv2_bcs
    if not props.use_body or not 0 <= props.active_body < len(props.bodies):
        raise ValueError("Turn on Body Scale and pick a body first")
    scales: dict[str, mathutils.Matrix] = {}
    for bone_scale in props.bodies[props.active_body].bone_scales:
        if bone_scale.bone_name in arm_obj.data.bones:
            scale = mathutils.Matrix.Diagonal(bone_scale.scale).to_4x4()
            scales[bone_scale.bone_name] = scales.get(bone_scale.bone_name, IDENTITY) @ scale
    main_rest = _new_rest(arm_obj, scales, {})
    plans = [(arm_obj, main_rest)]
    # SCD armatures copy the world transform of the bones they share with the character.
    for physics in bpy.data.objects:
        if physics.type == "ARMATURE" and physics.xv2_armature.scd_target == arm_obj:
            shared = {
                bone.name: main_rest[bone.name]
                for bone in physics.data.bones
                if bone.name in main_rest
            }
            plans.append((physics, _new_rest(physics, {}, shared)))
    props.use_body = False
    for obj, new_rest in plans:
        moves = {
            bone.name: new_rest[bone.name] @ bone.matrix_local.inverted() for bone in obj.data.bones
        }
        for mesh_obj in _skinned_meshes(obj):
            _bake_mesh(mesh_obj, obj, moves)
        _set_rest(context, obj, new_rest)


def _new_rest(arm_obj, scales, fixed) -> dict[str, mathutils.Matrix]:
    bones = arm_obj.data.bones
    deform_names = sorted((bone.name for bone in bones if not is_rig_bone(bone.name)), key=len)
    new: dict[str, mathutils.Matrix] = {}

    def world(bone) -> mathutils.Matrix:
        if bone.name in new:
            return new[bone.name]
        if bone.name in fixed:
            matrix = fixed[bone.name]
        elif is_rig_bone(bone.name):
            # Rig bones are built from a deform bone, like CTRL_IK_b_L_Foot from b_L_Foot, so they
            # move with it.
            source = next((name for name in reversed(deform_names) if name in bone.name), None)
            anchor = bones[source] if source else bone.parent
            while anchor and is_rig_bone(anchor.name):
                anchor = anchor.parent
            move = world(anchor) @ anchor.matrix_local.inverted() if anchor else IDENTITY
            matrix = move @ bone.matrix_local
        else:
            local = bone.matrix_local
            parent = IDENTITY
            if bone.parent:
                local = bone.parent.matrix_local.inverted() @ local
                parent = world(bone.parent)
            matrix = parent @ local @ scales.get(bone.name, IDENTITY)
        new[bone.name] = matrix
        return matrix

    for bone in bones:
        world(bone)
    return new


def _skinned_meshes(arm_obj) -> list[bpy.types.Object]:
    meshes = {}
    for obj in bpy.data.objects:
        if obj.type == "MESH" and any(
            modifier.type == "ARMATURE" and modifier.object == arm_obj for modifier in obj.modifiers
        ):
            # Objects that share mesh data must move it once.
            meshes.setdefault(obj.data.as_pointer(), obj)
    return list(meshes.values())


def _bake_mesh(obj, arm_obj, moves) -> None:
    mesh = obj.data
    to_armature = arm_obj.matrix_world.inverted() @ obj.matrix_world
    from_armature = to_armature.inverted()
    group_moves = {
        group.index: moves[group.name]
        for group in obj.vertex_groups
        if group.name in moves and arm_obj.data.bones[group.name].use_deform
    }
    vertex_moves = []
    for vertex in mesh.vertices:
        total = 0.0
        blend = mathutils.Matrix(((0.0,) * 4,) * 4)
        for element in vertex.groups:
            move = group_moves.get(element.group)
            if move is not None and element.weight > 0.0:
                blend += move * element.weight
                total += element.weight
        if total > 0.0:
            vertex_moves.append(from_armature @ (blend * (1.0 / total)) @ to_armature)
        else:
            vertex_moves.append(IDENTITY)

    normals = None
    if mesh.has_custom_normals:
        normals = [
            (
                vertex_moves[loop.vertex_index].to_3x3().inverted_safe().transposed()
                @ normal.vector
            ).normalized()
            for loop, normal in zip(mesh.loops, mesh.corner_normals, strict=True)
        ]
    for vertex, move in zip(mesh.vertices, vertex_moves, strict=True):
        vertex.co = move @ vertex.co
    if mesh.shape_keys:
        for key in mesh.shape_keys.key_blocks:
            for point, move in zip(key.data, vertex_moves, strict=True):
                point.co = move @ point.co
    if normals is not None:
        set_custom_split_normals(mesh, normals)
    mesh.update()

    # Export shrinks the mesh of tiny scale bones around these pivots, so they move with the bone.
    for item in obj.xv2_mesh.bind_bones:
        if item.name in moves:
            item.pivot = (
                from_armature @ moves[item.name] @ to_armature @ mathutils.Vector(item.pivot)
            )


def _set_rest(context, arm_obj, new_rest) -> None:
    hidden = arm_obj.hide_get()
    arm_obj.hide_set(False)
    context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    edit_bones = arm_obj.data.edit_bones
    # Parents first, so a connected child that moves the tail of its parent moves it last.
    for edit_bone in sorted(edit_bones, key=lambda bone: len(bone.parent_recursive)):
        location, rotation, _scale = new_rest[edit_bone.name].decompose()
        edit_bone.matrix = mathutils.Matrix.LocRotScale(location, rotation, None)
    bpy.ops.object.mode_set(mode="OBJECT")
    arm_obj.hide_set(hidden)
