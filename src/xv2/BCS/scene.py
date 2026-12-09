import math
from contextlib import contextmanager
from pathlib import Path

import bmesh
import bpy
import mathutils

from ...utils import game_cpk_dir
from ..CPK import extract_game_file, is_cpk_copy
from ..EMD.importer import import_emd
from ..ESK import link_scd_armatures
from .BCS import (
    PART_FIELDS,
    PHYSICS_FIELDS,
    SKELETONS,
    BCSFile,
    ColliderShape,
    PartType,
    eye_move_scale,
    main_esk,
    part_files,
    physics_files,
    read_bcs,
)

IMPORT_FILES = (".emd", ".esk", ".emm", ".emb", ".dyt.emb")
DATA_KINDS = ("meshes", "armatures", "materials", "images")
BODY_CONSTRAINT = "BCS_Body"
COLLIDER_CONSTRAINT = "BCS_Collider"
COLLIDER_FIELDS = ("bone_name", "collision_filter", "offset", "rotation", "size")
_loading = False


def bcs_armature(obj: bpy.types.Object | None) -> bpy.types.Object | None:
    while obj is not None and not (obj.type == "ARMATURE" and obj.xv2_bcs.bcs_path):
        obj = obj.parent
    return obj


def find_game_file(context, near_path: str, name: str, use_cpk: bool) -> str:
    chara_dir = Path(bpy.path.abspath(near_path)).parent
    for path in (chara_dir.parent / name.removeprefix("data/chara/"), chara_dir / Path(name).name):
        if path.is_file():
            return str(path)
    if use_cpk:
        return extract_game_file(game_cpk_dir(context), name, is_cpk_copy(near_path))
    return ""


@contextmanager
def _no_rebuild():
    global _loading
    _loading = True
    try:
        yield
    finally:
        _loading = False


def setup_character(
    context, arm_obj: bpy.types.Object, bcs_path: str, part_set: int, use_cpk: bool
) -> None:
    props = arm_obj.xv2_bcs
    with _no_rebuild():
        props.bcs_path = bcs_path
        props.part_set = part_set
        props.use_cpk = use_cpk
    reload_bcs(context, arm_obj)


def reload_bcs(context, arm_obj: bpy.types.Object) -> None:
    props = arm_obj.xv2_bcs
    bcs = read_bcs(bpy.path.abspath(props.bcs_path))
    if not bcs.part_sets:
        raise ValueError(f"{Path(props.bcs_path).name} has no part sets")
    _load_part_sets(props, bcs)
    _load_bodies_and_skeletons(arm_obj, bcs)
    with _no_rebuild():
        props.shown_part_set = -1
    select_part_set(context, arm_obj)
    # Parts can add bones, so this runs after them.
    apply_body(arm_obj)
    build_colliders(arm_obj)


def _load_part_sets(props, bcs: BCSFile) -> None:
    with _no_rebuild():
        props.part_sets.clear()
        # Empty part set slots are not in the list.
        for part_set in bcs.part_sets:
            item = props.part_sets.add()
            item.set_id = part_set.id
            for part_type, part in sorted(part_set.parts.items()):
                slot = item.parts.add()
                slot.part_type = part_type
                _copy_fields(part, slot, PART_FIELDS)
                for physics in part.physics_parts:
                    _copy_fields(physics, slot.physics_parts.add(), PHYSICS_FIELDS)


# A value with no part set goes to the next part set in the direction it changed, so each step
# skips empty slots.
def select_part_set(context, arm_obj: bpy.types.Object) -> None:
    props = arm_obj.xv2_bcs
    with _no_rebuild():
        if props.active_part_set is None and props.part_sets:
            ids = sorted(item.set_id for item in props.part_sets)
            later = [set_id for set_id in ids if set_id > props.part_set]
            earlier = [set_id for set_id in ids if set_id < props.part_set]
            if props.part_set > props.shown_part_set:
                props.part_set = later[0] if later else earlier[-1]
            else:
                props.part_set = earlier[-1] if earlier else later[0]
        props.shown_part_set = props.part_set
        parts = props.parts
        for slot in parts:
            # Like the game: a part is hidden when another part type has its HideFlags bit.
            slot.show = not any(
                other.hide_flags & (1 << slot.part_type)
                for other in parts
                if other.part_type != slot.part_type
            )
            if slot.part_type == PartType.FaceEye:
                arm_obj.xv2_armature.eye_move_scale = eye_move_scale(slot)
    rebuild_parts(context, arm_obj)


def add_part(context, arm_obj: bpy.types.Object, part_type: int) -> None:
    props = arm_obj.xv2_bcs
    parts = props.active_part_set.parts
    with _no_rebuild():
        slot = parts.add()
        slot.part_type = part_type
        # The BCS file name is the character code, like GOK.bcs.
        slot.chara_code = Path(props.bcs_path).stem.upper()
    # The part list is sorted by part type, like the file.
    index = sorted(item.part_type for item in parts).index(part_type)
    parts.move(len(parts) - 1, index)
    _shift_part_indices(arm_obj, index, 1)
    props.active_part = index
    rebuild_part(context, arm_obj, index)


def remove_part(arm_obj: bpy.types.Object, index: int) -> None:
    props = arm_obj.xv2_bcs
    _free_unused(_remove_part_objects(arm_obj, index))
    _shift_part_indices(arm_obj, index + 1, -1)
    props.active_part_set.parts.remove(index)
    props.active_part = min(props.active_part, len(props.parts) - 1)


def _load_bodies_and_skeletons(arm_obj: bpy.types.Object, bcs: BCSFile) -> None:
    props = arm_obj.xv2_bcs
    with _no_rebuild():
        props.bodies.clear()
        for body in bcs.bodies:
            item = props.bodies.add()
            item.body_id = body.id
            for bone_scale in body.bone_scales:
                _copy_fields(bone_scale, item.bone_scales.add(), ("bone_name", "scale"))
        props.active_body = min(props.active_body, max(len(props.bodies) - 1, 0))
        for number in SKELETONS:
            colliders = getattr(props, f"skeleton{number}")
            colliders.clear()
            for collider in getattr(bcs, f"skeleton{number}"):
                try:
                    shape = ColliderShape(collider.shape)
                except ValueError:
                    print(f"Warning: {collider.bone_name} has unknown shape {collider.shape}")
                    continue
                item = colliders.add()
                item.shape = shape.name.upper()
                _copy_fields(collider, item, COLLIDER_FIELDS)


def apply_body(arm_obj: bpy.types.Object) -> None:
    props = arm_obj.xv2_bcs
    for pose_bone in arm_obj.pose.bones:
        for constraint in list(pose_bone.constraints):
            if constraint.name.startswith(BODY_CONSTRAINT):
                pose_bone.constraints.remove(constraint)
    if not props.use_body or not 0 <= props.active_body < len(props.bodies):
        return
    for bone_scale in props.bodies[props.active_body].bone_scales:
        pose_bone = arm_obj.pose.bones.get(bone_scale.bone_name)
        if pose_bone is None:
            continue
        constraint = pose_bone.constraints.new("TRANSFORM")
        constraint.name = BODY_CONSTRAINT
        constraint.target = _body_target(arm_obj)
        constraint.owner_space = "LOCAL"
        constraint.map_to = "SCALE"
        constraint.mix_mode_scale = "MULTIPLY"
        for axis, value in zip("xyz", bone_scale.scale, strict=True):
            setattr(constraint, f"from_max_{axis}", 1.0)
            setattr(constraint, f"to_min_{axis}_scale", value)
            setattr(constraint, f"to_max_{axis}_scale", value)
        pose_bone.constraints.move(len(pose_bone.constraints) - 1, 0)


def _body_target(arm_obj: bpy.types.Object) -> bpy.types.Object:
    props = arm_obj.xv2_bcs
    if props.body_target is None or props.body_target.name not in bpy.data.objects:
        target = bpy.data.objects.new(f"{arm_obj.name} Body Target", None)
        arm_obj.users_collection[0].objects.link(target)
        target.hide_viewport = True
        target.hide_render = True
        props.body_target = target
    return props.body_target


def _collider_objects(arm_obj: bpy.types.Object) -> list[bpy.types.Object]:
    return [
        obj
        for obj in bpy.data.objects
        if obj.type == "MESH"
        and (constraint := obj.constraints.get(COLLIDER_CONSTRAINT))
        and constraint.target == arm_obj
    ]


def build_colliders(arm_obj: bpy.types.Object) -> None:
    old_meshes = set()
    for obj in _collider_objects(arm_obj):
        old_meshes.add(obj.data.as_pointer())
        bpy.data.objects.remove(obj, do_unlink=True)
    _free_unused(old_meshes)
    props = arm_obj.xv2_bcs
    for number in SKELETONS:
        if not getattr(props, f"show_skeleton{number}"):
            continue
        for collider in getattr(props, f"skeleton{number}"):
            if collider.bone_name in arm_obj.pose.bones:
                _new_collider(arm_obj, number, collider)


def _new_collider(arm_obj: bpy.types.Object, number: int, collider) -> None:
    mesh = bpy.data.meshes.new(f"BCS{number} {collider.bone_name}")
    bm = _collider_mesh(collider.shape, collider.size)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(mesh.name, mesh)
    arm_obj.users_collection[0].objects.link(obj)
    obj.display_type = "WIRE"
    obj.hide_render = True
    obj.hide_select = True
    rotation = mathutils.Euler(collider.rotation, "XYZ").to_matrix().to_4x4()
    obj.matrix_basis = mathutils.Matrix.Translation(collider.offset) @ rotation
    constraint = obj.constraints.new("CHILD_OF")
    constraint.name = COLLIDER_CONSTRAINT
    constraint.target = arm_obj
    constraint.subtarget = collider.bone_name
    constraint.set_inverse_pending = False


def _collider_mesh(shape: str, size) -> bmesh.types.BMesh:
    radius, length = size[0], size[1]
    bm = bmesh.new()
    if shape == "BOX":
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=(size[0], size[2], size[1]), verts=bm.verts)
    elif shape == "CYLINDER":
        bmesh.ops.create_cone(
            bm, cap_ends=True, segments=8, radius1=radius, radius2=radius, depth=length
        )
    else:
        bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=9, radius=radius)
        if shape == "CAPSULE":
            for vert in bm.verts:
                vert.co.z += length / 2 if vert.co.z > 0 else -length / 2
    bmesh.ops.rotate(bm, matrix=mathutils.Matrix.Rotation(-math.pi / 2, 3, "X"), verts=bm.verts)
    return bm


def _copy_fields(source, target, names) -> None:
    for name in names:
        setattr(target, name, getattr(source, name))


def rebuild_parts(context, arm_obj: bpy.types.Object) -> None:
    count = len(arm_obj.xv2_bcs.parts)
    stale = {_part_index(obj) for obj in arm_obj.children_recursive} - set(range(-1, count))
    for index in stale:
        _free_unused(_remove_part_objects(arm_obj, index))
    for index in range(count):
        rebuild_part(context, arm_obj, index)


def rebuild_part(context, arm_obj: bpy.types.Object, index: int) -> None:
    props = arm_obj.xv2_bcs
    slot = props.parts[index]
    was_posing = context.mode == "POSE"
    if context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    _free_unused(_remove_part_objects(arm_obj, index))
    before = _data_pointers()
    if slot.show:
        files = part_files(slot)
        if files:
            files[".esk"] = main_esk(Path(props.bcs_path).stem.upper())
            _import(context, arm_obj, index, files, slot.texture, arm_obj)
        for physics in slot.physics_parts:
            files = physics_files(physics, slot)
            physics_arm = _import(context, arm_obj, index, files, physics.texture, None)
            if physics_arm not in (None, arm_obj):
                link_scd_armatures(physics_arm, arm_obj)
    _free_unused(_data_pointers() - before)
    for obj in context.selected_objects:
        obj.select_set(False)
    context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)
    if was_posing:
        bpy.ops.object.mode_set(mode="POSE")


def _import(context, arm_obj, index: int, files: dict[str, str], dyt_entry: int, shared_armature):
    props = arm_obj.xv2_bcs
    local = {
        ext: find_game_file(context, props.bcs_path, files[ext], props.use_cpk)
        if ext in files
        else ""
        for ext in IMPORT_FILES
    }
    if not local[".emd"]:
        print(f"Warning: {files.get('.emd', 'a part model')} was not found")
        return None
    before = set(bpy.data.objects)
    arm, _ = import_emd(
        local[".emd"],
        local[".esk"],
        import_normals=True,
        merge_by_distance=props.auto_merge_by_distance,
        merge_distance=props.merge_distance,
        tris_to_quads=props.tris_to_quads,
        split_submeshes=False,
        reuse_materials=props.reuse_materials,
        shared_armature=shared_armature,
        return_armature=True,
        emb_override=local[".emb"],
        emm_override=local[".emm"],
        dyt_override=local[".dyt.emb"],
        dyt_entry_index=dyt_entry,
    )
    for obj in set(bpy.data.objects) - before:
        _set_part_index(obj, index)
    return arm


def _part_index(obj: bpy.types.Object) -> int:
    if obj.type == "MESH":
        return obj.xv2_mesh.bcs_part
    if obj.type == "ARMATURE":
        return obj.xv2_armature.bcs_part
    return -1


def _set_part_index(obj: bpy.types.Object, index: int) -> None:
    if obj.type == "MESH":
        obj.xv2_mesh.bcs_part = index
    elif obj.type == "ARMATURE":
        obj.xv2_armature.bcs_part = index


def _shift_part_indices(arm_obj: bpy.types.Object, start: int, delta: int) -> None:
    for obj in arm_obj.children_recursive:
        index = _part_index(obj)
        if index >= start:
            _set_part_index(obj, index + delta)


def _remove_part_objects(arm_obj: bpy.types.Object, index: int) -> set[int]:
    doomed = [obj for obj in arm_obj.children_recursive if _part_index(obj) == index]
    old_data = set()
    for obj in doomed:
        old_data.add(obj.data.as_pointer())
        for material in (slot.material for slot in obj.material_slots if slot.material):
            old_data.add(material.as_pointer())
            if material.node_tree:
                old_data.update(
                    node.image.as_pointer()
                    for node in material.node_tree.nodes
                    if node.type == "TEX_IMAGE" and node.image
                )
        bpy.data.objects.remove(obj, do_unlink=True)
    return old_data


def _data_pointers() -> set[int]:
    return {block.as_pointer() for kind in DATA_KINDS for block in getattr(bpy.data, kind)}


def _free_unused(pointers: set[int]) -> None:
    for kind in DATA_KINDS:
        blocks = getattr(bpy.data, kind)
        for block in [block for block in blocks if block.as_pointer() in pointers]:
            if block.users == 0:
                blocks.remove(block)
