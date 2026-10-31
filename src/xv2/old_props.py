"""Copy custom properties from .blend files saved by add-on 1.2.1 and older into the typed
properties, then delete the old keys.

This module exists so that old scenes still export the same values. If you append or link
data from an old file later, the next file load moves it. Delete this module when files saved
with 1.2.1 or older no longer need to load.
"""

import json

import bpy
from bpy.app.handlers import persistent

from .EMD.material_sync import sync_paused
from .props import to_s32

ARMATURE_KEYS = {
    "esk_source_path": ("esk_template_path", str),
    "esk_version": ("esk_version", int),
    "esk_i10": ("esk_i10", int),
    "esk_i12": ("esk_i12", to_s32),
    "esk_i24": ("esk_i24", to_s32),
    "esk_skeleton_flag": ("skeleton_flag", int),
    "esk_skeleton_id": ("skeleton_id", str),
    "esk_root_name_original": ("nsk_root_name", str),
    "nsk_source_name": ("nsk_name", str),
    "ean_source": ("ean_template_path", str),
    "ean_i08": ("ean_version", to_s32),
    "ean_i17": ("ean_i17", int),
    "emo_version": ("emo_version", to_s32),
    "emo_i24": ("emo_i24", to_s32),
    "ema_version": ("ema_version", to_s32),
    "ema_i20": ("ema_i20", to_s32),
    "ema_i24": ("ema_i24", to_s32),
    "ema_i28": ("ema_i28", to_s32),
}

MAP_KEYS = {
    "fmp_source_path": ("source_path", str),
    "fmp_version": ("version", to_s32),
    "fmp_i08": ("i_08", to_s32),
    "fmp_i12": ("i_12", to_s32),
    "fmp_object_index": ("object_index", int),
    "fmp_object_name": ("object_name", str),
    "fmp_i_04": ("object_i04", int),
    "fmp_flags": ("flags", int),
    "fmp_instance_index": ("instance_index", int),
    "fmp_initial_entity_index": ("initial_entity_index", int),
    "fmp_f_32": ("f_32", float),
    "fmp_instance_data_json": ("instance_data_json", str),
    "fmp_entity_index": ("entity_index", int),
    "fmp_entity_i04": ("entity_i04", to_s32),
    "fmp_visual_name": ("visual_name", str),
    "fmp_visual_i04": ("visual_i04", to_s32),
    "fmp_visual_i24": ("visual_i24", to_s32),
    "fmp_visual_i28": ("visual_i28", to_s32),
    "fmp_visual_i36": ("visual_i36", to_s32),
    "fmp_visual_f40": ("visual_f40", float),
    "fmp_visual_f44": ("visual_f44", float),
    "fmp_emb_file": ("emb_file", str),
    "fmp_ema_file": ("ema_file", str),
    "fmp_lod_index": ("lod_index", int),
    "fmp_nsk_file": ("nsk_file", str),
    "fmp_emm_file": ("emm_file", str),
    "fmp_lod_distance": ("lod_distance", float),
    "fmp_collider_index": ("collider_index", int),
    "fmp_collider_i20": ("collider_i20", int),
    "fmp_collider_i22": ("collider_i22", int),
    "fmp_collider_f24": ("collider_f24", float),
    "fmp_collider_f28": ("collider_f28", float),
    "fmp_collider_action_offset": ("action_offset", to_s32),
    "fmp_collision_type": ("collision_type", int),
}

MAP_ROLE_KEYS = (
    ("fmp_source_path", "MAP"),
    ("fmp_object_index", "OBJECT"),
    ("fmp_entity_index", "ENTITY"),
    ("fmp_collider_index", "COLLIDER"),
    ("fmp_collision_mesh", "COLLISION_MESH"),
)

SUBPART_INT_FIELDS = ("i_00", "i_02", "i_04", "i_06", "i_08")
SUBPART_FLOAT_FIELDS = (
    "mass",
    "f_16",
    "f_20",
    "f_24",
    "f_28",
    "f_32",
    "f_36",
    "f_40",
    "f_44",
    "f_48",
    "f_52",
)

IMAGE_KEYS = {
    "emb_source": ("emb_path", str),
    "emb_source_token": ("source_token", str),
    "emb_entry_index": ("entry_index", int),
    "emb_entry_name": ("entry_name", str),
}

MATERIAL_KEYS = {
    "emd_vertex_flags": ("vertex_flags", int),
    "emm_name": ("emm_name", str),
    "emm_shader": ("emm_shader", str),
    "_xv2_shader_template_name": ("shader_template", str),
}

# Old keys that nothing reads any more.
UNUSED_KEYS = (
    "ema_source_path",
    "emo_source_path",
    "emb_source_norm",
    "emd_bone_palette",
    "emd_texture_sampler_defs",
    "fmp_collision_type_original",
    "nsk_placeholder_profile",
    "nsk_source_shader_name",
    "nsk_placeholder_has_uv2",
    "_xv2_shader_template",
)
OBJECT_UNUSED_KEYS = (
    *UNUSED_KEYS,
    "ean_source",
    "emd_texture_samplers_index",
    "fmp_collision_mesh",
)


def _plain(value):
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if hasattr(value, "to_list"):
        return value.to_list()
    if isinstance(value, list):
        return [_plain(item) for item in value]
    return value


def _take(owner, key: str, default=None):
    # Copy the value out first: a deleted ID property frees what its wrapper points to.
    if key not in owner:
        return default
    value = _plain(owner[key])
    del owner[key]
    return value


def _copy_keys(owner, props, keys: dict) -> None:
    for old_key, (attr, convert) in keys.items():
        if old_key in owner:
            setattr(props, attr, convert(_take(owner, old_key)))


def _delete_keys(owner, keys) -> None:
    for key in list(owner.keys()):
        if key in keys or key.startswith(("emd_texture_sampler_def_", "emm_param_")):
            del owner[key]


def _move_armature(obj: bpy.types.Object) -> None:
    props = obj.xv2_armature
    if "esk_skeleton_flag" not in obj and "ean_source" in obj:
        # Old ESK export wrote flag 0 for armatures that came from an EAN file.
        props.skeleton_flag = 0
    _copy_keys(obj, props, ARMATURE_KEYS)
    target_name = _take(obj, "xv2_scd_target_armature")
    if target_name:
        target = bpy.data.objects.get(str(target_name))
        if target is not None and target.type == "ARMATURE":
            props.scd_target = target

    _copy_keys(
        obj.data,
        props,
        {"xv2SourceRootName": ("root_name", str), "xv2SourceRootMatrix": ("root_matrix", list)},
    )


def _move_subpart(obj: bpy.types.Object, prefix: str, subpart) -> None:
    if f"{prefix}_i_00" not in obj:
        return
    subpart.enabled = True
    for field in SUBPART_INT_FIELDS:
        setattr(subpart, field, int(_take(obj, f"{prefix}_{field}", 0)))
    for field in SUBPART_FLOAT_FIELDS:
        setattr(subpart, field, float(_take(obj, f"{prefix}_{field}", 0.0)))
    subpart.width = [float(_take(obj, f"{prefix}_width_{axis}", 0.0)) for axis in "xyz"]
    subpart.quaternion = [
        float(_take(obj, f"{prefix}_quat_{axis}", 1.0 if axis == "w" else 0.0)) for axis in "xyzw"
    ]


def _move_map(obj: bpy.types.Object) -> None:
    props = obj.xv2_map
    role = next((role for key, role in MAP_ROLE_KEYS if key in obj), None)
    if role is None:
        return
    props.role = role
    if any(f"fmp_i96_{index}" in obj for index in range(4)):
        props.i_96 = [to_s32(_take(obj, f"fmp_i96_{index}", 0)) for index in range(4)]
    props.has_visual = "fmp_visual_name" in obj
    _copy_keys(obj, props, MAP_KEYS)

    if "fmp_lods_json" in obj:
        props.lods.clear()
        for lod in json.loads(_take(obj, "fmp_lods_json")):
            item = props.lods.add()
            item.index = int(lod["index"])
            item.distance = float(lod["distance"])
            item.nsk_file = str(lod["nsk_file"])
            item.emm_file = str(lod["emm_file"])
    if "fmp_collider_havok_params_json" in obj:
        props.havok_params.clear()
        for param in json.loads(_take(obj, "fmp_collider_havok_params_json")):
            item = props.havok_params.add()
            item.param1 = int(param["param1"])
            item.param2 = int(param["param2"])
    _move_subpart(obj, "fmp_collider_subpart1", props.subpart1)
    _move_subpart(obj, "fmp_collider_subpart2", props.subpart2)


def _move_object_samplers(obj: bpy.types.Object) -> None:
    # Old EMD export used the object samplers when the material had none.
    old_samplers = _take(obj, "emd_texture_samplers")
    if not old_samplers or obj.type != "MESH":
        return
    for mat in obj.data.materials:
        if mat is None or len(mat.emd_texture_samplers):
            continue
        for old in old_samplers:
            item = mat.emd_texture_samplers.add()
            item.flag0 = int(old.get("flag0", 0))
            item.texture_index = int(old.get("texture_index", 0))
            item.address_mode_u = str(int(old.get("address_mode_u", 0)))
            item.address_mode_v = str(int(old.get("address_mode_v", 0)))
            item.filtering_min = str(int(old.get("filtering_min", 2)))
            item.filtering_mag = str(int(old.get("filtering_mag", 2)))
            item.scale_u = float(old.get("scale_u", 1.0))
            item.scale_v = float(old.get("scale_v", 1.0))


def _move_mesh(obj: bpy.types.Object) -> None:
    _copy_keys(obj, obj.xv2_mesh, {"emd_file_version": ("emd_version", to_s32)})
    names = _take(obj, "xv2_bind_bones")
    data = _take(obj, "xv2_bind_data")
    if names and data:
        bind_bones = obj.xv2_mesh.bind_bones
        bind_bones.clear()
        for index, name in enumerate(names):
            pivot_x, pivot_y, pivot_z, scale = data[index * 4 : index * 4 + 4]
            item = bind_bones.add()
            item.name = str(name)
            item.pivot = (pivot_x, pivot_y, pivot_z)
            item.scale = scale


def _move_material(mat: bpy.types.Material) -> None:
    props = mat.xv2_material
    _copy_keys(mat, props, MATERIAL_KEYS)
    old_params = _take(mat, "emm_params")
    if old_params:
        props.emm_params.clear()
        for old in old_params:
            name = str(old["name"])
            item = props.emm_params.add()
            item.name = name
            item.type = int(old["type"])
            # The emm_param_<name> key was the editable copy, so it wins.
            item.value = str(mat.get(f"emm_param_{name}", old["value"]))


def move_old_props() -> None:
    with sync_paused():
        # Most IDs have no custom properties, so skip them before the key checks.
        for obj in bpy.data.objects:
            if obj.type == "ARMATURE" and (obj.keys() or obj.data.keys()):
                _move_armature(obj)
            if not obj.keys():
                continue
            _move_map(obj)
            _move_object_samplers(obj)
            _move_mesh(obj)
            _delete_keys(obj, OBJECT_UNUSED_KEYS)
        for mat in bpy.data.materials:
            if mat.keys():
                _move_material(mat)
                _delete_keys(mat, UNUSED_KEYS)
        for action in bpy.data.actions:
            if action.keys():
                _copy_keys(action, action.xv2_action, {"ean_index": ("ean_index", int)})
        for image in bpy.data.images:
            if not image.keys():
                continue
            _copy_keys(image, image.xv2_image, IMAGE_KEYS)
            _delete_keys(image, UNUSED_KEYS)
        for scene in bpy.data.scenes:
            _take(scene, "xv2_scd_link")


@persistent
def move_old_props_on_load(_filepath=None) -> None:
    move_old_props()


def register_old_props_handler() -> None:
    bpy.app.handlers.load_post.append(move_old_props_on_load)
    # bpy.data is read-only while the add-on registers, so the open file waits for a timer.
    bpy.app.timers.register(move_old_props, first_interval=0.0)


def unregister_old_props_handler() -> None:
    if move_old_props_on_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(move_old_props_on_load)
