import bpy
from bpy.app.handlers import persistent

from ..xv2.consts import BLENDER_DUPLICATE_SUFFIX_RE, strip_blender_duplicate_suffix
from ..xv2.EAN.exporter_char import action_anim_index
from ..xv2.EAN.names import build_action_name, split_action_name
from ..xv2.ESK.ESK import new_skeleton_id

_last_counts = (-1, -1)


def _name_new_armature_actions() -> None:
    # Rename only on armatures that already have XV2 animations, so other rigs keep their names.
    prefixes = {parts[0] for parts in map(split_action_name, bpy.data.actions.keys()) if parts}
    for obj in bpy.data.objects:
        if obj.type != "ARMATURE" or obj.animation_data is None or obj.name not in prefixes:
            continue
        action = obj.animation_data.action
        if action is not None and split_action_name(action.name) is None:
            action.name = build_action_name(obj.name, -1, action.name)


def _fix_duplicate_indices() -> None:
    groups: dict[str, list[bpy.types.Action]] = {}
    for action in bpy.data.actions:
        parts = split_action_name(action.name)
        if parts is not None:
            groups.setdefault(parts[0], []).append(action)

    for prefix, actions in groups.items():
        # Originals keep their index. Copies that Blender named "*.001" get a new index.
        actions.sort(
            key=lambda action: (bool(BLENDER_DUPLICATE_SUFFIX_RE.match(action.name)), action.name)
        )
        indices = {action.name: action_anim_index(action, -1) for action in actions}
        next_free = max(indices.values(), default=-1) + 1
        used: set[int] = set()
        for action in actions:
            index = indices[action.name]
            if index < 0 or index in used:
                index = next_free
                next_free += 1
                label = strip_blender_duplicate_suffix(split_action_name(action.name)[2])
                action.name = build_action_name(prefix, index, label)
            if action.xv2_action.ean_index != index:
                action.xv2_action.ean_index = index
            used.add(index)


def _assign_skeleton_ids() -> None:
    for obj in bpy.data.objects:
        if obj.type == "ARMATURE" and not obj.xv2_armature.skeleton_id:
            obj.xv2_armature.skeleton_id = str(new_skeleton_id())


@persistent
def assign_new_ids(_scene, _depsgraph) -> None:
    global _last_counts
    # Only added or removed actions and armatures can need an ID. Skip every other update.
    counts = (len(bpy.data.actions), len(bpy.data.armatures))
    if counts == _last_counts:
        return
    if counts[0] != _last_counts[0]:
        _name_new_armature_actions()
        _fix_duplicate_indices()
    if counts[1] != _last_counts[1]:
        _assign_skeleton_ids()
    _last_counts = counts


def register_auto_ids_handler() -> None:
    global _last_counts
    _last_counts = (-1, -1)
    bpy.app.handlers.depsgraph_update_post.append(assign_new_ids)


def unregister_auto_ids_handler() -> None:
    if assign_new_ids in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(assign_new_ids)
