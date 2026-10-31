from __future__ import annotations

import bpy

from ..EAN.importer import import_ean_data
from ..props import to_s32
from .EMA import ema_obj_to_ean, parse_ema


def import_ema_animations(
    path: str,
    target_armature: bpy.types.Object | None = None,
    replace_armature: bool = False,
    preserve_bone_axes: bool = True,
) -> bpy.types.Object | None:
    ema_file = parse_ema(path)
    ean_file = ema_obj_to_ean(ema_file)
    armature = import_ean_data(
        ean_file,
        source_path=path,
        target_armature=target_armature,
        replace_armature=replace_armature,
        preserve_bone_axes=preserve_bone_axes,
    )
    if armature is not None:
        props = armature.xv2_armature
        props.ema_version = to_s32(ema_file.version)
        props.ema_i20 = to_s32(ema_file.i_20)
        props.ema_i24 = to_s32(ema_file.i_24)
        props.ema_i28 = to_s32(ema_file.i_28)
    return armature


__all__ = ["import_ema_animations"]
