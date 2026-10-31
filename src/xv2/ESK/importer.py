import math
import struct

import bpy

from .ESK import build_armature, parse_esk, store_esk_header


def import_esk(path: str, preserve_bone_axes: bool = False) -> bpy.types.Object | None:
    try:
        esk = parse_esk(path)
    except (OSError, ValueError, struct.error) as exc:
        print(f"Failed to read ESK: {exc}")
        return None

    arm_name = esk.bones[0].name if esk.bones else "Armature"
    arm_obj = build_armature(esk, arm_name, preserve_bone_axes=preserve_bone_axes)
    arm_obj.name = arm_name
    store_esk_header(arm_obj, esk, path)
    arm_obj.rotation_euler[0] = math.radians(90.0)
    if arm_obj.data:
        arm_obj.data.display_type = "STICK"
    return arm_obj


__all__ = ["import_esk"]
