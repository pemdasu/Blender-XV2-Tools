import struct

import bpy

from .ESK import build_armature, esk_armature_name, finish_esk_armature, parse_esk


def import_esk(path: str) -> bpy.types.Object | None:
    try:
        esk = parse_esk(path)
    except (OSError, ValueError, struct.error) as exc:
        print(f"Failed to read ESK: {exc}")
        return None

    arm_name = esk_armature_name(esk)
    arm_obj = build_armature(esk, arm_name)
    finish_esk_armature(arm_obj, esk, path)
    return arm_obj
