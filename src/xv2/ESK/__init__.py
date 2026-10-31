from .ESK import (
    DEFAULT_BONE_EXTRA_BYTES,
    ESK_SIGNATURE,
    ESK_Bone,
    ESK_File,
    build_armature,
    parse_esk,
    parse_esk_bytes,
    store_esk_header,
)
from .importer import import_esk


def export_esk(filepath: str, arm_obj):
    # Lazy import to avoid circular import during addon initialization.
    from .exporter import export_esk as _export_esk

    return _export_esk(filepath, arm_obj)


__all__ = [
    "DEFAULT_BONE_EXTRA_BYTES",
    "ESK_SIGNATURE",
    "ESK_Bone",
    "ESK_File",
    "parse_esk",
    "parse_esk_bytes",
    "build_armature",
    "store_esk_header",
    "export_esk",
    "import_esk",
]
