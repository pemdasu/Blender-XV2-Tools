from . import addon
from .utils.blender_compat import check_blender_version

bl_info = {
    "name": "DRAGON BALL XENOVERSE 2 Tools",
    "author": "Pemdasu",
    "version": (1, 3, 0),
    "blender": (4, 0, 0),
    "location": "File > Import/Export",
    "description": "Import and export Dragon Ball Xenoverse 2 files",
    "category": "Import-Export",
}


def register():
    check_blender_version(bl_info["blender"])
    addon.register()


def unregister():
    addon.unregister()
