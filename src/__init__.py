import sys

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
    # Installing an update over an enabled add-on keeps the old submodules in sys.modules.
    for name in [name for name in sys.modules if name.startswith(f"{__name__}.")]:
        del sys.modules[name]

    from .addon import register as register_addon
    from .utils.blender_compat import check_blender_version

    check_blender_version(bl_info["blender"])
    register_addon()


def unregister():
    from . import addon

    addon.unregister()
