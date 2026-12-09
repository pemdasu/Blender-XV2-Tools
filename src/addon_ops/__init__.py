from pathlib import Path

import bpy
import bpy.utils.previews
from bpy.types import Menu

from .bcs import CLASSES as BCS_CLASSES
from .bcs import EXPORT_OT_bcs, IMPORT_OT_bcs
from .cpk import CLASSES as CPK_CLASSES
from .cpk import IMPORT_OT_game_file
from .create import CLASSES as CREATE_CLASSES
from .create import VIEW3D_MT_xv2_add
from .ean import CLASSES as EAN_CLASSES
from .ean import (
    EXPORT_OT_cam_ean,
    EXPORT_OT_ean,
    IMPORT_OT_cam_ean,
    IMPORT_OT_ean,
)
from .ema import CLASSES as EMA_CLASSES
from .ema import EXPORT_OT_ema, IMPORT_OT_ema
from .emd import CLASSES as EMD_CLASSES
from .emd import EXPORT_OT_emd, IMPORT_OT_emd
from .emm import CLASSES as EMM_CLASSES
from .emm import EXPORT_OT_emm
from .emo import CLASSES as EMO_CLASSES
from .emo import EXPORT_OT_emo, IMPORT_OT_emo
from .esk import CLASSES as ESK_CLASSES
from .esk import EXPORT_OT_esk, IMPORT_OT_esk
from .fmp import CLASSES as FMP_CLASSES
from .fmp import EXPORT_OT_map, IMPORT_OT_map
from .nsk import CLASSES as NSK_CLASSES
from .nsk import EXPORT_OT_nsk, IMPORT_OT_nsk

_custom_icons = None
_icon_ids: dict[str, int] = {}
_icon_dir = Path(__file__).resolve().parent.parent / "icons"
_icon_paths = {
    "assets": _icon_dir / "DBXV2.png",
    "ema": _icon_dir / "icon_ean.png",
    **{
        key: _icon_dir / f"icon_{key}.png"
        for key in ("emd", "bcs", "esk", "ean", "cam", "emo", "nsk", "map")
    },
}

# Each entry is (operator, menu label, icon key). None draws a separator.
IMPORT_ENTRIES = (
    (IMPORT_OT_game_file, "From Game Files (CPK)", None),
    None,
    (IMPORT_OT_emd, "EMD (.emd)", "emd"),
    (IMPORT_OT_esk, "ESK (.esk)", "esk"),
    (IMPORT_OT_ean, "EAN (.ean)", "ean"),
    (IMPORT_OT_cam_ean, "Camera EAN (.cam.ean)", "cam"),
    (IMPORT_OT_bcs, "BCS (.bcs)", "bcs"),
    None,
    (IMPORT_OT_emo, "EMO (.emo)", "emo"),
    (IMPORT_OT_ema, "EMA (.ema)", "ema"),
    None,
    (IMPORT_OT_nsk, "NSK (.nsk)", "nsk"),
    (IMPORT_OT_map, "MAP (.map)", "map"),
)
EXPORT_ENTRIES = (
    (EXPORT_OT_emd, "EMD (.emd)", "emd"),
    (EXPORT_OT_emm, "EMM (.emm)", "emd"),
    (EXPORT_OT_esk, "ESK (.esk)", "esk"),
    (EXPORT_OT_ean, "EAN (.ean)", "ean"),
    (EXPORT_OT_cam_ean, "Camera EAN (.cam.ean)", "cam"),
    (EXPORT_OT_bcs, "BCS (.bcs)", "bcs"),
    None,
    (EXPORT_OT_emo, "EMO (.emo)", "emo"),
    (EXPORT_OT_ema, "EMA (.ema)", "ema"),
    None,
    (EXPORT_OT_nsk, "NSK (.nsk)", "nsk"),
    (EXPORT_OT_map, "MAP (.map)", "map"),
)


def _draw_entries(layout, entries) -> None:
    for entry in entries:
        if entry is None:
            layout.separator()
            continue
        operator, label, icon_key = entry
        layout.operator(
            operator.bl_idname,
            text=f"Dragon Ball XV2 {label}",
            icon_value=_icon_ids.get(icon_key, 0),
        )


class XV2_MT_import_assets(Menu):
    bl_idname = "TOPBAR_MT_xv2_import_assets"
    bl_label = "Dragon Ball XV2 Assets"

    def draw(self, _context):
        _draw_entries(self.layout, IMPORT_ENTRIES)


class XV2_MT_export_assets(Menu):
    bl_idname = "TOPBAR_MT_xv2_export_assets"
    bl_label = "Dragon Ball XV2 Assets"

    def draw(self, _context):
        _draw_entries(self.layout, EXPORT_ENTRIES)


def _draw_assets_menu(layout, menu_id: str) -> None:
    layout.menu(menu_id, text="Dragon Ball XV2 Assets", icon_value=_icon_ids["assets"])


def menu_func(self, _context):
    _draw_assets_menu(self.layout, XV2_MT_import_assets.bl_idname)


def menu_func_add(self, _context):
    self.layout.menu(VIEW3D_MT_xv2_add.bl_idname, icon_value=_icon_ids["assets"])


def menu_func_export(self, _context):
    _draw_assets_menu(self.layout, XV2_MT_export_assets.bl_idname)


def register_icons():
    global _custom_icons, _icon_ids

    _custom_icons = bpy.utils.previews.new()
    _icon_ids = {}
    for icon_key, icon_path in _icon_paths.items():
        preview = _custom_icons.load(f"xv2_{icon_key}", str(icon_path), "IMAGE", force_reload=True)
        if not all(preview.icon_size):
            raise RuntimeError(f"Could not load icon: {icon_path}")
        _icon_ids[icon_key] = int(preview.icon_id)


def unregister_icons():
    global _custom_icons, _icon_ids

    if _custom_icons is not None:
        bpy.utils.previews.remove(_custom_icons)
    _custom_icons = None
    _icon_ids = {}


OPERATOR_CLASSES = [
    *BCS_CLASSES,
    *CPK_CLASSES,
    *EMD_CLASSES,
    *EMO_CLASSES,
    *EMM_CLASSES,
    *NSK_CLASSES,
    *FMP_CLASSES,
    *ESK_CLASSES,
    *EAN_CLASSES,
    *EMA_CLASSES,
    *CREATE_CLASSES,
]

MENU_CLASSES = [
    XV2_MT_import_assets,
    XV2_MT_export_assets,
]
