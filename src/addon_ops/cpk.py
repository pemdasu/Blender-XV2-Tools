import json
import os
import shutil
import sys
from functools import partial
from pathlib import Path

import bpy
from bpy.props import CollectionProperty, StringProperty
from bpy.types import Operator
from bpy_extras.io_utils import ImportHelper

from ..utils import game_cpk_dir
from ..utils.blender_compat import layout_panel
from ..xv2.CPK import (
    cpk_copies_dir,
    extract_with_siblings,
    game_copies_dir,
    game_files,
    game_key,
    temp_dir,
)
from .bcs import IMPORT_OT_bcs
from .ean import IMPORT_OT_cam_ean, IMPORT_OT_ean
from .ema import IMPORT_OT_ema
from .emd import IMPORT_OT_emd
from .emo import IMPORT_OT_emo
from .esk import IMPORT_OT_esk
from .fmp import IMPORT_OT_map
from .nsk import IMPORT_OT_nsk

if sys.platform == "win32":
    import ctypes
    import msvcrt
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.DeviceIoControl.argtypes = (
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        wintypes.LPVOID,
    )
    FSCTL_SET_SPARSE = 0x900C4

# A .cam.ean file also ends in .ean, so the camera importer comes first.
IMPORTERS = (
    (".cam.ean", "xv2_cam_ean"),
    (".ean", "xv2_ean"),
    (".emd", "xv2_emd"),
    (".esk", "xv2_esk"),
    (".bcs", "xv2_bcs"),
    (".emo", "xv2_emo"),
    (".ema", "xv2_ema"),
    (".nsk", "xv2_nsk"),
    (".map", "xv2_map"),
)
EXTENSIONS = tuple(extension for extension, _importer in IMPORTERS)
# Skeletons and models import first, so the animations after them land on the new armature.
IMPORT_ORDER = (
    ("xv2_bcs", "BCS", IMPORT_OT_bcs),
    ("xv2_esk", "ESK", IMPORT_OT_esk),
    ("xv2_emd", "EMD", IMPORT_OT_emd),
    ("xv2_nsk", "NSK", IMPORT_OT_nsk),
    ("xv2_emo", "EMO", IMPORT_OT_emo),
    ("xv2_map", "MAP", IMPORT_OT_map),
    ("xv2_ema", "EMA", IMPORT_OT_ema),
    ("xv2_ean", "EAN", IMPORT_OT_ean),
    ("xv2_cam_ean", "Camera EAN", IMPORT_OT_cam_ean),
)
ANIMATION_IMPORTERS = ("xv2_ema", "xv2_ean")
BROWSER_SET_OPTIONS = {"filepath", "files", "directory", "filter_glob", "use_cpk"}
POLL_SECONDS = 0.2

# Blender's file browser shows only real files, so each game file gets an empty placeholder.
_open_browser: dict = {}
# Only the newest CPK stamp is kept.
_loaded_trees: dict[str, dict] = {}


def _mirror_dir() -> Path:
    return temp_dir() / "xv2_cpk_browser"


def _cpk_stamp(cpk_dir: str) -> str:
    cpk_files = sorted(Path(cpk_dir).glob("*.cpk"))
    return "\n".join([cpk_dir, *(f"{path.name} {path.stat().st_mtime_ns}" for path in cpk_files)])


def _parent(folder: str) -> str:
    return folder[: folder.rstrip("/").rfind("/") + 1]


# The CPK tables take about a second to read, so the list stays in the temp folder until a CPK
# file changes.
def _browser_files(cpk_dir: str, stamp: str) -> list[list]:
    index = temp_dir() / "xv2_cpk_index.json"
    try:
        saved = json.loads(index.read_text(encoding="utf-8"))
        if saved["stamp"] == stamp:
            return saved["files"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    files = [
        [name, size]
        for key, (name, size) in game_files(cpk_dir).items()
        if key.endswith(EXTENSIONS) and "_lod0" not in key
    ]
    index.parent.mkdir(parents=True, exist_ok=True)
    index.write_text(json.dumps({"stamp": stamp, "files": files}), encoding="utf-8")
    return files


# Keys are lower case folder paths that end in "/", and "" is the top folder.
def _folder_tree(cpk_dir: str, stamp: str) -> dict[str, tuple[str, set[str], list]]:
    tree = {"": ("", set(), [])}
    for name, size in _browser_files(cpk_dir, stamp):
        key = game_key(name)
        cut = key.rfind("/") + 1
        folder = key[:cut]
        if folder not in tree:
            _add_folder(tree, folder, name[:cut])
        tree[folder][2].append((name[cut:], size))
    return tree


def _add_folder(tree: dict, folder: str, display_folder: str):
    parent = _parent(folder)
    if parent not in tree:
        _add_folder(tree, parent, _parent(display_folder))
    tree[folder] = (display_folder, set(), [])
    tree[parent][1].add(folder)


def _fill_folder(tree: dict, folder: str):
    display_folder, subfolders, files = tree[folder]
    path = _mirror_dir() / display_folder
    path.mkdir(parents=True, exist_ok=True)
    for subfolder in subfolders:
        (_mirror_dir() / tree[subfolder][0]).mkdir(exist_ok=True)
    for name, size in files:
        _make_placeholder(path / name, size)
    _open_browser["filled"].add(folder)


# The placeholder has the size of the game file, so the browser shows it, but uses no disk space.
def _make_placeholder(path: Path, size: int):
    with open(path, "wb") as file:
        if sys.platform == "win32":
            _set_sparse(file)
        # truncate() on Windows writes zeros, so write only the last byte.
        if size:
            file.seek(size - 1)
            file.write(b"\0")


# NTFS reserves disk space for the whole size unless the file is sparse. Other file systems leave
# the unwritten part empty by themselves.
def _set_sparse(file):
    handle = msvcrt.get_osfhandle(file.fileno())
    returned = wintypes.DWORD()
    if not _kernel32.DeviceIoControl(
        handle, FSCTL_SET_SPARSE, None, 0, None, 0, ctypes.byref(returned), None
    ):
        raise ctypes.WinError(ctypes.get_last_error())


def _mirror_folder(path: Path) -> str | None:
    if not path.is_relative_to(_mirror_dir()):
        return None
    folder = game_key(path.relative_to(_mirror_dir()).as_posix())
    return "" if folder == "." else folder + "/"


def _fill_open_folders():
    if not _open_browser:
        return None
    tree = _open_browser["tree"]
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            params = area.spaces.active.params if area.type == "FILE_BROWSER" else None
            if params is None:
                continue
            folder = _mirror_folder(Path(params.directory.decode(errors="replace")))
            if folder is None or folder in _open_browser["filled"] or folder not in tree:
                continue
            _fill_folder(tree, folder)
            with bpy.context.temp_override(window=window, area=area):
                bpy.ops.file.refresh()
    return POLL_SECONDS


def _load_and_open(window, area, cpk_dir: str, stamp: str):
    try:
        tree = _folder_tree(cpk_dir, stamp)
        message = ""
    except FileNotFoundError as error:
        message = str(error)
    window.cursor_set("DEFAULT")
    window.workspace.status_text_set(None)
    with bpy.context.temp_override(window=window, area=area):
        if message:
            bpy.context.window_manager.popup_menu(
                lambda menu, _context: menu.layout.label(text=message),
                title="Import Game File",
                icon="ERROR",
            )
            return None
        _loaded_trees.clear()
        _loaded_trees[stamp] = tree
        bpy.ops.import_scene.xv2_game_file("INVOKE_DEFAULT")
    return None


def _close_browser():
    _open_browser.clear()
    shutil.rmtree(_mirror_dir(), ignore_errors=True)


def _activate_new_armature(context, objects_before: set):
    new_armatures = [
        obj
        for obj in context.scene.objects
        # SCD armatures have a parent, so the filter skips them.
        if obj not in objects_before and obj.type == "ARMATURE" and obj.parent is None
    ]
    if new_armatures:
        context.view_layer.objects.active = new_armatures[0]


def _import_options(importer_class) -> dict:
    options = {}
    for base in reversed(importer_class.__mro__):
        options.update(base.__dict__.get("__annotations__", {}))
    return {
        name: prop
        for name, prop in options.items()
        if isinstance(prop, bpy.props._PropertyDeferred)
        and name not in BROWSER_SET_OPTIONS
        and "HIDDEN" not in prop.keywords.get("options", ())
    }


IMPORT_OPTIONS = {
    op: _import_options(importer_class) for op, _label, importer_class in IMPORT_ORDER
}


class IMPORT_OT_game_file(Operator, ImportHelper):
    bl_idname = "import_scene.xv2_game_file"
    bl_label = "Import Game File"
    bl_description = "Browse the game CPK files and import files with the matching importers"
    bl_options = {"REGISTER", "UNDO"}

    files: CollectionProperty(type=bpy.types.OperatorFileListElement)  # type: ignore
    directory: StringProperty(subtype="DIR_PATH")  # type: ignore
    filter_glob: StringProperty(  # type: ignore
        default=";".join(f"*{extension}" for extension in EXTENSIONS), options={"HIDDEN"}
    )

    def invoke(self, context, event):
        cpk_dir = game_cpk_dir(context)
        stamp = _cpk_stamp(cpk_dir)
        tree = _loaded_trees.get(stamp)
        if tree is None:
            # Blender does not redraw while Python works, so show the message now and load the
            # list on the next timer step. The timer opens the browser again when it is done.
            context.window.cursor_set("WAIT")
            context.workspace.status_text_set("Loading the game file list...")
            load = partial(_load_and_open, context.window, context.area, cpk_dir, stamp)
            bpy.app.timers.register(load, first_interval=0.05)
            return {"CANCELLED"}
        last_folder = _mirror_folder(Path(self.filepath).parent)
        folder = last_folder if last_folder in tree else "data/"
        _close_browser()
        _open_browser.update(tree=tree, filled=set())
        chain = [folder]
        while chain[-1]:
            chain.append(_parent(chain[-1]))
        for parent in reversed(chain):
            _fill_folder(tree, parent)
        self.filepath = str(_mirror_dir() / tree[folder][0]) + os.sep
        if not bpy.app.timers.is_registered(_fill_open_folders):
            bpy.app.timers.register(_fill_open_folders, first_interval=POLL_SECONDS)
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def cancel(self, context):
        _close_browser()

    def draw(self, context):
        for op, label, _importer_class in IMPORT_ORDER:
            header, body = layout_panel(self.layout, f"xv2_game_file_{op}")
            header.label(text=label)
            if body:
                for name in IMPORT_OPTIONS[op]:
                    body.prop(self, f"{op}_{name}")

    def execute(self, context):
        selected = [Path(self.directory, file.name) for file in self.files if file.name]
        selected = selected or [Path(self.filepath)]
        folder = _mirror_folder(selected[0].parent)
        _close_browser()
        if folder is None:
            self.report({"ERROR"}, f"Select files inside {_mirror_dir()}")
            return {"CANCELLED"}
        groups = {op: [] for op, _label, _importer_class in IMPORT_ORDER}
        for path in selected:
            name = folder + game_key(path.name)
            importer = next((op for extension, op in IMPORTERS if name.endswith(extension)), None)
            if importer:
                groups[importer].append(name)
        # An ESK selected with EMD files is the skeleton of those EMD files.
        if groups["xv2_emd"]:
            groups["xv2_emd"] += groups["xv2_esk"]
            groups["xv2_esk"] = []
        cpk_dir = game_cpk_dir(context)
        objects_before = set(context.scene.objects)
        imported = 0
        for op, names in groups.items():
            if not names:
                continue
            if op in ANIMATION_IMPORTERS:
                _activate_new_armature(context, objects_before)
            imported += self._import_files(op, names, cpk_dir)
        if not imported:
            self.report({"ERROR"}, "Select one or more game files to import")
            return {"CANCELLED"}
        return {"FINISHED"}

    def _import_files(self, op: str, names: list[str], cpk_dir: str) -> int:
        paths = []
        for name in names:
            path = extract_with_siblings(cpk_dir, name, cpk_only=True)
            if path:
                paths.append(path)
            else:
                self.report({"WARNING"}, f"{name} is not in the game files in {cpk_dir}")
        if not paths:
            return 0
        operator = getattr(bpy.ops.import_scene, op)
        options = {name: getattr(self, f"{op}_{name}") for name in IMPORT_OPTIONS[op]}
        # Importers with this option find the other files they need in the CPK themselves.
        if "use_cpk" in operator.get_rna_type().properties:
            options["use_cpk"] = True
        if op == "xv2_emd":
            # One EMD import shares the armature between all parts and uses a selected ESK.
            options["auto_detect_esk"] &= not any(path.endswith(".esk") for path in paths)
            calls = [
                {
                    "directory": str(Path(paths[0]).parent) + os.sep,
                    "files": [{"name": Path(path).name} for path in paths],
                }
            ]
        else:
            calls = [{"filepath": path} for path in paths]
        finished = 0
        for call in calls:
            try:
                result = operator("EXEC_DEFAULT", **call, **options)
            except RuntimeError as error:
                self.report({"WARNING"}, str(error).strip())
                continue
            # The MAP importer runs on a timer and keeps going after this call returns.
            finished += bool(result & {"FINISHED", "RUNNING_MODAL"})
        return finished


for _op, _options in IMPORT_OPTIONS.items():
    for _name, _prop in _options.items():
        IMPORT_OT_game_file.__annotations__[f"{_op}_{_name}"] = _prop


class XV2_OT_delete_game_file_copies(Operator):
    bl_idname = "xv2.delete_game_file_copies"
    bl_label = "Delete Copies"
    bl_description = (
        "Delete the copies of game files in the temp folder. After this, characters and maps "
        "imported from these copies cannot reload parts or export"
    )

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        folders = [folder for folder in (game_copies_dir(), cpk_copies_dir()) if folder.is_dir()]
        if not folders:
            self.report({"INFO"}, f"No copies in {temp_dir()}")
            return {"CANCELLED"}
        for folder in folders:
            shutil.rmtree(folder)
        self.report({"INFO"}, f"Deleted {', '.join(map(str, folders))}")
        return {"FINISHED"}


CLASSES = [IMPORT_OT_game_file, XV2_OT_delete_game_file_copies]
