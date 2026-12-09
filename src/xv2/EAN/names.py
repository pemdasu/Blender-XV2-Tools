CAMERA_NODE_PREFIX = "Node_"
CAMERA_TARGET_PREFIX = "Target_"
CAMERA_TARGET_NAME = "CameraTarget"
CAMERA_SENSOR_SIZE = 32.0
DEFAULT_CAMERA_ACTION = "NewCam"


def camera_action_names(base: str) -> tuple[str, str]:
    return f"{CAMERA_NODE_PREFIX}{base}", f"{CAMERA_TARGET_PREFIX}{base}"


def camera_action_base(action_name: str) -> str | None:
    base = action_name.removeprefix(CAMERA_NODE_PREFIX)
    return base if base != action_name else None


def is_camera_target(obj) -> bool:
    return obj.type == "EMPTY" and obj.name.lower().startswith(CAMERA_TARGET_NAME.lower())


# Character action names are "<prefix>|<index>|<label>".
def split_action_name(action_name: str) -> tuple[str, int, str] | None:
    parts = action_name.split("|", 2)
    if len(parts) < 3:
        return None
    try:
        index = int(parts[1])
    except ValueError:
        return None
    return parts[0], index, parts[2]


def build_action_name(prefix: str, index: int, label: str) -> str:
    return f"{prefix}|{index}|{label}"
