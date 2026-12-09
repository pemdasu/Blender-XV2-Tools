import math

import bpy
import mathutils

from ...utils import is_armature

RIG_PREFIX = "CTRL_"
ACCESSORY_PREFIX = "a_"
CRYSTAL_PREFIX = "a_x_crystal"

LIMBS = (
    ("ik_arm_l", "b_L_Arm1", "b_L_Arm2", "b_L_Hand", None),
    ("ik_arm_r", "b_R_Arm1", "b_R_Arm2", "b_R_Hand", None),
    ("ik_leg_l", "b_L_Leg1", "b_L_Leg2", "b_L_Foot", "b_L_Toe"),
    ("ik_leg_r", "b_R_Leg1", "b_R_Leg2", "b_R_Foot", "b_R_Toe"),
)
SWITCH_LABELS = {
    "ik_arm_l": "Left Arm",
    "ik_arm_r": "Right Arm",
    "ik_leg_l": "Left Leg",
    "ik_leg_r": "Right Leg",
    "aim_head": "Head Aim",
    "auto_helpers": "Auto Helpers",
}
HELPER_RULES = (
    ("LegHelper", "Leg1", "full", 0.5),
    ("ArmRoll", "Hand", "twist", 0.5),
    ("ArmHelper", "Arm1", "full", 1.0),
    ("ArmHelper", "Arm1", "twist", -0.5),
)
SWITCHES = tuple(SWITCH_LABELS)
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")
HOLD_HANDS = (("R", "xv2_hold_right", "b_R_Hand"), ("L", "xv2_hold_left", "b_L_Hand"))
CONTROL_PREFIXES = tuple(
    RIG_PREFIX + name
    for name in (
        "IK_",
        "POLE_",
        "HEEL_",
        "TOETIP_",
        "BALL_",
        "TOE_",
        "CURL_",
        "AIM_",
        "BOARD",
        "SWITCH_",
        "SLIDER_",
        "LABEL_",
    )
)
BOARD_ROW = 0.35
BOARD_SCALE = 0.12
BOARD_BONE = f"{RIG_PREFIX}BOARD"
BOARD_TURN = "Unmirror Turn"

COLLECTIONS = (
    "Body",
    "Arm.L",
    "Arm.R",
    "Leg.L",
    "Leg.R",
    "Fingers",
    "Upper Face",
    "Lower Face",
    "Accessories",
    "Tail",
    "Controls",
    "Effects",
    "Helpers",
    "Rig Internals",
    "Other",
)
HIDDEN_COLLECTIONS = {"Effects", "Helpers", "Rig Internals"}
HELPER_WORDS = ("Helper", "ArmorParts", "Roll", "Knee", "Elbow")
# The vanilla upper and lower face EAN files split the face bones this way.
LOWER_FACE_WORDS = ("Jaw", "Mouth", "Tooth", "Tongue", "Cheek")

# Armature space is the game space: Y is up and the face looks along -Z.
UP = mathutils.Vector((0.0, 1.0, 0.0))
FORWARD = mathutils.Vector((0.0, 0.0, -1.0))

WIDGET_COLLECTION = "XV2 Rig Widgets"
# Fractions of the skeleton size.
FK_SHAPE_SIZES = {
    "Body": 0.15,
    "Arm.L": 0.06,
    "Arm.R": 0.06,
    "Leg.L": 0.06,
    "Leg.R": 0.06,
    "Fingers": 0.012,
    "Accessories": 0.04,
    "Tail": 0.05,
}


def is_rig_bone(name: str) -> bool:
    return name.startswith(RIG_PREFIX)


def switch_bone(switch: str) -> str:
    return f"{RIG_PREFIX}SWITCH_{switch}"


def _slider_bone(switch: str) -> str:
    return f"{RIG_PREFIX}SLIDER_{switch}"


def _label_bone(switch: str) -> str:
    return f"{RIG_PREFIX}LABEL_{switch}"


def ik_bone(end: str) -> str:
    return f"{RIG_PREFIX}IK_{end}"


def hold_bone(side: str, accessory: str) -> str:
    return f"{RIG_PREFIX}HOLD_{side}_{accessory}"


def _side_palette(side: str) -> str:
    return {"L": "THEME04", "R": "THEME01"}.get(side, "THEME09")


def _switch_path(switch: str) -> str:
    return f'pose.bones["{switch_bone(switch)}"].location[0]'


def has_control_rig(arm_obj: bpy.types.Object | None) -> bool:
    if not is_armature(arm_obj):
        return False
    bones = arm_obj.data.bones
    markers = (ik_bone(limb[3]) for limb in LIMBS)
    return f"{RIG_PREFIX}AIM_Head" in bones or any(name in bones for name in markers)


def is_accessory(name: str) -> bool:
    return name.startswith(ACCESSORY_PREFIX) and not name.lower().startswith(CRYSTAL_PREFIX)


def _collection_name(name: str) -> str:
    if name.lower().startswith(CRYSTAL_PREFIX):
        return "Effects"
    if name.startswith(f"{RIG_PREFIX}HOLD_") or is_accessory(name):
        return "Accessories"
    if "tail" in name.lower():
        return "Tail"
    if name.startswith(CONTROL_PREFIXES):
        return "Controls"
    if is_rig_bone(name):
        return "Rig Internals"
    if name.startswith("f_"):
        return "Lower Face" if any(word in name for word in LOWER_FACE_WORDS) else "Upper Face"
    if name.startswith("h_"):
        return "Fingers"
    # g_x_LND and g_x_CAM are not effect bones.
    if name.startswith(("b_C_", "g_x_")):
        return "Body"
    if name.startswith("g_"):
        return "Effects"
    if any(word in name for word in HELPER_WORDS):
        return "Helpers"
    if name.startswith(("b_L_", "b_R_")):
        part = "Leg" if any(word in name for word in ("Leg", "Foot", "Toe")) else "Arm"
        return f"{part}.{name[2]}"
    return "Other"


def _new_bone(edit_bones, name: str, head, tail, parent, roll: float = 0.0):
    bone = edit_bones.new(name)
    bone.head = head
    bone.tail = tail
    bone.roll = roll
    bone.parent = parent
    bone.use_deform = False
    return bone


def _copy_bone(edit_bones, name: str, source, parent):
    return _new_bone(edit_bones, name, source.head, source.tail, parent, source.roll)


def _pole_angle(start, end, pole: mathutils.Vector) -> float:
    start_axis = start.tail - start.head
    pole_normal = (end.tail - start.head).cross(pole - start.head)
    pole_axis = pole_normal.cross(start_axis)
    angle = start.x_axis.angle(pole_axis)
    if start.x_axis.cross(pole_axis).dot(start_axis) > 0:
        angle = -angle
    return angle


def _track_axis(bone, direction: mathutils.Vector) -> str:
    axes = {"X": bone.x_axis, "Y": bone.y_axis, "Z": bone.z_axis}
    axis_name, dot = max(
        ((name, axis.dot(direction)) for name, axis in axes.items()), key=lambda item: abs(item[1])
    )
    return f"TRACK_{axis_name}" if dot > 0 else f"TRACK_NEGATIVE_{axis_name}"


# Pose bones only exist after edit mode, so rig parts queue their constraints and shapes here.
class _Rig:
    def __init__(self, edit_bones, size: float, root) -> None:
        self.edit_bones = edit_bones
        self.size = size
        self.root = root
        self.constraints: list[tuple[str, str, str, dict]] = []
        self.shapes: list[tuple[str, str, float, mathutils.Vector | None]] = []

    def add_shape(self, bone, widget: str, size: float, normal=None) -> None:
        self.shapes.append((bone.name, widget, size * self.size, normal))


def _add_fk_shapes(rig: _Rig) -> None:
    for bone in rig.edit_bones:
        collection = _collection_name(bone.name)
        if bone.name == "b_C_Head":
            size = 0.12
        elif bone.parent is None:
            size = 0.35
        else:
            size = FK_SHAPE_SIZES.get(collection)
        if size is None:
            continue
        normal = UP
        if collection != "Body":
            if bone.children:
                directions = (child.head - bone.head for child in bone.children)
                normal = max(directions, key=lambda direction: direction.length)
            elif bone.parent is not None:
                normal = bone.head - bone.parent.head
        rig.add_shape(bone, "circle", size, normal)


def _add_foot_roll(rig: _Rig, foot, toe, switch: str) -> tuple[str, mathutils.Vector]:
    edit_bones = rig.edit_bones
    forward = toe.head - foot.head
    forward.y = 0.0
    length = forward.length
    forward.normalize()
    # Foot proportions of the vanilla boots.
    sole = toe.head.y - 0.25 * length
    root_height = rig.root.head.y if rig.root else sole
    lift = UP * (root_height - sole)

    def at_root_height(point: mathutils.Vector) -> mathutils.Vector:
        return mathutils.Vector((point.x, root_height, point.z))

    pivot_tail = forward * 0.3 * length
    under_ankle = at_root_height(foot.head)
    control = _new_bone(
        edit_bones, ik_bone(foot.name), under_ankle, under_ankle + forward * length, rig.root
    )
    heel_head = under_ankle - forward * 0.6 * length
    heel = _new_bone(
        edit_bones, f"{RIG_PREFIX}HEEL_{foot.name}", heel_head, heel_head + pivot_tail, control
    )
    tip_head = at_root_height(toe.head) + forward * 0.3 * length
    tip = _new_bone(
        edit_bones, f"{RIG_PREFIX}TOETIP_{foot.name}", tip_head, tip_head + pivot_tail, heel
    )
    ball_head = toe.head + lift
    ball = _new_bone(
        edit_bones, f"{RIG_PREFIX}BALL_{foot.name}", ball_head, ball_head + pivot_tail, tip
    )
    ankle = _new_bone(
        edit_bones,
        f"{RIG_PREFIX}ANKLE_{foot.name}",
        foot.head + lift,
        foot.tail + lift,
        ball,
        foot.roll,
    )
    toe_control = _new_bone(
        edit_bones, f"{RIG_PREFIX}TOE_{toe.name}", toe.head + lift, toe.tail + lift, tip, toe.roll
    )
    rig.constraints.append(
        ("COPY_ROTATION", toe.name, toe_control.name, {"switch": _switch_path(switch)})
    )

    side_axis = forward.cross(UP)
    rig.add_shape(control, "circle", 0.12, UP)
    for pivot in (heel, tip, ball):
        rig.add_shape(pivot, "circle", 0.04, side_axis)
    rig.add_shape(toe_control, "circle", 0.05, forward)
    return ankle.name, lift


def _add_limb(rig: _Rig, switch: str, start_name, middle_name, end_name, toe_name) -> None:
    edit_bones = rig.edit_bones
    start = edit_bones.get(start_name)
    middle = edit_bones.get(middle_name)
    end = edit_bones.get(end_name)
    if start is None or middle is None or end is None:
        return

    # XV2 bones do not point at their children, so the IK runs on a chain along the limb.
    # Follow bones under the chain keep the rest offset of each XV2 bone.
    chain_length = (middle.head - start.head).length + (end.head - middle.head).length
    limb_axis = (end.head - start.head).normalized()
    offset = middle.head - start.head
    bend = offset - limb_axis * offset.dot(limb_axis)
    if bend.length < 1e-4:
        # Vanilla limbs are straight at rest. Knees bend forward and elbows bend back.
        bend = FORWARD.copy() if "Leg" in start_name else -FORWARD
    bend.normalize()
    # A small bend in the chain tells the IK solver which way the joint goes.
    joint = middle.head + bend * (chain_length * 0.001)

    chain_start = _new_bone(
        edit_bones, f"{RIG_PREFIX}CHAIN_{start_name}", start.head, joint, start.parent
    )
    chain_end = _new_bone(
        edit_bones, f"{RIG_PREFIX}CHAIN_{middle_name}", joint, end.head, chain_start
    )
    chain_end.use_connect = True
    follow_start = _copy_bone(edit_bones, f"{RIG_PREFIX}FOLLOW_{start_name}", start, chain_start)
    follow_middle = _copy_bone(edit_bones, f"{RIG_PREFIX}FOLLOW_{middle_name}", middle, chain_end)

    toe = edit_bones.get(toe_name) if toe_name else None
    lift = mathutils.Vector()
    if toe is not None:
        target_name, lift = _add_foot_roll(rig, end, toe, switch)
    else:
        target = _copy_bone(edit_bones, ik_bone(end_name), end, rig.root)
        target_name = target.name
        rig.add_shape(target, "cube", 0.05)
    pole_head = middle.head + bend * chain_length + lift
    pole = _new_bone(
        edit_bones,
        f"{RIG_PREFIX}POLE_{middle_name}",
        pole_head,
        pole_head + bend * chain_length * 0.2,
        rig.root,
    )
    rig.add_shape(pole, "sphere", 0.03)

    pole_options = {"pole": pole.name, "pole_angle": _pole_angle(chain_start, chain_end, pole_head)}
    options = {"switch": _switch_path(switch)}
    rig.constraints += [
        ("IK", chain_end.name, target_name, pole_options),
        ("COPY_ROTATION", start_name, follow_start.name, options),
        ("COPY_ROTATION", middle_name, follow_middle.name, options),
        ("COPY_ROTATION", end_name, target_name, options),
    ]


def _add_finger_curls(rig: _Rig) -> None:
    edit_bones = rig.edit_bones
    for side in "LR":
        for finger in FINGERS:
            segments = [edit_bones.get(f"h_{side}_{finger}{index}") for index in (1, 2, 3)]
            segments = [segment for segment in segments if segment is not None]
            if not segments:
                continue
            first = segments[0]
            control = _copy_bone(
                edit_bones, f"{RIG_PREFIX}CURL_h_{side}_{finger}", first, first.parent
            )
            # Each segment adds the curl rotation on top of its own animation.
            for segment in segments:
                rig.constraints.append(("COPY_ROTATION", segment.name, control.name, {"add": True}))
            direction = segments[-1].head - first.head
            rig.add_shape(control, "circle", 0.02, direction if direction.length > 1e-6 else None)


def _add_aims(rig: _Rig) -> None:
    edit_bones = rig.edit_bones
    head = edit_bones.get("b_C_Head")
    if head is None:
        return
    # Turning the eye bones opens the pupil dilation mesh on some characters, so aim the irises.
    eyes = [edit_bones.get("f_L_EyeIris"), edit_bones.get("f_R_EyeIris")]
    if all(eyes):
        distance = FORWARD * 0.4 * rig.size
        center = (eyes[0].head + eyes[1].head) * 0.5 + distance
        eyes_control = _new_bone(
            edit_bones, f"{RIG_PREFIX}AIM_Eyes", center, center + UP * 0.05 * rig.size, head
        )
        rig.add_shape(eyes_control, "circle", 0.06, FORWARD)
        for eye in eyes:
            aim_head = eye.head + distance
            target = _new_bone(
                edit_bones,
                f"{RIG_PREFIX}AIM_{eye.name}",
                aim_head,
                aim_head + UP * 0.03 * rig.size,
                head,
            )
            # The eye targets copy the control moves times the BCS eye move scale. Both bones
            # point up with no roll, so local X is across the face and local Y is up.
            options = {
                "add": True,
                "drivers": {
                    "to_max_x": "xv2_armature.eye_move_scale[0]",
                    "to_max_y": "xv2_armature.eye_move_scale[1]",
                },
            }
            rig.constraints.append(("TRANSFORM", target.name, eyes_control.name, options))
            options = {"track_axis": _track_axis(eye, FORWARD)}
            rig.constraints.append(("DAMPED_TRACK", eye.name, target.name, options))
            rig.add_shape(target, "circle", 0.02, FORWARD)

    aim_head = head.head + FORWARD * 0.6 * rig.size
    target = _new_bone(
        edit_bones, f"{RIG_PREFIX}AIM_Head", aim_head, aim_head + UP * 0.05 * rig.size, rig.root
    )
    options = {"switch": _switch_path("aim_head"), "track_axis": _track_axis(head, FORWARD)}
    rig.constraints.append(("DAMPED_TRACK", head.name, target.name, options))
    rig.add_shape(target, "sphere", 0.05)


def _add_hold_controls(rig: _Rig) -> None:
    edit_bones = rig.edit_bones
    hands = [
        (side, switch, edit_bones[name]) for side, switch, name in HOLD_HANDS if name in edit_bones
    ]
    # This is a list, because the loop adds bones to edit_bones.
    accessories = [
        bone
        for bone in edit_bones
        if is_accessory(bone.name)
        and bone.parent
        and not bone.parent.name.startswith(ACCESSORY_PREFIX)
    ]
    for accessory in accessories:
        for side, switch, hand in hands:
            # An accessory that already sits in this hand keeps its grip. Others start at the hand.
            offset = mathutils.Vector() if accessory.parent == hand else hand.head - accessory.head
            hold = _new_bone(
                edit_bones,
                hold_bone(side, accessory.name),
                accessory.head + offset,
                accessory.tail + offset,
                hand,
                accessory.roll,
            )
            # Location and rotation only: the animated scale shows and hides weapons.
            options = {"switch": f'pose.bones["{accessory.name}"].{switch}'}
            rig.constraints += [
                ("COPY_LOCATION", accessory.name, hold.name, options),
                ("COPY_ROTATION", accessory.name, hold.name, options),
            ]
            rig.add_shape(hold, "cube", 0.03)


def _add_switch_board(rig: _Rig) -> None:
    edit_bones = rig.edit_bones
    corner = mathutils.Vector((-0.45 * rig.size, 0.95 * rig.size, 0.0))

    # The board bones point up with a half turn of roll. Seen from the front of the character,
    # their local X runs to the right and their local Z faces the viewer.
    def board_bone(name: str, x: float, y: float, parent):
        head = corner + mathutils.Vector((-x, y, 0.0))
        return _new_bone(edit_bones, name, head, head + UP * 0.2, parent, math.pi)

    board = board_bone(BOARD_BONE, 0.0, 0.0, rig.root)
    rig.shapes.append((board.name, "board", 1.0, None))
    for row, switch in enumerate(SWITCHES):
        y = -(row + 0.5) * BOARD_ROW
        slider = board_bone(_slider_bone(switch), 0.0, y, board)
        rig.shapes.append((slider.name, "slider", 1.0, None))
        handle = board_bone(switch_bone(switch), 0.0, y, board)
        rig.shapes.append((handle.name, "circle", 0.08, FORWARD))
        label = board_bone(_label_bone(switch), -0.15, y, board)
        rig.shapes.append((label.name, f"text_{SWITCH_LABELS[switch]}", 1.0, None))


def set_board_turn(arm_obj: bpy.types.Object, mirrored: bool) -> None:
    board = arm_obj.pose.bones.get(BOARD_BONE)
    turn = board.constraints.get(BOARD_TURN) if board else None
    if turn is not None:
        turn.min_y = turn.max_y = math.pi if mirrored else 0.0


def _finish_switch_board(arm_obj: bpy.types.Object, size: float) -> None:
    pose = arm_obj.pose.bones
    board = pose[BOARD_BONE]
    board.lock_scale = (True, True, True)
    board.lock_rotation = (True, True, True)
    board.lock_rotation_w = True
    # Constraints hold the board size and the Unmirror half turn, so a pose reset or an EAN
    # import cannot change them.
    scale = BOARD_SCALE * size
    limit_scale = board.constraints.new("LIMIT_SCALE")
    limit_scale.owner_space = "LOCAL"
    turn = board.constraints.new("LIMIT_ROTATION")
    turn.name = BOARD_TURN
    turn.owner_space = "LOCAL"
    for axis in "xyz":
        setattr(limit_scale, f"use_min_{axis}", True)
        setattr(limit_scale, f"use_max_{axis}", True)
        setattr(limit_scale, f"min_{axis}", scale)
        setattr(limit_scale, f"max_{axis}", scale)
        setattr(turn, f"use_limit_{axis}", True)
    set_board_turn(arm_obj, arm_obj.scale.x < 0)
    for switch in SWITCHES:
        handle = pose[switch_bone(switch)]
        handle.lock_location = (False, True, True)
        handle.lock_rotation = (True, True, True)
        handle.lock_rotation_w = True
        handle.lock_scale = (True, True, True)
        limit = handle.constraints.new("LIMIT_LOCATION")
        limit.owner_space = "LOCAL"
        limit.use_transform_limit = True
        limit.use_min_x = limit.use_max_x = limit.use_min_y = limit.use_max_y = True
        limit.use_min_z = limit.use_max_z = True
        limit.max_x = 1.0
        slider = _slider_bone(switch)
        label = _label_bone(switch)
        palette = _side_palette(switch[-1].upper())
        for name in (handle.name, slider, label):
            pose[name].color.palette = palette
        for name in (slider, label):
            arm_obj.data.bones[name].hide_select = True
    pose[switch_bone("auto_helpers")].location.x = 1.0


def _drive(
    constraint, prop: str, arm_obj: bpy.types.Object, data_path: str, factor: float = 1.0
) -> None:
    driver = constraint.driver_add(prop).driver
    driver.type = "AVERAGE" if factor == 1.0 else "SCRIPTED"
    variable = driver.variables.new()
    variable.name = "switch"
    variable.type = "SINGLE_PROP"
    variable.targets[0].id = arm_obj
    variable.targets[0].data_path = data_path
    driver.expression = f"switch * {factor}"


def _add_helper_constraints(arm_obj: bpy.types.Object) -> None:
    pose = arm_obj.pose.bones
    switch = _switch_path("auto_helpers")
    for side in "LR":
        for helper_name, driver_name, part, factor in HELPER_RULES:
            helper = pose.get(f"b_{side}_{helper_name}")
            driver = f"b_{side}_{driver_name}"
            if helper is None or driver not in pose:
                continue
            if part == "full":
                if factor != 1.0:
                    # A partial copy blends with the rotation before it, so start from rest.
                    rest = helper.constraints.new("LIMIT_ROTATION")
                    rest.name = "Auto Helper rest"
                    rest.owner_space = "LOCAL"
                    rest.use_limit_x = rest.use_limit_y = rest.use_limit_z = True
                    _drive(rest, "influence", arm_obj, switch)
                constraint = helper.constraints.new("COPY_ROTATION")
                constraint.owner_space = constraint.target_space = "LOCAL"
                _drive(constraint, "influence", arm_obj, switch, factor)
            else:
                # The twist of the driver about its X axis, the arm axis, turns the helper about X.
                constraint = helper.constraints.new("TRANSFORM")
                constraint.owner_space = constraint.target_space = "LOCAL"
                constraint.map_from = constraint.map_to = "ROTATION"
                constraint.from_rotation_mode = "SWING_TWIST_X"
                constraint.use_motion_extrapolate = True
                constraint.from_max_x_rot = 1.0
                constraint.to_max_x_rot = factor
                constraint.map_to_y_from = constraint.map_to_z_from = "X"
                constraint.mix_mode_rot = "AFTER" if factor < 0 else "REPLACE"
                _drive(constraint, "influence", arm_obj, switch)
            constraint.name = f"Auto Helper {part}"
            constraint.target = arm_obj
            constraint.subtarget = driver


def _add_constraint(arm_obj: bpy.types.Object, kind: str, owner: str, target: str, options) -> None:
    constraint = arm_obj.pose.bones[owner].constraints.new(kind)
    constraint.target = arm_obj
    constraint.subtarget = target
    if kind == "IK":
        constraint.pole_target = arm_obj
        constraint.pole_subtarget = options["pole"]
        constraint.pole_angle = options["pole_angle"]
        constraint.chain_count = 2
    elif kind == "DAMPED_TRACK":
        constraint.track_axis = options["track_axis"]
    elif kind == "TRANSFORM":
        constraint.use_motion_extrapolate = True
        constraint.from_max_x = constraint.from_max_y = constraint.from_max_z = 1.0
        constraint.to_max_x = constraint.to_max_y = constraint.to_max_z = 1.0
    for prop, data_path in options.get("drivers", {}).items():
        _drive(constraint, prop, arm_obj, data_path)
    if options.get("add"):
        constraint.mix_mode = "ADD"
        constraint.owner_space = "LOCAL"
        constraint.target_space = "LOCAL"
    elif kind in ("COPY_ROTATION", "COPY_LOCATION"):
        # World space breaks when Unmirror gives the armature a negative X scale.
        constraint.owner_space = "POSE"
        constraint.target_space = "POSE"
    if "switch" in options:
        _drive(constraint, "influence", arm_obj, options["switch"])


def _widget(name: str) -> bpy.types.Object:
    object_name = f"WGT_XV2_{name}"
    widget = bpy.data.objects.get(object_name)
    if widget is not None:
        return widget

    if name.startswith("text_"):
        mesh = _text_mesh(object_name, name.removeprefix("text_"))
    else:
        mesh = bpy.data.meshes.new(object_name)
        mesh.from_pydata(*_widget_lines(name), [])
    widget = bpy.data.objects.new(object_name, mesh)
    collection = bpy.data.collections.get(WIDGET_COLLECTION)
    if collection is None:
        collection = bpy.data.collections.new(WIDGET_COLLECTION)
        bpy.context.scene.collection.children.link(collection)
        collection.hide_viewport = True
        collection.hide_render = True
    collection.objects.link(widget)
    return widget


def _widget_lines(name: str) -> tuple[list, list]:
    if name == "cube":
        verts = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        edges = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
        return verts, edges
    if name == "slider":
        verts = [(0, 0, 0), (1, 0, 0), (0, -0.06, 0), (0, 0.06, 0), (1, -0.06, 0), (1, 0.06, 0)]
        return verts, [(0, 1), (2, 3), (4, 5)]
    if name == "board":
        bottom = -len(SWITCHES) * BOARD_ROW - 0.05
        verts = [(-1.5, 0.05, 0), (1.25, 0.05, 0), (1.25, bottom, 0), (-1.5, bottom, 0)]
        return verts, [(0, 1), (1, 2), (2, 3), (3, 0)]
    rings = [(0, 2)] if name == "circle" else [(0, 2), (0, 1), (1, 2)]
    verts, edges = [], []
    for axis_a, axis_b in rings:
        start = len(verts)
        for step in range(32):
            point = [0.0, 0.0, 0.0]
            point[axis_a] = math.cos(step * math.tau / 32)
            point[axis_b] = math.sin(step * math.tau / 32)
            verts.append(tuple(point))
        edges += [(start + step, start + (step + 1) % 32) for step in range(32)]
    return verts, edges


def _text_mesh(mesh_name: str, text: str) -> bpy.types.Mesh:
    curve = bpy.data.curves.new(mesh_name, "FONT")
    curve.body = text
    curve.size = 0.2
    curve.align_x = "RIGHT"
    curve.align_y = "CENTER"
    holder = bpy.data.objects.new(mesh_name, curve)
    bpy.context.scene.collection.objects.link(holder)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(holder.evaluated_get(depsgraph))
    bpy.data.objects.remove(holder)
    bpy.data.curves.remove(curve)
    mesh.name = mesh_name
    return mesh


def _set_shape(arm_obj: bpy.types.Object, shape) -> None:
    bone_name, widget, size, normal = shape
    pose_bone = arm_obj.pose.bones[bone_name]
    pose_bone.custom_shape = _widget(widget)
    pose_bone.use_custom_shape_bone_size = False
    pose_bone.custom_shape_scale_xyz = (size, size, size)
    if normal is not None:
        # Widgets face +Y. Turn them so they face the normal in armature space.
        local_normal = pose_bone.bone.matrix_local.to_3x3().inverted() @ normal
        rotation = UP.rotation_difference(local_normal)
        pose_bone.custom_shape_rotation_euler = rotation.to_euler()
    side = next((part for part in bone_name.split("_") if part in ("L", "R")), "C")
    pose_bone.color.palette = _side_palette(side)


def _sort_into_collections(armature: bpy.types.Armature) -> None:
    for collection in list(armature.collections):
        armature.collections.remove(collection)
    bone_collections = {bone.name: _collection_name(bone.name) for bone in armature.bones}
    collections = {}
    used = set(bone_collections.values())
    for name in COLLECTIONS:
        if name in used:
            collections[name] = armature.collections.new(name)
            collections[name].is_visible = name not in HIDDEN_COLLECTIONS
    for bone in armature.bones:
        collections[bone_collections[bone.name]].assign(bone)


def build_control_rig(arm_obj: bpy.types.Object) -> None:
    if has_control_rig(arm_obj):
        return

    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    edit_bones = arm_obj.data.edit_bones
    size = max((bone.head.length for bone in edit_bones), default=1.0) or 1.0
    root = next((bone for bone in edit_bones if bone.parent is None), None)
    rig = _Rig(edit_bones, size, root)
    _add_fk_shapes(rig)
    for limb in LIMBS:
        _add_limb(rig, *limb)
    _add_finger_curls(rig)
    _add_aims(rig)
    _add_hold_controls(rig)
    _add_switch_board(rig)

    bpy.ops.object.mode_set(mode="POSE")
    for constraint in rig.constraints:
        _add_constraint(arm_obj, *constraint)
    for shape in rig.shapes:
        _set_shape(arm_obj, shape)
    for pose_bone in arm_obj.pose.bones:
        if is_rig_bone(pose_bone.name):
            pose_bone.rotation_mode = "QUATERNION"
    _finish_switch_board(arm_obj, size)
    _add_helper_constraints(arm_obj)
    bpy.ops.object.mode_set(mode="OBJECT")
    _sort_into_collections(arm_obj.data)


def _match_limb(arm_obj: bpy.types.Object, limb, fk: dict) -> list[str]:
    _switch, start, middle, end, toe = limb
    bones = arm_obj.data.bones
    pose = arm_obj.pose.bones
    control = ik_bone(end)
    pole = f"{RIG_PREFIX}POLE_{middle}"
    # On legs the IK target is the ankle at the end of the foot roll chain.
    target = f"{RIG_PREFIX}ANKLE_{end}" if toe else control
    foot_roll = []
    if toe:
        kinds = ("HEEL", "TOETIP", "BALL", "ANKLE")
        foot_roll = [f"{RIG_PREFIX}{kind}_{end}" for kind in kinds] + [f"{RIG_PREFIX}TOE_{toe}"]
        for name in foot_roll:
            pose[name].matrix_basis = mathutils.Matrix.Identity(4)
    pose[control].matrix = (
        fk[end] @ bones[target].matrix_local.inverted() @ bones[control].matrix_local
    )

    lift = bones[target].head_local - bones[end].head_local
    rest_bend = bones[pole].head_local - lift - bones[middle].head_local
    start_head, middle_head, end_head = (fk[name].translation for name in (start, middle, end))
    axis = (end_head - start_head).normalized()
    offset = middle_head - start_head
    bend = offset - axis * offset.dot(axis)
    if bend.length < 0.05 * rest_bend.length:
        # A straight limb has no bend, so turn the rest bend with the upper bone.
        turn = fk[start].to_quaternion() @ bones[start].matrix_local.to_quaternion().inverted()
        bend = turn @ rest_bend
    pole_matrix = bones[pole].matrix_local.copy()
    pole_matrix.translation = middle_head + bend.normalized() * rest_bend.length
    pose[pole].matrix = pole_matrix

    if toe:
        bpy.context.view_layer.update()
        toe_control = pose[f"{RIG_PREFIX}TOE_{toe}"]
        toe_matrix = fk[toe].copy()
        toe_matrix.translation = toe_control.matrix.translation
        toe_control.matrix = toe_matrix
    # The ankle is a hidden rig bone that stays at rest. A key on it is invisible in the Dope Sheet
    # but still makes the export longer.
    return [control, pole, *(name for name in foot_roll if name != target)]


def match_ik_to_pose(arm_obj: bpy.types.Object, switches, frames, insert_keys: bool) -> list[str]:
    pose = arm_obj.pose.bones
    limbs = [limb for limb in LIMBS if limb[0] in switches and ik_bone(limb[3]) in pose]
    scene = bpy.context.scene
    start_frame = scene.frame_current

    # Read the FK pose of every frame first, so the IK keys of earlier frames cannot change it.
    fk_by_frame = {}
    for frame in frames:
        scene.frame_set(frame)
        for limb in limbs:
            pose[switch_bone(limb[0])].location.x = 0.0
        bpy.context.view_layer.update()
        fk_by_frame[frame] = {
            name: pose[name].matrix.copy() for limb in limbs for name in limb[1:] if name
        }

    for frame in frames:
        scene.frame_set(frame)
        for limb in limbs:
            moved = _match_limb(arm_obj, limb, fk_by_frame[frame])
            pose[switch_bone(limb[0])].location.x = 1.0
            if not insert_keys:
                continue
            for name in moved:
                pose[name].keyframe_insert("location", frame=frame)
                pose[name].keyframe_insert("rotation_quaternion", frame=frame)
            pose[switch_bone(limb[0])].keyframe_insert("location", index=0, frame=frame)
    if len(frames) > 1:
        scene.frame_set(start_frame)
    return [limb[0] for limb in limbs]
