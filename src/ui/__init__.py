from .camera_props import CAMERA_FOV_PROPERTY, CameraEANProperties
from .camera_props import CLASSES as CAMERA_CLASSES
from .outline import OUTLINE_PROPERTY, VIEW3D_PT_xv2_display
from .panels import CLASSES as PANEL_CLASSES
from .samplers import CLASSES as SAMPLER_CLASSES
from .samplers import EMDTextureSamplerPropertyGroup
from .scd import CLASSES as SCD_CLASSES

# The sampler panel registers before the panels that use it as their parent.
UI_CLASSES = [
    *SAMPLER_CLASSES,
    *SCD_CLASSES,
    *CAMERA_CLASSES,
    *PANEL_CLASSES,
    VIEW3D_PT_xv2_display,
]

__all__ = [
    "CAMERA_FOV_PROPERTY",
    "CameraEANProperties",
    "EMDTextureSamplerPropertyGroup",
    "OUTLINE_PROPERTY",
    "UI_CLASSES",
]
