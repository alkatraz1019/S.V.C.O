"""S.V.C.O - Rete neurale gesture da zero.

Top-level exports per uso rapido::

    from svco import GestureNet, FramePreprocessor
"""

from svco.actions import GestureActionMapper as GestureActionMapper
from svco.camera import CameraProcessor as CameraProcessor
from svco.gesture_model import GestureNet as GestureNet
from svco.model import Sequential as Sequential
from svco.preprocessing import FramePreprocessor as FramePreprocessor

__all__ = [
    "CameraProcessor",
    "FramePreprocessor",
    "GestureActionMapper",
    "GestureNet",
    "Sequential",
]
