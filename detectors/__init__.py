"""
FakeProof Detectors Package
----------------------------
This package contains all detection modules for analyzing various file types
for forgery, manipulation, and authenticity verification.

Available Detectors:
- DocumentForgerDetector: PDF and image document analysis
- DeepfakeDetector: Video deepfake detection
- AudioManipulationDetector: Audio manipulation detection
- AIContractDetector: Legal contract verification
"""

from .document_detector import DocumentForgerDetector
from .deepfake_detector import DeepfakeDetector
from .audio_detector import AudioManipulationDetector
from .contract_detector import AIContractDetector

__all__ = [
    "DocumentForgerDetector",
    "DeepfakeDetector",
    "AudioManipulationDetector",
    "AIContractDetector"
]

__version__ = "1.0.0"