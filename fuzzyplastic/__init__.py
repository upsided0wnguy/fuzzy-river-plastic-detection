"""Fuzzy confidence refinement for floating river plastic detection.

Neural stage : a YOLOv8 detector proposes candidate boxes (low confidence threshold).
Fuzzy stage  : a Mamdani fuzzy inference system rescores every box from five cues
               (confidence, glare, turbidity, relative size, colour contrast).
"""

__version__ = "1.0.0"
