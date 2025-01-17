import random
from typing import Any, Dict, List, Tuple
from PIL import Image
import numpy as np

from .base import BaseGenerator, Sample

# Spatial relation vocabulary
RELATIONS = [
    "to the left of", "to the right of", "above", "below",
    "in front of", "behind", "inside", "next to", "overlapping with",
]

DIRECTION_PAIRS = [
    ("left", "right"),
    ("top", "bottom"),
    ("above", "below"),
]

OBJECT_TEMPLATES = [
    "a red circle", "a blue square", "a green triangle",
    "a yellow star", "an orange pentagon", "a purple hexagon",
    "a white cross", "a black diamond",
]


class SpatialReasoningGenerator(BaseGenerator):
    """
    Generates spatial reasoning QA from annotated images.

    Each source is a dict with:
      - 'image': PIL.Image or path
      - 'objects': list of {'label': str, 'bbox': [x1,y1,x2,y2]}
    """

    def __init__(self, config: Dict):
        super().__init__(config)
        self.modality = "spatial"
        self.question_types = config.get("question_types", ["binary", "mcq", "counting"])
        self.image_size = config.get("image_size", (640, 480))

    def generate_one(self, source: Any) -> Sample:
        objects = source.get("objects", [])
        if len(objects) < 2:
            raise ValueError("Need at least 2 objects for spatial reasoning")

        qtype = random.choice(self.question_types)
        if qtype == "binary":
            return self._binary_relation(objects)
        elif qtype == "mcq":
            return self._mcq_relation(objects)
        elif qtype == "counting":
            return self._counting_question(objects)
        else:
            return self._binary_relation(objects)

    def _get_center(self, bbox: List[float]) -> Tuple[float, float]:
        return (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2

    def _spatial_relation(self, obj_a: Dict, obj_b: Dict) -> str:
        cx_a, cy_a = self._get_center(obj_a["bbox"])
        cx_b, cy_b = self._get_center(obj_b["bbox"])
        dx, dy = cx_a - cx_b, cy_a - cy_b
        if abs(dx) > abs(dy):
            return "to the left of" if dx < 0 else "to the right of"
        else:
            return "above" if dy < 0 else "below"

    def _binary_relation(self, objects: List[Dict]) -> Sample:
        a, b = random.sample(objects, 2)
        relation = self._spatial_relation(a, b)
        question = f"Is the {a['label']} {relation} the {b['label']}?"
        answer = "yes"
        if random.random() < 0.5:
            # flip to create a "no" sample
            neg_relations = [r for r in ["above", "below", "to the left of", "to the right of"] if r != relation]
            relation = random.choice(neg_relations)
            question = f"Is the {a['label']} {relation} the {b['label']}?"
            answer = "no"
        return Sample(modality=self.modality, question=question, answer=answer,
                      metadata={"type": "binary", "objects": [a["label"], b["label"]]})

    def _mcq_relation(self, objects: List[Dict]) -> Sample:
        a, b = random.sample(objects, 2)
        correct_relation = self._spatial_relation(a, b)
        pool = [r for r in RELATIONS if r != correct_relation]
        n_distractors = min(3, len(pool))
        distractors = random.sample(pool, n_distractors)
        # pad to 3 if needed (shouldn't happen given RELATIONS size)
        while len(distractors) < 3:
            distractors.append("adjacent to")
        question = f"What is the spatial relationship between the {a['label']} and the {b['label']}?"
        return self._format_mcq(question, correct_relation, distractors[:3])

    def _counting_question(self, objects: List[Dict]) -> Sample:
        if not objects:
            raise ValueError("No objects")
        label_counts: Dict[str, int] = {}
        for obj in objects:
            label_counts[obj["label"]] = label_counts.get(obj["label"], 0) + 1
        target_label = random.choice(list(label_counts.keys()))
        count = label_counts[target_label]
        question = f"How many {target_label}s are visible in the image?"
        return Sample(
            modality=self.modality,
            question=question,
            answer=str(count),
            metadata={"type": "counting", "object": target_label, "count": count},
        )

    @staticmethod
    def make_synthetic_source(n_objects: int = 4) -> Dict:
        """Create a synthetic annotated source for testing."""
        objects = []
        used_labels = []
        for _ in range(n_objects):
            available = [o for o in OBJECT_TEMPLATES if o not in used_labels]
            if not available:
                available = OBJECT_TEMPLATES
            label = random.choice(available)
            used_labels.append(label)
            x1 = random.randint(0, 500)
            y1 = random.randint(0, 380)
            objects.append({
                "label": label,
                "bbox": [x1, y1, x1 + random.randint(40, 100), y1 + random.randint(40, 100)],
            })
        return {"objects": objects, "image": None}
