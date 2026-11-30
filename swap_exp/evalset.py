"""Fixed evaluation set: 32 ImageNet classes x 6 seeds = 192 items, nested prefixes.

Item i uses class ORDER[i % 32] and seed index i // 32, so the first 16 items
(stage A) cover 16 classes (4 per category), the first 64 (stage B) cover all 32
classes x 2 seeds, and all 192 (stage C) cover 6 seeds. Every config sees the
same (class, seed) and the same initial noise (CPU generator seeded per item).
"""
import json
from pathlib import Path

PATH = Path(__file__).with_name("evalset.json")
N_CLASSES, N_SEEDS = 32, 6
BASE_SEED = 7000

# Category -> eight ImageNet-1k ids. Names are checked against torchvision's list.
CATEGORIES = {
    "animal": [207, 281, 388, 22, 340, 323, 130, 386],
    "object": [417, 504, 579, 609, 817, 530, 574, 701],
    "scene": [970, 972, 975, 979, 980, 973, 497, 978],
    "food_texture": [933, 950, 949, 947, 985, 963, 928, 984],
}


def class_names():
    from torchvision.models import ResNet50_Weights
    return ResNet50_Weights.IMAGENET1K_V2.meta["categories"]


def build():
    names = class_names()
    order = []
    for j in range(8):  # interleave categories so every prefix of 4 is balanced
        for category, ids in CATEGORIES.items():
            order.append((ids[j], category))
    items = []
    for i in range(N_CLASSES * N_SEEDS):
        class_id, category = order[i % N_CLASSES]
        items.append(dict(idx=i, class_id=class_id, class_name=names[class_id],
                          category=category, seed_idx=i // N_CLASSES, seed=BASE_SEED + i))
    return items


def write():
    items = build()
    PATH.write_text(json.dumps(items, indent=1))
    return items


def load():
    if not PATH.exists():
        return write()
    return json.loads(PATH.read_text())


if __name__ == "__main__":
    for it in write()[:32]:
        print(it["idx"], it["class_id"], it["category"], it["class_name"])
