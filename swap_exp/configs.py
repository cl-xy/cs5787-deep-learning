"""Experiment configs, ordered by tier.

Entry fields
    id        unique name, also the output folder name
    tier      1, 2 or 3 (run in this order)
    group     intact | target | control | negative | optional | single
    target    removed pair as "a_b" (loop and removal entries of one pair share it)
    removed   removed slots
    anchors   {slot: anchor} for looping, null for removal
    alphas    {slot: alpha} for looping, null for removal
    removal_of  id of the matching removal config (looping entries)

Usage
    python -m swap_exp.configs                       # (re)write configs.json
    python -m swap_exp.configs --add-alpha 19_20 --anchor 21 --alphas 0.25 0.75
"""
import argparse
import json
import random
from pathlib import Path

PATH = Path(__file__).with_name("configs.json")
DEPTH = 28
RANDOM_SEED = 5787


def alpha_tag(alpha):
    return f"alpha{alpha:g}"


def pair_tag(removed):
    return "_".join(str(s) for s in removed)


def removal(removed, tier, group, name=None):
    removed = sorted(removed)
    return dict(id=name or f"rm_{pair_tag(removed)}", tier=tier, group=group,
                target=pair_tag(removed), removed=removed, anchors=None, alphas=None,
                removal_of=None)


def loop(removed, anchors, alphas, tier, group, id_suffix=""):
    """anchors: {slot: anchor}; alphas: float (all slots) or {slot: alpha}."""
    removed = sorted(removed)
    alphas = {s: float(alphas) for s in removed} if not isinstance(alphas, dict) else \
        {int(s): float(a) for s, a in alphas.items()}
    anchors = {int(s): int(a) for s, a in anchors.items()}
    anchor_tag = "-".join(str(anchors[s]) for s in removed) if len(set(anchors.values())) > 1 \
        else str(next(iter(anchors.values())))
    values = sorted(set(alphas.values()))
    a_tag = id_suffix or (alpha_tag(values[0]) if len(values) == 1 else "mixed")
    return dict(id=f"loop_{pair_tag(removed)}_a{anchor_tag}_{a_tag}", tier=tier, group=group,
                target=pair_tag(removed), removed=removed, anchors=anchors, alphas=alphas,
                removal_of=f"rm_{pair_tag(removed)}")


def intact():
    return dict(id="intact", tier=1, group="intact", target=None, removed=[], anchors=None,
                alphas=None, removal_of=None)


def rules_for(entry):
    """{slot: (anchor_or_None, alpha)} for SlotBlocks."""
    if entry["anchors"] is None:
        return {int(s): (None, 0.0) for s in entry["removed"]}
    return {int(s): (int(entry["anchors"][str(s)] if str(s) in entry["anchors"]
                         else entry["anchors"][s]),
                     float(entry["alphas"][str(s)] if str(s) in entry["alphas"]
                           else entry["alphas"][s])) for s in entry["removed"]}


def random_pairs(count, exclude, seed=RANDOM_SEED):
    rng = random.Random(seed)
    pairs = []
    while len(pairs) < count:
        pair = tuple(sorted(rng.sample(range(4, 28), 2)))
        if pair not in exclude and pair not in pairs:
            pairs.append(pair)
    return pairs


def build():
    named = {(19, 20), (16, 17), (20, 21), (17, 20), (13, 14), (2, 3), (17, 18)}
    rand = random_pairs(3, named)
    configs = [intact(), removal((19, 20), 1, "target"), removal((16, 17), 1, "target")]

    def both(removed, anchors, tier, group):
        return [loop(removed, anchors, a, tier, group) for a in (1.0, 0.5)]

    configs += both((19, 20), {19: 21, 20: 21}, 1, "target")
    configs += both((16, 17), {16: 15, 17: 15}, 1, "target")
    configs += [removal(rand[0], 1, "control", name="rm_rand1"), removal((13, 14), 1, "control")]
    configs[-2]["note"] = f"random pair {list(rand[0])}"

    # Tier 2
    configs += [removal((20, 21), 2, "target")] + both((20, 21), {20: 19, 21: 19}, 2, "target")
    configs += [removal((17, 20), 2, "target")] + both((17, 20), {17: 16, 20: 19}, 2, "target")
    configs += [removal((17,), 2, "single"), removal((20,), 2, "single")]  # additivity (H4)
    configs += both((19, 20), {19: 18, 20: 18}, 2, "anchor18")
    configs += both((16, 17), {16: 18, 17: 18}, 2, "anchor18")
    configs += both((20, 21), {20: 22, 21: 22}, 2, "anchor22")
    configs += [removal((2, 3), 2, "negative")]
    for k in (1, 2):
        configs.append(removal(rand[k], 2, "control", name=f"rm_rand{k + 1}"))
        configs[-1]["note"] = f"random pair {list(rand[k])}"

    # Tier 3 (fitted alpha and extra alpha values are appended after stage A/B)
    configs += [removal((17, 18), 3, "optional")] + both((17, 18), {17: 16, 18: 19}, 3, "optional")
    for c in configs:
        c.setdefault("note", "")
    ids = [c["id"] for c in configs]
    assert len(ids) == len(set(ids)), "duplicate config id"
    return configs


def load(path=PATH):
    return json.loads(Path(path).read_text())


def save(configs, path=PATH):
    Path(path).write_text(json.dumps(configs, indent=1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--add-alpha", metavar="TARGET", help='pair such as "19_20"')
    p.add_argument("--anchor", type=int, nargs="+", help="anchor per removed slot (one value is reused)")
    p.add_argument("--alphas", type=float, nargs="+")
    p.add_argument("--tier", type=int, default=3)
    args = p.parse_args(argv)
    if not args.add_alpha:
        configs = build()
        save(configs)
        by_tier = {t: sum(c["tier"] == t for c in configs) for t in (1, 2, 3)}
        print(f"wrote {len(configs)} configs to {PATH} {by_tier}")
        return
    configs = load()
    removed = [int(x) for x in args.add_alpha.split("_")]
    anchors = args.anchor * len(removed) if len(args.anchor) == 1 else args.anchor
    known = {c["id"] for c in configs}
    for a in args.alphas:
        entry = loop(removed, dict(zip(removed, anchors)), a, args.tier, "target")
        entry["note"] = "extra alpha"
        if entry["id"] not in known:
            configs.append(entry)
            print("added", entry["id"])
    save(configs)


if __name__ == "__main__":
    main()
