"""Read the public integer splits, regenerate D-clean and label recurrent queries."""
import numpy as np

DATASETS = ("ICEWS14", "ICEWS05-15", "GDELT_DCLEAN", "GDELT_PUB")
SPLITS = ("train", "valid", "test")


def load_facts(root):
    result = {}
    for ds in DATASETS:
        with np.load(root / "facts" / f"{ds}.npz", allow_pickle=False) as archive:
            result[ds] = {split: archive[split] for split in SPLITS}
    return result


def dimensions(splits):
    limits = np.max([f.max(axis=0) for f in splits.values()], axis=0) + 1
    return int(max(limits[0], limits[2])), int(limits[1]), int(limits[3])


def fact_keys(rows, shape):
    entities, relations, times = shape
    s, r, o, t = rows.T
    return ((s.astype(np.int64) * relations + r) * entities + o) * times + t


def clean_and_audit(splits):
    shape = dimensions(splits)
    packed = {name: fact_keys(f, shape) for name, f in splits.items()}
    overlap = int(np.count_nonzero(np.isin(packed["test"], packed["train"], kind="sort")))
    cleaned = {}
    occupied = np.empty(0, dtype=np.int64)
    for split in ("train", "test", "valid"):
        _, first = np.unique(packed[split], return_index=True)
        indices = np.sort(first)
        keys = packed[split][indices]
        keep = ~np.isin(keys, occupied, kind="sort")
        cleaned[split] = splits[split][indices[keep]]
        occupied = np.concatenate((occupied, keys[keep]))
    return cleaned, overlap


def seen_directions(splits):
    """Group original facts by forward (s, r, t) recurrence, as in the archived diagnostic.

    Both evaluation directions inherit the same fact-level label.
    """
    _, n_rel, n_time = dimensions(splits)
    def keys(f):
        return (f[:, 0].astype(np.int64) * n_rel + f[:, 1]) * n_time + f[:, 3]
    mask = np.isin(keys(splits["test"]), keys(splits["train"]), kind="sort")
    return np.tile(mask, 2)
