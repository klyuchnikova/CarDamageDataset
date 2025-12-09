import json
import os
import random
from copy import deepcopy
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import albumentations as A
import numpy as np
from albumentations.pytorch import ToTensorV2
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler, Subset


# ============================================================================
# CarDD Dataset Loader
# ============================================================================

class CarDDDataset:
    """
    Unified CarDD loader that returns detection annotations plus the corresponding
    SOD mask/edge (if present) for every image in a given split.
    """

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        include_mask: bool = True,
        include_edge: bool = False,
        transform: Optional[Callable[[Dict], Dict]] = None,
    ):
        self.root = Path(root_dir)
        assert split in {"train", "val", "test"}, "split must be train/val/test"
        self.split = split
        self.include_mask = include_mask
        self.include_edge = include_edge
        self.transform = transform

        split_map = {"train": "train2017", "val": "val2017", "test": "test2017"}
        self.coco_split = split_map[split]
        coco_ann = self.root / "CarDD_COCO" / "annotations" / f"instances_{self.coco_split}.json"
        with open(coco_ann, "r") as f:
            coco_data = json.load(f)

        self.categories = {cat["id"]: cat["name"] for cat in coco_data["categories"]}
        self.images = {img["id"]: img for img in coco_data["images"]}
        self.image_ids = sorted(self.images.keys())
        self._group_annotations(coco_data["annotations"])
        self.image_dir = self.root / "CarDD_COCO" / self.coco_split

        sod_map = {
            "train": ("CarDD-TR", "CarDD-TR-Image", "CarDD-TR-Mask", "CarDD-TR-Edge"),
            "val": ("CarDD-VAL", "CarDD-VAL-Image", "CarDD-VAL-Mask", "CarDD-VAL-Edge"),
            "test": ("CarDD-TE", "CarDD-TE-Image", "CarDD-TE-Mask", "CarDD-TE-Edge"),
        }
        self.sod_folder, self.sod_image_dir, self.sod_mask_dir, self.sod_edge_dir = sod_map[split]
        self.sod_base = self.root / "CarDD_SOD" / self.sod_folder

    def _group_annotations(self, annotations: List[Dict]):
        self.annotations = {}
        for ann in annotations:
            img_id = ann["image_id"]
            self.annotations.setdefault(img_id, []).append(ann)

    def __len__(self) -> int:
        return len(self.image_ids)

    def _mask_path(self, file_name: str) -> Optional[Path]:
        mask_name = Path(file_name).with_suffix(".png").name
        path = self.sod_base / self.sod_mask_dir / mask_name
        return path if path.exists() else None

    def _edge_path(self, file_name: str) -> Optional[Path]:
        edge_name = Path(file_name).with_suffix(".png").name
        path = self.sod_base / self.sod_edge_dir / edge_name
        return path if path.exists() else None

    def __getitem__(self, idx: int) -> Dict:
        image_id = self.image_ids[idx]
        info = self.images[image_id]
        image_path = self.image_dir / info["file_name"]
        image = Image.open(image_path).convert("RGB")

        mask = None
        edge = None
        mask_path = None
        edge_path = None

        if self.include_mask:
            mask_path = self._mask_path(info["file_name"])
            if mask_path:
                mask = Image.open(mask_path).convert("L")

        if self.include_edge:
            edge_path = self._edge_path(info["file_name"])
            if edge_path:
                edge = Image.open(edge_path).convert("L")

        sample = {
            "image": image,
            "image_id": image_id,
            "file_name": info["file_name"],
            "width": info["width"],
            "height": info["height"],
            "annotations": self.annotations.get(image_id, []),
            "categories": self.categories,
            "type": "detection",
            "split": self.split,
            "mask": mask,
            "mask_path": str(mask_path) if mask_path else None,
            "edge": edge,
            "edge_path": str(edge_path) if edge_path else None,
            "has_mask": mask is not None,
            "has_edge": edge is not None,
        }

        if self.transform:
            sample = self.transform(sample)

        return sample

    def __iter__(self):
        for idx in range(len(self)):
            yield self[idx]

    def get_category_name(self, category_id: int) -> str:
        return self.categories.get(category_id, "unknown")


# ============================================================================
# Humans-in-the-Loop Kaggle Dataset Loader
# ============================================================================

class HumansInTheLoopKaggleDataset:
    """
    Loader for Humans-in-the-Loop Kaggle car damage dataset.
    """

    DATASET_CFG = {
        "damages": {
            "name": "Car damages dataset",
            "meta": Path("Car damages dataset/meta.json"),
            "root": Path("Car damages dataset/File1"),
        },
        "parts": {
            "name": "Car parts dataset",
            "meta": Path("Car parts dataset/meta.json"),
            "root": Path("Car parts dataset/File1"),
        },
    }
    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

    def __init__(
        self,
        root_dir: str,
        subset: str = "damages",
        mask_source: Optional[str] = None,
        load_masks: bool = False,
        transform: Optional[Callable[[Dict], Dict]] = None,
        filter_fn: Optional[Callable[[Dict], bool]] = None,
    ):
        self.root_dir = Path(root_dir)
        self.subset = subset
        self.load_masks = load_masks
        self.transform = transform
        self.filter_fn = filter_fn

        if subset not in self.DATASET_CFG:
            raise ValueError(f"Unknown subset {subset!r}, choose from {list(self.DATASET_CFG)}")
        cfg = self.DATASET_CFG[subset]

        self.meta_path = self.root_dir / cfg["meta"]
        self.base_dir = self.root_dir / cfg["root"]
        if not self.meta_path.exists():
            raise FileNotFoundError(f"Missing meta.json at {self.meta_path}")
        if not self.base_dir.exists():
            raise FileNotFoundError(f"Missing data folder at {self.base_dir}")

        with open(self.meta_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        self.categories = {cls["id"]: cls["title"] for cls in meta.get("classes", [])}

        self.image_dir = self.base_dir / "img"
        self.annotation_dir = self.base_dir / "ann"

        mask_dirs = {
            "human": self.base_dir / "masks_human",
            "machine": self.base_dir / "masks_machine",
        }
        self.mask_dir = mask_dirs.get(mask_source) if mask_source else None
        self.mask_mode = mask_source if mask_source in mask_dirs else None

        self.samples = self._collect_samples()

    def _collect_samples(self) -> List[Dict]:
        samples = []
        if not self.image_dir.exists():
            return samples

        image_files = sorted(
            p for p in self.image_dir.iterdir() if p.is_file() and p.suffix.lower() in self.IMAGE_EXTENSIONS
        )
        for image_path in image_files:
            ann_path = self.annotation_dir / f"{image_path.name}.json"
            if not ann_path.exists():
                continue

            annotations = self._parse_annotation(ann_path)
            sample_meta = {
                "image_path": image_path,
                "ann_path": ann_path,
                "annotations": annotations,
                "subset": self.subset,
            }

            if self.mask_dir:
                mask_candidate = self.mask_dir / f"{image_path.stem}.png"
                if mask_candidate.exists():
                    sample_meta["mask_path"] = mask_candidate
                else:
                    sample_meta["mask_path"] = None
            else:
                sample_meta["mask_path"] = None

            if self.filter_fn and not self.filter_fn(sample_meta):
                continue

            samples.append(sample_meta)

        return samples

    def _parse_annotation(self, path: Path) -> List[Dict]:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)

        objects = data.get("objects", [])
        parsed = []
        for obj in objects:
            exterior = obj.get("points", {}).get("exterior", [])
            if not exterior:
                continue

            bbox = self._polygon_to_bbox(exterior)
            parsed.append(
                {
                    "category_id": obj.get("classId"),
                    "category_name": obj.get("classTitle"),
                    "geometry_type": obj.get("geometryType"),
                    "labeler": obj.get("labelerLogin"),
                    "polygon_exterior": exterior,
                    "polygon_interior": obj.get("points", {}).get("interior", []),
                    "bbox": bbox,
                    "raw": obj,
                }
            )
        return parsed

    @staticmethod
    def _polygon_to_bbox(polygon: Sequence[Sequence[float]]) -> List[float]:
        xs = [pt[0] for pt in polygon]
        ys = [pt[1] for pt in polygon]
        if not xs or not ys:
            return [0.0, 0.0, 0.0, 0.0]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        return [min_x, min_y, max_x - min_x, max_y - min_y]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        meta = self.samples[idx]
        image = Image.open(meta["image_path"]).convert("RGB")

        mask = None
        if self.load_masks and meta.get("mask_path"):
            mask = Image.open(meta["mask_path"]).convert("L")

        sample = {
            "image": image,
            "file_name": os.path.basename(meta["image_path"]),
            "annotations": meta["annotations"],
            "subset": meta["subset"],
            "mask": mask,
            "mask_path": meta.get("mask_path"),
            "mask_mode": self.mask_mode,
            "categories": self.categories,
        }

        if self.transform:
            sample = self.transform(sample)
        return sample

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def get_category_name(self, category_id: int) -> str:
        return self.categories.get(category_id, "unknown")


# ============================================================================
# Unified Dataset
# ============================================================================

class UnifiedCarDamageDataset(Dataset):
    """
    Combines CarDD (COCO + SOD) with the Humans-In-The-Loop Kaggle export while
    exposing a deterministic torch Dataset interface.
    """

    UNIFIED_CATEGORIES = {
        "dent": {"id": 1, "name": "dent"},
        "scratch": {"id": 2, "name": "scratch"},
        "crack": {"id": 3, "name": "crack"},
        "glass shatter": {"id": 4, "name": "glass shatter"},
        "lamp broken": {"id": 5, "name": "lamp broken"},
        "tire flat": {"id": 6, "name": "tire flat"},
        "part damage": {"id": 7, "name": "car part damage"},
        "unknown": {"id": -1, "name": "unknown"},
    }

    HUMAN_CLASS_TO_GROUP = {
        11380055: "dent",
        11380053: "scratch",
        11380054: "crack",
        11380052: "part damage",
        11380057: "part damage",
        11380051: "part damage",
        11380056: "part damage",
        11380058: "part damage",
    }

    def __init__(
        self,
        cardd_root: str,
        human_root: str,
        human_subset: str = "Car damages dataset",
        include_cardd_splits: Sequence[str] = ("train", "val", "test"),
        human_mask_source: Optional[str] = None,
        seed: Optional[int] = 0,
        shuffle: bool = True,
        transform: Optional[Callable[[Dict], Dict]] = None,
        filter_fn: Optional[Callable[[Dict], bool]] = None,
    ):
        super().__init__()
        self.transform = transform
        self.filter_fn = filter_fn
        self.shuffle = shuffle
        self._rng = random.Random(seed) if seed is not None else None
        self.samples: List[Dict] = []
        self._load_cardd(cardd_root, include_cardd_splits)
        self._load_human(human_root, human_subset, human_mask_source)
        if self.shuffle:
            self._shuffle()

    def _normalize_annotation(self, annotation: Dict, cid: int, original_name: str) -> Dict:
        group = self.UNIFIED_CATEGORIES.get(original_name, None)
        if group is None:
            mapped = self.UNIFIED_CATEGORIES.get(self.HUMAN_CLASS_TO_GROUP.get(cid, "unknown"))
        else:
            mapped = self.UNIFIED_CATEGORIES[original_name]
        if mapped is None:
            mapped = self.UNIFIED_CATEGORIES["unknown"]
        data = deepcopy(annotation)
        data["unified_category_id"] = mapped["id"]
        data["unified_category_name"] = mapped["name"]
        return data

    def _load_cardd(self, root: str, splits: Sequence[str]):
        for split in splits:
            try:
                ds = CarDDDataset(
                    root_dir=root,
                    split=split,
                    include_mask=True,
                    include_edge=False,
                )
            except FileNotFoundError:
                continue
            for sample in ds:
                sample_data = {
                    "image": sample["image"],
                    "file_name": sample["file_name"],
                    "source": "carDD",
                    "split": split,
                    "annotations": [],
                    "mask": sample.get("mask"),
                    "categories": sample["categories"],
                }
                for ann in sample["annotations"]:
                    category_name = sample["categories"].get(ann["category_id"], "unknown")
                    unified_ann = self._normalize_annotation(ann, ann["category_id"], category_name)
                    unified_ann["category_name"] = category_name
                    sample_data["annotations"].append(unified_ann)
                if self.filter_fn and not self.filter_fn(sample_data):
                    continue
                self.samples.append(sample_data)

    def _load_human(self, root: str, subset: str, mask_source: Optional[str]):
        ds = HumansInTheLoopKaggleDataset(
            root_dir=root,
            subset="damages" if "damage" in subset.lower() else "parts",
            load_masks=bool(mask_source),
            transform=None,
        )
        for sample in ds:
            sample_copy = {
                "image": sample["image"],
                "file_name": sample["file_name"],
                "source": "human_loop",
                "split": subset,
                "mask": sample.get("mask"),
                "annotations": [],
                "categories": ds.categories,
            }
            for ann in sample.get("annotations", []):
                cid = ann["category_id"]
                category_name = ds.get_category_name(cid)
                unified_ann = self._normalize_annotation(ann, cid, category_name)
                unified_ann["category_name"] = category_name
                sample_copy["annotations"].append(unified_ann)
            if self.filter_fn and not self.filter_fn(sample_copy):
                continue
            self.samples.append(sample_copy)

    def _shuffle(self):
        if self._rng is None:
            self._rng = random.Random()
        self._rng.shuffle(self.samples)

    def reseed(self, seed: int):
        """Reset the RNG and reshuffle deterministically."""
        self._rng = random.Random(seed)
        if self.shuffle:
            self._shuffle()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]
        if self.transform:
            return self.transform(sample)
        return sample


# ============================================================================
# Augmentation
# ============================================================================

def validate_and_filter_bboxes(bboxes, min_width=1, min_height=1, min_area=1):
    """Filter out invalid bboxes (zero/negative width/height)."""
    valid_bboxes = []
    valid_indices = []
    
    for idx, bbox in enumerate(bboxes):
        if len(bbox) < 4:
            continue
        
        x, y, w, h = bbox[:4]
        
        if w > min_width and h > min_height and (w * h) >= min_area:
            if x >= 0 and y >= 0:
                valid_bboxes.append(bbox)
                valid_indices.append(idx)
    
    return valid_bboxes, valid_indices


class CarDamageAugmentor:
    """Bbox-aware augmentation for car damage detection."""

    def __init__(
        self,
        size: int = 224,
        min_bbox_area: int = 64,
        small_focus_prob: float = 0.3,
        min_visibility: float = 0.4,
        normalizer: Optional[Callable] = None,
        seed: int = 42,
    ):
        self.size = size
        self.small_focus_prob = small_focus_prob
        self.min_bbox_area = min_bbox_area

        random.seed(seed)
        np.random.seed(seed)

        self.global_aug = A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.ShiftScaleRotate(
                    shift_limit=0.15, scale_limit=0.20, rotate_limit=15,
                    border_mode=0, p=0.8),
                A.ColorJitter(p=0.4),
                A.GaussianBlur(blur_limit=3, p=0.2),
                A.RandomBrightnessContrast(p=0.4),
                A.RandomGamma(p=0.3),
                A.Resize(size, size),
            ],
            bbox_params=A.BboxParams(
                format="coco",
                min_area=min_bbox_area,
                min_visibility=min_visibility,
                label_fields=["category_ids"],
            )
        )

        self.small_crop_aug = A.Compose(
            [
                A.RandomSizedBBoxSafeCrop(height=size, width=size, erosion_rate=0.2, p=1.0),
                A.HorizontalFlip(p=0.5),
                A.ColorJitter(p=0.4),
                A.Resize(size, size),
            ],
            bbox_params=A.BboxParams(
                format="coco",
                min_area=min_bbox_area,
                min_visibility=min_visibility,
                label_fields=["category_ids"],
            )
        )

        self.normalize_transform = normalizer

    def __call__(self, sample: dict) -> dict:
        image = np.array(sample["image"])

        bboxes = [ann["bbox"] for ann in sample["annotations"]]
        labels = [ann["unified_category_id"] for ann in sample["annotations"]]
        
        valid_bboxes, valid_indices = validate_and_filter_bboxes(
            bboxes, 
            min_width=1, 
            min_height=1, 
            min_area=self.min_bbox_area
        )
        
        if len(valid_bboxes) == 0:
            return sample
        
        valid_labels = [labels[i] for i in valid_indices]
        valid_annotations = [sample["annotations"][i] for i in valid_indices]

        aug = self.small_crop_aug if random.random() < self.small_focus_prob else self.global_aug

        try:
            transformed = aug(
                image=image,
                bboxes=valid_bboxes,
                category_ids=valid_labels,
            )
        except ValueError as e:
            print(f"Augmentation error: {e}, returning original sample")
            return sample

        new_bboxes = transformed["bboxes"]
        new_labels = transformed["category_ids"]

        final_bboxes, final_indices = validate_and_filter_bboxes(
            new_bboxes,
            min_width=1,
            min_height=1,
            min_area=self.min_bbox_area
        )
        
        if len(final_bboxes) == 0:
            return sample

        final_labels = [new_labels[i] for i in final_indices]
        final_annotations_refs = [valid_annotations[i] for i in final_indices]

        new_annotations = []
        for bbox, cid, old_ann in zip(final_bboxes, final_labels, final_annotations_refs):
            new_annotations.append({
                "bbox": bbox,
                "unified_category_id": cid,
                "unified_category_name": old_ann["unified_category_name"]
            })

        if self.normalize_transform:
            tensor_img = self.normalize_transform(image=transformed["image"])["image"]
        else:
            tensor_img = transformed["image"]

        return {
            "image": Image.fromarray(transformed["image"]),
            "tensor_img": tensor_img,
            "annotations": new_annotations
        }


# ============================================================================
# Dataset Wrappers
# ============================================================================

class TrainUnifiedDataset(Dataset):
    """Wrapper for training with augmentation."""

    def __init__(self, unified_dataset: UnifiedCarDamageDataset, augmentor: Callable, min_bbox_area: int = 64):
        self.base = unified_dataset
        self.transform = augmentor
        self.min_bbox_area = min_bbox_area

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        sample = deepcopy(self.base[idx])
        if self.transform:
            sample = self.transform(sample)
        filtered_anns = [
            ann for ann in sample["annotations"]
            if ann["bbox"][2] * ann["bbox"][3] >= self.min_bbox_area
        ]
        sample["annotations"] = filtered_anns
        return sample


class EvalUnifiedDataset(Dataset):
    """Wrapper for validation/test with normalization only."""

    def __init__(self, unified_dataset: UnifiedCarDamageDataset, normalize: Callable):
        self.base = unified_dataset
        self.normalize = normalize

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        sample = deepcopy(self.base[idx])
        
        if self.normalize:
            image_np = np.array(sample["image"])
            normalized = self.normalize(image=image_np)
            sample["tensor_img"] = normalized["image"]
        
        return sample


# ============================================================================
# Helper Functions
# ============================================================================

def create_bbox_validator(min_width=1, min_height=1, min_area=1):
    """Returns a filter function that validates bboxes in samples."""
    def is_valid_bbox(bbox):
        if len(bbox) < 4:
            return False
        x, y, w, h = bbox[0], bbox[1], bbox[2], bbox[3]
        return (w > min_width and 
                h > min_height and 
                w * h >= min_area and
                x >= 0 and 
                y >= 0)
    
    def filter_fn(sample):
        if any(ann.get("unified_category_name") == "unknown" for ann in sample.get("annotations", [])):
            return False
        
        annotations = sample.get("annotations", [])
        if not annotations:
            return False
        
        for ann in annotations:
            bbox = ann.get("bbox", [])
            if not is_valid_bbox(bbox):
                return False
        
        return True
    
    return filter_fn


def compute_image_class_weights(dataset):
    """Compute per-sample weights based on class frequencies."""
    if isinstance(dataset, Subset):
        base_dataset = dataset.dataset
        if hasattr(base_dataset, 'base'):
            base_dataset = base_dataset.base
        indices = dataset.indices
    else:
        base_dataset = dataset
        indices = range(len(dataset))
    
    class_freq = {}
    for idx in indices:
        if isinstance(base_dataset, (TrainUnifiedDataset, EvalUnifiedDataset)):
            sample = base_dataset.base[idx]
        else:
            sample = base_dataset[idx]
        
        for ann in sample.get("annotations", []):
            cat_id = ann.get("unified_category_id")
            if cat_id is not None:
                class_freq[cat_id] = class_freq.get(cat_id, 0) + 1
    
    total_samples = sum(class_freq.values())
    class_w = {}
    for cat_id, freq in class_freq.items():
        weight = total_samples / (len(class_freq) * freq) if freq > 0 else 1.0
        class_w[cat_id] = min(max(weight, 1.0), 10.0)
    
    image_weights = []
    for idx in indices:
        if isinstance(base_dataset, (TrainUnifiedDataset, EvalUnifiedDataset)):
            sample = base_dataset.base[idx]
        else:
            sample = base_dataset[idx]
        
        annotations = sample.get("annotations", [])
        if not annotations:
            image_weights.append(1.0)
        else:
            sample_weight = sum(
                class_w.get(ann.get("unified_category_id"), 1.0)
                for ann in annotations
            )
            image_weights.append(sample_weight)
    
    return image_weights


def worker_init_fn(worker_id):
    """Initialize worker with deterministic seed."""
    seed = 42 + worker_id
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)


# ============================================================================
# Main Function: Create Train/Val/Test Splits
# ============================================================================

def create_data_splits(
    unified_dataset: UnifiedCarDamageDataset,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    batch_size: int = 16,
    num_workers: int = 4,
    picture_size: int = 224,
):
    """
    Create train/val/test splits with appropriate transforms and loaders.
    
    Returns:
        Dictionary with datasets, loaders, and metadata
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    n_total = len(unified_dataset)
    indices = np.arange(n_total)
    rng = np.random.RandomState(seed)
    rng.shuffle(indices)

    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train + n_val]
    test_indices = indices[n_train + n_val:]

    # Normalizer (used in both train augmentor and eval)
    normalizer = A.Compose([
        A.Resize(picture_size, picture_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

    # Create datasets
    train_dataset = TrainUnifiedDataset(
        unified_dataset,
        augmentor=CarDamageAugmentor(
            size=picture_size,
            min_bbox_area=80,
            small_focus_prob=0.3,
            min_visibility=0.4,
            normalizer=normalizer,
            seed=seed,
        ),
        min_bbox_area=64,
    )
    train_dataset = Subset(train_dataset, train_indices)

    val_dataset = Subset(
        EvalUnifiedDataset(unified_dataset, normalize=normalizer),
        val_indices
    )

    test_dataset = Subset(
        EvalUnifiedDataset(unified_dataset, normalize=normalizer),
        test_indices
    )

    train_weights = compute_image_class_weights(train_dataset)

    sampler = WeightedRandomSampler(
        weights=train_weights,
        num_samples=len(train_weights),
        replacement=True
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
    )

    return {
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "test_dataset": test_dataset,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "normalizer": normalizer,
        "split_info": {
            "train_size": len(train_indices),
            "val_size": len(val_indices),
            "test_size": len(test_indices),
            "train_indices": train_indices,
            "val_indices": val_indices,
            "test_indices": test_indices,
        }
    }


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":

    import kagglehub
    import zipfile
    import os
    import gdown

    cardd_root = "CarDD_release"
    cardd_zip = "CarDD_release.zip"
    google_drive_file_id = "1bbyqVCKZX5Ur5Zg-uKj0jD0maWAVeOLx"
    
    if not os.path.exists(cardd_root):
        print("Downloading CarDD dataset from Google Drive...")
        gdown.download(
            f"https://drive.google.com/uc?export=download&id={google_drive_file_id}",
            cardd_zip,
            quiet=False
        )
        print("Extracting CarDD dataset...")
        with zipfile.ZipFile(cardd_zip, 'r') as zip_ref:
            zip_ref.extractall(".")
        os.remove(cardd_zip)  # Clean up zip file
        print(f"CarDD dataset extracted to: {cardd_root}")
    else:
        print(f"CarDD dataset already exists at: {cardd_root}")

    humansintheloop_path = './car-parts-and-car-damages'
    if not os.path.exists(humansintheloop_path):
        print("Downloading Humans-in-the-Loop dataset from Kaggle...")
        kagglehub.dataset_download("humansintheloop/car-parts-and-car-damages", path=humansintheloop_path, unzip=True)
        print(f"Path to kaggle dataset files: {humansintheloop_path}")
    else:
        print(f"Humans-in-the-Loop dataset already exists at: {humansintheloop_path}")

    unified_dataset = UnifiedCarDamageDataset(
        cardd_root=cardd_root,
        human_root=humansintheloop_path,
        human_subset="Car damages dataset",
        seed=42,
        filter_fn=create_bbox_validator(min_width=1, min_height=1, min_area=1)
    )

    splits = create_data_splits(
        unified_dataset,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        seed=42,
        batch_size=16,
        num_workers=0,
        picture_size=224,
    )

    print(f"Train: {splits['split_info']['train_size']} samples")
    print(f"Val: {splits['split_info']['val_size']} samples")
    print(f"Test: {splits['split_info']['test_size']} samples")

