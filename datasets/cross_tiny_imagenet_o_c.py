# datasets/cross_tiny_imagenet_o_c.py
import os
import numpy as np
from tqdm import tqdm
import random
from .utils import Datum, DatasetBase, listdir_nohidden
from .imagenet import imagenet_classes as ALL_IMAGENET_CLASSNAMES_LIST

TINY_IMAGENET_NUM_CLASSES = 200

# --- Templates (can be customized for Tiny-ImageNet) ---
tiny_imagenet_template = [
    'a photo of a {}.',
    'a rendering of a {}.',
    'a cropped photo of a {}.',
    'a good photo of a {}.',
    'a photo of the {}.',
    'itap of a {}.',
]

def load_tiny_imagenet_wnids(file_path):
    if not os.path.exists(file_path):
        print(f"Warning: Tiny-ImageNet WNID file not found at {file_path}. Cannot determine specific Tiny-ImageNet classes.")
        return None
    with open(file_path, 'r') as f:
        wnids = [line.strip() for line in f if line.strip()]
    if len(wnids) != TINY_IMAGENET_NUM_CLASSES:
        print(f"Warning: Expected {TINY_IMAGENET_NUM_CLASSES} WNIDs for Tiny-ImageNet, but found {len(wnids)} in {file_path}.")
    return wnids

def get_wnid_to_name_map(imagenet_classnames_file_path):
    wnid_to_name = {}
    if not os.path.exists(imagenet_classnames_file_path):
        print(f"Warning: Main ImageNet classnames file not found at {imagenet_classnames_file_path}.")
        return wnid_to_name # empty
    with open(imagenet_classnames_file_path, "r") as f:
        for line in f:
            parts = line.strip().split(" ", 1)
            if len(parts) == 2:
                wnid_to_name[parts[0]] = parts[1]
    return wnid_to_name


class CrossDatasetTinyImageNetOC(DatasetBase):
    dataset_dir_id_base = "Tiny-ImageNet-C" # Base directory for Tiny-ImageNet-C
    dataset_dir_ood_base = "ImageNet-O-64x64-C" # Base directory for ImageNet-O-C
    fixed_severity = "5" # Using severity level 5

    ood_label = -1
    ood_classname = "unknown_imagenet_o_object"

    TINY_IMAGENET_WNIDS_SUBPATH = "Tiny-ImageNet-C/tiny_imagenet_200_wnids.txt"
    MAIN_IMAGENET_CLASSNAMES_SUBPATH = "Tiny-ImageNet-C/classnames.txt"


    def __init__(self, root, corruption_filter=None):
        root = os.path.abspath(os.path.expanduser(root))
        self.corruption_filter = corruption_filter
        self.root_dir = root # Store root for resolving meta file paths

        path_to_tiny_wnids = os.path.join(self.root_dir, self.TINY_IMAGENET_WNIDS_SUBPATH)
        path_to_main_classnames = os.path.join(self.root_dir, self.MAIN_IMAGENET_CLASSNAMES_SUBPATH)
        
        # --- Determine Known Classnames for Tiny-ImageNet (ID) ---
        self.tiny_imagenet_target_wnids = load_tiny_imagenet_wnids(path_to_tiny_wnids)
        self.wnid_to_readable_name_map = get_wnid_to_name_map(path_to_main_classnames)

        # 3. Create the ordered list of readable classnames for Tiny-ImageNet
        _known_classnames_tiny = []
        for wnid in self.tiny_imagenet_target_wnids:
            readable_name = self.wnid_to_readable_name_map.get(wnid)
            if readable_name:
                _known_classnames_tiny.append(readable_name)
            else:
                print(f"Warning: WNID '{wnid}' from Tiny-ImageNet WNID list not found in main ImageNet classname map. Using WNID as name.")
                _known_classnames_tiny.append(wnid)
        
        self.known_classnames = _known_classnames_tiny
        self.known_class_indices = set(range(len(self.known_classnames))) # Labels 0 to 199

        # --- Paths to data based on corruption filter and severity ---
        if not self.corruption_filter:
            raise ValueError("Corruption filter must be provided for CrossDatasetTinyImageNetOC.")

        # ID Data Path (Tiny-ImageNet-C)
        self.id_data_dir = os.path.join(root, self.dataset_dir_id_base, self.corruption_filter, self.fixed_severity)
        # OOD Data Path (ImageNet-O-C)
        self.ood_data_dir = os.path.join(root, self.dataset_dir_ood_base, self.corruption_filter, self.fixed_severity)

        if not os.path.isdir(self.id_data_dir):
             raise RuntimeError(f"ID data (Tiny-ImageNet-C) directory not found at {self.id_data_dir}")
        if not os.path.isdir(self.ood_data_dir):
             raise RuntimeError(f"OOD data (ImageNet-O-C) directory not found at {self.ood_data_dir}")

        print(f"Initializing CrossDataset (Tiny-ImageNet-C as ID, ImageNet-O-C as OOD)")
        print(f"Corruption: '{self.corruption_filter}', Severity: '{self.fixed_severity}'")

        print("Reading ID data (Tiny-ImageNet-C)...")
        id_data = self.read_data_by_wnid_folders(
            base_data_dir=self.id_data_dir,
            target_wnids=self.tiny_imagenet_target_wnids,
            is_ood=False
        )

        print("\nReading OOD data (ImageNet-O-C)...")
        ood_data = self.read_data_by_wnid_folders(
            base_data_dir=self.ood_data_dir,
            target_wnids=None,
            is_ood=True,
            ood_label=self.ood_label,
            ood_classname_base=self.ood_classname
        )

        all_data = id_data + ood_data
        if not all_data:
             print(f"Warning: No data found for corruption '{self.corruption_filter}' severity '{self.fixed_severity}'. The loader will be empty.")
        print(f"\nTotal combined samples loaded: {len(all_data)} (ID: {len(id_data)}, OOD: {len(ood_data)})")

        super().__init__(test=all_data)

        self.template = tiny_imagenet_template
        self.cupl_path = './gpt3_prompts/CuPL_prompts_imagenet.json'
        self.classes = self.known_classnames


    def read_data_by_wnid_folders(self, base_data_dir, target_wnids, is_ood=False, ood_label=-1, ood_classname_base="unknown"):
        """
        Reads image data from folders named by WordNet IDs.
        Args:
            base_data_dir (str): Path to the directory containing WNID class folders (e.g., .../brightness/5/).
            target_wnids (list or None):
                - If not is_ood: List of WNID strings that are expected (ID classes). Label is index in this list.
                - If is_ood: None. All WNID folders found will be read as OOD.
            is_ood (bool): True if reading OOD data.
            ood_label (int): Label for OOD samples.
            ood_classname_base (str): Base string for OOD classnames.
        """
        items = []
        print(f"--- Scanning directory for WNID folders: {base_data_dir} ---")

        actual_wnid_folders_in_dir = sorted(
            [f for f in listdir_nohidden(base_data_dir) if os.path.isdir(os.path.join(base_data_dir, f)) and f.startswith('n')]
        )
        print(f"WNID-like folders found: {len(actual_wnid_folders_in_dir)}")

        wnid_to_id_label_map = {wnid: i for i, wnid in enumerate(target_wnids)} if not is_ood and target_wnids else {}

        folder_iterator = tqdm(actual_wnid_folders_in_dir, desc=f"Reading WNID folders from {os.path.basename(base_data_dir)}", leave=False)

        for wnid_folder_name in folder_iterator:
            label = None
            classname = None

            if is_ood:
                label = ood_label
                readable_ood_name = self.wnid_to_readable_name_map.get(wnid_folder_name, wnid_folder_name)
                classname = f"{ood_classname_base}_{readable_ood_name}"
            else:
                if wnid_folder_name in wnid_to_id_label_map:
                    label = wnid_to_id_label_map[wnid_folder_name]
                    classname = self.known_classnames[label]
                else:
                    continue

            class_path = os.path.join(base_data_dir, wnid_folder_name)
            try:
                imnames = listdir_nohidden(class_path)
            except FileNotFoundError:
                print(f"Warning: WNID class sub-directory not found: {class_path}")
                continue

            for imname in imnames:
                if not imname.lower().endswith(('.png', '.jpg', '.jpeg', '.JPEG')):
                    continue
                
                impath = os.path.join(class_path, imname)
                item = Datum(impath=impath, label=label, classname=classname)
                items.append(item)
        
        print(f"--- Finished scanning {base_data_dir}. Items added: {len(items)} ---")
        return items