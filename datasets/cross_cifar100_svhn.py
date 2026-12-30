import os
import numpy as np
from tqdm import tqdm

try:
    from .utils import Datum, DatasetBase, listdir_nohidden
except ImportError:
    from utils import Datum, DatasetBase, listdir_nohidden # Fallback

# --- CIFAR-100 Specifics ---
ID_CLASSNAMES_CIFAR100 = [
    "apple", "aquarium_fish", "baby", "bear", "beaver", "bed", "bee", "beetle", "bicycle", "bottle",
    "bowl", "boy", "bridge", "bus", "butterfly", "camel", "can", "castle", "caterpillar", "cattle",
    "chair", "chimpanzee", "clock", "cloud", "cockroach", "couch", "crab", "crocodile", "cup", "dinosaur",
    "dolphin", "elephant", "flatfish", "forest", "fox", "girl", "hamster", "house", "kangaroo", "keyboard",
    "lamp", "lawn_mower", "leopard", "lion", "lizard", "lobster", "man", "maple_tree", "motorcycle", "mountain",
    "mouse", "mushroom", "oak_tree", "orange", "orchid", "otter", "palm_tree", "pear", "pickup_truck", "pine_tree",
    "plain", "plate", "poppy", "porcupine", "possum", "rabbit", "raccoon", "ray", "road", "rocket",
    "rose", "sea", "seal", "shark", "shrew", "skunk", "skyscraper", "snail", "snake", "spider",
    "squirrel", "streetcar", "sunflower", "sweet_pepper", "table", "tank", "telephone", "television", "tiger", "tractor",
    "train", "trout", "tulip", "turtle", "wardrobe", "whale", "willow_tree", "wolf", "woman", "worm"
]


OOD_FOLDER_NAMES_SVHN = [str(i) for i in range(10)]


cifar100_template = [
    'a photo of a {}.', 'a blurry photo of a {}.', 'a black and white photo of a {}.',
    'a low resolution photo of a {}.', 'a rendering of a {}.', 'a bad photo of a {}.',
    'a cropped photo of a {}.', 'a bright photo of a {}.', 'a dark photo of a {}.',
    'a photo of a small {}.', 'a photo of a big {}.', 'a photo of the {}.',
    'a blurry photo of the {}.', 'a black and white photo of the {}.', 'a low resolution photo of the {}.',
    'a rendering of the {}.', 'a bad photo of the {}.', 'a cropped photo of the {}.',
    'a bright photo of the {}.', 'a dark photo of the {}.', 'a photo of the small {}.',
    'a photo of the big {}.',
]

class CrossDatasetCIFAR100SVHNC(DatasetBase):
    """
    Dataset class combining CIFAR-100-C (ID) and SVHN-C (OOD).
    Can optionally filter data based on a specific corruption type.

    - CIFAR-100-C samples are labeled 0-99.
    - SVHN-C samples are labeled -1 (or a specified ood_label).
    - Only CIFAR-100 class names are provided as 'known_classnames'.
    """
    dataset_dir_id = "cifar100c"  # EXPECTED directory name for ID data (CIFAR-100-C)
    dataset_dir_ood = "svhn-c"    # Directory name for OOD data (SVHN-C, can be reused)
    ood_label = -1                # Label assigned to all OOD samples
    ood_classname = "unknown_object_from_different_domain" # More descriptive OOD classname

    def __init__(self, root, corruption_filter=None):
        root = os.path.abspath(os.path.expanduser(root))
        self.corruption_filter = corruption_filter

        # --- Paths ---
        # Assume CIFAR-100-C also has a "test" subfolder or similar structure
        self.id_data_dir = os.path.join(root, self.dataset_dir_id, "test") # e.g., ./dataset/cifar100c/test
        self.ood_data_dir = os.path.join(root, self.dataset_dir_ood)       # e.g., ./dataset/svhn-c

        if not os.path.isdir(self.id_data_dir):
             raise RuntimeError(f"ID data (CIFAR-100-C) directory not found at {self.id_data_dir}")
        if not os.path.isdir(self.ood_data_dir):
             raise RuntimeError(f"OOD data (SVHN-C) directory not found at {self.ood_data_dir}")

        print(f"Initializing CrossDataset (CIFAR-100-C as ID, SVHN-C as OOD) with corruption filter: '{self.corruption_filter if self.corruption_filter else 'None (All)'}'")

        print("Reading ID data (CIFAR-100-C)...")
        # For CIFAR-100-C, the subfolder names within 'test' should correspond to the 100 class names/IDs
        # If your CIFAR-100-C data is structured by class name folders:
        id_class_folders = ID_CLASSNAMES_CIFAR100 
        # If it's structured by numerical IDs (e.g., "0", "1", ..., "99"):
        # id_class_folders = [str(i) for i in range(100)]
        # Choose the one that matches your CIFAR-100-C data structure.
        # Let's assume class name folders for now.

        id_data = self.read_data(
            data_dir=self.id_data_dir,
            classnames_or_foldernames=id_class_folders, # Use CIFAR-100 class folders
            is_ood=False,
            corruption_filter=self.corruption_filter
        )

        print("\nReading OOD data (SVHN-C)...")
        ood_data = self.read_data(
            data_dir=self.ood_data_dir,
            classnames_or_foldernames=OOD_FOLDER_NAMES_SVHN, # SVHN folder names (0-9)
            is_ood=True,
            ood_label=self.ood_label,
            ood_classname=self.ood_classname,
            corruption_filter=self.corruption_filter
        )

        all_data = id_data + ood_data
        if not all_data and self.corruption_filter:
             print(f"Warning: No data found for corruption filter '{self.corruption_filter}'. The loader will be empty.")
        print(f"\nTotal combined samples loaded: {len(all_data)} (ID: {len(id_data)}, OOD: {len(ood_data)}) for filter '{self.corruption_filter if self.corruption_filter else 'All'}'")

        super().__init__(test=all_data)

        # --- Set attributes for the main script ---
        self.template = cifar100_template # Use CIFAR-100 specific templates
        
        self.cupl_path = './gpt3_prompts/CuPL_prompts_cifar100.json' 
        if not os.path.exists(self.cupl_path):
            print(f"Warning: CUPL prompts for CIFAR-100 not found at {self.cupl_path}. Will proceed without them.")
            self.cupl_path = None


        self.known_classnames = ID_CLASSNAMES_CIFAR100 # 100 known classes
        self.known_class_indices = set(range(len(ID_CLASSNAMES_CIFAR100))) # Indices 0 to 99

        # If your main script uses 'known_classnames_host', you can set it too:
        self.known_classnames_host = self.known_classnames
        self.known_class_indices_host = self.known_class_indices


    def read_data(self, data_dir, classnames_or_foldernames, is_ood=False, ood_label=-1, ood_classname="unknown", corruption_filter=None):
        # This read_data method can be identical to the one in CrossDatasetCIFAR10SVHNC
        # as long as classnames_or_foldernames correctly maps to folders and labels.
        items = []
        filter_prefix = corruption_filter + "_" if corruption_filter else None

        print(f"--- Scanning directory: {data_dir} (Filter: {filter_prefix or 'None'}) ---")
        
        # Check if data_dir itself contains images (flat structure for OOD if folders are not per-class)
        # Or if it contains class subfolders. The current logic assumes class subfolders.
        
        try:
            folders_found_in_dir = sorted(listdir_nohidden(data_dir))
        except FileNotFoundError:
            print(f"Error: Directory not found during read_data: {data_dir}")
            return items # Return empty list
            
        print(f"Folders/files found in {data_dir}: {len(folders_found_in_dir)}")

        # Create a mapping from folder/class name to label index for ID data
        # For OOD data, this map is not used as label is fixed.
        name_to_id_label = {name: i for i, name in enumerate(classnames_or_foldernames)} if not is_ood else {}

        total_items_scanned_in_dir = 0
        items_added_from_dir = 0

        # Iterate through what we expect to be class folders
        folder_iterator = tqdm(folders_found_in_dir, desc=f"Reading from {data_dir} (Filter: {corruption_filter or 'All'})", leave=False) if len(folders_found_in_dir) > 5 else folders_found_in_dir

        for potential_folder_or_file_name in folder_iterator:
            # For ID data, potential_folder_or_file_name should be a class folder name
            # For OOD data (SVHN), potential_folder_or_file_name should be a class folder name ('0' through '9')
            
            is_expected_class_folder = potential_folder_or_file_name in classnames_or_foldernames
            
            if not is_expected_class_folder:
                # print(f"  Skipping unexpected item in {data_dir}: {potential_folder_or_file_name}")
                continue

            # At this point, potential_folder_or_file_name is an expected class folder name
            class_folder_name = potential_folder_or_file_name
            current_class_path = os.path.join(data_dir, class_folder_name)

            if not os.path.isdir(current_class_path):
                # print(f"  Skipping non-directory item in {data_dir}: {class_folder_name}")
                continue

            if is_ood:
                label = ood_label
                classname = ood_classname # All OOD samples get this classname
            else: # ID data
                label = name_to_id_label.get(class_folder_name) 
                if label is None: # Should not happen if class_folder_name is in classnames_or_foldernames
                    print(f"Warning: Could not map folder '{class_folder_name}' to a label for ID data.")
                    continue
                classname = class_folder_name # For ID, classname is the folder name

            try:
                imnames_in_class_folder = listdir_nohidden(current_class_path)
            except FileNotFoundError:
                print(f"Warning: Class sub-directory not found or inaccessible: {current_class_path}")
                continue

            for imname in imnames_in_class_folder:
                total_items_scanned_in_dir += 1
                if filter_prefix and not imname.startswith(filter_prefix):
                    continue
                if not imname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')):
                    continue
                
                impath = os.path.join(current_class_path, imname)
                item = Datum(impath=impath, label=label, classname=classname)
                items.append(item)
                items_added_from_dir += 1
        
        print(f"--- Finished scanning {data_dir}. Total files potentially scanned: {total_items_scanned_in_dir}. Valid items added: {items_added_from_dir} ---")
        return items