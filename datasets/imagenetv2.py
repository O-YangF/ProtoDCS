import os
from .utils import Datum, DatasetBase, listdir_nohidden
from collections import OrderedDict
from .imagenet import ImageNet

TO_BE_IGNORED = ["README.txt"]
template = ["itap of a {}.",
                        "a bad photo of the {}.",
                        "a origami {}.",
                        "a photo of the large {}.",
                        "a {} in a video game.",
                        "art of the {}.",
                        "a photo of the small {}."]

class ImageNetV2(DatasetBase):
    """ImageNetV2.

    This dataset is used for testing only.
    """

    dataset_dir = "imagenetv2"

    def __init__(self, root):
        root = os.path.abspath(os.path.expanduser(root))
        self.dataset_dir = os.path.join(root, self.dataset_dir)
        image_dir = "imagenetv2-matched-frequency-format-val"
        self.image_dir = os.path.join(self.dataset_dir, image_dir)
        self.template = template
        self.cupl_path = './gpt3_prompts/CuPL_prompts_imagenet.json'
        text_file = os.path.join(self.dataset_dir, "classnames.txt")
        self._ordered_imagenet_classnames = read_imagenet_classnames_to_list(text_file)

        self.known_classnames = self._ordered_imagenet_classnames
        self.known_class_indices = set(range(len(self.known_classnames))) # Should be set(range(1000))
        self.classes = self.known_classnames # Common attribute

        data = self.read_data_numeric_folders(self.image_dir, self.known_classnames)
        
        super().__init__(test=data)

    def read_data_numeric_folders(self, image_directory_path, ordered_class_names_list):
        items = []
        folder_names = sorted(
            [f for f in listdir_nohidden(image_directory_path) if os.path.isdir(os.path.join(image_directory_path, f))],
            key=lambda x: int(x)
        )

        if not folder_names:
            raise ValueError(f"No class folders (0-999) found in {image_directory_path}")

        expected_num_folders = len(ordered_class_names_list)
        if len(folder_names) != expected_num_folders:
            print(f"Warning: Found {len(folder_names)} numeric folders in {image_directory_path}, "
                  f"but expected {expected_num_folders} based on class names list.")

        for folder_name_str in folder_names:
            try:
                label = int(folder_name_str)
            except ValueError:
                print(f"Warning: Skipping non-numeric folder name '{folder_name_str}' in {image_directory_path}.")
                continue

            if not (0 <= label < len(ordered_class_names_list)):
                print(f"Warning: Folder name '{folder_name_str}' (label {label}) is out of bounds "
                      f"for the provided class names list (length {len(ordered_class_names_list)}). Skipping.")
                continue
            
            classname = ordered_class_names_list[label]
            
            class_path = os.path.join(image_directory_path, folder_name_str)
            imnames = listdir_nohidden(class_path)
            for imname in imnames:
                impath = os.path.join(class_path, imname)
                item = Datum(impath=impath, label=label, classname=classname)
                items.append(item)
        
        return items


def read_imagenet_classnames_to_list(text_file_path):
    ordered_classnames = []
    if not os.path.exists(text_file_path):
        raise FileNotFoundError(f"Classnames file not found: {text_file_path}")
    with open(text_file_path, "r") as f:
        for line in f:
            parts = line.strip().split(" ", 1)
            if len(parts) == 2:
                readable_name = parts[1]
                ordered_classnames.append(readable_name)
            else:
                print(f"Warning: Skipping malformed line in {text_file_path}: {line.strip()}")
    if len(ordered_classnames) != 1000:
        print(f"Warning: Expected 1000 classes from {text_file_path}, but found {len(ordered_classnames)}.")
    return ordered_classnames