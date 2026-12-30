import os
from .utils import Datum, DatasetBase, listdir_nohidden

from .imagenet import ImageNet

TO_BE_IGNORED = ["README.txt"]
template = [
    "itap of a {}.",
    "a bad photo of the {}.",
    "a origami {}.",
    "a photo of the large {}.",
    "a {} in a video game.",
    "art of the {}.",
    "a photo of the small {}.",
]

class ImageNetA(DatasetBase):
    """ImageNet-A(dversarial).

    This dataset is used for testing only.
    """

    dataset_dir = "imagenet-adversarial"

    def __init__(self, root):
        root = os.path.abspath(os.path.expanduser(root))
        self.dataset_dir = os.path.join(root, self.dataset_dir)
        self.image_dir = os.path.join(self.dataset_dir, "imagenet-a")
        self.template = template
        self.cupl_path = './gpt3_prompts/CuPL_prompts_imagenet.json'

        text_file = os.path.join(self.dataset_dir, "classnames.txt")
        classnames = ImageNet.read_classnames(text_file)
        
        actual_folders = sorted([
            f for f in listdir_nohidden(self.image_dir) if f not in TO_BE_IGNORED and os.path.isdir(os.path.join(self.image_dir, f))
        ])
        _known_classnames = []
        for folder_name in actual_folders:
            if folder_name in classnames:
                _known_classnames.append(classnames[folder_name])
            else:
                print(f"Warning: Folder '{folder_name}' in ImageNet-A image directory "
                      f"not found in classnames file. Using folder name as class name.")
                _known_classnames.append(folder_name.replace('_', ' '))

        self.known_classnames = _known_classnames
        self.known_class_indices = set(range(len(self.known_classnames)))
        self.classes = self.known_classnames

        data = self.read_data(self.image_dir, actual_folders, self.known_classnames)

        super().__init__(test=data) 

    def read_data(self, image_dir_path, ordered_folders, ordered_classnames_list):
        items = []
        for label, folder_name in enumerate(ordered_folders):
            # The classname for this label is taken directly from the ordered list
            classname = ordered_classnames_list[label]
            
            class_path = os.path.join(image_dir_path, folder_name)
            imnames = listdir_nohidden(class_path)
            for imname in imnames:
                impath = os.path.join(class_path, imname)
                item = Datum(impath=impath, label=label, classname=classname)
                items.append(item)
        return items