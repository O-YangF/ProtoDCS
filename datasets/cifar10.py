import os
# 确保导入了 Datum 和 DatasetBase
from .utils import Datum, DatasetBase, listdir_nohidden

# 保持完整的 10 个类别名称，主要用于 read_data 指导
CIFAR10_ALL_CLASSNAMES = [
    "airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"
]

# 模板 (保持不变)
cifar10_template = [
    'a photo of a {}.',
    'a blurry photo of a {}.',
    'a black and white photo of a {}.',
    'a low resolution photo of a {}.',
    'a rendering of a {}.',
    'a bad photo of a {}.',
    'a cropped photo of a {}.',
    'a bright photo of a {}.',
    'a dark photo of a {}.',
    'a photo of a small {}.',
    'a photo of a big {}.',
    'a photo of the {}.',
    'a blurry photo of the {}.',
    'a black and white photo of the {}.',
    'a low resolution photo of the {}.',
    'a rendering of the {}.',
    'a bad photo of the {}.',
    'a cropped photo of the {}.',
    'a bright photo of the {}.',
    'a dark photo of the {}.',
    'a photo of the small {}.',
    'a photo of the big {}.',
]


class CIFAR10(DatasetBase):
    """Standard CIFAR-10 Dataset (Test Set Only from folders)."""
    dataset_dir = "cifar-10"

    def __init__(self, root):
        root = os.path.abspath(os.path.expanduser(root))
        self.dataset_dir = os.path.join(root, self.dataset_dir)
        self.test_dir = os.path.join(self.dataset_dir, "test")

        if not os.path.isdir(self.test_dir):
             raise RuntimeError(f"Test directory not found at {self.test_dir}.")

        # 读取数据 (使用 classnames 作为 guide)
        test_data = self.read_data(self.test_dir, CIFAR10_ALL_CLASSNAMES)

        # 调用 super().__init__
        super().__init__(test=test_data)

        # --- 设置我们自己的属性，避开 'classnames' ---
        self.all_classnames = CIFAR10_ALL_CLASSNAMES
        self.template = cifar10_template
        self.cupl_path = './gpt3_prompts/CuPL_prompts_cifar10.json'

        # 定义已知/未知索引和名称 (基于我们自己的 all_classnames)
        self.known_class_indices = list(range(5))
        self.unknown_class_indices = list(range(5, 10))
        self.known_classnames = [self.all_classnames[i] for i in self.known_class_indices] # <<< 基于 all_classnames
        # --- 结束设置 ---

    # read_data 函数保持不变
    def read_data(self, data_dir, classnames_guide):
        print(f"--- Starting read_data for {data_dir} ---") # 新增
        items = []
        folders = sorted(listdir_nohidden(data_dir))
        print(f"Folders found: {len(folders)} -> {folders}") # 新增
        classname_to_label = {classname: i for i, classname in enumerate(classnames_guide)}

        valid_folders = [f for f in folders if f in classname_to_label]
        print(f"Valid folders (in classnames_guide): {len(valid_folders)} -> {valid_folders}") # 新增
        if len(valid_folders) != len(folders):
            print(f"警告: '{data_dir}' 中发现未知文件夹，将忽略非预定义类别。")

        total_items_found = 0 # 新增计数器
        for class_folder in valid_folders:
            label = classname_to_label[class_folder]
            classname = class_folder
            class_path = os.path.join(data_dir, class_folder)
            imnames = listdir_nohidden(class_path)
            print(f"  Processing folder '{class_folder}': Found {len(imnames)} images.") # 新增
            folder_items_added = 0 # 新增计数器
            for imname in imnames:
                # 可以在这里加一些检查，比如 imname 是否以预期扩展名结尾
                if not imname.lower().endswith(('.png', '.jpg', '.jpeg')): # 示例检查
                    print(f"    Skipping non-image file: {imname}")
                    continue
                impath = os.path.join(class_path, imname)
                item = Datum(impath=impath, label=label, classname=classname)
                items.append(item)
                folder_items_added += 1 # 新增
            total_items_found += folder_items_added # 新增
            # print(f"    Added {folder_items_added} items from {class_folder}.") # 可以取消注释查看每个文件夹

        print(f"--- Finished read_data for {data_dir}. Total items found: {total_items_found}. Total items returned: {len(items)} ---") # 新增
        return items