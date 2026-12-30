import os
import numpy as np
from tqdm import tqdm

# 假设 Datum, DatasetBase, listdir_nohidden 在 .utils 或可访问
try:
    from .utils import Datum, DatasetBase, listdir_nohidden
except ImportError:
    from utils import Datum, DatasetBase, listdir_nohidden # Fallback

# CIFAR-10 的完整10个类别名称
CIFAR10_ALL_CLASSNAMES = [
    "airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"
]

# CIFAR-10 的模板 (保持不变)
cifar10_template = [
    'a photo of a {}.', 'a blurry photo of a {}.', 'a black and white photo of a {}.',
    'a low resolution photo of a {}.', 'a rendering of a {}.', 'a bad photo of a {}.',
    'a cropped photo of a {}.', 'a bright photo of a {}.', 'a dark photo of a {}.',
    'a photo of a small {}.', 'a photo of a big {}.', 'a photo of the {}.',
    'a blurry photo of the {}.', 'a black and white photo of the {}.', 'a low resolution photo of the {}.',
    'a rendering of the {}.', 'a bad photo of the {}.', 'a cropped photo of the {}.',
    'a bright photo of the {}.', 'a dark photo of the {}.', 'a photo of the small {}.',
    'a photo of the big {}.',
]


class CIFAR10CSeverity5KnownUnknown(DatasetBase):
    """
    CIFAR-10-C 数据集，仅包含最高严重级别 (severity 5) 的数据。
    支持在 CIFAR-10 类别内部划分已知/未知类别。
    可以根据损坏类型过滤数据（所有数据都假定为 severity 5）。
    """
    dataset_dir_name = "cifar10c" # CIFAR-10-C 数据集文件夹的名称
                                 # 确保这个文件夹下是 severity 5 的数据

    def __init__(self, root, known_class_indices, corruption_filter=None):
        """
        初始化数据集。

        Args:
            root (str): 包含数据集文件夹的根目录。
            known_class_indices (list or range): 已知类别的索引列表 (基于 CIFAR10_ALL_CLASSNAMES)。
                                                例如 range(5) 表示前5个类别为已知。
            corruption_filter (str, optional): 如果提供，则只加载特定损坏类型的图像。
                                               例如 "gaussian_noise", "shot_noise"。
                                               文件名应以此字符串开头 (例如 "gaussian_noise_xxxx.png")。
                                               如果为 None，则加载该类别下所有（severity 5 的）损坏图像。
        """

        if known_class_indices is None:
            # 默认行为：所有类别都作为已知 (即标准的 CIFAR-10C)
            known_class_indices = range(10)
            
        root = os.path.abspath(os.path.expanduser(root))
        # 假设你的 cifar10c 目录直接包含 test 子目录，test 子目录内是类别文件夹
        # 并且这些类别文件夹内的图像都是 severity 5 的
        self.data_dir = os.path.join(root, self.dataset_dir_name, "test")

        if not os.path.isdir(self.data_dir):
             raise RuntimeError(f"CIFAR-10-C (Severity 5) 数据目录未找到: {self.data_dir}")

        # 文件名前缀过滤器，基于 corruption_filter
        # 假设文件名格式为: corruptiontype_imagename.png (例如: gaussian_noise_0001.png)
        self.filename_prefix = corruption_filter + "_" if corruption_filter else None


        print(f"初始化 CIFAR10CSeverity5KnownUnknown:")
        print(f"  数据目录: {self.data_dir} (期望为 Severity 5 数据)")
        print(f"  已知类别索引: {list(known_class_indices)}")
        print(f"  损坏过滤器: {corruption_filter if corruption_filter else '无 (所有可用的 Severity 5 损坏类型)'}")
        if self.filename_prefix:
            print(f"  文件名将以此开头: '{self.filename_prefix}'")


        # 读取数据 (使用 CIFAR10_ALL_CLASSNAMES 作为指导)
        all_items = self._read_cifar10c_s5_data(self.data_dir, CIFAR10_ALL_CLASSNAMES)

        super().__init__(test=all_items)

        # --- 设置我们自己的属性 ---
        self.all_classnames = CIFAR10_ALL_CLASSNAMES
        self.template = cifar10_template
        self.cupl_path = './gpt3_prompts/CuPL_prompts_cifar10.json' # 示例路径

        # 定义已知/未知索引和名称
        self.known_class_indices = sorted(list(set(known_class_indices))) #确保唯一和排序
        all_indices = list(range(len(self.all_classnames)))
        self.unknown_class_indices = sorted(list(set(all_indices) - set(self.known_class_indices)))

        self.known_classnames = [self.all_classnames[i] for i in self.known_class_indices]
        self.unknown_classnames = [self.all_classnames[i] for i in self.unknown_class_indices]

        print(f"  已知类别 ({len(self.known_classnames)}): {self.known_classnames}")
        print(f"  未知类别 ({len(self.unknown_classnames)}): {self.unknown_classnames}")
        print(f"  总共加载图像数: {len(all_items)}")
        if not all_items and self.filename_prefix :
            print(f"  警告: 当前损坏过滤器 '{corruption_filter}' 下没有加载到任何数据。")

        print(f"DEBUG in CIFAR10CSeverity5KnownUnknown: self.known_classnames length: {len(self.known_classnames)}")
        print(f"DEBUG in CIFAR10CSeverity5KnownUnknown: self.known_classnames: {self.known_classnames}")
        print(f"DEBUG in CIFAR10CSeverity5KnownUnknown: self.all_classnames length: {len(self.all_classnames)}")


    def _read_cifar10c_s5_data(self, data_dir, classnames_guide):
        items = []
        classname_to_label = {classname: i for i, classname in enumerate(classnames_guide)}

        folder_iterator = tqdm(classnames_guide, desc="读取类别文件夹 (Severity 5)")
        for classname_from_guide in folder_iterator:
            label = classname_to_label[classname_from_guide]
            class_folder_name = classname_from_guide # 文件夹名与类别名一致
            class_path = os.path.join(data_dir, class_folder_name)

            if not os.path.isdir(class_path):
                # print(f"警告: 类别文件夹 '{class_path}' 未找到，跳过。")
                continue

            try:
                imnames = listdir_nohidden(class_path)
            except FileNotFoundError: # 以防万一文件夹在迭代中消失
                print(f"警告: 类别文件夹 '{class_path}' 在列出文件时未找到。")
                continue

            if not imnames:
                continue
            
            folder_items_added = 0
            for imname in imnames:
                # 1. 损坏类型过滤 (基于前缀)
                #    如果 self.filename_prefix 为 None，则不进行过滤，加载所有文件。
                if self.filename_prefix and not imname.startswith(self.filename_prefix):
                    continue

                # 2. 扩展名检查
                if not imname.lower().endswith(('.png', '.jpg', '.jpeg')):
                    continue

                impath = os.path.join(class_path, imname)
                item = Datum(impath=impath, label=label, classname=classname_from_guide)
                items.append(item)
                folder_items_added += 1
            
            # if folder_items_added > 0:
            #    print(f"    从 '{class_folder_name}' 添加了 {folder_items_added} 个图像 (过滤器: '{self.filename_prefix or '无'}')")

        print(f"--- 为 '{data_dir}' 完成数据读取。总共返回图像数: {len(items)} ---")
        return items