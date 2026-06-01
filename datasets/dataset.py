from torch.utils.data import Dataset
import numpy as np
import os
from PIL import Image
import random
import h5py
import torch
from scipy import ndimage
from scipy.ndimage.interpolation import zoom
import re  # [新增] 用于提取 case name


class NPY_datasets(Dataset):
    def __init__(self, path_Data, config, train=True):
        super(NPY_datasets, self).__init__()  # 修复这一行
        if train:
            images_list = sorted(os.listdir(path_Data+'train/images/'))
            masks_list = sorted(os.listdir(path_Data+'train/masks/'))
            self.data = []
            for i in range(len(images_list)):
                img_path = path_Data+'train/images/' + images_list[i]
                mask_path = path_Data+'train/masks/' + masks_list[i]
                self.data.append([img_path, mask_path])
            self.transformer = config.train_transformer
        else:
            images_list = sorted(os.listdir(path_Data+'val/images/'))
            masks_list = sorted(os.listdir(path_Data+'val/masks/'))
            self.data = []
            for i in range(len(images_list)):
                img_path = path_Data+'val/images/' + images_list[i]
                mask_path = path_Data+'val/masks/' + masks_list[i]
                self.data.append([img_path, mask_path])
            self.transformer = config.test_transformer


    def __getitem__(self, indx):
        img_path, msk_path = self.data[indx]
        img = np.array(Image.open(img_path).convert('RGB'))
        msk = np.expand_dims(np.array(Image.open(msk_path).convert('L')), axis=2) / 255
        img, msk = self.transformer((img, msk))
        return img, msk

    def __len__(self):
        return len(self.data)


def random_rot_flip(image, label):
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()
    return image, label
#========================Synapse=========================

def random_rotate(image, label):
    angle = np.random.randint(-20, 20)
    image = ndimage.rotate(image, angle, order=0, reshape=False)
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    return image, label


class RandomGenerator(object):
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample['image'], sample['label']

        if random.random() > 0.5:
            image, label = random_rot_flip(image, label)
        elif random.random() > 0.5:
            image, label = random_rotate(image, label)
        x, y = image.shape
        if x != self.output_size[0] or y != self.output_size[1]:
            image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=3)  # why not 3?
            label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)
        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        label = torch.from_numpy(label.astype(np.float32))
        sample = {'image': image, 'label': label.long()}
        return sample


# ---------------------------------------------------------------------------
#  Synapse_dataset 以适配npy 格式
# ---------------------------------------------------------------------------
class Synapse_dataset(Dataset):
    def __init__(self, base_dir, list_dir, split, transform=None):
        self.transform = transform  # using transform in torch!
        self.split = split
        self.base_dir = base_dir  # 保存 base_dir 路径


        if split == "train":
            list_file = os.path.join(list_dir, "train_list.txt")
        else:
            # 兼容 test_vol, test, val
            list_file = os.path.join(list_dir, "test_list.txt")

        # 读取列表
        self.sample_list = []
        if os.path.exists(list_file):
            with open(list_file, 'r') as f:
                lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                if len(parts) == 2:
                    self.sample_list.append((parts[0], parts[1]))
        else:
            print(f"Warning: List file not found: {list_file}")

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        # 获取相对路径
        img_rel_path, label_rel_path = self.sample_list[idx]

        # 拼接绝对路径
        img_path = os.path.join(self.base_dir, img_rel_path)
        label_path = os.path.join(self.base_dir, label_rel_path)

        # 训练模式
        if self.split == "train":
            try:
                image = np.load(img_path)
                label = np.load(label_path)
            except Exception as e:
                print(f"Error loading {img_path}: {e}")
                # 防止崩坏的默认值
                image = np.zeros((224, 224), dtype=np.float32)
                label = np.zeros((224, 224), dtype=np.float32)

            sample = {'image': image, 'label': label}

            # 使用原始的 transform (RandomGenerator)
            if self.transform:
                sample = self.transform(sample)

            # 提取 case_name 用于日志 (正则匹配)
            case_name_match = re.search(r'(case\d+_slice\d+)', img_rel_path)
            sample['case_name'] = case_name_match.group(0) if case_name_match else "unknown_slice"
            return sample

        # 测试/验证模式
        else:
            try:
                image = np.load(img_path)
                label = np.load(label_path)
            except Exception as e:
                print(f"Error loading volume {img_path}: {e}")
                # 默认值
                image = np.zeros((10, 224, 224), dtype=np.float32)
                label = np.zeros((10, 224, 224), dtype=np.float32)

            sample = {'image': image, 'label': label}

            # 提取 case_name
            case_name_match = re.search(r'case(\d+)', img_rel_path)
            if case_name_match:
                sample['case_name'] = case_name_match.group(0)
            else:
                # 如果没匹配到 caseX，使用文件名
                sample['case_name'] = os.path.basename(img_rel_path).split('.')[0]

            return sample
