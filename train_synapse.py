import torch
from torch import nn
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms

from datasets.dataset import RandomGenerator
from engine_synapse import *

from models.vmunet.vmunet import VMUNet

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # "0, 1, 2, 3"

from utils import *
from configs.config_setting_synapse import setting_config

import warnings

warnings.filterwarnings("ignore")


def main(config):
    print('#----------Creating logger----------#')
    sys.path.append(config.work_dir + '/')
    log_dir = os.path.join(config.work_dir, 'log')
    checkpoint_dir = os.path.join(config.work_dir, 'checkpoints')
    resume_model = os.path.join(checkpoint_dir, 'latest.pth')
    outputs = os.path.join(config.work_dir, 'outputs')
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)
    if not os.path.exists(outputs):
        os.makedirs(outputs)

    global logger
    logger = get_logger('train', log_dir)

    log_config_info(config, logger)

    print('#----------GPU init----------#')
    set_seed(config.seed)
    gpu_ids = [0]
    torch.cuda.empty_cache()
    gpus_type, gpus_num = torch.cuda.get_device_name(), torch.cuda.device_count()
    if config.distributed:
        print('#----------Start DDP----------#')
        dist.init_process_group(backend='nccl', init_method='env://')
        torch.cuda.manual_seed_all(config.seed)
        config.local_rank = torch.distributed.get_rank()

    print('#----------Preparing dataset----------#')
    train_dataset = config.datasets(base_dir=config.data_path, list_dir=config.list_dir, split="train",
                                    transform=transforms.Compose(
                                        [RandomGenerator(output_size=[config.input_size_h, config.input_size_w])]))
    train_sampler = DistributedSampler(train_dataset, shuffle=True) if config.distributed else None
    train_loader = DataLoader(train_dataset,
                              batch_size=config.batch_size // gpus_num if config.distributed else config.batch_size,
                              shuffle=(train_sampler is None),
                              pin_memory=True,
                              num_workers=config.num_workers,
                              sampler=train_sampler)

    val_dataset = config.datasets(base_dir=config.volume_path, split="test_vol", list_dir=config.list_dir)
    val_sampler = DistributedSampler(val_dataset, shuffle=False) if config.distributed else None
    val_loader = DataLoader(val_dataset,
                            batch_size=1,
                            shuffle=False,
                            pin_memory=True,
                            num_workers=config.num_workers,
                            sampler=val_sampler,
                            drop_last=True)

    print('#----------Prepareing Models----------#')
    model_cfg = config.model_config
    if config.network == 'vmunet':
        model = VMUNet(
            num_classes=model_cfg['num_classes'],
            input_channels=model_cfg['input_channels'],
            depths=model_cfg['depths'],
            depths_decoder=model_cfg['depths_decoder'],
            drop_path_rate=model_cfg['drop_path_rate'],
            load_ckpt_path=model_cfg['load_ckpt_path'],
        )
        model.load_from()
    else:
        raise Exception('Please prepare a right net!')

    if config.distributed:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model).cuda()
        model = DDP(model, device_ids=[config.local_rank], output_device=config.local_rank)
    else:
        model = torch.nn.DataParallel(model.cuda(), device_ids=gpu_ids, output_device=gpu_ids[0])

    print('#----------Prepareing loss, opt, sch and amp----------#')
    criterion = config.criterion
    optimizer = get_optimizer(config, model)
    scheduler = get_scheduler(config, optimizer)
    scaler = GradScaler()

    print('#----------Set other params----------#')
    # ==================== 初始化独立的跟踪变量 ====================
    max_dice = 0.0  # Dice 最佳记录
    min_hd95 = float('inf')  # HD95 最佳记录
    best_dice_epoch = 1  # Dice 最佳 epoch
    best_hd95_epoch = 1  # HD95 最佳 epoch
    start_epoch = 1

    if config.only_test_and_save_figs:
        print(f"Loading checkpoint from: {config.best_ckpt_path}")
        checkpoint = torch.load(config.best_ckpt_path, map_location=torch.device('cpu'))

        if 'model_state_dict' in checkpoint:
            checkpoint = checkpoint['model_state_dict']

        model_keys = list(model.state_dict().keys())
        ckpt_keys = list(checkpoint.keys())

        if model_keys[0].startswith('module.') and not ckpt_keys[0].startswith('module.'):
            new_state_dict = {'module.' + k: v for k, v in checkpoint.items()}
            checkpoint = new_state_dict
        elif not model_keys[0].startswith('module.') and ckpt_keys[0].startswith('module.'):
            new_state_dict = {k[7:]: v for k, v in checkpoint.items()}
            checkpoint = new_state_dict

        msg = model.load_state_dict(checkpoint, strict=True)
        print(f"Load state_dict result: {msg}")

        print('#----------Testing----------#')
        save_path = os.path.join(config.work_dir, 'predictions')
        os.makedirs(save_path, exist_ok=True)
        val_one_epoch(val_dataset, val_loader, model, 0, logger, config, test_save_path=save_path, val_or_test=True)
        return

    if os.path.exists(resume_model):
        print('#----------Resume Model and Other params----------#')
        checkpoint = torch.load(resume_model, map_location=torch.device('cpu'))
        model.module.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        saved_epoch = checkpoint['epoch']
        start_epoch += saved_epoch

        # ==================== 加载断点时，读取所有独立变量 ====================
        max_dice = checkpoint['max_dice']
        min_hd95 = checkpoint['min_hd95']
        best_dice_epoch = checkpoint['best_dice_epoch']
        best_hd95_epoch = checkpoint['best_hd95_epoch']
        loss = checkpoint['loss']

        log_info = f'resuming model from {resume_model}. resume_epoch: {saved_epoch}, Best Dice: {max_dice:.4f}, Best HD95: {min_hd95:.2f}'
        logger.info(log_info)

    # ==================== 训练循环：独立保存两个最佳模型 ====================
    print('#----------Training----------#')
    for epoch in range(start_epoch, config.epochs + 1):
        torch.cuda.empty_cache()
        if config.distributed:
            train_sampler.set_epoch(epoch)

        loss = train_one_epoch(
            train_loader,
            model,
            criterion,
            optimizer,
            scheduler,
            epoch,
            logger,
            config,
            scaler=scaler
        )

        # 动态验证频率
        val_interval = 50 if epoch < 200 else 10
        if epoch % val_interval == 0:
            logger.info(f"Start validation at epoch {epoch}...")
            mean_dice, mean_hd95 = val_one_epoch(val_dataset, val_loader, model, epoch, logger, config,
                                                 test_save_path=outputs, val_or_test=False)

            # --- 1. 检查并保存 Dice 最佳模型 ---
            if mean_dice > max_dice:
                print(f"[Best Dice] Epoch {epoch}: {mean_dice:.4f} (Update from {max_dice:.4f})")
                torch.save(model.module.state_dict(), os.path.join(checkpoint_dir, 'best_dice.pth'))
                max_dice = mean_dice
                best_dice_epoch = epoch

            # --- 2. 检查并保存 HD95 最佳模型 ---
            if mean_hd95 < min_hd95:
                print(f"[Best HD95] Epoch {epoch}: {mean_hd95:.2f} (Update from {min_hd95:.2f})")
                torch.save(model.module.state_dict(), os.path.join(checkpoint_dir, 'best_hd95.pth'))
                min_hd95 = mean_hd95
                best_hd95_epoch = epoch

            logger.info(
                f"[Val] Epoch {epoch:04d} | Dice: {mean_dice:.4f} | HD95: {mean_hd95:.2f} | Best Dice: {max_dice:.4f} | Best HD95: {min_hd95:.2f}")

        # 保存 latest.pth 用于断点续训
        torch.save(
            {
                'epoch': epoch,
                'max_dice': max_dice,
                'min_hd95': min_hd95,
                'best_dice_epoch': best_dice_epoch,
                'best_hd95_epoch': best_hd95_epoch,
                'loss': loss,
                'model_state_dict': model.module.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
            }, os.path.join(checkpoint_dir, 'latest.pth'))

    # ==================== 训练结束，重命名最佳模型 ====================
    print('#----------Testing and Renaming Best Models----------#')

    # 1. 处理 Dice 最佳模型
    dice_path = os.path.join(checkpoint_dir, 'best_dice.pth')
    if os.path.exists(dice_path):
        best_dice_weight = torch.load(dice_path, map_location='cpu')
        model.module.load_state_dict(best_dice_weight)
        # 跑一遍测试获取最终指标
        final_dice, final_hd95 = val_one_epoch(val_dataset, val_loader, model, best_dice_epoch, logger, config,
                                               test_save_path=outputs, val_or_test=True)
        new_name = f'best_dice-epoch{best_dice_epoch}-dice{final_dice:.4f}-hd95{final_hd95:.2f}.pth'
        os.rename(dice_path, os.path.join(checkpoint_dir, new_name))
        print(f'Saved: {new_name}')

    # 2. 处理 HD95 最佳模型
    hd95_path = os.path.join(checkpoint_dir, 'best_hd95.pth')
    if os.path.exists(hd95_path):
        best_hd95_weight = torch.load(hd95_path, map_location='cpu')
        model.module.load_state_dict(best_hd95_weight)
        # 跑一遍测试获取最终指标
        final_dice, final_hd95 = val_one_epoch(val_dataset, val_loader, model, best_hd95_epoch, logger, config,
                                               test_save_path=outputs, val_or_test=True)
        new_name = f'best_hd95-epoch{best_hd95_epoch}-dice{final_dice:.4f}-hd95{final_hd95:.2f}.pth'
        os.rename(hd95_path, os.path.join(checkpoint_dir, new_name))
        print(f'Saved: {new_name}')


if __name__ == '__main__':
    config = setting_config
    main(config)
