#  =================================用于ISIC2018==================================================
import torch
from torch.utils.data import DataLoader
import timm
from datasets.dataset import NPY_datasets
from tensorboardX import SummaryWriter
from models.vmunet.vmunet import VMUNet

from engine import *
import os
import sys

from utils import *
from configs.config_setting import setting_config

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
    global writer
    writer = SummaryWriter(config.work_dir + 'summary')

    log_config_info(config, logger)

    print('#----------GPU init----------#')
    os.environ["CUDA_VISIBLE_DEVICES"] = config.gpu_id
    set_seed(config.seed)
    torch.cuda.empty_cache()

    print('#----------Preparing dataset----------#')
    train_dataset = NPY_datasets(config.data_path, config, train=True)
    train_loader = DataLoader(train_dataset,
                              batch_size=config.batch_size,
                              shuffle=True,
                              pin_memory=True,
                              num_workers=config.num_workers)
    val_dataset = NPY_datasets(config.data_path, config, train=False)
    val_loader = DataLoader(val_dataset,
                            batch_size=1,
                            shuffle=False,
                            pin_memory=True,
                            num_workers=config.num_workers,
                            drop_last=True)

    print('#----------Prepareing Model----------#')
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
        raise Exception('network in not right!')
    model = model.cuda()

    cal_params_flops(model, 256, logger)

    print('#----------Prepareing loss, opt, sch and amp----------#')
    criterion = config.criterion
    optimizer = get_optimizer(config, model)
    scheduler = get_scheduler(config, optimizer)

    print('#----------Set other params----------#')
    max_dice = 0.0  # Dice越高越好，初始值0
    start_epoch = 1
    best_epoch = 1

    if config.only_test_and_save_figs:
        checkpoint = torch.load(config.best_ckpt_path, map_location=torch.device('cpu'))
        model.load_state_dict(checkpoint)
        config.work_dir = config.img_save_path
        if not os.path.exists(config.work_dir + 'outputs/'):
            os.makedirs(config.work_dir + 'outputs/')
        loss = test_one_epoch(
            val_loader,
            model,
            criterion,
            logger,
            config,
        )
        return

    if os.path.exists(resume_model):
        print('#----------Resume Model and Other params----------#')
        checkpoint = torch.load(resume_model, map_location=torch.device('cpu'))
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        saved_epoch = checkpoint['epoch']
        start_epoch += saved_epoch
        max_dice, best_epoch, loss = checkpoint['max_dice'], checkpoint['best_epoch'], checkpoint['loss']

        log_info = f'resuming model from {resume_model}. resume_epoch: {saved_epoch}, max_dice: {max_dice:.4f}, best_epoch: {best_epoch}, loss: {loss:.4f}'
        logger.info(log_info)

    step = 0
    print('#----------Training----------#')
    for epoch in range(start_epoch, config.epochs + 1):

        torch.cuda.empty_cache()

        step = train_one_epoch(
            train_loader,
            model,
            criterion,
            optimizer,
            scheduler,
            epoch,
            step,
            logger,
            config,
            writer
        )

        loss, dice = val_one_epoch(
            val_loader,
            model,
            criterion,
            epoch,
            logger,
            config
        )

        # 基于Dice保存最优模型（每10轮验证一次）
        if epoch % config.val_interval == 0 and dice > max_dice:
            torch.save(model.state_dict(), os.path.join(checkpoint_dir, 'best.pth'))
            max_dice = dice
            best_epoch = epoch
            logger.info(f'Update best model! Best Dice: {max_dice:.4f} (Epoch {best_epoch})')

        # 按配置的save_interval=100保存最新模型
        if epoch % config.save_interval == 0:
            torch.save(
                {
                    'epoch': epoch,
                    'max_dice': max_dice,
                    'best_epoch': best_epoch,
                    'loss': loss,
                    'dice': dice,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                }, os.path.join(checkpoint_dir, 'latest.pth'))
            logger.info(f'Save latest model at epoch {epoch}')

    # ===================== 训练结束后加载best模型做最终测试 =====================
    best_model_path = os.path.join(checkpoint_dir, 'best.pth')
    if os.path.exists(best_model_path):
        print('#----------Testing with BEST MODEL----------#')
        # 加载最优模型权重
        best_weight = torch.load(best_model_path, map_location=torch.device('cpu'))
        model.load_state_dict(best_weight)
        # 使用最优模型执行完整测试（含指标计算、可视化保存）
        test_loss = test_one_epoch(
            val_loader,
            model,
            criterion,
            logger,
            config,
        )
        # 重命名最优模型，包含Dice和测试损失
        final_best_name = f'best-epoch{best_epoch}-dice{max_dice:.4f}-test_loss{test_loss:.4f}.pth'
        os.rename(
            best_model_path,
            os.path.join(checkpoint_dir, final_best_name)
        )
        logger.info(f'Final test completed! Best model renamed to: {final_best_name}')
    else:

        logger.warning('No best model found! Test with last epoch model instead.')
        test_loss = test_one_epoch(
            val_loader,
            model,
            criterion,
            logger,
            config,
        )


if __name__ == '__main__':
    config = setting_config
    main(config)
