# import numpy as np
# from tqdm import tqdm
# import torch
# from torch.cuda.amp import autocast as autocast
# from sklearn.metrics import confusion_matrix
# from utils import save_imgs
#
#
# def train_one_epoch(train_loader,
#                     model,
#                     criterion,
#                     optimizer,
#                     scheduler,
#                     epoch,
#                     step,
#                     logger,
#                     config,
#                     writer):
#     '''
#     train model for one epoch
#     '''
#     # switch to train mode
#     model.train()
#
#     loss_list = []
#
#     for iter, data in enumerate(train_loader):
#         step += iter
#         optimizer.zero_grad()
#         images, targets = data
#         images, targets = images.cuda(non_blocking=True).float(), targets.cuda(non_blocking=True).float()
#
#         out = model(images)
#         loss = criterion(out, targets)
#
#         loss.backward()
#         optimizer.step()
#
#         loss_list.append(loss.item())
#
#         now_lr = optimizer.state_dict()['param_groups'][0]['lr']
#
#         writer.add_scalar('loss', loss, global_step=step)
#
#         if iter % config.print_interval == 0:
#             log_info = f'train: epoch {epoch}, iter:{iter}, loss: {np.mean(loss_list):.4f}, lr: {now_lr}'
#             print(log_info)
#             logger.info(log_info)
#     scheduler.step()
#     return step
#
#
# def val_one_epoch(test_loader,
#                     model,
#                     criterion,
#                     epoch,
#                     logger,
#                     config):
#     # switch to evaluate mode
#     model.eval()
#     preds = []
#     gts = []
#     loss_list = []
#     with torch.no_grad():
#         for data in tqdm(test_loader):
#             img, msk = data
#             img, msk = img.cuda(non_blocking=True).float(), msk.cuda(non_blocking=True).float()
#
#             out = model(img)
#             loss = criterion(out, msk)
#
#             loss_list.append(loss.item())
#             gts.append(msk.squeeze(1).cpu().detach().numpy())
#             if type(out) is tuple:
#                 out = out[0]
#             out = out.squeeze(1).cpu().detach().numpy()
#             preds.append(out)
#
#     if epoch % config.val_interval == 0:
#         preds = np.array(preds).reshape(-1)
#         gts = np.array(gts).reshape(-1)
#
#         y_pre = np.where(preds>=config.threshold, 1, 0)
#         y_true = np.where(gts>=0.5, 1, 0)
#
#         confusion = confusion_matrix(y_true, y_pre)
#         TN, FP, FN, TP = confusion[0,0], confusion[0,1], confusion[1,0], confusion[1,1]
#
#         accuracy = float(TN + TP) / float(np.sum(confusion)) if float(np.sum(confusion)) != 0 else 0
#         sensitivity = float(TP) / float(TP + FN) if float(TP + FN) != 0 else 0
#         specificity = float(TN) / float(TN + FP) if float(TN + FP) != 0 else 0
#         f1_or_dsc = float(2 * TP) / float(2 * TP + FP + FN) if float(2 * TP + FP + FN) != 0 else 0
#         miou = float(TP) / float(TP + FP + FN) if float(TP + FP + FN) != 0 else 0
#
#         log_info = f'val epoch: {epoch}, loss: {np.mean(loss_list):.4f}, miou: {miou}, f1_or_dsc: {f1_or_dsc}, accuracy: {accuracy}, \
#                 specificity: {specificity}, sensitivity: {sensitivity}, confusion_matrix: {confusion}'
#         print(log_info)
#         logger.info(log_info)
#
#     else:
#         log_info = f'val epoch: {epoch}, loss: {np.mean(loss_list):.4f}'
#         print(log_info)
#         logger.info(log_info)
#
#     return np.mean(loss_list)
#
#
# def test_one_epoch(test_loader,
#                     model,
#                     criterion,
#                     logger,
#                     config,
#                     test_data_name=None):
#     # switch to evaluate mode
#     model.eval()
#     preds = []
#     gts = []
#     loss_list = []
#     with torch.no_grad():
#         for i, data in enumerate(tqdm(test_loader)):
#             img, msk = data
#             img, msk = img.cuda(non_blocking=True).float(), msk.cuda(non_blocking=True).float()
#
#             out = model(img)
#             loss = criterion(out, msk)
#
#             loss_list.append(loss.item())
#             msk = msk.squeeze(1).cpu().detach().numpy()
#             gts.append(msk)
#             if type(out) is tuple:
#                 out = out[0]
#             out = out.squeeze(1).cpu().detach().numpy()
#             preds.append(out)
#             if i % config.save_interval == 0:
#                 save_imgs(img, msk, out, i, config.work_dir + 'outputs/', config.datasets, config.threshold, test_data_name=test_data_name)
#
#         preds = np.array(preds).reshape(-1)
#         gts = np.array(gts).reshape(-1)
#
#         y_pre = np.where(preds>=config.threshold, 1, 0)
#         y_true = np.where(gts>=0.5, 1, 0)
#
#         confusion = confusion_matrix(y_true, y_pre)
#         TN, FP, FN, TP = confusion[0,0], confusion[0,1], confusion[1,0], confusion[1,1]
#
#         accuracy = float(TN + TP) / float(np.sum(confusion)) if float(np.sum(confusion)) != 0 else 0
#         sensitivity = float(TP) / float(TP + FN) if float(TP + FN) != 0 else 0
#         specificity = float(TN) / float(TN + FP) if float(TN + FP) != 0 else 0
#         f1_or_dsc = float(2 * TP) / float(2 * TP + FP + FN) if float(2 * TP + FP + FN) != 0 else 0
#         miou = float(TP) / float(TP + FP + FN) if float(TP + FP + FN) != 0 else 0
#
#         if test_data_name is not None:
#             log_info = f'test_datasets_name: {test_data_name}'
#             print(log_info)
#             logger.info(log_info)
#         log_info = f'test of best model, loss: {np.mean(loss_list):.4f},miou: {miou}, f1_or_dsc: {f1_or_dsc}, accuracy: {accuracy}, \
#                 specificity: {specificity}, sensitivity: {sensitivity}, confusion_matrix: {confusion}'
#         print(log_info)
#         logger.info(log_info)
#
#     return np.mean(loss_list)

# ======================ISIC2018====================================
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import numpy as np
from tqdm import tqdm
from sklearn.metrics import confusion_matrix
from utils import *
import matplotlib.pyplot as plt


def train_one_epoch(train_loader,
                    model,
                    criterion,
                    optimizer,
                    scheduler,
                    epoch,
                    step,
                    logger,
                    config,
                    writer):
    model.train()
    loss_list = []
    for data in tqdm(train_loader):
        img, msk = data
        img, msk = img.cuda(non_blocking=True).float(), msk.cuda(non_blocking=True).float()

        optimizer.zero_grad()
        # 核心修复：移除 autocast 混合精度上下文，解决 BCELoss 兼容问题
        out = model(img)
        loss = criterion(out, msk)

        loss.backward()
        optimizer.step()
        loss_list.append(loss.item())

        if step % config.print_interval == 0:
            log_info = f'train: epoch {epoch}, iter:{step}, loss: {np.mean(loss_list):.4f}, lr: {optimizer.param_groups[0]["lr"]}'
            print(log_info)
            logger.info(log_info)
            writer.add_scalar('loss', loss.item(), step)
            writer.add_scalar('lr', optimizer.param_groups[0]["lr"], step)
        step += 1
    scheduler.step()
    return step


def val_one_epoch(test_loader,
                  model,
                  criterion,
                  epoch,
                  logger,
                  config):
    model.eval()
    preds = []
    gts = []
    loss_list = []
    f1_or_dsc = 0.0  # 初始化Dice系数
    with torch.no_grad():
        for data in tqdm(test_loader):
            img, msk = data
            img, msk = img.cuda(non_blocking=True).float(), msk.cuda(non_blocking=True).float()

            out = model(img)
            loss = criterion(out, msk)

            loss_list.append(loss.item())
            gts.append(msk.squeeze(1).cpu().detach().numpy())
            if type(out) is tuple:
                out = out[0]
            out = out.squeeze(1).cpu().detach().numpy()
            preds.append(out)

    if epoch % config.val_interval == 0:
        preds = np.array(preds).reshape(-1)
        gts = np.array(gts).reshape(-1)

        y_pre = np.where(preds >= config.threshold, 1, 0)
        y_true = np.where(gts >= 0.5, 1, 0)

        confusion = confusion_matrix(y_true, y_pre)
        TN, FP, FN, TP = confusion[0, 0], confusion[0, 1], confusion[1, 0], confusion[1, 1]

        accuracy = float(TN + TP) / float(np.sum(confusion)) if float(np.sum(confusion)) != 0 else 0
        sensitivity = float(TP) / float(TP + FN) if float(TP + FN) != 0 else 0
        specificity = float(TN) / float(TN + FP) if float(TN + FP) != 0 else 0
        f1_or_dsc = float(2 * TP) / float(2 * TP + FP + FN) if float(2 * TP + FP + FN) != 0 else 0
        miou = float(TP) / float(TP + FP + FN) if float(TP + FP + FN) != 0 else 0

        log_info = f'val epoch: {epoch}, loss: {np.mean(loss_list):.4f}, miou: {miou}, f1_or_dsc: {f1_or_dsc}, accuracy: {accuracy}, \
                specificity: {specificity}, sensitivity: {sensitivity}, confusion_matrix: {confusion}'
        print(log_info)
        logger.info(log_info)

    else:
        log_info = f'val epoch: {epoch}, loss: {np.mean(loss_list):.4f}'
        print(log_info)
        logger.info(log_info)

    # 同时返回损失和Dice系数
    return np.mean(loss_list), f1_or_dsc


def test_one_epoch(test_loader,
                    model,
                    criterion,
                    logger,
                    config):
    model.eval()
    preds = []
    gts = []
    loss_list = []
    with torch.no_grad():
        for i, data in enumerate(tqdm(test_loader)):
            img, msk = data
            img, msk = img.cuda(non_blocking=True).float(), msk.cuda(non_blocking=True).float()

            out = model(img)
            loss = criterion(out, msk)

            loss_list.append(loss.item())
            msk = msk.squeeze(1).cpu().detach().numpy()
            if type(out) is tuple:
                out = out[0]
            out = out.squeeze(1).cpu().detach().numpy()
            preds.append(out)
            gts.append(msk)
            # 核心修复：增加hasattr判断，避免save_visualization未定义报错
            if hasattr(config, 'save_visualization') and config.save_visualization:
                save_imgs(img, msk, out, i, config.work_dir + 'outputs/', config.datasets, config.threshold)

        preds = np.array(preds).reshape(-1)
        gts = np.array(gts).reshape(-1)

        y_pre = np.where(preds>=config.threshold, 1, 0)
        y_true = np.where(gts>=0.5, 1, 0)

        confusion = confusion_matrix(y_true, y_pre)
        TN, FP, FN, TP = confusion[0,0], confusion[0,1], confusion[1,0], confusion[1,1]

        accuracy = float(TN + TP) / float(np.sum(confusion)) if float(np.sum(confusion)) != 0 else 0
        sensitivity = float(TP) / float(TP + FN) if float(TP + FN) != 0 else 0
        specificity = float(TN) / float(TN + FP) if float(TN + FP) != 0 else 0
        f1_or_dsc = float(2 * TP) / float(2 * TP + FP + FN) if float(2 * TP + FP + FN) != 0 else 0
        miou = float(TP) / float(TP + FP + FN) if float(TP + FP + FN) != 0 else 0

        log_info = f'test, loss: {np.mean(loss_list):.4f}, miou: {miou}, f1_or_dsc: {f1_or_dsc}, accuracy: {accuracy}, \
                specificity: {specificity}, sensitivity: {sensitivity}, confusion_matrix: {confusion}'
        print(log_info)
        logger.info(log_info)

    return np.mean(loss_list)



def test_single_volume(image, label, model, classes, patch_size=[256, 256], test_save_path=None, case=None,
                       z_spacing=1):
    model.eval()
    with torch.no_grad():
        image = image.squeeze(0).cpu().detach().numpy()
        label = label.squeeze(0).cpu().detach().numpy()

        if len(image.shape) == 3:
            prediction = np.zeros_like(label)
            for ind in range(image.shape[0]):
                slice = image[ind, :, :]
                x, y = slice.shape[0], slice.shape[1]
                if x != patch_size[0] or y != patch_size[1]:
                    slice = zoom(slice, (patch_size[0] / x, patch_size[1] / y), order=3)
                input = torch.from_numpy(slice).unsqueeze(0).unsqueeze(0).float().cuda()
                out = model(input)
                if type(out) is tuple:
                    out = out[0]
                out = torch.argmax(out.squeeze(), dim=0).squeeze().cpu().detach().numpy()
                if x != patch_size[0] or y != patch_size[1]:
                    out = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
                prediction[ind] = out
        else:
            input = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).float().cuda()
            out = model(input)
            if type(out) is tuple:
                out = out[0]
            out = torch.argmax(out.squeeze(), dim=0).squeeze().cpu().detach().numpy()
            prediction = out

        metric_list = []
        for i in range(1, classes):
            metric_list.append(calculate_metric_percase(prediction == i, label == i))

        if test_save_path is not None:
            save_3D_img(image, prediction, label, test_save_path, case, z_spacing)

    return metric_list