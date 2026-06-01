from torchvision import transforms
from utils import *  # 沿用你原有工具函数
from datetime import datetime
# 新增：导入ACDC专属的数据增强器（根据你的dataset.py路径调整）
from datasets.dataset import RandomGenerator

class setting_config:
    """
    ACDC数据集训练配置（心脏分割任务）
    """
    # 1. 模型配置（沿用VM-UNet，适配ACDC单通道输入）
    network = 'vmunet'
    model_config = {
        'num_classes': 4,  # ACDC分割4类：背景+左心室+右心室+心肌
        'input_channels': 1,  # ACDC是单通道MRI图像
        'depths': [2,2,2,2],
        'depths_decoder': [2,2,2,1],
        'drop_path_rate': 0.2,
        'load_ckpt_path': './pre_trained_weights/vmamba_small_e238_ema.pth',
    }

    # 2. 数据集配置（直接调用指定路径，不复制）
    datasets = 'acdc'
    data_path = '/mnt/public/zy/pycharm_project/Swin-Unet-BTCV/data/ACDC/'  # ACDC数据集根路径

    # 3. 损失函数（多分类DiceLoss）
    # 或使用交叉熵+Dice混合损失（推荐，训练更稳定）
    criterion = CeDiceLoss(num_classes=4, loss_weight=[0.4, 0.6])

    # 4. 基础训练配置
    pretrained_path = './pre_trained/'
    num_classes = 4
    input_size_h = 256  # ACDC图像尺寸适配
    input_size_w = 256
    input_channels = 1  # 单通道MRI
    distributed = False
    local_rank = -1
    num_workers = 4  # 适当提高，加速H5文件读取
    seed = 42
    world_size = None
    rank = None
    amp = False
    gpu_id = '0'
    batch_size = 32  # ACDC单通道，可适当提高batch_size
    epochs = 300

    # 5. 工作目录（区分ACDC数据集）
    work_dir = 'results/' + network + '_' + datasets + '_' + datetime.now().strftime('%A_%d_%B_%Y_%Hh_%Mm_%Ss') + '/'

    # 6. 日志/验证/保存配置
    print_interval = 20
    val_interval = 10  # 每10轮验证一次
    save_interval = 100  # 每100轮保存最新模型
    threshold = 0.5  # 多分类时该参数仅用于可视化
    only_test_and_save_figs = False
    best_ckpt_path = ''  # 测试时填写最优模型路径
    img_save_path = 'results/vmunet_acdc_outputs/'
    save_visualization = True  # 开启测试图片保存

    # 7. 数据增强（适配ACDC单通道，沿用你提供的RandomGenerator）
    train_transformer = RandomGenerator(output_size=(input_size_h, input_size_w))  # 直接使用ACDC专属增强
    test_transformer = None  # 验证/测试集仅归一化，无增强

    # 8. 优化器配置（AdamW，适配多分类）
    opt = 'AdamW'
    if opt == 'AdamW':
        lr = 0.0001  # 多分类任务适当降低学习率
        betas = (0.9, 0.999)
        eps = 1e-8
        weight_decay = 1e-2
        amsgrad = False

    # 9. 学习率调度器
    sch = 'WP_CosineLR'
    if sch == 'WP_CosineLR':
        warm_up_epochs = 20  # 预热20轮

    # 10. 多分类评估配置
    ignore_label = 0  # 背景不参与部分指标计算
