from torch.utils.data import DataLoader
from geoseg.losses import *
from geoseg.datasets.potsdam_dataset import *
from geoseg.models.Oneablation13 import Model
from catalyst.contrib.nn import Lookahead      #Catalyst 提供的 Lookahead 优化器包装器，用于优化训练过程
from catalyst import utils      #Catalyst 提供的工具函数，用于处理模型参数等

# training hparam
max_epoch = 105#最大训练轮数
ignore_index = len(CLASSES)#忽略的索引值，通常用于处理数据集中未标记的部分，这里等于类别总数
train_batch_size = 4
val_batch_size = 4
lr = 6e-4
weight_decay = 0.01
backbone_lr = 6e-5
backbone_weight_decay = 0.01
num_classes = len(CLASSES)
classes = CLASSES
weights_name = "potsdam"
weights_path = "model_weights/potsdam/{}".format(weights_name)
test_weights_name = "potsdam-v43"
log_name = 'potsdam/{}'.format(weights_name)#日志保存路径
monitor = 'val_F1'
monitor_mode = 'max'
save_top_k = 3
save_last = False
check_val_every_n_epoch = 1#每多少个 epoch 检查一次验证集
pretrained_ckpt_path = None # the path for the pretrained model weight
gpus = [6]  # default or gpu ids:[0] or gpu nums: 2, more setting can refer to pytorch_lightning
resume_ckpt_path = None  # whether continue training with the checkpoint, default None

#  定义网路模型
net = Model(num_classes=num_classes)

# 定义损失函数
loss = JointLoss(SoftCrossEntropyLoss(smooth_factor=0.05, ignore_index=ignore_index),
                 DiceLoss(smooth=0.05, ignore_index=ignore_index), 1.0, 1.0)
use_aux_loss = False

# define the dataloader

train_dataset = PotsdamDataset(data_root='./data/Potsdam/train', mode='train',
                                 mosaic_ratio=0.25, transform=train_aug)

val_dataset = PotsdamDataset(transform=val_aug)
test_dataset = PotsdamDataset(data_root='./data/Potsdam/test',
                                transform=val_aug)

train_loader = DataLoader(dataset=train_dataset,
                          batch_size=train_batch_size,
                          num_workers=4,
                          pin_memory=True,
                          shuffle=True,
                          drop_last=True)

val_loader = DataLoader(dataset=val_dataset,
                        batch_size=val_batch_size,
                        num_workers=4,
                        shuffle=False,
                        pin_memory=True,
                        drop_last=False)

# define the optimizer
layerwise_params = {"backbone.*": dict(lr=backbone_lr, weight_decay=backbone_weight_decay)}
net_params = utils.process_model_params(net, layerwise_params=layerwise_params)
base_optimizer = torch.optim.AdamW(net_params, lr=lr, weight_decay=weight_decay)
optimizer = Lookahead(base_optimizer)
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=2)

