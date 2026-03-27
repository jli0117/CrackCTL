import datetime
import os
from functools import partial

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.optim as optim
from torch.utils.data import DataLoader

from nets.hrnet import HRnet
from nets.hrnet_training import (get_lr_scheduler, set_optimizer_lr,
                                 weights_init)
from utils.callbacks import EvalCallback, LossHistory
from utils.dataloader import SegmentationDataset, seg_dataset_collate
from utils.utils import (download_weights, seed_everything, show_config,
                         worker_init_fn)
from utils.utils_fit import fit_one_epoch
from myloss import ContrastCELoss,ContrastAuxCELoss
from nets.hrnet_ocr import HighResolutionNet




class model_configs:

    contrast={
      "proj_dim": 256,
      "temperature": 0.07,
      "base_temperature": 0.07,
      "max_samples": 10000,
      "max_views": 20,
      "stride": 8,
      "warmup_iters": 5000,
      "loss_weight": 0.1,
      "use_rmi": False,
      "with_memory": True,
      "memory_size": 5000,
      "pixel_update_freq": 5
    }
    loss_weights={
        "corr_loss": 0.01,
        "aux_loss": 0.4,
        "seg_loss": 1.0
      }#给不使用contrast的时候用的

if __name__ == "__main__":

    all_set_path = "/root/project/HRNet-Contrast/All_set1/"
    for set_name in os.listdir(all_set_path):
        VOCdevkit_path  = os.path.join(all_set_path, set_name)+'/VOCdevkit'

        model_config = model_configs()
        loss = ContrastCELoss(model_config)
        use_contrast = True
        use_ocr =False
        evl_range = 1###############################################################原本4
        for i in range(evl_range):
            Cuda            = True
            seed            = 3
            distributed     = False          #是否开启分布式训练（多机多卡训练）
            sync_bn         = False           #True 时，多卡训练时会让不同 GPU 的 BatchNorm 统计信息同步，提升多卡训练的稳定性和精度。
            fp16            = False           #True 时，会用 torch.cuda.amp 进行自动混合精度训练，显著减少显存占用并加快训练速度
            #-----------------------------------------------------#
            #   num_classes     训练自己的数据集必须要修改的
            #                   自己需要的分类个数+1，如2+1
            #-----------------------------------------------------#
            num_classes     = 2
            #-------------------------------------------------------------------#
            #   所使用的的主干网络：
            #   hrnetv2_w18
            #   hrnetv2_w32
            #   hrnetv2_w48
            #-------------------------------------------------------------------#
            backbone        = "hrnetv2_w48"
            
            if use_ocr:
                loss = ContrastAuxCELoss(model_config)
            pretrained      = True
            #----------------------------------------------------------------------------------------------------------------------------#
            model_path      = '/root/project/HRNet-Contrast/logs/hunningtupre/hunningtu_pretrain.pth'#'/root/project/HRNet-Contrast/model_data/ocr_pretrain.pth'#"/root/project/HRNet-Contrast/model_data/hunningtu_pretrain.pth",'/root/project/HRNet-Contrast/model_data/hrnet_ocr_pascal_ctx_5618_torch11.pth'
            input_shape     = [256,256]
            
            #------------------------------------------------------------------#
            Init_Epoch          = 0
            Freeze_Epoch        = 500
            Freeze_batch_size   = 128
            #------------------------------------------------------------------#
            
            #------------------------------------------------------------------#
            UnFreeze_Epoch      = 1000 #训练的轮次就是这个
            Unfreeze_batch_size = 8
            
            Freeze_Train        = False       #############################################################################dong'jie'bu'fen

            
            #------------------------------------------------------------------#
            Init_lr             = 3e-2              #初始学习率3e-2
            Min_lr              = Init_lr * 0.01     #最小学习率
        
            #------------------------------------------------------------------#
            optimizer_type      = "sgd"              #优化器类型
            momentum            = 0.9                #动量
            weight_decay        = 1e-4               #权重衰减
        
            #------------------------------------------------------------------#
            lr_decay_type       = 'cos'
            #------------------------------------------------------------------#
            #   save_period     多少个epoch保存一次权值
            #------------------------------------------------------------------#
            save_period         = 5
            #------------------------------------------------------------------#
            #   save_dir        权值与日志文件保存的文件夹
            #------------------------------------------------------------------#
            if use_contrast == False:
                save_dir            = '/root/project/HRNet-Contrast/logs/huapo_weitiao1/no_contrast/'+set_name+'/'
                
                if not os.path.exists(save_dir):
                    os.mkdir(save_dir)
            if use_contrast == True:
                save_dir            = '/root/project/HRNet-Contrast/logs/huapo_weitiao1/contrast/'+set_name+'/'
                
                if not os.path.exists(save_dir):
                    os.mkdir(save_dir)
           




            eval_flag           = True
            eval_period         = 1



            
            #------------------------------------------------------------------#
            #   建议选项：
            #   种类少（几类）时，设置为True
            #   种类多（十几类）时，如果batch_size比较大（10以上），那么设置为True
            #   种类多（十几类）时，如果batch_size比较小（10以下），那么设置为False
            #------------------------------------------------------------------#
            dice_loss       = True
            #------------------------------------------------------------------#
            #   是否使用focal loss来防止正负样本不平衡
            #------------------------------------------------------------------#
            focal_loss      = False

            cls_weights     = np.ones([num_classes], np.float32)
            num_workers     = 4

            seed_everything(seed)
            #------------------------------------------------------#
            #   设置用到的显卡
            #------------------------------------------------------#
            ngpus_per_node = torch.cuda.device_count()


            # 否则用单机单卡/多卡普通训练

            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            local_rank = 0
            rank = 0


            
            #----------------------------------------------------#
            #   下载预训练权重
            #----------------------------------------------------#
            if pretrained:
                if distributed:
                    if local_rank == 0:
                        download_weights(backbone)  
                    dist.barrier()
                else:
                    download_weights(backbone)

            model   = HRnet(num_classes=num_classes, backbone=backbone, pretrained=pretrained)


            if not pretrained:
                weights_init(model)
            if model_path != '':
                #------------------------------------------------------#
                #   权值文件请看README，百度网盘下载
                #------------------------------------------------------#
                if local_rank == 0:
                    print('Load weights {}.'.format(model_path))
                
                #------------------------------------------------------#
                #   根据预训练权重的Key和模型的Key进行加载
                #------------------------------------------------------#
                model_dict      = model.state_dict()
                pretrained_dict = torch.load(model_path, map_location = device)
                load_key, no_load_key, temp_dict = [], [], {}
                for k, v in pretrained_dict.items():
                    if k in model_dict.keys() and np.shape(model_dict[k]) == np.shape(v):
                        temp_dict[k] = v
                        load_key.append(k)
                    else:
                        no_load_key.append(k)
                model_dict.update(temp_dict)
                model.load_state_dict(model_dict)
                #------------------------------------------------------#
                #   显示没有匹配上的Key
                #------------------------------------------------------#
                if local_rank == 0:
                    print("\nSuccessful Load Key:", str(load_key)[:500], "……\nSuccessful Load Key Num:", len(load_key))
                    print("\nFail To Load Key:", str(no_load_key)[:500], "……\nFail To Load Key num:", len(no_load_key))
                    print("\n\033[1;33;44m温馨提示，head部分没有载入是正常现象，Backbone部分没有载入是错误的。\033[0m")
            if use_ocr and model_path =='/root/project/HRNet-Contrast/model_data/hrnet_ocr_pascal_ctx_5618_torch11.pth':
                model.init_weights(model_path)
            #----------------------#
            #   记录Loss
            #----------------------#
            if local_rank == 0:
                time_str        = datetime.datetime.strftime(datetime.datetime.now(),'%Y_%m_%d_%H_%M_%S')
                log_dir         = os.path.join(save_dir, "loss_" + str(time_str))
                loss_history    = LossHistory(log_dir, model, input_shape=input_shape)
            else:
                loss_history    = None
                
            #------------------------------------------------------------------#
            #   torch 1.2不支持amp，建议使用torch 1.7.1及以上正确使用fp16
            #   因此torch1.2这里显示"could not be resolve"
            #------------------------------------------------------------------#
            if fp16:
                from torch.cuda.amp import GradScaler as GradScaler
                scaler = GradScaler()
            else:
                scaler = None

            model_train     = model.train()
            #----------------------------#
            #   多卡同步Bn
            #----------------------------#
            if sync_bn and ngpus_per_node > 1 and distributed:
                model_train = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model_train)
            elif sync_bn:
                print("Sync_bn is not support in one gpu or not distributed.")

            if Cuda:
                if distributed:
                    #----------------------------#
                    #   多卡平行运行
                    #----------------------------#
                    model_train = model_train.cuda(local_rank)
                    model_train = torch.nn.parallel.DistributedDataParallel(model_train, device_ids=[local_rank], find_unused_parameters=True)
                else:
                    model_train = torch.nn.DataParallel(model)
                    cudnn.benchmark = True
                    model_train = model_train.cuda()
            
            #---------------------------#
            #   读取数据集对应的txt
            #---------------------------#
            with open(os.path.join(VOCdevkit_path, "VOC2012/ImageSets/Segmentation/train.txt"),"r") as f:
                train_lines = f.readlines()
            with open(os.path.join(VOCdevkit_path, "VOC2012/ImageSets/Segmentation/val.txt"),"r") as f:
                val_lines = f.readlines()
            num_train   = len(train_lines)
            num_val     = len(val_lines)

            if local_rank == 0:
                show_config(
                    num_classes = num_classes, backbone = backbone, model_path = model_path, input_shape = input_shape, \
                    Init_Epoch = Init_Epoch, Freeze_Epoch = Freeze_Epoch, UnFreeze_Epoch = UnFreeze_Epoch, Freeze_batch_size = Freeze_batch_size, Unfreeze_batch_size = Unfreeze_batch_size, Freeze_Train = Freeze_Train, \
                    Init_lr = Init_lr, Min_lr = Min_lr, optimizer_type = optimizer_type, momentum = momentum, lr_decay_type = lr_decay_type, \
                    save_period = save_period, save_dir = save_dir, num_workers = num_workers, num_train = num_train, num_val = num_val
                )
                #---------------------------------------------------------#
                #   总训练世代指的是遍历全部数据的总次数
                #   总训练步长指的是梯度下降的总次数 
                #   每个训练世代包含若干训练步长，每个训练步长进行一次梯度下降。
                #   此处仅建议最低训练世代，上不封顶，计算时只考虑了解冻部分
                #----------------------------------------------------------#
                wanted_step = 1.5e4 if optimizer_type == "sgd" else 0.5e4
                total_step  = num_train // Unfreeze_batch_size * UnFreeze_Epoch
                if total_step <= wanted_step:
                    if num_train // Unfreeze_batch_size == 0:
                        raise ValueError('数据集过小，无法进行训练，请扩充数据集。')
                    wanted_epoch = wanted_step // (num_train // Unfreeze_batch_size) + 1
                    print("\n\033[1;33;44m[Warning] 使用%s优化器时，建议将训练总步长设置到%d以上。\033[0m"%(optimizer_type, wanted_step))
                    print("\033[1;33;44m[Warning] 本次运行的总训练数据量为%d，Unfreeze_batch_size为%d，共训练%d个Epoch，计算出总训练步长为%d。\033[0m"%(num_train, Unfreeze_batch_size, UnFreeze_Epoch, total_step))
                    print("\033[1;33;44m[Warning] 由于总训练步长为%d，小于建议总步长%d，建议设置总世代为%d。\033[0m"%(total_step, wanted_step, wanted_epoch))

            #------------------------------------------------------#
            #   主干特征提取网络特征通用，冻结训练可以加快训练速度
            #   也可以在训练初期防止权值被破坏。
            #   Init_Epoch为起始世代
            #   Interval_Epoch为冻结训练的世代
            #   Epoch总训练世代
            #   提示OOM或者显存不足请调小Batch_size
            #------------------------------------------------------#
            if True:
                UnFreeze_flag = False
                #------------------------------------#
                #   冻结一定部分训练
                #------------------------------------#
                if Freeze_Train:
                    for param in model.backbone.parameters():
                        param.requires_grad = False

                #-------------------------------------------------------------------#
                #   如果不冻结训练的话，直接设置batch_size为Unfreeze_batch_size
                #-------------------------------------------------------------------#
                batch_size = Freeze_batch_size if Freeze_Train else Unfreeze_batch_size

                #-------------------------------------------------------------------#
                #   判断当前batch_size，自适应调整学习率
                #-------------------------------------------------------------------#
                nbs             = 16
                lr_limit_max    = 5e-4 if optimizer_type == 'adam' else 1e-1
                lr_limit_min    = 3e-4 if optimizer_type == 'adam' else 5e-4
                Init_lr_fit     = min(max(batch_size / nbs * Init_lr, lr_limit_min), lr_limit_max)
                Min_lr_fit      = min(max(batch_size / nbs * Min_lr, lr_limit_min * 1e-2), lr_limit_max * 1e-2)

                #---------------------------------------#
                #   根据optimizer_type选择优化器
                #---------------------------------------#
                optimizer = {
                    'adam'  : optim.Adam(model.parameters(), Init_lr_fit, betas = (momentum, 0.999), weight_decay = weight_decay),
                    'sgd'   : optim.SGD(model.parameters(), Init_lr_fit, momentum = momentum, nesterov=True, weight_decay = weight_decay)
                }[optimizer_type]

                #---------------------------------------#
                #   获得学习率下降的公式
                #---------------------------------------#
                lr_scheduler_func = get_lr_scheduler(lr_decay_type, Init_lr_fit, Min_lr_fit, UnFreeze_Epoch)
                
                #---------------------------------------#
                #   判断每一个世代的长度
                #---------------------------------------#
                epoch_step      = num_train // batch_size
                epoch_step_val  = num_val // batch_size
                
                # if epoch_step == 0 or epoch_step_val == 0:
                #     raise ValueError("数据集过小，无法继续进行训练，请扩充数据集。")
                
                train_dataset   = SegmentationDataset(train_lines, input_shape, num_classes, True, VOCdevkit_path)
                val_dataset     = SegmentationDataset(val_lines, input_shape, num_classes, False, VOCdevkit_path)
            
                if distributed:
                    train_sampler   = torch.utils.data.distributed.DistributedSampler(train_dataset, shuffle=True,)
                    val_sampler     = torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=False,)
                    batch_size      = batch_size // ngpus_per_node
                    shuffle         = False
                else:
                    train_sampler   = None
                    val_sampler     = None
                    shuffle         = True

                gen             = DataLoader(train_dataset, shuffle = shuffle, batch_size = batch_size, num_workers = num_workers, pin_memory=True,
                                            drop_last = True, collate_fn = seg_dataset_collate, sampler=train_sampler, 
                                            worker_init_fn=partial(worker_init_fn, rank=rank, seed=seed))
                gen_val         = DataLoader(val_dataset  , shuffle = shuffle, batch_size = batch_size, num_workers = num_workers, pin_memory=True, 
                                            drop_last = True, collate_fn = seg_dataset_collate, sampler=val_sampler, 
                                            worker_init_fn=partial(worker_init_fn, rank=rank, seed=seed))

                #----------------------#
                #   记录eval的map曲线
                #----------------------#
                if local_rank == 0:
                    eval_callback   = EvalCallback(model, input_shape, num_classes, val_lines, VOCdevkit_path, log_dir, Cuda, \
                                                    eval_flag=eval_flag, period=eval_period)
                    
                else:
                    eval_callback   = None
                
                #---------------------------------------#
                #   开始模型训练
                #---------------------------------------#
                with open(log_dir+'/other_zhibiao.txt', 'w') as f:
                    pass
                for epoch in range(Init_Epoch, UnFreeze_Epoch):
                    #---------------------------------------#
                    #   如果模型有冻结学习部分
                    #   则解冻，并设置参数
                    #---------------------------------------#
                    if epoch >= Freeze_Epoch and not UnFreeze_flag and Freeze_Train:
                        batch_size = Unfreeze_batch_size

                        #-------------------------------------------------------------------#
                        #   判断当前batch_size，自适应调整学习率
                        #-------------------------------------------------------------------#
                        nbs             = 16
                        lr_limit_max    = 5e-4 if optimizer_type == 'adam' else 1e-1
                        lr_limit_min    = 3e-4 if optimizer_type == 'adam' else 5e-4
                        Init_lr_fit     = min(max(batch_size / nbs * Init_lr, lr_limit_min), lr_limit_max)
                        Min_lr_fit      = min(max(batch_size / nbs * Min_lr, lr_limit_min * 1e-2), lr_limit_max * 1e-2)
                        #---------------------------------------#
                        #   获得学习率下降的公式
                        #---------------------------------------#
                        lr_scheduler_func = get_lr_scheduler(lr_decay_type, Init_lr_fit, Min_lr_fit, UnFreeze_Epoch)
                            
                        for param in model.backbone.parameters():
                            param.requires_grad = True
                                    
                        gen             = DataLoader(train_dataset, shuffle = shuffle, batch_size = batch_size, num_workers = num_workers, pin_memory=True,
                                                    drop_last = True, collate_fn = seg_dataset_collate, sampler=train_sampler, 
                                                    worker_init_fn=partial(worker_init_fn, rank=rank, seed=seed))
                        gen_val         = DataLoader(val_dataset  , shuffle = shuffle, batch_size = batch_size, num_workers = num_workers, pin_memory=True, 
                                                    drop_last = True, collate_fn = seg_dataset_collate, sampler=val_sampler, 
                                                    worker_init_fn=partial(worker_init_fn, rank=rank, seed=seed))

                        UnFreeze_flag   = True

                    if distributed:
                        train_sampler.set_epoch(epoch)

                    set_optimizer_lr(optimizer, lr_scheduler_func, epoch)

                    precision_mean,recall_mean,f1_score_mean=fit_one_epoch(evl_range,model_train, model,loss_history,eval_callback, optimizer, epoch, epoch_step, epoch_step_val, gen, gen_val, UnFreeze_Epoch, Cuda, \
                        dice_loss, focal_loss, cls_weights, num_classes, fp16, scaler, save_period, save_dir,loss,use_contrast,local_rank)
                    with open(log_dir+'/other_zhibiao.txt', 'a') as f2:
                        f2.write(str(epoch+1))
                        f2.write('\n')
                        f2.write('Pr:'+str(precision_mean))
                        f2.write('\n')
                        f2.write('Re:'+str(recall_mean))
                        f2.write('\n')
                        f2.write('F1:'+str(f1_score_mean))
                        f2.write('\n')
                        
                        f2.write('\n')
                    if distributed:
                        dist.barrier()

                if local_rank == 0:
                    loss_history.writer.close()