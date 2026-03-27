import os

import torch
from nets.hrnet_training import (CE_Loss, Dice_loss, Focal_Loss,
                                     weights_init)
from tqdm import tqdm
import torch.nn.functional as F
from utils.utils import get_lr
from utils.utils_metrics import f_score
from sklearn.metrics import precision_recall_fscore_support
import torchvision

def Pr_Re_f1_score(inputs, target, beta=1, smooth = 1e-5, threhold = 0.5):
    n, c, h, w = inputs.size()
    nt, ht, wt, ct = target.size()
    if h != ht and w != wt:
        inputs = F.interpolate(inputs, size=(ht, wt), mode="bilinear", align_corners=True)
        
    temp_inputs = torch.softmax(inputs.transpose(1, 2).transpose(2, 3).contiguous().view(n, -1, c),-1)
    temp_target = target.view(n, -1, ct)

    #--------------------------------------------#
    #   计算dice系数
    #--------------------------------------------#
    temp_inputs = torch.gt(temp_inputs, threhold).float()
    tp = torch.sum(temp_target[...,:-1] * temp_inputs, axis=[0,1])
    fp = torch.sum(temp_inputs                       , axis=[0,1]) - tp
    fn = torch.sum(temp_target[...,:-1]              , axis=[0,1]) - tp
    precision = tp / (tp + fp + smooth)
    recall = tp / (tp + fn + smooth)
    
    precision = torch.mean(tp / (tp + fp + smooth))
    recall = torch.mean(tp / (tp + fn + smooth))

    score = ((1 + beta ** 2) * tp + smooth) / ((1 + beta ** 2) * tp + beta ** 2 * fn + fp + smooth)
    score = torch.mean(score)
    return precision,recall,score


def fit_one_epoch(evl_range,model_train, model, loss_history, eval_callback, optimizer, epoch, epoch_step, epoch_step_val, gen, gen_val, Epoch, cuda, dice_loss, focal_loss, cls_weights, num_classes, fp16, scaler, save_period, save_dir,loss_contrast,use_contrast, local_rank=0):
    total_loss      = 0
    total_f_score   = 0

    val_loss        = 0
    val_f_score     = 0

    if local_rank == 0:
        print('Start Train')
        pbar = tqdm(total=epoch_step,desc=f'Epoch {epoch + 1}/{Epoch}',postfix=dict,mininterval=0.3)
    model_train.train()
    for iteration, batch in enumerate(gen):
        if iteration >= epoch_step: 
            break
        imgs, pngs, labels = batch
        with torch.no_grad():
            weights = torch.from_numpy(cls_weights)
            if cuda:
                imgs    = imgs.cuda(local_rank)
                pngs    = pngs.cuda(local_rank)
                labels  = labels.cuda(local_rank)
                weights = weights.cuda(local_rank)

        optimizer.zero_grad()
        if not fp16:
            #----------------------#
            #   前向传播
            #----------------------#
            outputs = model_train(imgs)
            #----------------------#
            #  计算损失
            #----------------------#
            if use_contrast ==False :
                if focal_loss:
                    loss = Focal_Loss(outputs['seg'], pngs, weights, num_classes = num_classes)
                else:
                    loss = CE_Loss(outputs['seg'], pngs, weights, num_classes = num_classes)

                if dice_loss:
                    main_dice = Dice_loss(outputs['seg'], labels)
                    loss      = loss + main_dice







            #-----------------contrast loss -----------------#  
            if use_contrast ==True :
                loss = loss_contrast(outputs,pngs)
            
        
            # #-------------------------------#












            with torch.no_grad():
                #-------------------------------#
                #   计算f_score
                #-------------------------------#
                _f_score = f_score(outputs['seg'], labels)

            loss.backward()
            optimizer.step()
        else:
            from torch.cuda.amp import autocast
            with autocast():
                #----------------------#
                #   前向传播
                #----------------------#
                outputs = model_train(imgs)
                #----------------------#
                #   计算损失
                #----------------------#
                if use_contrast ==False :
                    if focal_loss:
                        loss = Focal_Loss(outputs['seg'], pngs, weights, num_classes = num_classes)
                    else:
                        loss = CE_Loss(outputs['seg'], pngs, weights, num_classes = num_classes)

                    if dice_loss:
                        main_dice = Dice_loss(outputs['seg'], labels)
                        loss      = loss + main_dice

                
                
                
                
                
                
                
                #-----------------contrast loss -----------------#  
                if use_contrast ==True :
                    loss = loss_contrast(outputs,pngs)
                #-------------------------------#









                with torch.no_grad():
                    #-------------------------------#
                    #   计算f_score
                    #-------------------------------#
                    _f_score = f_score(outputs['seg'], labels)

            #----------------------#
            #   反向传播
            #----------------------#
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
        total_loss      += loss.item()
        total_f_score   += _f_score.item()
        
        if local_rank == 0:
            pbar.set_postfix(**{'total_loss': total_loss / (iteration + 1), 
                                'f_score'   : total_f_score / (iteration + 1),
                                'lr'        : get_lr(optimizer)})
            pbar.update(1)

    if local_rank == 0:
        pbar.close()
        print('Finish Train')
        print('Start Validation')
        pbar = tqdm(total=epoch_step_val, desc=f'Epoch {epoch + 1}/{Epoch}',postfix=dict,mininterval=0.3)

    model_train.eval()
    precision_list = []
    recall_list = []
    f1_score_list = []
    for iteration, batch in enumerate(gen_val):
        if iteration >= epoch_step_val:
            break
        imgs, pngs, labels = batch
        with torch.no_grad():
            weights = torch.from_numpy(cls_weights)
            if cuda:
                imgs    = imgs.cuda(local_rank)
                pngs    = pngs.cuda(local_rank)
                labels  = labels.cuda(local_rank)
                weights = weights.cuda(local_rank)

            #----------------------#
            #   前向传播
            #----------------------#
            outputs     = model_train(imgs)
            #----------------------#
            #   损失计算
            #----------------------#
            if use_contrast ==False :
                if focal_loss:
                    loss = Focal_Loss(outputs['seg'], pngs, weights, num_classes = num_classes)
                else:
                    loss = CE_Loss(outputs['seg'], pngs, weights, num_classes = num_classes)

                if dice_loss:
                    main_dice = Dice_loss(outputs['seg'], labels)
                    loss  = loss + main_dice




            #-----------------contrast loss -----------------#  
            if use_contrast ==True :
                loss = loss_contrast(outputs,pngs)
            #-------------------------------#








            #-------------------------------#
            #   计算f_score
            #-------------------------------#
            _f_score    = f_score(outputs['seg'], labels)
            precision,recall,f1_score = Pr_Re_f1_score(outputs['seg'], labels)
            val_loss    += loss.item()
            val_f_score += _f_score.item()
            
            precision_list.append(precision.cpu().numpy())
            recall_list.append(recall.cpu().numpy())
            f1_score_list.append(f1_score.cpu().numpy())
        if local_rank == 0:
            pbar.set_postfix(**{'val_loss'  : val_loss / (iteration + 1),
                                'f_score'   : val_f_score / (iteration + 1),
                                'lr'        : get_lr(optimizer),
                                'Pr'        : sum(precision_list) / len(precision_list),
                                'Re'        : sum(recall_list) / len(recall_list),
                                'F1_score'  : sum(f1_score_list) / len(f1_score_list)})
            pbar.update(1)
    precision_mean = sum(precision_list) / len(precision_list)
    recall_mean = sum(recall_list) / len(recall_list)
    f1_score_mean = sum(f1_score_list) / len(f1_score_list)
    if local_rank == 0:
        pbar.close()
        print('Finish Validation')
        loss_history.append_loss(epoch + 1, total_loss / epoch_step, val_loss / epoch_step_val)
        eval_callback.on_epoch_end(epoch + 1, model_train)
        print('Epoch:'+ str(epoch + 1) + '/' + str(Epoch))
        print('Total Loss: %.3f || Val Loss: %.3f ' % (total_loss / epoch_step, val_loss / epoch_step_val))
        
        #-----------------------------------------------#
        #   保存权值
        #-----------------------------------------------#
        # if (epoch + 1) % save_period == 0 or epoch + 1 == Epoch:
        #     torch.save(model.state_dict(), os.path.join(save_dir, 'ep%03d-loss%.3f-val_loss%.3f.pth'%((epoch + 1), total_loss / epoch_step, val_loss / epoch_step_val)))

        if len(loss_history.val_loss) <= 1 or (val_loss / epoch_step_val) <= min(loss_history.val_loss):
            print('Save best model to best_epoch_weights.pth')
            torch.save(model.state_dict(), os.path.join(save_dir, "best_epoch_weights.pth"))
            
        torch.save(model.state_dict(), os.path.join(save_dir, "last_epoch_weights.pth"))
    return precision_mean,recall_mean,f1_score_mean
