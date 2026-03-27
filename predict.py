#----------------------------------------------------#
#   将单张图片预测、摄像头检测和FPS测试功能
#   整合到了一个py文件中，通过指定mode进行模式的修改。
#----------------------------------------------------#
import time
import os
import cv2
import numpy as np
from PIL import Image

from hrnet import HRnet_Segmentation

if __name__ == "__main__":
    #-------------------------------------------------------------------------#
    #   如果想要修改对应种类的颜色，到generate函数里修改self.colors即可
    #-------------------------------------------------------------------------#
    hrnet = HRnet_Segmentation()
    #----------------------------------------------------------------------------------------------------------#
    #   mode用于指定测试的模式：
    #   'predict'           表示单张图片预测，如果想对预测过程进行修改，如保存图片，截取对象等，可以先看下方详细的注释
    #   'video'             表示视频检测，可调用摄像头或者视频进行检测，详情查看下方注释。
    #   'fps'               表示测试fps，使用的图片是img里面的street.jpg，详情查看下方注释。
    #   'dir_predict'       表示遍历文件夹进行检测并保存。默认遍历img文件夹，保存img_out文件夹，详情查看下方注释。
    #   'export_onnx'       表示将模型导出为onnx，需要pytorch1.7.1以上。
    #----------------------------------------------------------------------------------------------------------#
    mode = "dir_predict"
    #-------------------------------------------------------------------------#
    #   count               指定了是否进行目标的像素点计数（即面积）与比例计算
    #   name_classes        区分的种类，和json_to_dataset里面的一样，用于打印种类和数量
    #
    #   count、name_classes仅在mode='predict'时有效
    #-------------------------------------------------------------------------#
    count           = False
    #name_classes    = ["background","aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor"]
    name_classes    = ["background","crack"]
    #----------------------------------------------------------------------------------------------------------#
    #   video_path          用于指定视频的路径，当video_path=0时表示检测摄像头
    #                       想要检测视频，则设置如video_path = "xxx.mp4"即可，代表读取出根目录下的xxx.mp4文件。
    #   video_save_path     表示视频保存的路径，当video_save_path=""时表示不保存
    #                       想要保存视频，则设置如video_save_path = "yyy.mp4"即可，代表保存为根目录下的yyy.mp4文件。
    #   video_fps           用于保存的视频的fps
    #
    #   video_path、video_save_path和video_fps仅在mode='video'时有效
    #   保存视频时需要ctrl+c退出或者运行到最后一帧才会完成完整的保存步骤。
    #----------------------------------------------------------------------------------------------------------#
    video_path      = 0
    video_save_path = ""
    video_fps       = 25.0
    #----------------------------------------------------------------------------------------------------------#
    #   test_interval       用于指定测量fps的时候，图片检测的次数。理论上test_interval越大，fps越准确。
    #   fps_image_path      用于指定测试的fps图片
    #   
    #   test_interval和fps_image_path仅在mode='fps'有效
    #----------------------------------------------------------------------------------------------------------#
    test_interval = 100
    fps_image_path  = "img/street.jpg"
    #-------------------------------------------------------------------------#
    #   dir_origin_path     指定了用于检测的图片的文件夹路径
    #   dir_save_path       指定了检测完图片的保存路径
    #   
    #   dir_origin_path和dir_save_path仅在mode='dir_predict'时有效
    #-------------------------------------------------------------------------#
    dir_origin_path = "/root/project/HRNet-Contrast/real_data/JPEGImages"
    #dir_origin_path = "/root/project/HRNet-Contrast/All_set/set1/VOCdevkit/VOC2012/JPEGImages"
    dir_save_path   = "/root/project/HRNet-Contrast/real_data"
    #dir_save_path   = "/root/project/HRNet-Contrast/All_set/set1/VOCdevkit/VOC2012/JPEGImages_out"
    #-------------------------------------------------------------------------#
    #   simplify            使用Simplify onnx
    #   onnx_save_path      指定了onnx的保存路径
    #-------------------------------------------------------------------------#
    simplify        = True
    onnx_save_path  = "model_data/models.onnx"

    if mode == "predict":
        '''
        predict.py有几个注意点
        1、该代码无法直接进行批量预测，如果想要批量预测，可以利用os.listdir()遍历文件夹，利用Image.open打开图片文件进行预测。
        具体流程可以参考get_miou_prediction.py，在get_miou_prediction.py即实现了遍历。
        2、如果想要保存，利用r_image.save("img.jpg")即可保存。
        3、如果想要原图和分割图不混合，可以把blend参数设置成False。
        4、如果想根据mask获取对应的区域，可以参考detect_image函数中，利用预测结果绘图的部分，判断每一个像素点的种类，然后根据种类获取对应的部分。
        seg_img = np.zeros((np.shape(pr)[0],np.shape(pr)[1],3))
        for c in range(self.num_classes):
            seg_img[:, :, 0] += ((pr == c)*( self.colors[c][0] )).astype('uint8')
            seg_img[:, :, 1] += ((pr == c)*( self.colors[c][1] )).astype('uint8')
            seg_img[:, :, 2] += ((pr == c)*( self.colors[c][2] )).astype('uint8')
        '''
        while True:
            img = input('Input image filename:')
            #/root/project/HRNet-Contrast/real_data/JPEGImages/图1.png
            #/root/project/HRNet-Contrast/real_data/JPEGImages/图2.png
            try:
                image = Image.open(img)
            except:
                print('Open Error! Try again!')
                continue
            else:
                #r_image = hrnet.detect_image(image, count=count, name_classes=name_classes)
                #r_image.show()

                r_image = hrnet.detect_image(image, count=count, name_classes=name_classes)

                # 保存到指定路径
                save_path = "/root/project/HRNet-Contrast/real_data"
                os.makedirs(save_path, exist_ok=True)
                base_name = os.path.basename(img)
                save_file = os.path.join(save_path, f"seg_{base_name}")
                r_image.save(save_file)
                print(f"结果已保存到: {save_file}")


    elif mode == "video":
        capture=cv2.VideoCapture(video_path)
        if video_save_path!="":
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            out = cv2.VideoWriter(video_save_path, fourcc, video_fps, size)

        ref, frame = capture.read()
        if not ref:
            raise ValueError("未能正确读取摄像头（视频），请注意是否正确安装摄像头（是否正确填写视频路径）。")

        fps = 0.0
        while(True):
            t1 = time.time()
            # 读取某一帧
            ref, frame = capture.read()
            if not ref:
                break
            # 格式转变，BGRtoRGB
            frame = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            # 转变成Image
            frame = Image.fromarray(np.uint8(frame))
            # 进行检测
            frame = np.array(hrnet.detect_image(frame))
            # RGBtoBGR满足opencv显示格式
            frame = cv2.cvtColor(frame,cv2.COLOR_RGB2BGR)
            
            fps  = ( fps + (1./(time.time()-t1)) ) / 2
            print("fps= %.2f"%(fps))
            frame = cv2.putText(frame, "fps= %.2f"%(fps), (0, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.imshow("video",frame)
            c= cv2.waitKey(1) & 0xff 
            if video_save_path!="":
                out.write(frame)

            if c==27:
                capture.release()
                break
        print("Video Detection Done!")
        capture.release()
        if video_save_path!="":
            print("Save processed video to the path :" + video_save_path)
            out.release()
        cv2.destroyAllWindows()

    elif mode == "fps":
        img = Image.open(fps_image_path)
        tact_time = hrnet.get_FPS(img, test_interval)
        print(str(tact_time) + ' seconds, ' + str(1/tact_time) + 'FPS, @batch_size 1')
    
    elif mode == "dir_predict":
        import os
        from tqdm import tqdm
        import numpy as np
        from PIL import Image
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, jaccard_score

        # --------------------参数--------------------
        n = 8            # 窗口大小比例 = 1/n
        step = 10         # 滑动步长
        fusion_mode = "weighted"   # 可选: override / average / vote / max / or / weighted
        num_classes = 2      # 背景+裂缝（二分类）
        mask_dir_path = "/root/project/HRNet-Contrast/real_data/SegmentationClass"  # 真值mask路径
        # -------------------------------------------

        img_names = os.listdir(dir_origin_path)
        for img_name in tqdm(img_names):
            if img_name.lower().endswith(('.bmp', '.dib', '.png', '.jpg', '.jpeg',
                                        '.pbm', '.pgm', '.ppm', '.tif', '.tiff')):
                image_path  = os.path.join(dir_origin_path, img_name)
                image       = Image.open(image_path).convert("RGB")
                w, h        = image.size

                # --- 窗口大小 ---
                win_w = w // n
                win_h = h // n

                # --- 初始化结果容器 ---
                if fusion_mode in ["average", "weighted"]:
                    canvas = np.zeros((h, w, 3), dtype=np.float32)
                    count_map = np.zeros((h, w, 1), dtype=np.float32)
                elif fusion_mode in ["vote"]:
                    vote_map = np.zeros((h, w, num_classes), dtype=np.int32)
                elif fusion_mode in ["max"]:
                    prob_map = np.zeros((h, w, num_classes), dtype=np.float32)
                elif fusion_mode in ["or"]:
                    final_mask = np.zeros((h, w), dtype=np.uint8)
                elif fusion_mode in ["override"]:
                    final_mask = np.zeros((h, w, 3), dtype=np.uint8)

                # --- 滑动窗口 ---
                for top in range(0, h, step):
                    for left in range(0, w, step):
                        right = min(left + win_w, w)
                        bottom = min(top + win_h, h)

                        sub_img = image.crop((left, top, right, bottom))
                        r_sub = hrnet.detect_image(sub_img)
                        r_sub = np.array(r_sub)

                        # ---------------- 不同融合模式 ----------------
                        if fusion_mode == "override":
                            final_mask[top:bottom, left:right] = r_sub

                        elif fusion_mode == "average":
                            canvas[top:bottom, left:right] += r_sub.astype(np.float32)
                            count_map[top:bottom, left:right] += 1

                        elif fusion_mode == "vote":
                            sub_mask = (np.sum(r_sub, axis=-1) > 0).astype(np.int32)
                            for c in range(num_classes):
                                vote_map[top:bottom, left:right, c] += (sub_mask == c).astype(np.int32)

                        elif fusion_mode == "max":
                            sub_mask = (np.sum(r_sub, axis=-1) > 0).astype(np.int32)
                            sub_prob = np.zeros((bottom-top, right-left, num_classes), dtype=np.float32)
                            sub_prob[sub_mask == 0, 0] = 1.0
                            sub_prob[sub_mask == 1, 1] = 1.0
                            prob_map[top:bottom, left:right] = np.maximum(
                                prob_map[top:bottom, left:right], sub_prob
                            )

                        elif fusion_mode == "or":
                            sub_mask = (np.sum(r_sub, axis=-1) > 0).astype(np.uint8)
                            final_mask[top:bottom, left:right] = np.maximum(
                                final_mask[top:bottom, left:right], sub_mask
                            )

                        elif fusion_mode == "weighted":
                            yy, xx = np.ogrid[:(bottom-top), :(right-left)]
                            cy, cx = (bottom-top)//2, (right-left)//2
                            weight = 1.0 / (1.0 + ((yy-cy)**2 + (xx-cx)**2))
                            weight = weight[..., None]
                            canvas[top:bottom, left:right] += r_sub.astype(np.float32) * weight
                            count_map[top:bottom, left:right] += weight

                # ------------------- 融合收尾 -------------------
                if fusion_mode == "average":
                    count_map[count_map == 0] = 1
                    canvas /= count_map
                    result = np.clip(canvas, 0, 255).astype(np.uint8)

                elif fusion_mode == "vote":
                    final_mask = np.argmax(vote_map, axis=-1)
                    result = np.zeros((h, w, 3), dtype=np.uint8)
                    result[final_mask == 1] = [255, 0, 0]

                elif fusion_mode == "max":
                    final_mask = np.argmax(prob_map, axis=-1)
                    result = np.zeros((h, w, 3), dtype=np.uint8)
                    result[final_mask == 1] = [255, 0, 0]

                elif fusion_mode == "or":
                    result = np.zeros((h, w, 3), dtype=np.uint8)
                    result[final_mask == 1] = [255, 0, 0]

                elif fusion_mode == "override":
                    result = final_mask

                elif fusion_mode == "weighted":
                    count_map[count_map == 0] = 1
                    canvas /= count_map
                    result = np.clip(canvas, 0, 255).astype(np.uint8)

                # --- 保存结果 ---
                r_full = Image.fromarray(result)
                if not os.path.exists(dir_save_path):
                    os.makedirs(dir_save_path)
                save_path = os.path.join(dir_save_path, img_name)
                r_full.save(save_path)
                print(f"保存结果到: {save_path}")

                # --- 评估指标计算 ---
                mask_path = os.path.join(mask_dir_path, img_name)
                if not os.path.exists(mask_path):
                    print(f"Warning: {mask_path} not found, skipping metrics calculation.")
                    continue
                true_mask = np.array(Image.open(mask_path).convert("L"))
                true_mask = (true_mask > 127).astype(np.uint8)
                pred_mask = np.array(r_full)[:,:,0]
                pred_mask = (pred_mask > 127).astype(np.uint8)

                y_true = true_mask.flatten()
                y_pred = pred_mask.flatten()

                acc = accuracy_score(y_true, y_pred)
                precision = precision_score(y_true, y_pred, zero_division=0)
                recall = recall_score(y_true, y_pred, zero_division=0)
                f1 = f1_score(y_true, y_pred, zero_division=0)
                iou = jaccard_score(y_true, y_pred, zero_division=0)

                print(f"{img_name} => Acc: {acc:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1-score: {f1:.4f}, IoU: {iou:.4f}")


                                                                
                
    elif mode == "export_onnx":
        hrnet.convert_to_onnx(simplify, onnx_save_path)
        
    else:
        raise AssertionError("Please specify the correct mode: 'predict', 'video', 'fps' or 'dir_predict'.")
  

print("over")