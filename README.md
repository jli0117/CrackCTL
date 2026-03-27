# A Unified Contrastive Transfer Learning Framework for Effective Landslide Crack Segmentation in Data-Scarce Environments


![License](https://img.shields.io/badge/License-Apache--2.0-blue)

This repository contains the official PyTorch implementation of our paper. We propose a **Unified Contrastive Transfer Learning** framework to address the challenge of landslide crack segmentation in **data-scarce environments**. The framework leverages Transfer Learning (TL) for domain adaptation and Contrastive Learning (CL) to enhance feature representation, achieving robust detection even with limited labeled data.

![](assets/pipeline.png)

*Overview of the proposed framework for landslide crack segmentation.*

## 📄 Abstract
Landslides are catastrophic natural events that present substantial threats to human lives and infrastructure. Early detection of landslide surface cracks is crucial for understanding deformation mechanisms and predicting hazards. However, identifying these cracks in data-scarce environments remains challenging. This study presents a unified framework that integrates transfer learning (TL) and contrastive learning (CL) to improve the segmentation of landslide cracks. The framework utilizes pretraining on a concrete crack dataset, fine-tuned with landslide-specific data, and integrates CL to enhance performance in data-scarce environments. Three semantic segmentation models—fully convolutional network (FCN), high-resolution network (HRNet), and DeepLab v3—were tested on a custom mixed-slope crack dataset and a real-world case from the Livadea landslide. The results show that fine-tuning with TL enhanced model performance, with HRNet achieving the highest accuracy. CL further improved segmentation, especially with reduced fine-tuning data, boosting recall at the cost of slight precision trade-off. Real-world validation on the Livadea landslide confirmed the method's robustness, effectively detecting crack locations and distributions despite challenges like vegetation interference and blurred edges. This research highlights the TL-CL framework's potential for robust landslide crack detection in data-limited environments, offering a promising solution for large-scale monitoring and real-time hazard assessment.

![](assets/contrastive.png)

*The illustration of contrastive learning (conbining the segmentation loss and the CL loss).*

![](assets/bar_plot.png)

*Precision and recall scores for different models with and without CL at different fine-tuning data scales.*


## 🧰 Related Repositories
The following models are based on the implementations by [bubbliiiing](https://github.com/bubbliiiing).

| Model | Implementation Path |
| :--- | :--- |
| Unet | [bubbliiiing/unet-pytorch](https://github.com/bubbliiiing/unet-pytorch) |
| PSPnet | [bubbliiiing/pspnet-pytorch](https://github.com/bubbliiiing/pspnet-pytorch) |
| DeepLabv3+ | [bubbliiiing/deeplabv3-plus-pytorch](https://github.com/bubbliiiing/deeplabv3-plus-pytorch) |
| HRNet | [bubbliiiing/hrnet-pytorch](https://github.com/bubbliiiing/hrnet-pytorch) |

## ⚙️ Environment
The code is implemented based on **PyTorch**. Please make sure the following dependencies are installed.

- **PyTorch:** `1.2.0`

## 🚀 Training

### Training on Your Own Dataset
1.  Organize your dataset in the VOC format.
2.  Place your label images in `VOCdevkit/VOC2007/SegmentationClass`.
3.  Place your input images in `VOCdevkit/VOC2007/JPEGImages`.
4.  Run `voc_annotation.py` to generate the required text files for training.
5.  Open `train.py` and select your desired backbone network.
6.  Modify `num_classes` in `train.py` to `number_of_classes + 1`.
7.  Run `train.py` to start training.

### One-Shot Fine-Tuning
1.  After training, locate your pretrained weights. In `oneshot.py`, set the paths:
    ```python
    pretrained_path = r'/root/project/HRNet-Contrast/logs/ls_ft1/contrast/set1/best_epoch_weights.pth'
    oneshot_data_path = r'/root/project/HRNet-Contrast/one_shot_set'
    save_dir = r'/root/project/HRNet-Contrast/logs/ls_oneshot_metrics/'
    ```
2.  Place the fine-tuning data in the `one_shot_set` folder.
3.  Run `oneshot.py` to perform fine-tuning and save the new weights.

## 🔍 Prediction and Evaluation

### Using Custom Trained Weights
1.  Follow the training steps above to obtain your model weights.
2.  Open `hrnet.py` and modify the `_defaults` dictionary to match your trained model:
    ```python
    _defaults = {
        #---------------------------------------------------#
        #   model_path points to the weight file in the logs folder.
        #   Choose the one with lower validation loss.
        #   Lower validation loss indicates better generalization.
        #---------------------------------------------------#
        "model_path"        : r'/root/project/HRNet-Contrast/logs/ls_oneshot_metrics/.....pth',
        #--------------------------------#
        #   Number of classes to be distinguished + 1
        #--------------------------------#
        "num_classes"       : 3,
        #--------------------------------#
        #   Backbone network to use:
        #   hrnetv2_w18
        #   hrnetv2_w32
        #   hrnetv2_w48
        #--------------------------------#
        "backbone"          : "hrnetv2_w48",
        #--------------------------------#
        #   Input image size
        #--------------------------------#
        "input_shape"       : [480, 480],
        #-----------------------------------------------#
        #   mix_type controls the visualization mode:
        #
        #   mix_type = 0: Mix original and predicted image
        #   mix_type = 1: Show only the predicted image
        #   mix_type = 2: Remove background, keep only objects
        #-----------------------------------------------#
        "mix_type"          : 0,
        #-------------------------#
        #   Use CUDA? Set to False if no GPU is available.
        #-------------------------#
        "cuda"              : True,
    }
    ```
    **Note: The data to be predicted should be placed in the `real_data` folder.**
3.  In `predict.py`, select the appropriate parameters and set the data path.
4.  Run `predict.py` to perform prediction and print evaluation metrics.


## Data Availability
Data will be made available on request to the corresponding authors.


## Citation

If you find this code useful, please cite our paper:

```bibtex
@article{CrackCTL2026,
  title={A Unified Contrastive Transfer Learning Framework for Effective Landslide Crack Segmentation in Data-Scarce Environments},
  author={Qi Ge, Chenxi Zhang, Pengyuan Quan, Ming Sun, Liqiu Zhang, Wei Wei, Jin Li, Hongyue Sun},
  journal={Computers & Geosciences},
  note={Preprint submitted to Computers & Geosciences},
  year={2026}
}