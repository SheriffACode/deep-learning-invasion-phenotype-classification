# Classifying collective cancer invasion from simulated images

Can a single image distinguish a compact tumor from one shedding individual cells or advancing in groups? I compared a small convolutional neural network with ResNet18 and ResNet34 on images generated in CompuCell3D.

**ResNet34 reached 96.7% validation accuracy in the final epoch.** This result measures agreement with labels derived from simulation parameters. Performance on patient images remains an open question.

**[Explore all eight optimizer runs in the notebook](compare_optimizers.ipynb)** · The saved chart is viewable on GitHub. Run the notebook locally with Python 3 and Matplotlib.

## What the models saw

Each image captures a simulation at 700 Monte Carlo steps. The four target classes were no invasion (compact), single-cell invasion, bulk invasion and multimodal invasion. The last class combines more than one invasion pattern.

I resized images to 128 × 128 or 256 × 256 pixels, normalized the inputs and used inverse-frequency sampling to compensate for class imbalance. I trained the models in PyTorch and examined confusion matrices, learning curves and one-vs-rest ROC curves.

## What changed with the model?

| Model | Reported validation accuracy | Observation |
| --- | ---: | --- |
| SimpleCNN, 128 × 128 | About 94% at peak | Many errors involved bulk and multimodal invasion. |
| ResNet18 | Above 96% in the final epoch | Training accuracy passed 99% within ten epochs. |
| ResNet34 | 96.7% in the final epoch | Some bulk and compact patterns remained difficult to separate. |

The baseline and residual networks use different reporting points. The table summarizes the study and does not establish a statistically significant difference between architectures.

## Accuracy and loss tell different stories

In the SimpleCNN comparison, ReLU with Adam achieved 94.13% validation accuracy. ReLU with Adagrad came within 0.20 percentage points and had lower validation loss (0.1636 versus 0.2394). The choice of optimizer depends in part on whether the goal is to maximize correct labels or reduce the loss assigned to the predicted probabilities.

The comparison below reproduces the values recorded in the project report.

| Activation | Optimizer | Training loss | Validation loss | Validation accuracy |
| --- | --- | ---: | ---: | ---: |
| ReLU | Adam | 0.0241 | 0.2394 | 94.13% |
| ReLU | Adagrad | 0.0890 | 0.1636 | 93.93% |
| ReLU | RMSProp | 0.0254 | 0.3209 | 92.67% |
| Tanh | SGD | 0.2161 | 0.1875 | 91.84% |
| ReLU | SGD | 0.2362 | 0.2054 | 91.25% |
| Tanh | Adagrad | 1.3892 | 1.3430 | 70.54% |
| Tanh | Adam | 1.4092 | 1.4520 | 7.23% |
| Tanh | RMSProp | 1.4187 | 1.3627 | 6.04% |

## Scope

[DLProject2.ipynb](DLProject2.ipynb) contains the training and evaluation code. Run the notebook from a folder containing labeled_image_paths.csv, with one filename and label per image. The first cell lists the Python packages. The notebook saves curves, confusion matrices, ROC curves, sample predictions and checkpoints under Results/. Model selection uses the validation split. The image collection and original checkpoints stay outside Git. The table above records the historical experiment. For the cell-based modeling background, see [Collective cancer invasion in CompuCell3D](https://github.com/SheriffACode/tumor-invasion-model).

Sheriff A. Akeeb · Georgia State University
