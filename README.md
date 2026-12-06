# Deep Learning - Invasion Phenotype Classification

**Can a single image show whether a simulated tumor stays compact, sheds individual cells, or invades as a group?** I trained convolutional neural networks to distinguish four invasion patterns in CompuCell3D images. ResNet34 reached **96.7% validation accuracy** in the final epoch of the reported experiment.

Sheriff Akeeb · Mathematical Foundations of Deep Learning · Georgia State University · Spring 2025

[Training code](implementation/DLProject2.ipynb) · [Data](data/) · [Results](results/) · [Course references](course-materials/)

| Compact | Single-cell invasion | Bulk invasion | Multimodal invasion |
| --- | --- | --- | --- |
| ![Compact](data/examples/compact.png) | ![Single cells](data/examples/singles.png) | ![Bulk invasion](data/examples/bulk.png) | ![Multimodal](data/examples/multimodal.png) |

The four images above are original examples at 700 Monte Carlo steps. The labels describe simulated morphology. The study did not test clinical images.

## Why the class distribution matters

Of 15,771 labeled images, 11,125 were multimodal and only 954 showed single-cell invasion. A classifier that always picked the largest class would already score about 70.5%. I used inverse-frequency sampling in the weighted runs and checked class-level errors with confusion matrices and one-versus-rest ROC curves.

![Class balance and the eight optimizer results](results/comparison.png)

## From simulations to predictions

1. **Build the labels.** The study covered 8,400 parameter settings. The [simulation analysis notebooks](https://github.com/SheriffACode/tumor-invasion-model/tree/main/code/analysis_2025) extract morphology and classify the endpoints. The [manifest](data/labeled_image_paths.csv) connects each image to one of the four labels.
2. **Prepare inputs.** Resize to 128 × 128 or 256 × 256 pixels, convert to RGB and normalize. The notebook uses a stratified 70/30 image split. The held-out set was used to select models. Replicates can share parameter settings across the split.
3. **Compare architectures.** The 128-pixel SimpleCNN peaked around 94%. ResNet18 exceeded 96% validation accuracy. ResNet34 reached 96.7% in its final epoch. These figures summarize the course report.
4. **Inspect the trade-off.** ReLU with Adam gave the best final validation accuracy in the eight-run sweep at 94.13%. ReLU with Adagrad reached 93.93% with a lower validation loss of 0.1636. A 0.20 percentage point gap leaves little reason to choose by accuracy alone.

[Inspect all eight runs](results/ranking.csv) · [Open the original ResNet34 confusion matrix](results/resnet34_confusion.png)

## Run it on GitHub

[Open Run project](https://github.com/SheriffACode/deep-learning-invasion-phenotype-classification/actions/workflows/run-project.yml) and select **Run workflow** on `main`. Open the completed run and download the results under **Artifacts**. The workflow runs the label audit, four-image gallery and optimizer comparison. It has read-only access to the repository. If you are visiting the project, fork it and run the workflow from the Actions tab of your fork.

For a local run, use Python 3.11 in a fresh environment at the repository root.

```bash
python -m pip install -r requirements.txt
python run.py
```

[run.py](run.py) writes to `outputs/`. The [saved results](results/) remain available for comparison.

## Train on the full image collection

Install `python -m pip install -r implementation/training-requirements.txt`. Copy the [training notebook](implementation/DLProject2.ipynb) and [label file](data/labeled_image_paths.csv) into a working directory that contains the original `scan_iteration_*` folders. Start Jupyter there. A path in the CSV should resolve to an actual image before training. The four examples alone cannot support the full split.

Run the setup cell first, then the SimpleCNN, optimizer sweep and ResNet sections in order. The notebook writes its plots and model checkpoints under `Results/`. Pretrained weights may download on first use. The small GitHub workflow regenerates the study summaries without retraining a network. The [comparison notebook](implementation/compare_optimizers.ipynb) also works independently.

**Source** · Sheriff Akeeb, *Classifying Collective Cancer Invasion Phenotypes from Biophysical Simulations with CNNs*, May 5, 2025. The class counts are computed from the submitted CSV, the optimizer scores come from Table 1, and the example images and confusion matrix come from the project archive.
