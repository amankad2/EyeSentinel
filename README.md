# EyeSentinel

EyeSentinel is a six-class image classification project using photographs of the front of the eye. We used an ImageNet-pretrained ResNet18 to classify images as amebic, bacterial, fungal, noninfectious, normal, or viral.

Our main question was whether the model could distinguish these categories and whether additional image curation would improve performance. The longer-term goal is to explore smartphone-based referral support for community health workers. This project establishes an initial benchmark; it does not validate a diagnostic or referral tool.

## What We Did

We audited 1,916 source records from EyeWorld and FrontofEyeDx. The audit included image readability, dimensions, exact and near-duplicate checks, possible text and watermarks, image quality concerns, and label conflicts. Flagged images and labels were reviewed by the team, with decisions and reasons saved separately.

The preliminary modeling dataset contained 1,381 images. After applying updated reviews, the curated dataset contained 1,246 images. We kept the existing split assignments and left the original test images and labels unchanged.

| Dataset | Training | Validation | Test |
|---|---:|---:|---:|
| Original preliminary | 966 | 207 | 208 |
| Curated | 858 | 180 | 208 |

The finalized label review contained 41 resolved groups and 18 unresolved groups. Of the resolved groups, 29 had labels within our six classes. Fifteen newly eligible groups did not already have split assignments, so we saved them separately and did not add them to these experiments. Not every retained image or label was manually verified.

## Models and Training

We completed four ResNet18 experiments:

1. Full fine-tuning on the original preliminary dataset.
2. A frozen backbone on the original dataset, training only the final classifier.
3. Full fine-tuning on the curated dataset.
4. Partial fine-tuning on the curated dataset, training only `layer4` and the classifier.

Images were converted to RGB, resized to 224 × 224 with black padding to preserve their aspect ratio, and normalized using ImageNet mean and standard deviation. Training images received random horizontal flips with probability 0.5. Validation and test images were not augmented.

We used weighted cross-entropy to account for class imbalance, with weights calculated from each training set. Training used AdamW, batch size 32, weight decay 0.0001, seed 42, and up to 20 epochs. Checkpoints were selected using validation macro F1, with early-stopping patience of five epochs.

The full fine-tuning and frozen-backbone experiments used a learning rate of 0.0001. Partial fine-tuning used 0.00001 for `layer4` and 0.0001 for the classifier. Earlier parameters and batch normalization statistics remained fixed in that experiment.

## Main Results

We compared the original baseline and both curated models on the same 180 curated validation images.

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Original full fine-tuning | 64.4% | 0.5651 |
| Curated full fine-tuning | 61.7% | 0.5347 |
| Curated partial fine-tuning | 55.0% | 0.4686 |

The original baseline had the highest observed performance. The paired bootstrap interval for the macro F1 difference between curated full fine-tuning and the baseline included zero, so we did not establish a clear difference between those runs. Partial fine-tuning performed worse than the baseline, with its paired interval entirely below zero. These comparisons used one training seed per configuration.

On the original 207-image validation set, full fine-tuning reached 64.7% accuracy and macro F1 of 0.5506. The frozen-backbone model reached 48.3% accuracy and macro F1 of 0.3735. These results use a different validation set from the table above.

The original baseline achieved **62.0% accuracy and macro F1 of 0.4591 on 208 test images**. It correctly classified 68 of 71 normal images, but none of the 23 bacterial images. Overall accuracy therefore hides substantial differences between classes.

## Repository Organization

| Folder | Purpose |
|---|---|
| `notebooks/` | Main audit, curation, training, and comparison notebooks |
| `notebooks/supporting/` | Supporting review and label-processing notebooks |
| `demo/` | Prediction demo notebook, sample manifest, sample images, and predictions |
| `docs/` | Demo setup instructions and expected-output PDF |
| `models/` | Checkpoint access instructions |
| `manifests/` | Original and curated dataset manifests |
| `reviews/` | Saved quality and label review records |
| `results/` | Training records, evaluation tables, and model comparisons |
| `figures/` | Saved project figures |

## Run the Prediction Demo

The demo runs the original baseline checkpoint on six existing validation images, one per recorded class. It does not train the model. A CPU is sufficient.

### 1. Download the Checkpoint

Download the original baseline checkpoint from [Google Drive](https://drive.google.com/file/d/1-blN8GZrmoOOkirkS_mKPSeGMU-5DHLA/view?usp=sharing) and keep the filename `best_model.pt`.

This is the original fully fine-tuned model selected at epoch 9. Do not substitute a checkpoint from one of the other experiments.

### 2. Open the Notebook in Colab

Open [prediction_demo.ipynb](demo/prediction_demo.ipynb) in Google Colab. You can also select **File → Open notebook → GitHub** in Colab and search for `amankad2/EyeSentinel`.

Run the cells in order. When prompted, upload:

- `best_model.pt`
- A ZIP of the contents of `demo/sample_images/`, containing `sample_manifest.csv` and the six image files

Your repository keeps the six images and their manifest together in one folder:

```text
demo/
  prediction_demo.ipynb
  demo_predictions.csv
  sample_images/
    sample_manifest.csv
    Amebic Keratitis 002588.jpg
    Bacterial Corneal Ulcer 003530.jpg
    Non-infectious Keratitis 004278.jpg
    Normal Eye 003158.jpg
    Viral Keratitis 003452.jpg
    Viral Keratitis 003587.jpg
```

For the Colab upload, ZIP the seven files inside `demo/sample_images/`. The updated notebook accepts either files directly at the ZIP's top level or a containing `sample_images/` folder. It also accepts the original ZIP with class subfolders. Keep the image filenames unchanged. The manifest may still contain the original class-folder paths; the updated notebook also checks filenames directly inside the sample folder.

The notebook installs missing dependencies, loads the checkpoint, applies the evaluation preprocessing, and displays the predictions.

### 3. Check the Outputs

The demo saves `demo_predictions.csv`, `demo_predictions.png`, and `expected_demo_outputs.pdf` in `demo_outputs/`. In Colab, the CSV and PDF are also offered as downloads.

Compare your output with the saved [prediction CSV](demo/demo_predictions.csv) and [expected-output PDF](docs/expected_demo_outputs.pdf). The demo was checked against the saved original validation predictions, and all six predicted labels matched. Small numerical differences in scores can occur across hardware and library versions.

These six samples were selected by audit ID within each class, rather than by prediction correctness. Their results should not be used as a new estimate of model accuracy. Softmax scores are not calibrated clinical probabilities.

### Running Locally

Clone the repository and install the demo dependencies in a Python environment:

```bash
git clone https://github.com/amankad2/EyeSentinel.git
cd EyeSentinel
python -m pip install torch torchvision pandas Pillow matplotlib jupyter
jupyter notebook
```

Place the downloaded checkpoint at `models/best_model.pt`. Keep the six images and `sample_manifest.csv` together inside `demo/sample_images/`. Open `demo/prediction_demo.ipynb` and run all cells. The original sample demo was tested with Python 3.12, PyTorch 2.15.0+cpu, and torchvision 0.29.2+cpu.

## Reproducing the Training Experiments

The numbered notebooks document the workflow from the audit through the final comparisons. The original training notebooks were run in Google Colab using Google Drive paths and a Tesla T4 GPU. Running them requires access to the source datasets, metadata, saved manifests, and review inputs. Update the paths to match your own setup before running them.

The six-image demo is sufficient to reproduce sample inference, but it is not enough to retrain the models or recreate the full evaluation. Use the saved configurations and split manifests for each experiment rather than creating new splits. Training originally used PyTorch 2.14.1+cu130 and torchvision 0.29.1+cu130.

## Limitations

The dataset is small, class-imbalanced, and web-sourced. Quality review and label verification remain incomplete. Recorded duplicate-group and exact-hash checks found no overlap across splits, but patient identifiers were unavailable, so patient-level independence could not be confirmed.

The original and curated models used different validation sets for checkpoint selection. Evaluating them on a common subset improved comparability but did not remove that difference. Curation also changed training-set size, class balance, and some labels together, so we cannot isolate the effect of each change.

Bootstrap intervals describe image-sampling uncertainty for fixed checkpoints. They do not capture training-seed variability, label uncertainty, repeated validation use, or dependence between related images. The original test set had already been evaluated before the later experiments; later comparisons were guided by validation results.

The fungal demo sample has a source filename containing “Viral Keratitis,” while its recorded manifest label is fungal. We preserved the manifest label and documented the mismatch rather than treating it as independently confirmed.

We have not validated performance on independently collected smartphone images, clinical referral decisions, or mobile devices. Strong normal-image performance may partly reflect differences in source or photography, which would need further investigation.

## Data and Image Use

The images come from external sources. Inclusion in this research project does not establish permission for unrestricted reuse or redistribution. Check the original source terms before sharing or reusing images. Any license covering our code should not be assumed to cover the source images.

## Takeaway

This project provides a documented dataset audit and an initial comparison of ResNet18 training strategies. Additional curation did not clearly improve overall performance in these runs, and the model still struggled with important disease categories. Further label verification, repeated experiments, and independent patient data are needed before evaluating the longer-term referral application.
