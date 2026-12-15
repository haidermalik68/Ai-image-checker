# AI Image Checker

A small web app that estimates whether an image was made by an AI image generator. You upload a picture and get one of three answers (**likely real**, **likely fake**, or **uncertain**), a confidence bar, and a heatmap of where the model looked.

**Live demo:** https://ai-image-checker-scci.onrender.com
The demo runs on a free server that sleeps when nobody is using it, so the first load can take about a minute.

<img width="700" height="436" alt="image" src="https://github.com/user-attachments/assets/fbd7eeb5-33a6-4931-b51f-9a74b23e28c4" />


> **Honest summary.** The detector is very reliable on images from the two generators it was trained on (Stable Diffusion 2.1 and XL), but often wrong on generators it has never seen (Midjourney, DALL-E 3, Stable Diffusion 3). Measuring that gap carefully is the main result of this project, and the app says so on the page.

---

## Contents

1. [Key findings](#key-findings)
2. [How it works](#how-it-works)
3. [The project, phase by phase](#the-project-phase-by-phase)
4. [Results in detail](#results-in-detail)
5. [Limitations](#limitations)
6. [Lessons learned](#lessons-learned)
7. [Repository structure](#repository-structure)
8. [Run it yourself](#run-it-yourself)
9. [Tech stack](#tech-stack)
10. [Roadmap](#roadmap)
11. [Credits and notes](#credits-and-notes)

---

## Key findings

| Question | Answer |
|---|---|
| Can a small CNN learn to spot images from generators it was trained on? | Yes. When the deployed model gives a verdict on SDXL, SD 2.1 or real photos, it is right 89% to 98% of the time. |
| Does that carry over to generators it has never seen? | No. On Midjourney, SD 3 and DALL-E 3 the verdicts were right only 20% to 37% of the time, and most of the mistakes were confident "real" answers. |
| Is a single training run trustworthy? | No. The same recipe, trained three times with different random seeds, caught between 18% and 66% of unseen fakes. |
| Does random blur during training fix the weakness? | Not clearly. It made training more stable, but did not clearly improve detection of unseen generators. |
| Does image compression matter? | Yes. Saving images as JPEG quality 50 lowered fake detection for every generator. |

---

## How it works

```mermaid
flowchart LR
    A[Uploaded image] --> B[Safety checks<br/>type, size, readable]
    B --> C[Prepare<br/>center square, 256x256, JPEG q95]
    C --> D[ResNet-18 in ONNX format]
    D --> E[Fake probability]
    D --> F[Heatmap]
    E --> G{Cutoffs<br/>30% and 80%}
    G --> H[Likely real / Uncertain / Likely fake]
    F --> I[Photo vs heatmap slider]
```

- **Model:** ResNet-18, pre-trained on ImageNet and fine-tuned for two classes (real, fake).
- **Verdict:** the fake probability is compared with two cutoffs. Below 30% is "likely real", above 80% is "likely fake", and anything in between is "uncertain". The cutoffs were chosen on a validation set, never on the test set.
- **Heatmap:** a Grad-CAM style map showing which regions pushed the model toward "fake". It shows where the model looked, not proof of anything.
- **Privacy:** uploaded images are processed in memory and are not saved.

---

## The project, phase by phase

### Phase 1: Data
- **Dataset:** MS COCOAI (Defactify Image Dataset) from Hugging Face. It contains real MS COCO photos plus fakes from five generators: Stable Diffusion 2.1, SDXL, Stable Diffusion 3, DALL-E 3 and Midjourney v6.
- **Sample used:** 6,000 real images and 3,000 from each generator (21,000 total), streamed from Hugging Face so the full dataset never had to be downloaded.
- **Preprocessing, the same for every image:** center-crop to a square, resize to 256x256, save as JPEG (quality 95).
- **Why that matters:** the sources differ in many ways that have nothing to do with "real vs fake". Original sizes ranged from 270 px (DALL-E 3) to 1024 px (SDXL, SD 3), and real photos were rectangles. A model can latch onto such differences. An early version of the preprocessing squeezed real photos into squares while the fakes were already square, which would have taught the model a shortcut. Cropping instead of squeezing fixed it.
- **Split, decided before any training:**

| Set | Contents | Images |
|---|---|---|
| Train | 3,600 real, 1,800 SD 2.1, 1,800 SDXL | 7,200 |
| Validation | 600 real, 300 SD 2.1, 300 SDXL | 1,200 |
| Test | 1,800 real, 900 SD 2.1, 900 SDXL, plus **all** 3,000 each of **SD 3, DALL-E 3 and Midjourney** | 12,600 |

The three generators that appear only in the test set are the **unseen generators**. They are the honest exam.

### Phase 2: Model
- ResNet-18 fine-tuned for 5 epochs (Adam, learning rate 1e-4, batch size 32). Training images get a random 224x224 crop and a random flip.
- The first training run did not learn (loss stuck, accuracy near 50%). The cause was a single misplaced line, `optimizer.zero_grad()`, in the training loop. After the fix, validation accuracy reached about 0.91.
- Results are reported **per generator**, never as one combined number, because the test set is unbalanced.

### Phase 3: Testing it honestly
- **3.1 Robustness:** the test images were re-scored after JPEG compression (quality 50) and after shrinking to 128 px and enlarging back.
- **3.2 Shortcut experiment:** the model was trained three times with different seeds, with and without random shrink-and-enlarge augmentation, to see whether blur-robustness helps and how much one run can be trusted.
- **3.3 Explanations:** Grad-CAM heatmaps on 12 random test images.
- **3.4 Confidence:** cutoffs chosen on the validation set, then measured once on the test set.

### Phase 4: Web app
- **Backend:** FastAPI with `GET /health` and `POST /predict`. Uploads are limited to 5 MB and must be JPEG, PNG or WebP. Bad files get a clear error.
- **Frontend:** a single HTML page with drag-and-drop, paste, an animated probability gauge, a slider to compare the photo with the heatmap, and a "How reliable is this?" section.
- **Tests:** 18 automated tests cover the verdict logic, image preparation, model output, flat images, and the web endpoints including bad uploads.

### Phase 5: Making it light and deploying it
- **Export to ONNX:** the model is exported to ONNX (44.8 MB) and run with ONNX Runtime, so the live app does not need PyTorch. The heatmap is computed inside the exported model, with no gradients needed.
- **Checked against the original:** on a real photo and on random noise, ONNX and PyTorch gave the same fake probability to five decimals, and the heatmaps differed by less than 0.000003. Flat and blank images are covered by the automated tests.
- **A bug the tests caught:** on blank or single-colour images, the first ONNX export returned a heatmap full of NaN ("not a number"). The cause was in the exported graph. The fix was to move the final division into the app, where all-zero heatmaps stay zeros, plus permanent tests for black, white and flat images.
- **Deployment:** hosted on Render's free plan.

---

## Results in detail

Tables 1 and 2 are from **one specific model**: the deployed model (`shrink_aug_seed1`), trained with the random shrink-and-enlarge augmentation, last epoch, evaluated on the 12,600-image test set. Tables 3 and 4 come from other training runs, as labelled. Values are fractions of images, rounded.

### 1. Plain accuracy (single 0.5 cutoff)

| Source | Seen in training? | Correct |
|---|---|---|
| SDXL | yes | 0.951 |
| SD 2.1 | yes | 0.879 |
| Real photos | n/a | 0.776 |
| DALL-E 3 | no | 0.468 |
| Midjourney v6 | no | 0.334 |
| SD 3 | no | 0.361 |

### 2. With the "uncertain" answer (cutoffs 0.3 and 0.8)

The cutoffs were picked on validation: the combination that answers the most images while staying at least 90% accurate when it answers (69.9% of validation images answered, 90.2% accuracy).

| Source | Correct | Uncertain | Wrong | Accuracy when it answers |
|---|---|---|---|---|
| SDXL (seen) | 0.769 | 0.212 | 0.019 | 98% |
| SD 2.1 (seen) | 0.594 | 0.367 | 0.039 | 94% |
| Real photos | 0.649 | 0.273 | 0.078 | 89% |
| DALL-E 3 (unseen) | 0.204 | 0.453 | 0.343 | 37% |
| SD 3 (unseen) | 0.151 | 0.357 | 0.492 | 24% |
| Midjourney v6 (unseen) | 0.137 | 0.328 | 0.535 | 20% |

The "uncertain" zone works for what the model knows. For unseen generators it does not protect the user: the model is often confidently wrong, usually by calling an AI image "real". Validation contains only seen generators, so the 90% target could not warn us about this.

### 3. How much does a single run vary?

Same recipe, three random seeds. "Unseen average" is the mean accuracy over SD 3, DALL-E 3 and Midjourney.

| Training recipe | Seed | Real | SD 2.1 | SDXL | Unseen average |
|---|---|---|---|---|---|
| Baseline | 1 | 0.893 | 0.643 | 0.738 | 0.182 |
| Baseline | 2 | 0.586 | 0.974 | 0.977 | 0.663 |
| Baseline | 3 | 0.654 | 0.927 | 0.912 | 0.514 |
| Random shrink | 1 | 0.776 | 0.879 | 0.951 | 0.388 |
| Random shrink | 2 | 0.664 | 0.947 | 0.964 | 0.457 |
| Random shrink | 3 | 0.782 | 0.901 | 0.950 | 0.336 |

- Baseline mean on unseen generators: about 0.45. Random shrink mean: about 0.39.
- The rule for calling the augmentation a success was fixed before the experiment: it had to beat the baseline by more than the baseline's own spread without hurting real-photo accuracy. **It did not.**
- The shrink runs were more consistent with each other. With only three runs each, treat that as a hint.
- There is a trade-off between real and fake accuracy: the baseline run that caught the most unseen fakes (seed 2) also flagged 41% of real photos as fake.

### 4. Robustness to compression and blur

From one earlier full-test run of a model from the baseline recipe ("Run B"). Accuracy per source:

| Source | Original | JPEG quality 50 | Shrink to 128 and back |
|---|---|---|---|
| Real | 0.958 | 0.973 | 0.820 |
| SD 2.1 | 0.846 | 0.646 | 0.929 |
| SDXL | 0.956 | 0.838 | 0.970 |
| Midjourney | 0.309 | 0.130 | 0.280 |
| SD 3 | 0.186 | 0.094 | 0.352 |
| DALL-E 3 | 0.080 | 0.030 | 0.392 |

- **Compression hurts fake detection** for every generator, so images that went through messaging apps are harder to judge.
- **Blur pushes the model toward "fake"**: unseen generators rise, but real photos drop from 0.958 to 0.820. That is not better detection, it is more "fake" answers for everything. It suggests the model partly uses sharpness, a shortcut.

### 5. What the heatmaps show
On 12 random test images, the hottest areas were often on edges, image borders and backgrounds, with no clear sign that the model focuses on the actual generator traces. No explanation is claimed.

---

## Limitations

- **Narrow training data:** only two generators (SD 2.1 and SDXL, which are close relatives) and one source of real photos (MS COCO). Phone photos, screenshots and images from messaging apps were not tested.
- **Fails on newer generators:** see the results above. Images from tools such as Midjourney, DALL-E 3 and SD 3 are often called real.
- **Preprocessing can hide evidence:** images are shrunk by different amounts to reach 256x256, which can blur the faint traces a detector needs and may leave resolution shortcuts.
- **One model, one run:** the results describe this specific trained model. Other seeds behaved very differently.
- **Validation cannot see unseen generators**, so it could not warn about the generalization gap.
- **Heatmaps are not explanations.** They show where the model looked, not why.
- **Free hosting:** the demo server sleeps when idle and has little CPU and memory, so it can be slow.
- **Not a decision tool:** do not use the verdict as proof, for accusations, or for any legal, journalistic or safety decision.

---

## Lessons learned

1. **Shortcuts hide in the data.** File format, image size and stretching can separate real from fake without any "fakeness" involved. Audit how each source differs before training, and treat every source identically.
2. **Order inside a training loop matters.** Clearing gradients between the backward pass and the optimizer step silently turns off learning. The symptoms were a flat loss and 50% accuracy.
3. **One run is not a result.** The same recipe ranged from 0.18 to 0.66 on unseen generators. Report ranges, and name every checkpoint so one cannot be overwritten by accident (this happened once and made two sets of numbers impossible to compare directly).
4. **Fix the test and the rules first.** The unseen-generator split and the success rule for each experiment were decided before looking at results.
5. **Tests catch real bugs.** The blank-image NaN problem was found by an automated test, not by manual use.
6. **Check hosting rules before building on them.** Hugging Face Docker Spaces turned out to need a paid plan, which changed the deployment plan.
7. **Say what the model cannot do.** A visible reliability note on the page matters more than a good-looking demo.

---

## Repository structure

```
Ai-image-checker/
  app/
    main.py              FastAPI server: /, /health, /predict
    inference.py         image preparation, ONNX model call, verdict, heatmap overlay
    static/index.html    the web page
  dev/
    torch_model.py       PyTorch reference code (used only for export and comparison)
    torch_gradcam.py     PyTorch Grad-CAM reference
  models/
    model.onnx           the exported model (44.8 MB)
    thresholds.json      the two cutoffs and the model name
  notebooks/             Colab notebooks: data preparation, training, evaluation
  results/               result tables and figures (CSV and PNG)
  data/                  small CSV files: image lists and train / validation / test splits
  tests/                 automated tests (18)
  export_onnx.py         exports the model to ONNX and checks it against PyTorch
  requirements.txt       what the live app needs
  requirements-dev.txt   extra tools for development and export
  pytest.ini
```

The 21,000 images and the PyTorch checkpoints (`*.pt`) are not stored in the repository. The notebooks rebuild the images from Hugging Face.

---

## Run it yourself

**The web app** (Windows PowerShell; on macOS or Linux the activation command differs):

```powershell
git clone https://github.com/haidermalik68/Ai-image-checker.git
cd Ai-image-checker
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app
```

Then open http://127.0.0.1:8000/ in your browser.

**The tests:**

```powershell
pip install -r requirements-dev.txt
pytest
```

The development requirements do not include PyTorch. It is only needed to re-export the model:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -X utf8 export_onnx.py
```

**Retraining:** open the notebooks in Google Colab (a free T4 GPU is enough). They stream the dataset, prepare the images, train, and evaluate. Trained models and the image archive were kept on Google Drive.

---

## Tech stack

- **Machine learning:** PyTorch, torchvision (ResNet-18 transfer learning), scikit-learn (metrics), ONNX and ONNX Runtime
- **Data:** Hugging Face `datasets` (streaming), pandas, NumPy, Pillow
- **Backend:** FastAPI, Uvicorn
- **Frontend:** plain HTML, CSS and JavaScript (no framework)
- **Testing:** pytest and FastAPI's test client
- **Tools and hosting:** Google Colab, Git and GitHub, Render (free plan)

---

## Roadmap

Planned improvements, each to be measured on the same unseen-generator table so every change is judged by evidence:

1. **Leave-one-generator-out experiment:** train on four generators, test on the fifth, repeated for each, to measure whether more variety helps.
2. **A model trained on all five generators**, tested on a **new image source** the model has never seen.
3. **JPEG and blur augmentation** for robustness to compressed images.
4. **More real-photo sources** to reduce false alarms on real pictures.
5. **A different feature extractor** (for example, frozen features from a large pre-trained model with a simple classifier) as a possible way to generalize better.
6. **An outside "reality check" set** of AI images and real photos from many tools, used to compare version 1 with version 2 on realistic inputs.
7. **User feedback** on the live app, to find out where the model fails in practice.

---

## Credits and notes

- **Dataset:** MS COCOAI / Defactify Image Dataset, `Rajarshi-Roy-research/Defactify_Image_Dataset` on Hugging Face (described in arXiv:2601.00553). Real images come from MS COCO. Please check the dataset page for its license and citation details.
- **Model:** ResNet-18 with ImageNet weights from torchvision.
- **Built by** Haider ([@haidermalik68](https://github.com/haidermalik68)) as a learning and portfolio project.
- This is an experiment in detecting AI-generated images and in measuring how such detectors fail. It is not a reliable detector.
