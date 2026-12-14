# Wildfire Smoke Detection

## Introduction

The first minutes of a forest fire are critical for intervention: fires spread quickly, so they must be detected as early as possible. Early detection starts with spotting smoke in camera images. However, forest areas have limited access to power, internet, and computing resources. This calls for models that can run on low-cost edge devices while still detecting smoke accurately.

This project trains two object detectors on the same dataset, split, and evaluation protocol, and measures their accuracy-latency trade-off. Training and evaluation live in `baseline.ipynb` and `retinanet.ipynb`; the Streamlit interface in `GUI.py` runs the trained models on photos and videos. `main.ipynb` is the application entrypoint: it checks the environment and checkpoints, then starts `GUI.py`.

## Repository layout

| Path | Contents |
| --- | --- |
| `GUI.py` | Streamlit interface for photos, videos and model comparison |
| `main.ipynb` | Environment checks and application launcher |
| `baseline.ipynb` | Faster R-CNN training and evaluation |
| `retinanet.ipynb` | RetinaNet training and evaluation |
| `tests/` | GUI state and timing tests |
| `docs/images/` | Figures used in this README |
| `requirements.txt` | Python dependencies |

The trained checkpoints are published on [Hugging Face](https://huggingface.co/etaishi/Wildfire-Detection). The full dataset, sample videos and run logs are not committed; only the README figures under `docs/images/` are included.

## Model checkpoints

| File | Model | Download |
| --- | --- | --- |
| `model_baseline.pt` | Faster R-CNN (ResNet-50 FPN) | [Download](https://huggingface.co/etaishi/Wildfire-Detection/resolve/main/model_baseline.pt) |
| `model_retinanet.pt` | RetinaNet (ResNet-50 FPN) | [Download](https://huggingface.co/etaishi/Wildfire-Detection/resolve/main/model_retinanet.pt) |

Place both files next to `GUI.py`. The Hugging Face repository is at https://huggingface.co/etaishi/Wildfire-Detection.

## Dataset

> According to our problem, the model needed to be trained on early-stage wildfire images containing small and subtle smoke patterns. To meet this requirement, the HPWREN Fire Ignition Images Library dataset was selected. The dataset includes real wildfire ignition scenarios captured from different watchtower cameras.

Training in this repository uses the [wildfire-smoke](https://universe.roboflow.com/brad-dwyer/wildfire-smoke) version distributed through Roboflow, which contains a single `smoke` class. The dataset is released by AI For Mankind and HPWREN under the CC BY-NC-SA 4.0 license.

| Night vision | Cloudy conditions | Small distant smokes |
|:--:|:--:|:--:|
| ![Night-time watchtower view with faint distant smoke](docs/images/dataset-sample-1.jpeg) | ![Cloudy mountain view with smoke](docs/images/dataset-sample-2.jpeg) | ![Daytime view with small distant smoke](docs/images/dataset-sample-3.jpeg) |

*Figure 1. Samples from HPWREN watchtower cameras: night vision, cloudy conditions, and small/distant smoke.*

## Baseline Model and RetinaNet

**Baseline — Faster R-CNN (ResNet-50 FPN).** A two-stage detector. The Region Proposal Network (RPN) first proposes candidate regions; the ROI head then classifies each proposal and refines its box coordinates. The ResNet-50 FPN backbone provides multi-scale feature maps. In this project, Faster R-CNN is the reference model trained earlier on the same dataset.

**RetinaNet (ResNet-50 FPN).** A single-stage detector. It performs dense classification and box regression at every location on the multi-scale FPN feature maps. Because smoke covers only a small part of the image, RetinaNet handles the foreground/background imbalance with Focal Loss. In this project, RetinaNet is the model we propose as the faster alternative.

## Results

Test-set accuracy:

| Metric | Faster R-CNN (baseline) | RetinaNet |
| --- | ---: | ---: |
| mAP@0.50 | 0.9788 | 0.9590 |
| mAP@0.75 | 0.5450 | 0.5302 |
| mAP@0.50:0.95 | 0.5696 | 0.5283 |
| mAR | 0.9730 | 0.9730 |

RetinaNet is about **4.1 points** lower on mAP@0.50:0.95 (0.5696 → 0.5283), about **2 points** lower on mAP@0.50, and about **1.5 points** lower on mAP@0.75. The mAR is identical for both models. RetinaNet therefore gives up a small amount of accuracy.

| Faster R-CNN | RetinaNet |
|:--:|:--:|
| ![Faster R-CNN mAP and mAR chart](docs/images/metrics-baseline.png) | ![RetinaNet mAP and mAR chart](docs/images/metrics-retinanet.png) |

*Figure 2. Test-set mAP and mAR.*

Inference times on the same images show that RetinaNet is consistently faster:

| Example | Faster R-CNN | RetinaNet | RetinaNet gain |
| --- | ---: | ---: | ---: |
| Small smoke | 1123.16 ms | 837.97 ms | ~25% |
| Large smoke | 1300.91 ms | 844.96 ms | ~35% |
| Challenging case | 1168.73 ms | 781.12 ms | ~33% |

These are single-image sample timings; absolute values depend on the hardware, and the ranking between the two models is what matters. The interface in this repository reports the median of six runs after warm-up with alternating order instead of a single measurement; see **How the comparison is measured** in the app for details.

### Example Detections

![Small smoke: RetinaNet 838 ms, Faster R-CNN 1123 ms](docs/images/example-small-smoke.png)

*Figure 3. Small, distant smoke: both models detected the region; RetinaNet was faster (838 ms vs 1123 ms).*

![Large smoke: RetinaNet 845 ms, Faster R-CNN 1301 ms](docs/images/example-large-smoke.png)

*Figure 4. Large smoke region: both models succeeded; RetinaNet was faster (845 ms vs 1301 ms).*

![Challenging case: Faster R-CNN detected the smoke at 0.95, RetinaNet missed it](docs/images/example-challenging.png)

*Figure 5. Challenging case: Faster R-CNN detected the smoke at 0.95 confidence while RetinaNet missed it; RetinaNet was still faster (781 ms vs 1169 ms).*

### Conclusion

RetinaNet is 25-35% faster in every example, at the cost of roughly 4 points of mAP@0.50:0.95 and 2 points of mAP@0.50. This trade-off makes RetinaNet the more suitable candidate for resource-constrained edge devices, but it can miss regions that Faster R-CNN catches in challenging small-smoke cases.

## Running the application

Requires Python 3.10 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

PyTorch builds are platform-specific. If a CUDA build is needed, install `torch` and `torchvision` with the command generated at https://pytorch.org/get-started/locally/ before the other requirements.

The interface needs `model_retinanet.pt` and `model_baseline.pt` next to `GUI.py`. Download them from [Hugging Face](https://huggingface.co/etaishi/Wildfire-Detection), or train them with the notebooks and copy the resulting `model_<run>.pt` to the expected filename. Section 2.1 of `main.ipynb` does this copy.

Open `main.ipynb` and run the cells in order. The notebook is the entrypoint, not a reimplementation of the interface:

1. It locates the repository and checks the Python environment and dependencies.
2. It verifies `model_retinanet.pt` and `model_baseline.pt`. Download them from Hugging Face or copy a checkpoint produced by training.
3. It starts `streamlit run GUI.py` in the background, waits for the server, and opens the existing interface in the browser. If port 8501 is busy, the next free port is used.
4. The stop cell at the end shuts the server down.

Training, evaluation, and checkpoint details are at the end of `baseline.ipynb` and `retinanet.ipynb`. To start the interface without the notebook, run `streamlit run GUI.py` from the repository root.

## Tests

```bash
python -m unittest discover -s tests -v
```
