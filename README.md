# ETCA-DETR (public inference release)

**ETCA-DETR**: *Expert–Teacher Fusion and Class-Aware Scale Pseudo-label Alignment* for unsupervised domain-adaptive remote-sensing object detection.

This repository provides **inference code, evaluation configs, and links to the best student checkpoints** corresponding to the paper.  
**Training-time ETF / CSPA source code is withheld until the paper is accepted / published.**

Built on [DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2). At test time only the compact **ViT-T student (≈9.7M)** remains.

## Reported Full-model AP50 (paper)

| Transfer | Resolution | Config | Weight | AP50 (paper, 3-seed mean) |
|---|---|---|---|---|
| xView → DOTA | 800 | [`configs/inference/xview_to_dota_full.yml`](configs/inference/xview_to_dota_full.yml) | `etca_xview_to_dota_full_seed0.pth` | 75.9 |
| CARPK → UCAS | 800 | [`configs/inference/carpk_to_ucas_full.yml`](configs/inference/carpk_to_ucas_full.yml) | `etca_carpk_to_ucas_full.pth` | 81.7 |
| HRRSD → SSDD | 640 | [`configs/inference/hrrsd_to_ssdd_full.yml`](configs/inference/hrrsd_to_ssdd_full.yml) | `etca_hrrsd_to_ssdd_full.pth` | 81.8 |

Primary download: files in [`weights/`](weights/) (inference-only `model`+`ema` checkpoints, ~75MB each). Also mirrored under GitHub Releases (tag `weights-v1`) when assets are attached:

- [etca_xview_to_dota_full_seed0.pth](https://github.com/JackLeeAI/ETCA--DETR/releases/download/weights-v1/etca_xview_to_dota_full_seed0.pth)
- [etca_carpk_to_ucas_full.pth](https://github.com/JackLeeAI/ETCA--DETR/releases/download/weights-v1/etca_carpk_to_ucas_full.pth)
- [etca_hrrsd_to_ssdd_full.pth](https://github.com/JackLeeAI/ETCA--DETR/releases/download/weights-v1/etca_hrrsd_to_ssdd_full.pth)

> Seed-0 xView checkpoint is released as a representative Full student; paper tables report three-seed means.

## Setup

```bash
git clone https://github.com/JackLeeAI/ETCA--DETR.git
cd ETCA-DETR
pip install -r requirements.txt
```

Download ViT-T distill weights expected by the config (`DINOv3STAs.weights_path`):

```bash
mkdir -p ckpts
# place vitt_distill.pt under ./ckpts/  (same file used by DEIMv2 ViT-T recipes)
```

Edit dataset paths in `configs/dataset/*_source.yml` (or bind-mount your local RS datasets) so `val_dataloader` points to the target-domain val split used in the paper.

## Evaluate

```bash
# example: xView→DOTA Full student
python train.py -c configs/inference/xview_to_dota_full.yml \
  --test-only -r weights/etca_xview_to_dota_full_seed0.pth --use-amp
```

```bash
python train.py -c configs/inference/carpk_to_ucas_full.yml \
  --test-only -r weights/etca_carpk_to_ucas_full.pth --use-amp
```

```bash
python train.py -c configs/inference/hrrsd_to_ssdd_full.yml \
  --test-only -r weights/etca_hrrsd_to_ssdd_full.pth --use-amp
```

## What is / is not included

| Included | Not included (pre-publication) |
|---|---|
| DEIMv2 detector runtime | ETF fusion implementation |
| Inference YAML for three Full transfers | CSPA / SAM calibration pipeline |
| Eval entry (`train.py --test-only`) | Mean-teacher training loop & expert cache tools |
| This README + weight links | Private ablation / diagnostic scripts |

Full training code will be released after publication.

## Citation

If you use these checkpoints or configs, please cite the ETCA-DETR paper (bibtex will be added upon acceptance).

## License

See [`LICENSE.md`](LICENSE.md). Detector code follows the upstream DEIMv2 license terms.
