# Diffusion-based zero-shot image inverse problem toolbox

Author: Jiawei, Zhang. 2026.3.7

This repository contains the code for nine mainstream diffusion-based inverse algorithms.

This project is based on the following open-source implementations:

- **DDRM**: https://github.com/bahjat-kawar/ddrm  
- **DPS**: https://github.com/DPS2022/diffusion-posterior-sampling  
- **ProjDiff**: https://github.com/weigerzan/ProjDiff  

---

## Environment Setup

The environment configuration follows **DPS**.

Create the environment using:

```bash
conda env create -f environment.yml
conda activate map_rps
git clone https://github.com/VinAIResearch/blur-kernel-space-exploring bkse
pip install diffusers==0.35.2
```

---

Basic usage:
python main.py args...
python main.py --ni --config z_image.yaml --deg inp -i coco/inp_noisy/sitcom --algo sitcom args

Hyperparameters for different Algorithms:


## Metric Evaluation

Example scripts for computing evaluation metrics (e.g., RMSE, FID) are provided in:

```text
calculate_metrics/
```