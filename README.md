# SAG-GNN: Semantic-Aware Guided GNN for Descriptor-Free 2D-3D Matching

**Authors:** Shihua Zhang, Tianhao Xu, Zizhuo Li, Qing Ma, Jiayi Ma

## Overview

SAG-GNN is a semantic-aware graph neural network for descriptor-free 2D-3D matching. It introduces compact semantic guidance to improve correspondence reasoning between image keypoints and 3D points for 6-DoF camera pose estimation.

<p align="center">
  <img src="assets/SAG-GNN.png" width="90%" alt="SAG-GNN framework">
</p>

<p align="center">
  <em>Overview of the proposed SAG-GNN framework.</em>
</p>

## Results Preview

The qualitative examples below show the matching behavior of SAG-GNN on challenging image-to-point-cloud pairs.

<p align="center">
  <img src="assets/results.png" width="90%" alt="Qualitative matching results">
</p>

<p align="center">
  <em>Qualitative 2D-3D matching results produced by SAG-GNN.</em>
</p>

## Build the Environment

Clone the repository and create the conda environment:

```bash
git clone https://github.com/tinxu0203/SAG-GNN
cd saggnn
conda env create -f environment.yaml
conda activate saggnn
```

Install the matching `torch_scatter` wheel for the PyTorch/CUDA version used by the environment, then install the local package:

```bash
wget https://data.pyg.org/whl/torch-1.8.0%2Bcu111/torch_scatter-2.0.8-cp37-cp37m-linux_x86_64.whl
pip install torch_scatter-2.0.8-cp37-cp37m-linux_x86_64.whl
pip install . --find-links https://data.pyg.org/whl/torch-1.8.0+cu11.1.html
```

## Prepare

This repository follows the processed MegaDepth data format used by [DGC-GNN](https://github.com/AaltoVision/DGC-GNN-release). The semantic data processing follows the practice of [ProxyCLIP](https://github.com/mc-lan/ProxyCLIP). Download the processed data and pre-trained checkpoint from [here](https://drive.google.com/drive/folders/1bz8mHEU6C44X8b6kmDio6kbnRg3m1_gx), then place them under the repository root as shown below:

```text
saggnn/
├── data/
│   └── ...
├── checkpoint/
│   └── ...
├── train.sh
├── eval.sh
└── ...
```

The dataset directory is expected at:

```text
./data
```

The pre-trained models and related checkpoint files are expected at:

```text
./checkpoint
```

## Run SAG-GNN

Train SAG-GNN on MegaDepth with the provided script:

```bash
sh train.sh
```

Evaluate on MegaDepth after setting the desired checkpoint path and output directory in `eval.sh`:

```bash
sh eval.sh
```

## Acknowledgements

This codebase benefits from the following open-source projects:

* [GoMatch](https://github.com/dvl-tum/gomatch)
* [DGC-GNN](https://github.com/AaltoVision/DGC-GNN-release)
* [A2-GNN](https://github.com/YejunZhang/a2-gnn)
* [ProxyCLIP](https://github.com/mc-lan/ProxyCLIP)

We thank the authors for making their work available to the community.

## Citation

If this project is useful for your research, please cite:

```bibtex
@InProceedings{Zhang_2026_CVPR,
    author    = {Zhang, Shihua and Xu, Tianhao and Li, Zizhuo and Ma, Qing and Ma, Jiayi},
    title     = {SAG-GNN: Semantic-Aware Guided GNN for Descriptor-Free 2D-3D Matching},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2026},
    pages     = {31410-31420}
}
```
