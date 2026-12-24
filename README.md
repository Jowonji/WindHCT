# WindHCT

Official PyTorch implementation of [**WindHCT: context and local hybrid CNN Transformer for wind speed super-resolution**](https://doi.org/10.1007/s44443-026-01070-1).

Won-Ji Jo, Sung-Wook Park, Yeong-A Park, Hun-Je Lee, Se-Hoon Jung, and Chun-Bo Sim

*Journal of King Saud University Computer and Information Sciences*, **38**, Article 692 · 19 August 2026

[Paper](https://link.springer.com/article/10.1007/s44443-026-01070-1) · [PDF](https://link.springer.com/content/pdf/10.1007/s44443-026-01070-1.pdf) · [Results](#results) · [BibTeX](#citation)

[![WindHCT architecture showing the context and local branches, adaptive fusion and upsampling](assets/windhct-architecture.png)](assets/windhct-architecture.png)

<sub>[Figure 3](https://link.springer.com/article/10.1007/s44443-026-01070-1#Fig3) © 2026 Won-Ji Jo et al. · Reproduced unchanged under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).</sub>

WindHCT adaptively combines local CNN features with spatial context from a Transformer for **5× wind speed super-resolution**.

## Contents

1. [Dependencies](#dependencies)
1. [Datasets](#datasets)
1. [Models](#models)
1. [Training](#training)
1. [Testing](#testing)
1. [Results](#results)
1. [Citation](#citation)
1. [Acknowledgements](#acknowledgements)

---

## Dependencies

- Python 3.9
- PyTorch 2.1 (CUDA 11.8)
- NVIDIA GPU + [CUDA](https://developer.nvidia.com/cuda-downloads)

```bash
git clone git@github.com:Jowonji/WindHCT.git
cd WindHCT
pip install -r requirements.txt
python setup.py develop
```

## Datasets

- **ERA5 → CERRA** (5×): ERA5 reanalysis wind fields downscaled to CERRA reanalysis resolution.
- **WINDToolkit** (5×): coarsened low-resolution fields downscaled to native WINDToolkit resolution, built
  from the NREL WIND Toolkit via [`datasets/WINDToolkit/prepare_windtoolkit.ipynb`](datasets/WINDToolkit/prepare_windtoolkit.ipynb).

The configs expect paired LR/HR numpy arrays under `datasets/ERA5toCERRA/` and `datasets/WINDToolkit/`
(`{split}_hr_norm.npy`, `{split}_lr_norm.npy`, plus a normalization `.npz`) — update the `dataroot_gt` /
`dataroot_lq` / `norm_path` entries in the yml files if your data lives elsewhere.

For the grid alignment and data splits used in the study, see [Section 3 of the paper](https://link.springer.com/article/10.1007/s44443-026-01070-1).

## Models

The [WindHCT architecture](basicsr/archs/windhct_arch.py) is included. Pretrained weights are not bundled with this repository.
Before testing, set `pretrain_network_g` in the [ERA5 → CERRA](options/ERA5toCERRA/test/WindHCT.yml) or [WIND Toolkit](options/WINDToolkit/test/WindHCT.yml) configuration to the path of your trained checkpoint.

Both training configurations use exponential moving average (EMA) weights for validation.
Testing loads `params` by default. To evaluate the EMA weights, add `param_key_g: params_ema` under
`path` in the test YAML. Check the loading log for the selected key. If the checkpoint lacks
`params_ema`, the loader falls back to `params` when available.

## Training

```bash
# ERA5 → CERRA
python basicsr/train.py -opt options/ERA5toCERRA/train/WindHCT.yml

# WINDToolkit
python basicsr/train.py -opt options/WINDToolkit/train/WindHCT.yml
```

The training experiment is written to `experiments/`.

## Testing

```bash
# ERA5 → CERRA
python basicsr/test_wind.py -opt options/ERA5toCERRA/test/WindHCT.yml

# WINDToolkit
python basicsr/test_wind.py -opt options/WINDToolkit/test/WindHCT.yml
```

The output is written to `results/`.

## Results

The paper reports the following mean scores over three random seeds for 5× super-resolution.
Grid sizes are shown as input → output.

| Dataset | Grid size | RMSE ↓ (m/s) | MAE ↓ (m/s) | PSNR ↑ (dB) | SSIM ↑ |
|---|---|---:|---:|---:|---:|
| WIND Toolkit | 20 × 20 → 100 × 100 | 0.6650 | 0.4686 | 37.349 | 0.8802 |
| ERA5 → CERRA | 51 × 51 → 255 × 255 | 1.0603 | 0.7876 | 29.596 | 0.8172 |

See [Table 2](https://link.springer.com/article/10.1007/s44443-026-01070-1#Tab2) and [Table 3](https://link.springer.com/article/10.1007/s44443-026-01070-1#Tab3) for comparisons and standard deviations.
[Figure 8](https://link.springer.com/article/10.1007/s44443-026-01070-1#Fig8) shows sample reconstructions and absolute error maps.

## Citation

If you use WindHCT in your research, please cite the [published article](https://doi.org/10.1007/s44443-026-01070-1).

```bibtex
@article{jo2026windhct,
  author  = {Jo, Won-Ji and Park, Sung-Wook and Park, Yeong-A and Lee, Hun-Je and Jung, Se-Hoon and Sim, Chun-Bo},
  title   = {{WindHCT}: context and local hybrid {CNN Transformer} for wind speed super-resolution},
  journal = {Journal of King Saud University Computer and Information Sciences},
  year    = {2026},
  volume  = {38},
  pages   = {692},
  doi     = {10.1007/s44443-026-01070-1},
  url     = {https://doi.org/10.1007/s44443-026-01070-1}
}
```

## Acknowledgements

This code is built on [BasicSR](https://github.com/XPixelGroup/BasicSR). The architecture draws on ideas from
[Coordinate Attention](https://github.com/houqb/CoordAttention) (Hou et al., CVPR 2021) and
[Swin Transformer](https://github.com/microsoft/Swin-Transformer) (Liu et al., ICCV 2021).
