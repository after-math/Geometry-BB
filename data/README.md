# Data guide

## Model keys

| Key | Setting | Input | Clean-correct pairs |
| --- | --- | --- | ---: |
| D00 | MNIST, LeNet5 variant | 28 × 28 | 9,889 |
| D01 | CIFAR-10, standard WRN-28-10 | 32 × 32 | 949 |
| D02 | CIFAR-10, DDN-trained WRN-28-10 | 32 × 32 | 891 |
| D03 | ImageNet, torchvision ResNet-50 V2 | Resize 232, center crop 224 | 791 |
| D04 | ImageNet, MadryLab L2 radius-3 ResNet-50 | Resize 256, center crop 224 | 642 |

G-D00 is a separate CIFAR-100 MobileNetV2 mechanism study. Standard and robust models may share underlying images. The main experiment counts model–input pairs.

## Methods

M00 is Geometry-BB. M01–M06 denote Native BB, Budget-Adapted BB, ALMA, FMN, SuperDeepFool and Targeted FAB, in that order. Historical settings are in [frozen_attack_configs.json](frozen_attack_configs.json) and [frozen_statistical_protocol.json](frozen_statistical_protocol.json).

## File map

- **Main results.** [main_trials.csv.gz](main_trials.csv.gz) contains one row per model, sample, method and independent budget. Sample numbers are local to each model and shared with [reference_trials.csv](reference_trials.csv). These indices preserve pairing and carry no original pixels. Blank distance means no stable success. Other mechanism and timing exports use separate benchmark identifiers.
- **Scores.** [main_results.csv](main_results.csv) reports stable success rates, conditional distances, propagation counts and the failure-aware score. Each successful trial contributes the smaller of 1 and its L2 distance divided by the [frozen model cap](frozen_distortion_limits.json). Each failure contributes 1. The score is their mean. Smaller is better. A stable success requires a wrong full-model prediction on the same pixels in FP32 and FP64.
- **Comparisons.** [main_paired_statistics.csv](main_paired_statistics.csv) contains model-specific comparisons. The verifier recomputes mean differences and Holm adjustments separately at both budgets. It reads raw permutation p-values from this file. Resampling and bootstrap intervals are archived.
- **Quality.** [quality_efficiency.csv](quality_efficiency.csv) reports the fraction reaching each reference multiplier and the mean first-attainment cost, charging non-attainers the full budget. The verifier recomputes endpoint attainment from individual distances and integrates the survival curves from [per-model counts](original_figure5_propagation_by_model.csv). Each model contributes 200 valid references.
- **Timing.** [runtime_individual.csv](runtime_individual.csv) contains 100 inputs per model for six methods and two independent budgets. Targeted FAB was excluded. Use Total_Time for serial comparisons. Component timings may overlap. Historical platform was a Hygon BW 64 GB accelerator with PyTorch 2.9.0 and HIP 6.3.26093.
- **Figures.** The original_figure files preserve plotted aggregates. The B200 prefix curves and independent B100 runs use different schedules. The ablation, ranking, seed, sensitivity and robustness files support the mechanism and appendix analyses.
