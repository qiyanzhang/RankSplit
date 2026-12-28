# Experiment notes

## Input layout

IDs are zero-based original test indices. Positions in exported selection lists are one-based. Each pool CSV contains one row per image. Columns include the original DeepGini score computed in float64, the maximum original probability, and where applicable the smoothed Gini score, masked probability concentration for FAST-adapt and full-pool mean support. Higher Gini and lower concentration or support have higher priority. LC matches the archived float32 subtraction before sorting.

The views directory contains sparse CSV files with U, D, L and R columns. Each cell is the predicted probability of the original top class for a one-pixel translation of the original image. Edge pixels are replicated. Blank entries represent unobserved views. A request for an unobserved view fails instead of being imputed. The largest main-task shortlist contains 1,250 images. Additional tasks require only 600 candidates each. The supplied scores cover the paper configurations. Arbitrary new configurations may require fresh inference.

Evaluation CSV files hold the image ID, error flag, predicted class and reference class in model-column order. The evaluator recomputes each error from the two classes and checks the flag. Multiple images with the same failure cause count separately. SVHN codes 1 through 10 map to columns 0 through 9. The SETS file records ordered IDs from the historical baseline runs.

## Dataset and classifier alignment

[Model sources and hashes](sources.json) are taken from the experiment manifests. The original source URLs have not been tested for current availability. The file keys in [mapping](../data/mapping/) preserve the ordering of the image collections without copying images. For the other tasks, use the published test split in its native order.

| Group | Dataset and classifier | Pool | Preparation |
|---|---|---:|---|
| Development | CIFAR-10 / ResNet20 | 10,000 | CIFAR-10 Python test batch |
| Development | CIFAR-10 / 12Conv | 10,000 | Same batch with a different classifier |
| Development | SVHN / LeNet5 | 26,032 | Test MATLAB file, last image axis moved to the front |
| Development | Fashion-MNIST / LeNet4 | 10,000 | Official test split, 28 × 28 grayscale |
| Evaluation | CIFAR-100 / ResNet32 | 10,000 | Official test split, fine labels |
| Evaluation | ImageNetV2 / ResNet50 | 10,000 | Matched-frequency split, torchvision IMAGENET1K_V2 |
| Allocation only | Food-101 / ViT-Base/16 | 25,250 | Official test split in test.txt order |
| Allocation only | DTD / CLIP ViT-B/32 | 1,880 | Split 1 test images |
| Allocation only | FGVC-Aircraft / CLIP ViT-B/32 | 3,333 | Variant-level test images |

The first four tasks use frozen SETS checkpoints. Scale native input values to [0, 1], translate and subtract 0.5. Use [CIFAR](https://www.cs.toronto.edu/~kriz/cifar.html), [SVHN](http://ufldl.stanford.edu/housenumbers/) and [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) for the original images. The initial probabilities for these tasks were supplied by SETS.

For CIFAR-100 use RGB means (0.507, 0.4865, 0.4409) and standard deviations (0.2673, 0.2564, 0.2761). For ImageNetV2 resize the shorter edge to 232 pixels by bilinear interpolation, take a 224 × 224 center crop and use the ImageNet channel statistics. Food-101 uses RGB bilinear resizing to 224 × 224 and channel-wise mean and standard deviation 0.5. Use the Food-101 mapping to align class names and logit columns. For DTD and FGVC-Aircraft use the original CLIP preprocessing, class prompts from the mapping files, normalized embeddings and the native learned logit scale. All spatial translations operate at model input resolution.

The original study used separate environments for TensorFlow 1.15 with Keras 2.3.1 and PyTorch 2.5.1. The Food-101 run used Transformers 4.56.1. The archived CPU diagnostics used Python 3.12.11 and NumPy 2.1.2. The lightweight replay uses NumPy only. It starts after model inference and does not depend on the old TensorFlow environment.

## Decision rules and comparisons

* RankSplit takes the first 2B candidates in descending DeepGini order. Ascending mean LR support defines the provisional order. The middle B receive UD. The top B/2 keep their places and the remaining B/2 are selected within the review interval. Resolve ties by original ID. The four-view mean uses U, D, L, R in that order.
* Fixed, updated and random controls rank the entire shortlist using two or four views as available. The controls differ in review membership. Random review samples B distinct IDs from the sorted shortlist using NumPy PCG64 seeds 20261001 through 20261030, reset independently per configuration.
* Table 5 draws 8,000 IDs without replacement from each evaluation pool with PCG64 seeds 2026001 through 2026030. Each subset is sorted by ID before ranking. W/T/L counts positive, zero and negative paired differences. The sample standard deviation uses ddof=1. The empirical percentiles describe overlapping subsets.
* At fixed cost, the shortlist has n images and review width r = 3B − n. Directly accept min(max(0, B − floor(r/2)), n − r) images. Table 7 covers n/B from 1.50 to 2.50. Direction controls compare LR, UD and LU first.
* The two-wave gap control resolves B candidates with the largest score gap to the closest rank across the cutoff. Remaining candidates receive the second pair. Table 8 reports the number k accepted early and overlap between the two policies.
* A crossing is an ID in the symmetric difference between the top B under two views and the top B under four views for all 2B candidates. Coverage is averaged across configurations. This diagnostic uses observations outside the online 6B budget.
* Uniform-3 averages L, R, U. MSR-6B adds the original probability with equal weight. Full MSR uses 39 or 23 additional transformations per original on CIFAR-100 or ImageNetV2. The plotted costs exclude common original predictions.
* NNS-DG uses ten cosine neighbors excluding the image itself, with equal weight on the original vector and the neighbor mean. FAST-adapt selects 95% of final-layer features by class-specific contributions measured on correctly classified training images with confidence at least 0.9. ImageNetV2 lacks the required calibration data. SETS uses historical selections on development tasks and a VGG16 feature transfer on evaluation tasks.

## Provenance and checks

The portable exporter validates the 38 direct files listed in the Round 18 input manifest. It combines the development probabilities and Round 6 view records with Round 8 evaluation outputs and sparse Round 17 additions. Other inputs include Rounds 9, 10 and 15 and the Round 17 baseline scores. The broader original archive contains incomplete historical files outside this replay path. This package makes no claim of a complete raw-image reconstruction.

For each recorded sequence in Rounds 9, 10, 15, 17 and 18, hash the ordered decimal IDs joined by commas without spaces or trailing newline using SHA-256. Keys consist of section, task, budget, seed, method and stage. Multiple controls can share the same IDs. These checks verify order, not statistical independence. The reference table stores printed cells, zero-based row indices in replay order and precision for comparison. Regeneration checks rounded values with a half-unit tolerance at the last decimal place.

## Upstream credits

* [SETS](https://github.com/GIST-NJU/SETS/tree/09a2f518092f0cfeb401a0e2cad7be02afac8cb6) supplied development checkpoints and original predictions.
* [FAST](https://github.com/Testing4AI/FAST/tree/67fdb48327aee38bc27cca478a0714fd19e052df) informed the feature-masking adaptation.
* [Confidence estimation with test-time data augmentation](https://github.com/YuvalBahat/Confidence-Estimation/tree/b3146264a3e9c17b0e25f346882807bd7bf42d8d) informed the full-pool MSR comparator.
* The portable implementation follows the archived selection routines and study protocol. Third-party assets and source files remain subject to their own terms.
