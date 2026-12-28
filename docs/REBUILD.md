# Rebuilding model outputs and checking baselines

Start with the [offline replay](../README.md#run-the-paper-checks) to check all reported configurations. This optional workflow answers a narrower question: do independently generated predictions lead to the same ordered batches? It reads external images and checkpoints and writes into a **new** directory. It does not replace published inputs or revision records.

## Inputs

Use the original, trusted sources in [sources.json](sources.json) and [experiment notes](EXPERIMENTS.md). Obtain resources under the applicable upstream terms. Check archive hashes before unpacking. The CIFAR loaders read Python pickle batches, and the CIFAR-100 loader imports the specified architecture source. Do not use untrusted files. Checkpoints and the architecture file are checked against their recorded SHA-256 values. The source URLs were transcribed from experiment records. Availability of every external file has not been rechecked.

Use the exact task name and retain the official test order. For image folders, each source key in [data/mapping](../data/mapping/) is interpreted relative to the specified folder. The evaluation uses the archived reference labels in model-column order. Keep inputs outside the repository or under the ignored raw/ directory.

| Task argument | Folder passed to --images | File passed to --weights |
|---|---|---|
| cifar10_ResNet20 | cifar-10-batches-py with test_batch | model_cifar10_ResNet20.h5 |
| cifar10_12conv | same folder | model_cifar10_12Conv.h5 |
| SVHN_LeNet5 | directory with test_32x32.mat | model_SVHN_LeNet5.h5 |
| Fashion_mnist_LeNet4 | Fashion-MNIST directory with both t10k IDX gzip files | model_Fashion_mnist_LeNet4.h5 |
| CIFAR100_ResNet32 | cifar-100-python containing test | cifar100_resnet32-84213ce6.pt |
| ImageNetV2_ResNet50 | parent of imagenetv2-matched-frequency-format-val | resnet50-11ad3fa6.pth |
| Food-101 | food-101/images | pytorch_model.bin next to config.json |
| DTD | dtd/images | ViT-B-32.pt |
| FGVC-Aircraft | fgvc-aircraft-2013b/data/images | ViT-B-32.pt |

## CPU inference

Run all commands from the repository root. Use separate environments for replay, PyTorch and legacy Keras. The optional requirement files list compatibility targets, not a fully tested environment lock. CPU runs may require several GB of working space. Directory names in the commands below assume that the corresponding upstream files have been placed there.

For the last five tasks use Python 3.12 and a separate environment.

```bash
python3.12 -m venv .venv/torch
source .venv/torch/bin/activate
python -m pip install -r docs/requirements-torch.txt
python -m rebuild.infer CIFAR100_ResNet32 --images raw/cifar-100-python --weights raw/cifar100_resnet32-84213ce6.pt --architecture raw/cifar_resnet.py --calibrate --out generated/c100
python -m rebuild.compare generated/c100 --nns --fast
```

Save the upstream architecture as raw/cifar_resnet.py. The moving URL may change. Use the recorded Git blob and SHA-256 to identify the exact source. Add --full-msr to the inference command for the 39 or 23 additional transforms on CIFAR-100 or ImageNetV2. This step is computationally expensive. The comparison command checks full_msr.npy if present.

```bash
python -m rebuild.infer ImageNetV2_ResNet50 --images raw --weights raw/resnet50-11ad3fa6.pth --out generated/v2
python -m rebuild.compare generated/v2 --nns
python -m rebuild.infer Food-101 --images raw/food-101/images --weights raw/food/pytorch_model.bin --out generated/food
python -m rebuild.compare generated/food
```

For DTD and FGVC-Aircraft, install OpenAI CLIP at the revision in the source manifest. The class prompt and source-key files preserve order.

```bash
python -m pip install git+https://github.com/openai/CLIP.git@a1d071733d7111c9c014f024669f959182114e33
python -m rebuild.infer DTD --images raw/dtd/images --weights raw/ViT-B-32.pt --out generated/dtd
python -m rebuild.compare generated/dtd
python -m rebuild.infer FGVC-Aircraft --images raw/fgvc-aircraft-2013b/data/images --weights raw/ViT-B-32.pt --out generated/aircraft
python -m rebuild.compare generated/aircraft
```

For the first four tasks use a separate legacy Python 3.6 environment on compatible Linux x86-64 hardware. The historical classifiers require TensorFlow 1.15 and Keras 2.3.1. Do not install this stack in the main replay environment. The --original option selects the verified SETS probability matrix after checking agreement with fresh inference. Omitting it uses the new predictions for both screening and the original class.

```bash
python -m pip install -r docs/requirements-legacy.txt
python -m rebuild.infer cifar10_ResNet20 --images raw/cifar-10-batches-py --weights raw/model_cifar10_ResNet20.h5 --original raw/resnet20/output_probability.npy --calibrate --out generated/resnet20
```

Switch back to the Python 3.12 replay environment for the comparison.

```bash
python -m rebuild.compare generated/resnet20 --nns --fast --sets raw/resnet20/features_test.npy
```

## Baseline options

- **NNS-DG** uses --nns to recompute ten cosine neighbors in blocks, with index-based tie resolution. All six main models export classifier-input features.
- **FAST-adapt** uses --calibrate during inference, followed by --fast during comparison. Include the official training files next to the test files: the five CIFAR-10 data_batch files, CIFAR-100 train, train_32x32.mat or the two Fashion-MNIST training IDX gzip files. ImageNetV2 and the three allocation-only tasks have no FAST-adapt run.
- **SETS** uses the feature files referenced by features_test_source on the four development tasks. For CIFAR-100 and ImageNetV2 pass the Keras VGG16 no-top weights to --sets instead. See [Keras VGG16](https://keras.io/api/applications/vgg/#vgg16-function). The transfer uses block5_conv3 at 48 by 48 input resolution, then per-feature min-max scaling. Arithmetic differences in the log-determinant search can affect ordering. For these tasks run the comparison in the PyTorch environment.
- **Full-pool MSR** reuses the original top class for every transformation. Its geometric operators use the comparison protocol, which differs from the edge-replicating one-pixel RankSplit shifts.

## Interpreting the checks

The inference step writes probabilities.npy, views.npy and task.txt. Depending on the task it also writes model-resolution pixels, features and optional calibration or MSR outputs. It gathers a superset of the required shifts on the top 1,250 or 600 candidates for diagnostic reuse. The online selector requests only 6B predictions. Do not use the offline cache-generation cost as the online query count.

The comparison checks the original top classes and the ordered ID digest at each applicable budget. It exits with a nonzero status on disagreement. Check file order, preprocessing, external versions and numeric precision before interpreting a discrepancy. The offline replay remains the reference for the full tables, ablations and post hoc analyses.

## Validation scope

- The portable replay and plotting commands were tested from a clean copy with Python 3.12 and NumPy 2.3.5.
- With historical probability matrices and view records, the comparison code matched all 21 RankSplit batches across nine tasks. With historical features it also matched NNS-DG for CIFAR-10/ResNet20 and CIFAR-100/ResNet32 and FAST-adapt for CIFAR-10/ResNet20, each at all three budgets.
- The image adapters, VGG16 transfer, full transformation pipeline and all nine external environments have not been validated together from fresh downloads. The SETS search has a small synthetic test. Offline SETS results come from recorded IDs. Use these distinctions when citing results.
