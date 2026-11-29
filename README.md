# Optimization for neural classifiers

This code implements and compares SGD, Momentum, Nesterov accelerated gradient, AdaGrad, RMSProp, Adam and AdamW on a synthetic classification problem. Separate experiments examine batch normalization and a validation rule for selecting a late AdamW parameter average. The latter is also evaluated on the UCI Optical Recognition of Handwritten Digits dataset.

## Running the experiments

Use Python 3.12 and run these commands from the repository root:

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

The CPU runner generates the data, tunes learning rates, trains the networks and computes paired comparisons. It writes synthetic results to `reproduced/synthetic/` and digits results to `reproduced/digits/`. It requires a new or empty output directory. For another run, use `python reproduce.py --out my_run`. The bundled digits input permits offline execution after installing NumPy. Run `python experiment.py --check-only` for backpropagation and optimizer update checks.

To plot the results of a completed run:

```sh
python -m pip install -r requirements-figures.txt
python plot_results.py
```

This reads both local results directories and writes `curve.pdf`, `curve.png`, `pairs.pdf` and `pairs.png` to `reproduced/figures/`. For a custom run, use `python plot_results.py --data my_run`; optionally supply `--out my_figures`.

## Experiments

The synthetic generator draws independent 12-dimensional Gaussian latent inputs with seed 6704. Unequal feature scales range from 0.4 to 2.5. Each class score contains a linear term, a sine term, a pairwise product and Gaussian noise. Samples are allocated to training (1,024), validation (512) and testing (1,536). The classifier has two 32-unit ReLU layers and a softmax output. Each run takes 60 epochs of 16 minibatches. A coupled L2 penalty with coefficient 0.003 is applied to the weights for all methods except AdamW, which applies decoupled shrinkage. The SGD+BN variant uses running moments for evaluation.

Each optimizer receives four candidate constant learning rates. Final validation cross-entropy averaged across two tuning seeds selects the rate. Eight separate evaluation seeds pair initialization and minibatch order across methods on the fixed split. Measurements include cross-entropy, classification accuracy, the first epoch reaching a specified training-loss threshold, late validation fluctuations and variation across seeds.

The primary averaging rule forms the mean of the last 20 epoch-end parameter vectors and selects it when validation cross-entropy is strictly lower than that of the final iterate. Synthetic runs also inspect windows of 10 and 30. Held-out metrics compare the candidates and the validation selection against the final iterate. The paired uncertainty calculations describe variation in training randomness on the fixed split.

## Files

| Path | Purpose |
| --- | --- |
| reproduce.py | Run both experiments and the synthetic paired comparisons |
| experiment.py | Synthetic generator, neural network, optimization updates, gradient checks and training |
| paired_analysis.py | Apply the validation decision and compute paired seed contrasts |
| digits/run_digits.py | Train and evaluate AdamW on independently held-out handwriting samples |
| digits/optdigits_subset.zip | Original UCI training, test and description files |
| plot_results.py | Generate the trajectory and paired-comparison figures from local measurements |

The digits data are redistributed under CC BY 4.0. [Data source and attribution](digits/README.md)
