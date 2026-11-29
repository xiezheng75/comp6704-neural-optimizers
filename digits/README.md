# Optical Recognition of Handwritten Digits

E. Alpaydin and C. Kaynak (1998), *Optical Recognition of Handwritten Digits*, UCI Machine Learning Repository. [Dataset DOI](https://doi.org/10.24432/C50P49). The [UCI dataset record](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) licenses the data under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

The bundled archive contains the original `optdigits.tra`, `optdigits.tes` and `optdigits.names` files with unchanged contents. High-resolution source images are omitted. The original UCI download has SHA-256 `0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0`.

Each input has 64 block counts in the range 0–16 and a digit label. The program divides the features by 16. A stratified split reserves 763 of the 3,823 original training examples for validation. The 1,797 examples in the original test partition come from a separate group of writers. The validation split is by observation.

The network has two 32-unit ReLU layers and a softmax output. AdamW uses a constant learning rate of 0.001, beta values 0.9 and 0.999, epsilon 1e-8 and decoupled weight decay 0.003 on weights. Each seed trains for 60 epochs with batches of at most 64. The code compares the last iterate, the parameter mean over epochs 41–60 and a choice between them based on validation cross-entropy.

From the repository root, `python digits/run_digits.py` runs this study on its own. It writes per-seed metrics, epoch curves, validation-row indices and a JSON summary in `reproduced/digits/`. The `--out` option selects another directory. The script checks all parameter blocks by central finite differences and checks the first AdamW update.
