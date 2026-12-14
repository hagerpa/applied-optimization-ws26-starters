# ML4 · Banknote data

`load_data()` returns three pairs `(X, y)` with 818 observations for fitting, 281 for choosing the parameters and 273 for testing. The four columns of `X` are variance, skewness, kurtosis and entropy, in the order used by UCI. We mapped the original labels 0 and 1 to −1 and 1.

We kept observations with identical measurements together. Within each class we randomly assigned about 60% of the distinct feature vectors to the fitting set, 20% to the second set and the remainder to the test set. For each column we subtracted the fitting mean and divided by the fitting standard deviation, using the same two values for all three sets.

Run `python -m ml4.plotting` from `ML4/` to reproduce the [plot of the fitting observations](observations.png).

## Source and licence

Volker Lohweg (2012), [Banknote Authentication](https://doi.org/10.24432/C55P57), UCI Machine Learning Repository. The original data and the adapted arrays are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The [three banknote images](specimens.png) are from V. Lohweg et al. (2013), *Banknote authentication with mobile devices*. We reproduce them unchanged from [Figure 18 of *Topology of Deep Neural Networks*](https://jmlr.org/papers/volume21/20-345/20-345.pdf#page=32) by Gregory Naitzat, Andrey Zhitnikov and Lek-Heng Lim (2020). The article is published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The UCI file contains only measurements and labels, so we cannot match these images to individual rows.

## Reproducing the arrays

The package already includes [the arrays](src/ml4/banknotes.npz). To reproduce them, extract the text file from the [UCI archive](https://archive.ics.uci.edu/static/public/267/banknote%2Bauthentication.zip) and run this command from `ML4/`.

```sh
python prepare_data.py path/to/data_banknote_authentication.txt
```

[The script](prepare_data.py) checks the source file's SHA-256 digest and uses seed 2701. The file `banknotes.npz` also records the original row indices, starting at zero, and the four means and standard deviations.
