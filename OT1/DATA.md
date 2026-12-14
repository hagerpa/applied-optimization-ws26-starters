# OT1 · Rainfall data

The [prepared arrays](src/ot1/rainfall.npz) contain the images at 17:00, 17:10 and 17:20 on 29 May 2016, in that order. Each image sums to one. In Python, `from ot1 import images` and `first, middle, last = images(r)` give you all three arrays, including cells with zero rainfall.

For `r = 16` or `r = 32`, `load_data(r)` returns the positive weights $`a,b`$ and the corresponding cell centers $`x,y`$ of the first and last images, together with the complete middle image $`c`$. A cell in row `i` and column `j`, counting from zero, has center $`((j+0.5)/r,(i+0.5)/r)`$. The first row is at the top.

## Source and preparation

The images are based on radar data from [Deutscher Wetterdienst](https://www.dwd.de/EN/service/legal_notice/legal_notice_node.html) (DWD, RY product, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), distributed in the [rainymotion example](https://github.com/hydrogo/rainymotion/tree/39f55f3ea28f712effeb971cb5e52df1125afcd7/data) of [Ayzel, Heistermann and Winterrath (2019)](https://gmd.copernicus.org/articles/12/1387/2019/).

We used the same crop `[250:506, 300:556]` at all three times. The coverage mask confirms that every cell in the crop is covered. We summed the rainfall in each block of $`16\times16`$ pixels for $`r=16`$ and $`8\times8`$ pixels for $`r=32`$, then divided by the total rainfall in the crop at that time.

To reproduce the arrays, save [data.h5](https://raw.githubusercontent.com/hydrogo/rainymotion/39f55f3ea28f712effeb971cb5e52df1125afcd7/data/data.h5) and [RY_mask.npy](https://raw.githubusercontent.com/hydrogo/rainymotion/39f55f3ea28f712effeb971cb5e52df1125afcd7/data/RY_mask.npy) together outside the repository. From `OT1/`, run

```sh
python -m pip install h5py
python prepare_data.py path/to/the/two/files
```

The [preparation script](prepare_data.py) checks the SHA-256 digest of each file. Only this step requires `h5py`.
