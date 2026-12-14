# Shared finance routines

Follow the setup instructions for [MF1](../MF1/), [MF2](../MF2/), [MF3](../MF3/), [ML2](../ML2/) or [ML3](../ML3/). Each project installs `ao_finance` in its own virtual environment.

- [Quotes](src/ao_finance/quotes.py) and [volatility functions](src/ao_finance/volatility.py) provide the inputs for the examples.
- [Grids](src/ao_finance/grid.py) give the points at which we check bounds and compute the penalty.
- [Bergomi simulation](src/ao_finance/bergomi.py) generates stock prices and variances for a given leverage function.
- [Black–Scholes simulation](src/ao_finance/black_scholes.py) generates stock prices at equally spaced dates.
- [Pricing](src/ao_finance/pricing.py) and [plotting](src/ao_finance/plotting.py) let you compare call prices and implied volatilities.

MF1, MF2 and MF3 install the `pricing` extra for Black prices and implied volatilities. To run all shared tests, use one of those environments and run `python -m unittest discover -s tests` from `finance/`.

The optimization code is in your project's `my_fit.py`.
