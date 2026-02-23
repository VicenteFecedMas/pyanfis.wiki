```python
CLASS    pyanfis.algorithms.LSTSQ(n_vars, alpha, driver)
```
## What is this?
This is an algorithm used to compute the `theta` value inside of the consequents of the ANFIS. It is a wrapper of the `torch.linalg.lstsq` [function](https://docs.pytorch.org/docs/stable/generated/torch.linalg.lstsq.html). The idea behind this algorithm is to calculate a new value of the theta based on the data that is being seen currently, and create a new value `theta` taking into account present and past data.

For this to work properly you need to mainly set 2 different parameters, `n_vars` and `alpha` (to know the benefits of setting a different driver refer to the original torch function). The `n_vars` parameter is used to tell the algorithm the quantity of variables that are going to be considered in the computation. The operation done by this algorithm is something like:

$$
AX = B
$$

Where A will be the input data of our algorithm, X are the `theta` parameters and B are the expected results.

For `n_vars = 1` the X matrix will look like:

$$
\begin{bmatrix}
\theta_1
\end{bmatrix}
$$

For `n_vars = 4` the X matrix will look like:

$$
\begin{bmatrix}
\theta_1 \\
\theta_2 \\
\theta_3 \\
\theta_4
\end{bmatrix}
$$

In respect to the `alpha` value, it is used in:

$$
\theta_i = (1 - \alpha) \cdot \theta_{i-1} + \alpha \cdot X
$$

And it serves as some kind of step regulator, where bigger values of `alpha` will make the update of new values of `theta` more pronounced.

## Parameters

<div align="center">

| name | type | description | default value |
|------|------|-------------| ------------- | 
| **n_vars** | int | quantity of variables to be analysed | None | 
| **alpha** | float | parameter used to perform the weighted sum of the old 'theta' and the new 'theta' | 0.001 | 
| **driver** | string | name of the LAPACK/MAGMA method to be used | 'gels' |

<div>