This will be the third layer of an ANFIS. Every node in this layer is a circle node labeled $N$. The ith node calculates the ratio of the ith rule’s firing strength to the sum of all rules’ firing strengths:

$$
\overline{w_{i}} = \frac{w_{i}}{\sum {w_{i}}}
$$

For convenience, outputs of this layer will be called called normalized firing strengths.

## Example

```python
>>> import torch

>>> # This layer will be a torch normalisation layer
>>> normalization = torch.nn.functional.normalize
>>> # Its inputs will be the firing strength of the previous
>>> # layer, numbers between 0 and 1
>>> f = torch.rand((2,2,3))
>>> # The aim will be to normalize it to 1, and it is
>>> # expected to receive a batched tensor and it will
>>> # normalize each row of the tensor
>>> normalized = normalization(f, dim=2, p=1)

>>> print(f)
tensor([[[0.1093, 0.3165, 0.2515],
         [0.9086, 0.3770, 0.0402]],

        [[0.0688, 0.2752, 0.0310],
         [0.9465, 0.3515, 0.6905]]])

>>> print(normalized)
tensor([[[0.1613, 0.4673, 0.3713],
         [0.6853, 0.2843, 0.0304]],

        [[0.1835, 0.7340, 0.0825],
         [0.4760, 0.1768, 0.3473]]])
```