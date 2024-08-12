```python
CLASS    pyanfis.functions.Sigmoid(width, center)
```

## Parameters
- width(***float***) - width of the transition area of the sigmoid function.
- center(***float***) - center of the sigmoid function.

## Example
```python
>>> from pyanfis.functions import Sigmoid

>>> sigmoid = Sigmoid(1, 1.5) # A function with a width of 1 and center on 1.5
>>> x = torch.linspace(0, 3, 9)
>>> f_x = sigmoid(x)
>>> print(x)
tensor([0.0000, 0.3750, 0.7500, 1.1250, 1.5000, 1.8750, 2.2500, 2.6250, 3.0000])

>>> print(f_x)
tensor([0.1824, 0.2451, 0.3208, 0.4073, 0.5000, 0.5927, 0.6792, 0.7549, 0.8176], grad_fn=<MulBackward0>)
```