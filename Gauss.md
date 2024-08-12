## Gauss
```python
CLASS    pyanfis.functions.Gauss(mean, std)
```

## Parameters
- mean(***float***) - mean of the gaussian function.
- std(***float***) - standard deviation of the gaussian function.

## Example
```python
>>> from pyanfis.functions import Gauss

>>> gauss = Gauss(1.5, 0.5) # A function with mean on 1.5 and standard deviation of 0.5
>>> x = torch.linspace(0, 3, 9)
>>> f_x = gauss(x)
>>> print(x)
tensor([0.0000, 0.3750, 0.7500, 1.1250, 1.5000, 1.8750, 2.2500, 2.6250, 3.0000])

>>> print(f_x)
tensor([0.0111, 0.0796, 0.3247, 0.7548, 1.0000, 0.7548, 0.3247, 0.0796, 0.0111], grad_fn=<ExpBackward0>)
```