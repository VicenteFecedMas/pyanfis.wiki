# Linear Z
```python
CLASS    pyanfis.functions.LinearZ(shoulder, foot)
```

## parameters
- shoulder(***float***) - position of the shoulder of the function.
- foot(***float***) - position of the foot of the function.

## Example
```python
>>> from pyanfis.functions import LinearZ

>>> linear_z = LinearZ(1, 2) # A function with shoulder on 1 and foot on 2
>>> x = torch.linspace(0, 3, 9)
>>> f_x = linear_z(x)
>>> print(x)
tensor([0.0000, 0.3750, 0.7500, 1.1250, 1.5000, 1.8750, 2.2500, 2.6250, 3.0000])

>>> print(f_x)
tensor([1.0000, 1.0000, 1.0000, 0.8750, 0.5000, 0.1250, 0.0000, 0.0000, 0.0000], grad_fn=<MaximumBackward0>)
```
