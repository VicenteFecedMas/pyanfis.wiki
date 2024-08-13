```python
CLASS    pyanfis.functions.Bell(width, shape, center)
```

## Parameters
- width(***float***) - width of the bell function.
- shape(***float***) - shape of the transition area of the bell function.
- center(***float***) - center of the bell function.

## Example
```python
>>> from pyanfis.functions import Bell

>>> bell = Bell(1, 0.5, 1.5) # A function with a width of 1, shape of 0.5 and center on 1.5
>>> x = torch.linspace(0, 3, 9)
>>> f_x = bell(x)
>>> print(x)
tensor([0.0000, 0.3750, 0.7500, 1.1250, 1.5000, 1.8750, 2.2500, 2.6250, 3.0000])

>>> print(f_x)
tensor([0.4000, 0.4706, 0.5714, 0.7273, 1.0000, 0.7273, 0.5714, 0.4706, 0.4000], grad_fn=<MulBackward0>)
```

## Visualisation

```python
from pyanfis.functions import Bell
import matplotlib.pyplot as plt

bell = Bell(1, 2, 1.5) # A function with a width of 1, shape of 2 and center on 1.5
x = torch.linspace(0, 3, 100)  # A tensor with enough appearances for the function to be graphed properly
f_x = bell(x)

plt.style.use("classic")
plt.title("Bell")
plt.xlabel("x")
plt.ylabel("f (x)")
plt.margins(y=0.05)
plt.plot(x.detach(), f_x.detach())
plt.show()
```

<p align="center">
  <img src="https://github.com/user-attachments/assets/77e494a7-3520-45ef-811d-ad3933a44c6e" alt="Bell function"/>
</p>