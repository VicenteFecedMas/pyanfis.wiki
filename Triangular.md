```python
CLASS    pyanfis.functions.Triangular(left_foot, peak, right_foot)
```

## Parameters
- left_foot(***float***) - right place where the base of the triangular function will be located.
- peak(***float***) - place where the peak of the triangular function will be located.
- right_foot(***float***) - left place where the base of the triangular function will be located.

## Example
```python
>>> from pyanfis.functions import Sigmoid

>>> triangular = Triangular(1, 2, 3) # A function with a left foot on 1, peak on 2 and right foot on 3
>>> x = torch.linspace(0, 3, 9)
>>> f_x = triangular(x)
>>> print(x)
tensor([0.0000, 0.3750, 0.7500, 1.1250, 1.5000, 1.8750, 2.2500, 2.6250, 3.0000])

>>> print(f_x)
tensor([0.0000, 0.0000, 0.0000, 0.1250, 0.5000, 0.8750, 0.7500, 0.3750, 0.0000], grad_fn=<MaximumBackward0>)
```

## Visualisation

```python
from pyanfis.functions import Triangular
import matplotlib.pyplot as plt

triangular = Triangular(1, 2, 3) # A function with a left foot on 1, peak on 2 and right foot on 3
x = torch.linspace(0, 3, 100)  # A tensor with enough appearances for the function to be graphed properly
f_x = triangular(x)

plt.style.use("classic")
plt.title("Triangular")
plt.xlabel("x")
plt.ylabel("f (x)")
plt.margins(y=0.05)
plt.plot(x.detach(), f_x.detach())
plt.show()
```

<p align="center">
  <img src="https://github.com/user-attachments/assets/f98363fe-7a3d-46d9-93de-5e7168d47e7a" alt="Triangular function"/>
</p>
