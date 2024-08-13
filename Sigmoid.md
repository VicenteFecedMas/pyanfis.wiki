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

## Visualisation

```python
from pyanfis.functions import Sigmoid
import matplotlib.pyplot as plt

sigmoid = Sigmoid(0.25, 1.5) # A function with a width of 0.25 and center on 1.5
x = torch.linspace(0, 3, 100)  # A tensor with enough appearances for the function to be graphed properly
f_x = sigmoid(x)

plt.style.use("classic")
plt.title("Sigmoid")
plt.xlabel("x")
plt.ylabel("f (x)")
plt.margins(y=0.05)
plt.plot(x.detach(), f_x.detach())
plt.show()
```

<p align="center">
  <img src="https://github.com/user-attachments/assets/00980416-8d82-41d3-963a-39001491ca9a" alt="Sigmoid function"/>
</p>
