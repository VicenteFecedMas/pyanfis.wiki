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

## Visualisation

```python
from pyanfis.functions import Gauss
import matplotlib.pyplot as plt

gauss = Gauss(1.5, 0.5) # A function with mean on 1.5 and standard deviation of 0.5
x = torch.linspace(0, 3, 100) # A tensor with enough appearances for the function to be graphed properly
f_x = gauss(x)

plt.style.use("classic")
plt.title("Gauss")
plt.xlabel("x")
plt.ylabel("f (x)")
plt.margins(y=0.05)
plt.plot(x.detach(), f_x.detach())
plt.show()
```

<p align="center">
  <img src="https://github.com/user-attachments/assets/00ff6444-be7f-4ece-bd8c-33c5d21d6d5e" alt="Gauss function"/>
</p>
