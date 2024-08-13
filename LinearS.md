```python
CLASS    pyanfis.functions.LinearS(foot, shoulder)
```

## Parameters
- shoulder(***float***) - position of the shoulder of the function.
- foot(***float***) - position of the foot of the function.

## Example
```python
>>> from pyanfis.functions import LinearS

>>> linear_s = LinearS(1, 2) # A function with foot on 1 and shoulder on 2
>>> x = torch.linspace(0, 3, 9)
>>> f_x = linear_s(x)
>>> print(x)
tensor([0.0000, 0.3750, 0.7500, 1.1250, 1.5000, 1.8750, 2.2500, 2.6250, 3.0000])

>>> print(f_x)
tensor([0.0000, 0.0000, 0.0000, 0.1250, 0.5000, 0.8750, 1.0000, 1.0000, 1.0000], grad_fn=<MinimumBackward0>)
```

## Visualisation

```python
from pyanfis.functions import LinearZ
import matplotlib.pyplot as plt

linear_z = LinearZ(1, 2)  # A function with foot on 1 and shoulder on 2
x = torch.linspace(0, 3, 100) # A tensor with enough appearances for the function to be graphed properly
f_x = linear_z(x)

plt.style.use("classic")
plt.title("Linear Z")
plt.xlabel("x")
plt.ylabel("f (x)")

plt.margins(y=0.05)

plt.plot(x.detach(), f_x.detach())
plt.show()
```

<p align="center">
  <img src="https://github.com/user-attachments/assets/89fae9b4-b66f-4ef9-895f-3579b7214f25" alt="Linear S function"/>
</p>