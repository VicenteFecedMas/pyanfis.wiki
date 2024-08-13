```python
CLASS    pyanfis.functions.Universe(name, range, functions)
```

## Parameters
- name(***str***) - name of the universe.
- range(***tuple(float, float)***) - range of the universe, it should go from minimum to maximum.
- functions(***dict***) - dictionary with the functions inside a universe.

## Example
```python
>>> from pyanfis.functions import LinearZ, LinearS, Gauss, Universe

>>> # A universe will accept a universe name, a range where the
>>> # universe will be evaluated and a dictionari of functions
>>> # that will comprise the different linguistical variables
>>> params = {
       "name": "Dummy_Universe",
       "range": (0, 3),
       "functions": {
           "Small": LinearZ(0, 2),
           "Medium": Gauss(1.5, 1),
           "Big": LinearS(1, 3)
        }
     }

>>> universe = Universe(**params)

>>> # The input tensor must be of dimension 3 (a universe only accepts
>>> # batched tensors), we will create a tensor with 9 appearances that
>>> # go from 0 to 3, and put them in a tensor that has 1 batch, 1 column
>>> # and 9 rows. Each conlumn relates to a single universe.
>>> x = torch.linspace(0, 3, 9).unsqueeze(0).unsqueeze(-1)

>>> f_x = universe(x)
>>> print(x)
tensor([[[0.0000],
         [0.3750],
         [0.7500],
         [1.1250],
         [1.5000],
         [1.8750],
         [2.2500],
         [2.6250],
         [3.0000]]])

>>> # As expected, each input has been parsed through each of the 3 functions
>>> # of the universe to give back a tensor of dim (1, 9 3)
>>> print(f_x)
tensor([[[1.0000, 0.3247, 0.0000],
         [0.8125, 0.5311, 0.0000],
         [0.6250, 0.7548, 0.0000],
         [0.4375, 0.9321, 0.0625],
         [0.2500, 1.0000, 0.2500],
         [0.0625, 0.9321, 0.4375],
         [0.0000, 0.7548, 0.6250],
         [0.0000, 0.5311, 0.8125],
         [0.0000, 0.3247, 1.0000]]], grad_fn=<CatBackward0>)
```

## Visualisation

```python
from pyanfis.functions import LinearZ, LinearS, Gauss, Universe
import matplotlib.pyplot as plt

params = {
       "name": "Dummy_Universe",
       "range": (0, 3),
       "functions": {
           "Small": LinearZ(0, 2),
           "Medium": Gauss(1.5, 1),
           "Big": LinearS(1, 3)
        }
     }

universe = Universe(**params)
x = torch.linspace(0, 3, 100).unsqueeze(0).unsqueeze(-1) # A tensor with enough appearances for the function to be graphed properly
f_x = universe(x)

plt.style.use("classic")
plt.title(universe.name)
plt.xlabel("x")
plt.ylabel("f (x)")
plt.margins(y=0.05)
for i in f_x[0,:,:].T:
   plt.plot(x[0, :, 0].detach(), i.detach())
plt.show()
```
<p align="center">
  <img src="https://github.com/user-attachments/assets/b2d4a385-2645-4cb5-a30c-075b74d0f863" alt="Universe"/>
</p>