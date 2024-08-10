In this page you will find an explanation for each and every piece of the code. Here there will only be an explanation of the code and a sample of its usage.

## Linear Z
```python
CLASS    pyanfis.functions.LinearZ(shoulder, foot)
```

**parameters**
- shoulder(***float***) - position of the shoulder of the function.
- foot(***float***) - position of the foot of the function.
### Example
```python
>>> from pyanfis.functions import LinearZ

>>> linear_z = LinearZ(1, 2) # A function with shoulder on 1 and foot on 2
>>> x = torch.linspace(0, 3, 9) # A tensor with 9 appearances that go from 0 to 3
>>> f_x = linear_z(x)
>>> print(x)
tensor([0.0000, 0.3750, 0.7500, 1.1250, 1.5000, 1.8750, 2.2500, 2.6250, 3.0000])

>>> print(f_x)
tensor([1.0000, 1.0000, 1.0000, 0.8750, 0.5000, 0.1250, 0.0000, 0.0000, 0.0000], grad_fn=<MaximumBackward0>)
```

## Linear S
```python
CLASS    pyanfis.functions.LinearS(foot, shoulder> 1. * )
```

# Antecedents
In this section you will be able to find an explanation on how the antecedents work.

```python
CLASS    pyanfis.antecedents.Antecedents(num_inputs)
```

This class is used to define the range in which a variable is going to be defined in a fuzzy way, it is composed of several functions used to describe it. 

## Example
```python
from pyanfis.antecedents import Antecedents

# I have a system with 2 universes
>>> antecedents = Antecedents(num_inputs)
antecedents["Input 1"].functions["Small"] = LinearZ()
```


# Rules
In this section you will be able to find an explanation on how the rules work.

# Consequents
In this section you will be able to find an explanation on how the consequents work.

# Algorithms
In this section you will be able to find an explanation on how the algorithms work.
