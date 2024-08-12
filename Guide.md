In this page you will find an explanation for each and every piece of the code. Here there will only be an explanation of the code and a sample of its usage.
# Functions 

## Linear Z
```python
CLASS    pyanfis.functions.LinearZ(shoulder, foot)
```

**parameters**
- shoulder(***float***) - position of the shoulder of the function.
- foot(***float***) - position of the foot of the function.
**Example**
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

## Linear S
```python
CLASS    pyanfis.functions.LinearS(foot, shoulder)
```

**parameters**
- shoulder(***float***) - position of the shoulder of the function.
- foot(***float***) - position of the foot of the function.
**Example**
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

## Gauss
```python
CLASS    pyanfis.functions.Gauss(mean, std)
```

**parameters**
- mean(***float***) - mean of the gaussian function.
- std(***float***) - standard deviation of the gaussian function.
**Example**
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

## Bell
```python
CLASS    pyanfis.functions.Bell(width, shape, center)
```

**parameters**
- width(***float***) - width of the bell function.
- shape(***float***) - shape of the transition area of the bell function.
- center(***float***) - center of the bell function.

**Example**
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

## Sigmoid
```python
CLASS    pyanfis.functions.Sigmoid(width, center)
```

**parameters**
- width(***float***) - width of the transition area of the sigmoid function.
- center(***float***) - center of the sigmoid function.

**Example**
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

## Triangular
```python
CLASS    pyanfis.functions.Triangular(left_foot, peak, right_foot)
```

**parameters**
- left_foot(***float***) - right place where the base of the triangular function will be located.
- peak(***float***) - place where the peak of the triangular function will be located.
- right_foot(***float***) - left place where the base of the triangular function will be located.

**Example**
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

# Universe
```python
CLASS    pyanfis.functions.Universe(name, range)
```

**parameters**
- name(***str***) - name of the universe.
- range(***tuple(float, float)***) - range of the universe, it should go from minimum to maximum.
- functions(***dict***) - dictionary with the functions inside a universe.

**Example**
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

>>>f_x = universe(x)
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
