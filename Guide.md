In this page you will find an explanation for each and every piece of the code. Here there will only be an explanation of the code and a sample of its usage.
# Functions 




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
