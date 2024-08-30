System modelling based on conventional mathematical tools (e.g., differential equations) is not well suited for dealing with ill-defined and uncertain systems. By contrast, a fuzzy inference system employing fuzzy if-then rules can model the qualitative aspects of human knowledge and reason- ing processes without employing precise quantitative analyses. This fuzzy modeling or fuzzy identification, first explored systematically by [Takagi and Sugeno](https://dns2.asia.edu.tw/~ysho/YSHO-English/2000%20Engineering/PDF/IEE%20Tra%20Sys%20Man%20Cyb15,%20116.pdf), has found numerous practical applications in control prediction and inference. However, there are some basic aspects of this approach which are in need of better understanding. More specifically:

1. No standard methods exist for transforming human knowledge or experience into the rule base and database of a fuzzy inference system.
2. There is a need for effective methods for tuning the membership functions (MF’s) so as to minimize the output error measure or maximize performance index.

In this perspective, the aim of this library is to suggest a novel architecture called Adaptive-Network-based Fuzzy Inference System, or simply ANFIS, which can serve as a basis for constructing a set of fuzzy if-then rules with appropriate membership functions to generate the stipulated input-output pairs.

## Example
> [!NOTE]  
> The following will be a brief example on how to instantiate a dummy ANFIS model, please keep reading to get a more in detail explanation of each part.

```python
>>> parameters = {
>>> "antecedents": {
>>>     "Input 1": {
>>>         "name": "Num_1",
>>>         "range": [0, 10],
>>>         "functions": {
>>>             "Small": {
>>>                 "type": "LinearZ",
>>>                 "parameters": {
>>>                     "foot": 10,
>>>                     "shoulder": 0
>>>                 }
>>>             },
>>>             "Big": {
>>>                 "type": "LinearS",
>>>                 "parameters": {
>>>                     "shoulder": 10,
>>>                     "foot": 0
>>>                 }
>>>             }
>>>         }
>>>     },
>>>     "Input 2": {
>>>         "name": "Num_2",
>>>         "range": [0, 10],
>>>         "functions": {
>>>             "Small": {
>>>                 "type": "LinearZ",
>>>                 "parameters": {
>>>                     "foot": 10,
>>>                     "shoulder": 0
>>>                 }
>>>             },
>>>             "Big": {
>>>                 "type": "LinearS",
>>>                 "parameters": {
>>>                     "shoulder": 10,
>>>                     "foot": 0
>>>                 }
>>>             }
>>>         }
>>>     }
>>> },
>>> "rules": {
>>>     "intersection": "larsen",
>>>     "rules_base": [
>>>         "If Num_1 is Small then Result is Small",
>>>         "If Num_1 is Big then Result is Big",
>>>         "If Num_2 is Small then Result is Small",
>>>         "If Num_2 is Big then Result is Big"
>>>     ]
>>> },
>>> "consequents": {
>>>     "Output 1": {
>>>         "name": "Result",
>>>         "type": "Tsukamoto",
>>>         "range": [0, 10],
>>>         "functions": {
>>>             "Small": {
>>>                 "type": "LinearZ",
>>>                 "parameters": {
>>>                     "foot": 20,
>>>                     "shoulder": 0
>>>                 }
>>>             },
>>>             "Big": {
>>>                 "type": "LinearS",
>>>                 "parameters": {
>>>                     "shoulder": 20,
>>>                     "foot": 0
>>>                 }
>>>             }
>>>         }
>>>     }
>>> }
>>> }
>>> 
>>> model = ANFIS(**parameters)
>>> x_1 = torch.linspace(0, 3, 9).unsqueeze(0).unsqueeze(-1)
>>> x_2 = torch.linspace(0, 6, 9).unsqueeze(0).unsqueeze(-1)
>>> x = torch.cat((x_1, x_2), dim=2)
>>> f_x = model(x)
>>> 
>>> print(x)
tensor([[[0.0000, 0.0000],
         [0.3750, 0.7500],
         [0.7500, 1.5000],
         [1.1250, 2.2500],
         [1.5000, 3.0000],
         [1.8750, 3.7500],
         [2.2500, 4.5000],
         [2.6250, 5.2500],
         [3.0000, 6.0000]]])
>>> print(f_x)
tensor([[[[5.0000],
          [5.0000],
          [5.0000],
          [5.0000],
          [5.0000],
          [5.0000],
          [5.0000],
          [5.0000],
          [5.0000]]]], grad_fn=<IndexPutBackward0>)
```

### Input format
The parameters can be stored as as a json with all the parameters or as 3 different jsons, storing: antecedent parameters, rules parameters, consequent parameters.

### Antecedents parameters
The parameters will always be a group of universes. The input to a universe should look like:

```json
{
    "name": "Num_1",
    "range": [0, 10],
    "functions": {
        "Small": {
            "type": "LinearZ",
            "parameters": {
                "foot": 10,
                "shoulder": 0
            }
        },
        "Big": {
            "type": "LinearS",
            "parameters": {
                "shoulder": 10,
                "foot": 0
            }
        }
    }
}
```

It will have as main keys:
- name(***str***): name of the universe.
- range(***list***): list with two numbers, a minimum and a maximum.
- functions(***dictionary***): dictionary with all of the properties of the functions.
 
All the keys inside the functions are strings, and the values inside them are dictionaries with:
- type(***str***): name of the type of the function.
- parameters(***dictionary***): dictionary that contain the values of the parameters.
