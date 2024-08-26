This will be the second layer of an ANFIS. Every node in this layer is a circle node labeled $\prod$ which applies any of the ***T-norm*** operators on the incoming signals. For instance, for 2 input signals that come from the premise parameters ($\mu_{A_{i}}$ and $\mu_{B_{i}}$), the supported ***T-norms*** are:

- Mamdani: $w_{i}=\mu_{A_{i}}(x) \times \mu_{B_{i}}(x)$
- Larsen: $w_{i}=min\left(\mu_{A_{i}}(x), \mu_{B_{i}}(x)\right)$

Each node output represents the firing strength of a rule.

```python

```

