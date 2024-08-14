This will be the third layer of an ANFIS. Every node in this layer is a circle node labeled $N$. The ith node calculates the ratio of the ith rule’s firing strength to the sum of all rules’ firing strengths:

$$
\overline{w_{i}} = \frac{w_{i}}{\sum {w_{i}}}
$$

For convenience, outputs of this layer will be called called normalized firing strengths.

## Example