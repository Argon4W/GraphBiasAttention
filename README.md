# Graph Bias Attention

Graph Bias Attention is a pluggable module for scaled dot-product attention aiming to introduce non-linear inter-token 
relation capturing beyond dot-product via a learned graph based memory in directed weighted adjacency matrix form, while 
maintaining compatibility with FlashAttention.

$$E = \begin{bmatrix} \mathbf{e}_1 \\ \mathbf{e}_2 \\ \vdots \\ \mathbf{e}_{d_c} \end{bmatrix} \in \mathbb{R}^{d_c \times d_k}$$
$$A \in \mathbb{R}^{d_c \times d_c} \quad A_{ii} = 0 \quad (1 \le i \le d_c)$$
$$C^{\prime}_q \in \mathbb{R}^{m \times d_c} \quad C^{\prime}_{q,ij} = -\frac{\lVert \mathbf{q}_i - \mathbf{e}_j \rVert^2_2}{\tau} \quad (1 \le i \le m, 1 \le j \le d_c)$$
$$C^{\prime}_k \in \mathbb{R}^{n \times d_c} \quad C^{\prime}_{k,ij} = -\frac{\lVert \mathbf{k}_i - \mathbf{e}_j \rVert^2_2}{\tau} \quad (1 \le i \le n, 1 \le j \le d_c)$$
$$C_q = \mathrm{softmax}_{d_c}(C^{\prime}_q) \in \mathbb{R}^{m \times d_c}$$
$$C_k = \mathrm{softmax}_{d_c}(C^{\prime}_k) \in \mathbb{R}^{n \times d_c}$$
$$S = \frac{Q K^{\top}}{\sqrt{d_k}} + C_q A C_k^{\top} \in \mathbb{R}^{m \times n}$$
$$O = \mathrm{softmax}_n(S) \in \mathbb{R}^{m \times n}$$

## SDPA Form

Graph Bias Attention can be expressed losslessly as standard scaled dot-product attention form to be compatible with 
FlashAttention by absorbing bilinear form lookup into dot-product.

$$\mathbf{l}_j = A \mathbf{c}_{k,j}^{\top} \in \mathbb{R}^{d_c} \quad (1 \le j \le n)$$

$$\mathbf{q}^{\prime}_i = [\mathbf{q}_i; \mathbf{c}_{q,i}] \in \mathbb{R}^{d_k + d_c} \quad \mathbf{k}^{\prime}_j = [\mathbf{k}_j; \sqrt{d_k} \mathbf{l}_j] \in \mathbb{R}^{d_k + d_c} \quad (1 \le i \le m, 1 \le j \le n)$$
$$S_{ij} = \frac{\mathbf{q}_i \mathbf{k}_j^{\top}}{\sqrt{d_k}} + \mathbf{c}_{q,i} A \mathbf{c}_{k,j}^{\top} = \frac{\mathbf{q}_i \mathbf{k}_j^{\top} + \mathbf{c}_{q,i} \sqrt{d_k} \mathbf{l}_{l,j}^{\top}}{\sqrt{d_k}} = \frac{[\mathbf{q}_i; \mathbf{c}_{q,i}] [\mathbf{k}_j; \sqrt{d_k} \mathbf{l}_j]^{\top}}{\sqrt{d_k}} = \frac{\mathbf{q}^{\prime}_i {\mathbf{k}^{\prime}}_j^{\top}}{\sqrt{d_k}} \quad (1 \le i \le m, 1 \le j \le n)$$


