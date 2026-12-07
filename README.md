# Graph Bias Attention

Graph Bias Attention is a pluggable module for scaled dot-product attention aiming to introduce non-linear inter-token 
relation capturing beyond dot-product via a learned graph based memory in directed weighted adjacency matrix form, while 
maintaining compatibility with FlashAttention.

$$Q = \begin{bmatrix} \mathbf{e}_1 \\ \mathbf{e}_2 \\ \vdots \\ \mathbf{e}_{d_c} \end{bmatrix} \in \mathbb{R}^{d_c \times d_k}$$
$$A \in \mathbb{R}^{d_c \times d_c} \quad A_{ii} = 0 \quad (1 \le i \le d_c)$$
$$C^{\prime}_q \in \mathbb{R}^{m \times d_c} \quad C^{\prime}_{q,ij} = -\frac{\lVert \mathbf{q}_i - \mathbf{e}_j \rVert^2_2}{\tau} \quad (1 \le i \le m, 1 \le j \le d_c)$$
$$C^{\prime}_k \in \mathbb{R}^{n \times d_c} \quad C^{\prime}_{k,ij} = -\frac{\lVert \mathbf{k}_i - \mathbf{e}_j \rVert^2_2}{\tau} \quad (1 \le i \le n, 1 \le j \le d_c)$$
$$C_q = \mathrm{softmax}_{d_c}(C^{\prime}_q) \in \mathbb{R}^{m \times d_c}$$
$$C_k = \mathrm{softmax}_{d_c}(C^{\prime}_k) \in \mathbb{R}^{n \times d_c}$$
$$O = \mathrm{softmax}_{n}(\frac{Q K^{\top}}{\sqrt{d_k}} + C_q A C_k^{\top})$$