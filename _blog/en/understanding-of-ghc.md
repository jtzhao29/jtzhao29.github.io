---
layout: blog-post
lang: en
translation_url: /blog/zh/understanding-of-ghc/
date: 2026-12-06
title: "Understanding GHC"
excerpt: "What changes when each group in a Transformer layer can read and write its own residual update? A derivation connects GHC to the cardinality dimension of ResNeXt."
---

> This strategy exposes a new dimension, which we call “cardinality” (the size of the set of transformations), as an essential factor in addition to the dimensions of depth and width. — [Xie et al., ResNeXt](https://arxiv.org/abs/1611.05431)

Grouped Hyper-Connections (GHC) starts from a simple observation. Although mHC maintains several hidden-state streams, the transformation $f_t$ reads just one mixture of them. Its read matrix $H_t^{\mathrm{pre}}\in\mathbb{R}^{1\times n}$ combines $n$ streams into a single $c$-dimensional input, and its write matrix $H_t^{\mathrm{post}}\in\mathbb{R}^{n\times 1}$ distributes a single residual update across those streams. GHC gives the computation $r$ inputs instead. What does this change about the way one layer uses the work of another? [GHC paper](https://arxiv.org/abs/2611.31350)

## A residual-update view

This section follows the derivation by Jianlin Su in [his retrospective on Attention Residuals](https://www.kexue.fm/archives/11664). The starting point is the update $y_t$ that each layer writes to the residual stream.

Start with an ordinary residual connection,

$$x_t=x_{t-1}+f_t(x_{t-1})$$

and write $y_t=f_t(x_{t-1})$ for the update at layer $t$. Then $x_t=x_{t-1}+y_t$. Setting $y_0=x_0$ gives $x_t=y_0+\cdots+y_t$, so the next update is

$$y_{t+1}=f_{t+1}(y_0+y_1+\cdots+y_t)$$

Every previous update enters $f_{t+1}$ with unit weight. A natural extension is to let the layer choose its weights. If we also require the weights to be nonnegative and normalized, we obtain

$$y_{t+1}=f_{t+1}\!\left(\sum_{s=0}^{t}a_{t+1,s}y_s\right)\qquad\text{where }a_{t+1,s}\geq 0,\quad\sum_{s=0}^{t}a_{t+1,s}=1$$

This view connects Attention Residuals (AttnRes) and mHC. AttnRes assigns attention weights to earlier updates, while in mHC the effective weights arise from the residual read, transport, and write operations. I find the change of variables useful more generally. The transformations $f_t$ determine what each layer can represent, and writing the recurrence in terms of their outputs makes explicit which information each transformation receives. This is the perspective I will use for GHC.

## GHC in terms of residual updates

GHC partitions the attention heads or the intermediate channels of an FFN into $r$ computational groups. Each group reads a $c$-dimensional vector from the residual streams and produces a $c$-dimensional output. The widths along the computational branch are

$$nc \xrightarrow{H_l^{\mathrm{pre}}} rc \xrightarrow{W_l^{\mathrm{in}}} M_1 \xrightarrow{\Phi_l} M_2 \xrightarrow{W_l^{\mathrm{out}}} rc \xrightarrow{(H_l^{\mathrm{post}})^\top} nc.$$

Here $nc$ is the total width of the $n$ residual streams, and $rc$ is the total width of the $r$ groups at their inputs and outputs. The diagram uses the paper’s transpose convention. Below, $H_t^{\rm post}$ denotes the $n\times r$ matrix that acts directly on the group outputs.

How does an output at layer $s$ reach layer $t+1$? Stack the streams at layer $t$ as the rows of $X_t\in\mathbb R^{n\times c}$ and the group inputs and outputs as the rows of $U_t,Y_t\in\mathbb R^{r\times c}$. One layer computes

$$U_t=H_t^{\rm pre}X_{t-1},\qquad y_{t,g}=f_{t,g}(u_{t,g}),\qquad X_t=H_t^{\rm res}X_{t-1}+H_t^{\rm post}Y_t$$

Write $R_{t:s}=H_t^{\mathrm{res}}\cdots H_s^{\mathrm{res}}$, with $R_{t:t+1}=I_n$. Unrolling the recurrence gives

$$X_t=R_{t:1}X_0+\sum_{s=1}^{t}R_{t:s+1}H_s^{\rm post}Y_s$$

The next layer reads $U_{t+1}=H_{t+1}^{\rm pre}X_t$. The coefficient of the historical output $Y_s$ in that input is therefore

$$A_{t+1,s}=\underbrace{H_{t+1}^{\rm pre}}_{r\times n}\underbrace{R_{t:s+1}}_{n\times n}\underbrace{H_s^{\rm post}}_{n\times r}\in\mathbb R^{r\times r}$$

Reading from right to left, the three factors describe the write at layer $s$, transport through the intervening layers, and the read at layer $t+1$. When $r=1$, the product reduces to a scalar $a_{t+1,s}$. With multiple groups, entry $[A_{t+1,s}]_{g,h}$ gives the weight with which group $h$ at layer $s$ contributes to the input of group $g$ at layer $t+1$. Even if every intervening $H_j^{\mathrm{res}}$ is the identity, the product of the read and write matrices can have nonzero off-diagonal entries.

Suppose all streams start from the same embedding $e$, so that $X_0=\mathbf 1_n e$. Let $\beta_{t+1}=H_{t+1}^{\mathrm{pre}}R_{t:1}\mathbf 1_n$. Taking row $g$ of $U_{t+1}$ gives the GHC recurrence in terms of residual updates:

$$y_{t+1,g}=f_{t+1,g}\!\left(\beta_{t+1,g}e+\sum_{s=1}^{t}\sum_{h=1}^{r}[A_{t+1,s}]_{g,h}\,y_{s,h}\right).$$

The single-group case illustrates the value of this formulation. In mHC, one branch output is written to $n$ streams, carried through $n$ streams, and read back into a single input. For a given pair of layers, that entire path contributes one scalar coefficient. Once these coefficients are known, the history can be expressed directly in terms of updates. AttnRes makes this aggregation over past updates explicit.

## How cross-group connections use the parameters of earlier layers

Consider a historical layer $s$. For comparison, decompose the output projection of an mHC attention or FFN branch into $r$ contributions, $y_s=\sum_{h=1}^{r}z_{s,h}$, where $z_{s,h}$ is the contribution from the parameters in group $h$. All of these contributions share a single coefficient when a later layer reads them:

$$a_{t+1,s}y_s=\sum_{h=1}^{r}a_{t+1,s}z_{s,h}.$$

GHC retains the individual group outputs $y_{s,h}$. The contribution of layer $s$ to the input of group $g$ at layer $t+1$ is

$$[A_{t+1,s}Y_s]_{g,:}=\sum_{h=1}^{r}[A_{t+1,s}]_{g,h}\,y_{s,h}.$$

The sum runs over all source groups $h$. Each earlier group computes its output once, and different groups in a later layer can use that output with different weights. This is the sense in which cross-group connections allow more flexible use of the features that each group’s parameters produce.

## Depth, width, and cardinality

ResNeXt identified cardinality as an architectural dimension alongside depth and width. I see GHC as a development of this idea in the residual architecture of language models.

- **Depth** counts the computational layers applied in sequence.
- **Width** measures the number of channels in a representation or intermediate computation.
- **Cardinality** counts the transformations applied in parallel.

In ResNeXt, the residual branch aggregates several transformations of a common input:

$$F_t(x)=\sum_{g=1}^{r}f_{t,g}(x).$$

The number of parallel transformations $r$ is the cardinality. Now return to the weighted residual-update equation:

$$y_{t+1}=f_{t+1}\!\left(\sum_{s=0}^{t}a_{t+1,s}y_s\right)\qquad\text{where }a_{t+1,s}\geq 0,\quad\sum_{s=0}^{t}a_{t+1,s}=1$$

The index $s$ runs over depth. AttnRes makes this interaction explicit through attention over layers. In mHC, the analogous weights arise from composing stream writes, transport, and reads. The normalization in the equation above applies to the attention weights. Both architectures give later layers a way to draw selectively on computations at different depths.

GHC also acts along the cardinality dimension:

$$y_{t+1,g}=f_{t+1,g}\!\left(\beta_{t+1,g}e+\sum_{s=1}^{t}\sum_{h=1}^{r}[A_{t+1,s}]_{g,h}\,y_{s,h}\right).$$

Each layer has $r$ parallel transformations, so $r$ corresponds to cardinality in the ResNeXt sense. GHC gives each transformation its own residual read and write weights. The matrix $A_{t+1,s}$ therefore distinguishes both the group that produced a historical output and the group that will use it.

## References

1. Saining Xie et al. [Aggregated Residual Transformations for Deep Neural Networks](https://arxiv.org/abs/1611.05431). arXiv:1611.05431, 2016.
2. Zhenda Xie et al. [mHC: Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2512.24880). arXiv:2512.24880, 2025.
3. Kimi Team. [Attention Residuals](https://arxiv.org/abs/2603.15031). arXiv:2603.15031, 2026.
4. Tianyu Li et al. [GHC: Expanding Residual Interfaces in Hyper-Connections](https://arxiv.org/abs/2611.31350). arXiv:2611.31350, 2026.
5. 苏剑林. [Attention Residuals 回忆录](https://www.kexue.fm/archives/11664). 科学空间.

## Cite this post

```bibtex
{% include citations/understanding-of-ghc.bib %}
```
