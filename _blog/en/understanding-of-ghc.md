---
layout: blog-post
lang: en
translation_url: /blog/zh/understanding-of-ghc/
date: 2026-12-06
title: "Understanding GHC"
excerpt: "What changes when each group in a Transformer layer can read and write its own residual update? A derivation connects GHC to the cardinality dimension of ResNeXt."
---

> This strategy exposes a new dimension, which we call “cardinality” (the size of the set of transformations), as an essential factor in addition to the dimensions of depth and width. — [Xie et al., ResNeXt](https://arxiv.org/abs/1611.05431)

Grouped Hyper-Connections (GHC) starts from a simple observation. Although mHC maintains several hidden-state streams, the transformation <span markdown="0">\(f_t\)</span> reads just one mixture of them. Its read matrix <span markdown="0">\(H_t^{\mathrm{pre}}\in\mathbb{R}^{1\times n}\)</span> combines <span markdown="0">\(n\)</span> streams into a single <span markdown="0">\(c\)</span>-dimensional input, and its write matrix <span markdown="0">\(H_t^{\mathrm{post}}\in\mathbb{R}^{n\times 1}\)</span> distributes a single residual update across those streams. GHC gives the computation <span markdown="0">\(r\)</span> inputs instead. What does this change about the way one layer uses the work of another? [GHC paper](https://arxiv.org/abs/2611.31350)

## A residual-update view

This section follows the derivation by Jianlin Su in [his retrospective on Attention Residuals](https://www.kexue.fm/archives/11664). The starting point is the update <span markdown="0">\(y_t\)</span> that each layer writes to the residual stream.

Start with an ordinary residual connection,

$$x_t=x_{t-1}+f_t(x_{t-1})$$

and write <span markdown="0">\(y_t=f_t(x_{t-1})\)</span> for the update at layer <span markdown="0">\(t\)</span>. Then <span markdown="0">\(x_t=x_{t-1}+y_t\)</span>. Setting <span markdown="0">\(y_0=x_0\)</span> gives <span markdown="0">\(x_t=y_0+\cdots+y_t\)</span>, so the next update is

$$y_{t+1}=f_{t+1}(y_0+y_1+\cdots+y_t)$$

Every previous update enters <span markdown="0">\(f_{t+1}\)</span> with unit weight. A natural extension is to let the layer choose its weights. If we also require the weights to be nonnegative and normalized, we obtain

$$y_{t+1}=f_{t+1}\!\left(\sum_{s=0}^{t}a_{t+1,s}y_s\right)\qquad\text{where }a_{t+1,s}\geq 0,\quad\sum_{s=0}^{t}a_{t+1,s}=1$$

This view connects Attention Residuals (AttnRes) and mHC. AttnRes assigns attention weights to earlier updates, while in mHC the effective weights arise from the residual read, transport, and write operations. I find the change of variables useful more generally. The transformations <span markdown="0">\(f_t\)</span> determine what each layer can represent, and writing the recurrence in terms of their outputs makes explicit which information each transformation receives. This is the perspective I will use for GHC.

## GHC in terms of residual updates

GHC partitions the attention heads or the intermediate channels of an FFN into <span markdown="0">\(r\)</span> computational groups. Each group reads a <span markdown="0">\(c\)</span>-dimensional vector from the residual streams and produces a <span markdown="0">\(c\)</span>-dimensional output. The widths along the computational branch are

$$nc \xrightarrow{H_l^{\mathrm{pre}}} rc \xrightarrow{W_l^{\mathrm{in}}} M_1 \xrightarrow{\Phi_l} M_2 \xrightarrow{W_l^{\mathrm{out}}} rc \xrightarrow{(H_l^{\mathrm{post}})^\top} nc.$$

Here <span markdown="0">\(nc\)</span> is the total width of the <span markdown="0">\(n\)</span> residual streams, and <span markdown="0">\(rc\)</span> is the total width of the <span markdown="0">\(r\)</span> groups at their inputs and outputs. The diagram uses the paper’s transpose convention. Below, <span markdown="0">\(H_t^{\rm post}\)</span> denotes the <span markdown="0">\(n\times r\)</span> matrix that acts directly on the group outputs.

How does an output at layer <span markdown="0">\(s\)</span> reach layer <span markdown="0">\(t+1\)</span>? Stack the streams at layer <span markdown="0">\(t\)</span> as the rows of <span markdown="0">\(X_t\in\mathbb R^{n\times c}\)</span> and the group inputs and outputs as the rows of <span markdown="0">\(U_t,Y_t\in\mathbb R^{r\times c}\)</span>. One layer computes

$$U_t=H_t^{\rm pre}X_{t-1},\qquad y_{t,g}=f_{t,g}(u_{t,g}),\qquad X_t=H_t^{\rm res}X_{t-1}+H_t^{\rm post}Y_t$$

Write <span markdown="0">\(R_{t:s}=H_t^{\mathrm{res}}\cdots H_s^{\mathrm{res}}\)</span>, with <span markdown="0">\(R_{t:t+1}=I_n\)</span>. Unrolling the recurrence gives

$$X_t=R_{t:1}X_0+\sum_{s=1}^{t}R_{t:s+1}H_s^{\rm post}Y_s$$

The next layer reads <span markdown="0">\(U_{t+1}=H_{t+1}^{\rm pre}X_t\)</span>. The coefficient of the historical output <span markdown="0">\(Y_s\)</span> in that input is therefore

$$A_{t+1,s}=\underbrace{H_{t+1}^{\rm pre}}_{r\times n}\underbrace{R_{t:s+1}}_{n\times n}\underbrace{H_s^{\rm post}}_{n\times r}\in\mathbb R^{r\times r}$$

Reading from right to left, the three factors describe the write at layer <span markdown="0">\(s\)</span>, transport through the intervening layers, and the read at layer <span markdown="0">\(t+1\)</span>. When <span markdown="0">\(r=1\)</span>, the product reduces to a scalar <span markdown="0">\(a_{t+1,s}\)</span>. With multiple groups, entry <span markdown="0">\([A_{t+1,s}]_{g,h}\)</span> gives the weight with which group <span markdown="0">\(h\)</span> at layer <span markdown="0">\(s\)</span> contributes to the input of group <span markdown="0">\(g\)</span> at layer <span markdown="0">\(t+1\)</span>. Even if every intervening <span markdown="0">\(H_j^{\mathrm{res}}\)</span> is the identity, the product of the read and write matrices can have nonzero off-diagonal entries.

Suppose all streams start from the same embedding <span markdown="0">\(e\)</span>, so that <span markdown="0">\(X_0=\mathbf 1_n e\)</span>. Let <span markdown="0">\(\beta_{t+1}=H_{t+1}^{\mathrm{pre}}R_{t:1}\mathbf 1_n\)</span>. Taking row <span markdown="0">\(g\)</span> of <span markdown="0">\(U_{t+1}\)</span> gives the GHC recurrence in terms of residual updates:

$$y_{t+1,g}=f_{t+1,g}\!\left(\beta_{t+1,g}e+\sum_{s=1}^{t}\sum_{h=1}^{r}[A_{t+1,s}]_{g,h}\,y_{s,h}\right).$$

The single-group case illustrates the value of this formulation. In mHC, one branch output is written to <span markdown="0">\(n\)</span> streams, carried through <span markdown="0">\(n\)</span> streams, and read back into a single input. For a given pair of layers, that entire path contributes one scalar coefficient. Once these coefficients are known, the history can be expressed directly in terms of updates. AttnRes makes this aggregation over past updates explicit.

## How cross-group connections use the parameters of earlier layers

Consider a historical layer <span markdown="0">\(s\)</span>. For comparison, decompose the output projection of an mHC attention or FFN branch into <span markdown="0">\(r\)</span> contributions, <span markdown="0">\(y_s=\sum_{h=1}^{r}z_{s,h}\)</span>, where <span markdown="0">\(z_{s,h}\)</span> is the contribution from the parameters in group <span markdown="0">\(h\)</span>. All of these contributions share a single coefficient when a later layer reads them:

$$a_{t+1,s}y_s=\sum_{h=1}^{r}a_{t+1,s}z_{s,h}.$$

GHC retains the individual group outputs <span markdown="0">\(y_{s,h}\)</span>. The contribution of layer <span markdown="0">\(s\)</span> to the input of group <span markdown="0">\(g\)</span> at layer <span markdown="0">\(t+1\)</span> is

$$[A_{t+1,s}Y_s]_{g,:}=\sum_{h=1}^{r}[A_{t+1,s}]_{g,h}\,y_{s,h}.$$

The sum runs over all source groups <span markdown="0">\(h\)</span>. Each earlier group computes its output once, and different groups in a later layer can use that output with different weights. This is the sense in which cross-group connections allow more flexible use of the features that each group’s parameters produce.

## Depth, width, and cardinality

ResNeXt identified cardinality as an architectural dimension alongside depth and width. I see GHC as a development of this idea in the residual architecture of language models.

- **Depth** counts the computational layers applied in sequence.
- **Width** measures the number of channels in a representation or intermediate computation.
- **Cardinality** counts the transformations applied in parallel.

In ResNeXt, the residual branch aggregates several transformations of a common input:

$$F_t(x)=\sum_{g=1}^{r}f_{t,g}(x).$$

The number of parallel transformations <span markdown="0">\(r\)</span> is the cardinality. Now return to the weighted residual-update equation:

$$y_{t+1}=f_{t+1}\!\left(\sum_{s=0}^{t}a_{t+1,s}y_s\right)\qquad\text{where }a_{t+1,s}\geq 0,\quad\sum_{s=0}^{t}a_{t+1,s}=1$$

The index <span markdown="0">\(s\)</span> runs over depth. AttnRes makes this interaction explicit through attention over layers. In mHC, the analogous weights arise from composing stream writes, transport, and reads. The normalization in the equation above applies to the attention weights. Both architectures give later layers a way to draw selectively on computations at different depths.

GHC also acts along the cardinality dimension:

$$y_{t+1,g}=f_{t+1,g}\!\left(\beta_{t+1,g}e+\sum_{s=1}^{t}\sum_{h=1}^{r}[A_{t+1,s}]_{g,h}\,y_{s,h}\right).$$

Each layer has <span markdown="0">\(r\)</span> parallel transformations, so <span markdown="0">\(r\)</span> corresponds to cardinality in the ResNeXt sense. GHC gives each transformation its own residual read and write weights. The matrix <span markdown="0">\(A_{t+1,s}\)</span> therefore distinguishes both the group that produced a historical output and the group that will use it.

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
