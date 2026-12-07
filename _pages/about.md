---
permalink: /
author_profile: true
redirect_from:
  - /about/
  - /about.html
---

I am a physics undergraduate at Zhiyuan College, Shanghai Jiao Tong University, and an incoming Ph.D. student at Tsinghua University’s College of AI. 

Coming from physics, I want to develop my own **understanding** of how models learn and use it to improve how we train them. For me, this means starting from interesting observations, forming hypotheses, and testing them through experiments. I especially cherish **discussions** with friends: sharing unfinished ideas, questioning each other, and finding insights we might have missed on our own. As AI advances, this joy of thinking together remains one of the things I value most about being human.

My target is doing research for fun. My current interests lie in model architecture and LLM pre-training, particularly how architectural choices shape information flow, training dynamics, and efficiency. Some questions I have been exploring include:

- How should multiple residual streams interact, and what kinds of interactions are actually useful?

- Can sharing experts across groups improve MoE efficiency while preserving expert specialization?

Previously, I'm explored questions below:

- How to make large scale LLM RL training more stable, especially for MoE RL training.
- How to make our vlm understand physics in video?

<!-- I am currently a research intern at [THU C3I](https://c3i.ee.tsinghua.edu.cn/), supervised by [Ning Ding](https://www.stingning.cn/). Previously, I worked with [Jie Fu](https://bigaidream.github.io/) at Shanghai AI Lab and with [Junchi Yan](https://thinklab.sjtu.edu.cn/) and [Renqiu Xia](https://scholar.google.com/citations?user=E520fqQAAAAJ&hl=zh-CN) at Shanghai Jiao Tong University. -->

<!-- [CV](/files/Jiatong%20Zhao_Resume_202601.pdf) / [Publications](/academic-papers/) / [GitHub](https://github.com/jtzhao29) / [OpenReview](https://openreview.net/profile?id=%7EJiatong_Zhao1) -->

<!-- <div class="home-callout">
  <strong>Research question.</strong> How can models learn to reason beyond memorized trajectories when supervision is weak, feedback is sparse, and verification is available?
</div> -->

<span id="research"></span>
## Research Agenda

### Feedback-based learning for reasoning

I am interested in when and why reinforcement learning improves reasoning beyond imitation, especially under weak supervision, sparse feedback, and long-horizon exploration. I care about practical failure modes such as instability, reward hacking, and train-inference mismatch.

### Verifiable and self-evolving AI systems

I study how models can interact with formal or programmatic verifiers, generate tasks for themselves, and use curriculum or self-play mechanisms to create scalable supervision. The broader goal is to move from externally curated data toward systems that can propose, solve, and verify increasingly challenging problems.

### Hierarchical evaluation of multimodal reasoning

I am interested in decomposing reasoning failures into interpretable stages such as perception, planning, theorem application, and self-reflection. This motivates my work on GeoBench, a structured testbed for multimodal geometry reasoning.

<span id="projects"></span>
## Selected Work

{% include publication-list.html %}

## Experience

<div class="experience-list">
  <article class="experience-card"><p><strong>Sep 2025 - Present</strong><br>Research Intern, <a href="https://c3i.ee.tsinghua.edu.cn/">THU C3I</a>, supervised by <a href="https://www.stingning.cn/">Ning Ding</a>.</p></article>
  <article class="experience-card"><p><strong>Jul 2025 - Dec 2025</strong><br>Research Intern, Big AI Dream Lab, Shanghai AI Lab, supervised by <a href="https://bigaidream.github.io/">Jie Fu</a>.</p></article>
  <article class="experience-card"><p><strong>Mar 2025 - May 2025</strong><br>Research Intern, SAI, Shanghai Jiao Tong University, supervised by <a href="https://thinklab.sjtu.edu.cn/">Junchi Yan</a> and <a href="https://scholar.google.com/citations?user=E520fqQAAAAJ&hl=zh-CN">Renqiu Xia</a>.</p></article>
</div>
