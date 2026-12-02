---
title: "InstructBLIP : Towards General-purpose Vision-Language Models with Instruction Tuning"
date: 2026-12-01 13:46:54 +09:00
categories:
  - AI-ML-DL
  - etc.
tags:
  - ResearchScan
  - VLM
math: true
---

## InstructBLIP

- **논문:** InstructBLIP : Towards General-purpose Vision-Language Models with Instruction Tuning
- **발표:** NeurIPS 2023
- **PDF:** [https://papers.neurips.cc/paper_files/paper/2023/file/9a6a435e75419a836fe47ab6793623e6-Paper-Conference.pdf](https://papers.neurips.cc/paper_files/paper/2023/file/9a6a435e75419a836fe47ab6793623e6-Paper-Conference.pdf)
- **Code:** [https://github.com/salesforce/LAVIS/tree/main/projects/instructblip](https://github.com/salesforce/LAVIS/tree/main/projects/instructblip)

한 줄 요약

**BLIP-2의 Q-Former에 사용자 Instruction을 함께 입력**하여, 질문이나 Task의 목적에 따라 **필요한 시각적 정보를 선택적으로 추출**하도록 개선한 범용 Vision-Language Model

### 1. 연구 배경 및 목적

기본적인 BLIP-2는 Q-Former를 활용하여 이미지에서 언어와 관련된 정보를 추출하지만, 동일한 이미지가 입력되면 사용자의 질문이 무엇인지와 관계없이 Q-Former가 동일한 Visual Representation을 생성한다.

즉, 사용자의 Instruction은 LLM에 전달되지만, Q-Former가 Visual Feature를 추출하는 과정에는 반영되지 않는다.

e.g.

- 이 생물의 전체적인 모습을 설명하시오 → 전반적인 Visual Feature를 통해 비교적 쉽게 해결할 수 있다.
- 부리의 형태를 자세히 설명하시오 → 이때 Q-Former가 부리에 대한 자세한 특징을 추출하지 않았다면, LLM이 해당 질문을 정확하게 해결하기 어려울 수 있다.

특히 BLIP-2는 다수의 Image Patch Feature를 32개의 Query Token으로 압축하기 때문에, 사용자의 질문에 필요한 세부적인 정보가 압축 과정에서 손실될 가능성이 존재한다.

InstructBLIP은 이러한 문제를 해결하기 위해 **Feature Extraction 단계부터 Instruction을 고려**한다.

또한 기존 Image Captioning 중심의 학습에서 벗어나 다양한 Vision-Language Dataset을 Instruction Tuning 형태로 변환하고 학습함으로써, 새로운 데이터셋 및 Task에 대한 Zero-Shot Generalization 능력을 향상하고자 한다.

### 2. 핵심 아이디어 및 방법론 (Methodology)

![](/assets/img/posts/20261202_1428_INSTRUCTBLIP/3be256fff392efa8fa5581d0e0595bbe.png)

> 해당 논문의 Figure 3 : Instruction을 Q-Former에도 전달.

InstructBLIP은 BLIP-2의 기본 구조를 유지하며, 크게 다음과 같은 구성 요소로 이루어져 있다.

- **Frozen Vision Encoder:** ViT-g/14
- **Instruction-Aware Q-Former:** Instruction에 적합한 Visual Feature 추출
- **Linear Projection:** Q-Former의 출력을 LLM의 Embedding Space로 변환
- **Frozen LLM:** Flan-T5 또는 Vicuna

기존 BLIP-2와 마찬가지로 Vision Encoder와 LLM의 파라미터를 Freeze하고, 두 모델을 연결하는 Q-Former를 중심으로 학습한다.

#### 2.1. Instruction-Aware Visual Feature Extraction

##### 기존 BLIP-2의 Feature Extraction

$$
Z=Q_\theta(Q_0,H_I)
$$

- $Q_0$: Learnable Query
- $H_I$: Frozen Vision Encoder의 출력
- $Q_\theta$: 학습 가능한 Q-Former
- $Z$: Q-Former에서 추출한 Visual Representation

동일한 이미지에 대해서는 사용자의 Instruction과 관계없이 동일한 Visual Representation을 생성한다.

Instruction은 Q-Former 이후 LLM에 전달되므로, LLM은 이미 추출된 Visual Feature를 활용하여 질문에 답변해야 한다.

##### InstructBLIP의 Feature Extraction

InstructBLIP에는 Instruction $q$가 추가된다.

$$
\boxed{
Z_q=Q_\theta(Q_0,H_I,E(q))
}
$$

- $Q_0$: Learnable Query
- $H_I$: Frozen Vision Encoder의 출력
- $E(q)$: Instruction의 Token Embedding
- $Z_q$: 해당 Instruction을 고려하여 추출한 Visual Feature

Instruction Token은 Q-Former 내부의 Self-Attention을 통해 Learnable Query와 상호작용하고, Query가 이미지에서 어떤 정보를 추출할지가 Instruction에 따라 달라질 수 있다.

##### Q-Former 내부 작동 방식

입력 Visual Feature와 Learnable Query, Instruction Embedding을 다음과 같이 정의한다.

$$
H_I\in\mathbb R^{N\times d_v}
$$

$$
Q_0\in\mathbb R^{32\times d_q}
$$

$$
E(q)\in\mathbb R^{L_q\times d_q}
$$

- $N$: Vision Encoder에서 추출한 Visual Token의 개수
- $d_v$: Vision Encoder의 Feature Dimension
- $d_q$: Q-Former의 Hidden Dimension
- $L_q$: Instruction Token의 개수

**Step 1. Self-Attention**

Learnable Query와 Instruction Token을 하나의 Sequence로 결합한다.

$$
H_0=[Q_0;E(q)]
$$

$$
H_0\in\mathbb R^{(32+L_q)\times d_q}
$$

Self-Attention을 수행하여 Learnable Query와 Instruction Token 사이의 정보를 교환한다.

$$
\widetilde H
=
\operatorname{SelfAttention}(H_0)
$$

이때 Query Token에 해당하는 출력을 다음과 같이 나타낼 수 있다.

$$
\widetilde Q_q=\widetilde H_{1:32}
$$

즉, 기존 Learnable Query에 Instruction의 정보가 반영된다.

**Step 2. Cross-Attention**

Instruction 정보가 반영된 Query가 Vision Encoder의 출력에 대해 Cross-Attention을 수행한다.

$$
Z_q
=
\operatorname{CrossAttention}
(\widetilde Q_q,H_I,H_I)
$$

Attention의 구성을 살펴보면 다음과 같다. (Linear Projection 생략)

- **Query:** Instruction 정보가 반영된 Query Token
- **Key:** Vision Encoder의 출력
- **Value:** Vision Encoder의 출력

이를 통해 Instruction에 따라 이미지의 서로 다른 특징을 참조할 수 있게 된다.

실제 Q-Former에서는 이러한 Self-Attention과 Cross-Attention, Feed-Forward Network가 여러 Layer에 걸쳐 작동한다. 위 식은 Residual Connection, Normalization 및 여러 Layer를 생략한 개념적 표현이다.

**Step 3. Linear Projection**

Q-Former의 출력 중 Query Token에 해당하는 32개의 Feature만 사용한다.

$$
Z_q\in\mathbb R^{32\times d_q}
$$

이후 Linear Projection을 통해 LLM의 Embedding Dimension으로 변환한다.

$$
H_v=Z_qW_P
$$

$$
W_P\in\mathbb R^{d_q\times d_l}
$$

$$
H_v\in\mathbb R^{32\times d_l}
$$

- $W_P$: 학습 가능한 Projection Matrix
- $d_l$: LLM의 Embedding Dimension
- $H_v$: LLM에 전달할 Instruction-Aware Visual Token

이렇게 변환된 Visual Token은 사용자의 Instruction과 함께 LLM에 입력되며, Soft Visual Prompt 역할을 수행한다.

$$
H_{\mathrm{input}}
=
[H_v;E_{\mathrm{LLM}}(q)]
$$

여기서 $E_{\mathrm{LLM}}(q)$는 LLM의 Embedding Layer를 통해 얻은 Instruction Embedding이다.

즉, Instruction은 Q-Former와 LLM에 각각 전달된다.

- **Q-Former:** Instruction을 수행하는 데 필요한 Visual Feature 추출
- **LLM:** 추출된 Visual Feature와 Instruction을 조건으로 자연어 응답 생성

> Instruction에 따라 Learnable Query의 초기 파라미터 $Q_0$가 매번 변경되는 것은 아니다.
>
> 동일한 Learnable Query를 사용하더라도 Self-Attention을 통해 서로 다른 Instruction의 정보가 반영되므로, 최종적으로 추출되는 Visual Representation이 달라질 수 있다.
>
> 또한 Instruction의 길이가 달라지더라도 LLM에 전달되는 Visual Token의 개수는 32개로 유지된다.
{: .prompt-info }

##### BLIP-2와 InstructBLIP의 차이

동일한 이미지 $x$에 대해 서로 다른 Instruction $q_1,q_2$가 주어졌다고 하자.

BLIP-2에서는 다음이 성립한다.

$$
Z(x,q_1)=Z(x,q_2)=Z(x)
$$

반면 InstructBLIP에서는 Instruction에 따라 서로 다른 Visual Representation을 생성할 수 있다.

$$
Z(x,q_1)\neq Z(x,q_2)
$$

단, 이는 두 Representation이 반드시 다르다는 의미가 아니라, Instruction에 따라 달라질 수 있는 구조라는 의미이다.

| 구분 | BLIP-2 | InstructBLIP |
| --- | --- | --- |
| Q-Former 입력 | Image Feature + Learnable Query | Image Feature + Learnable Query + Instruction |
| Visual Representation | Instruction-Agnostic | Instruction-Aware |
| 동일 이미지에 대한 Feature | 질문과 관계없이 동일 | 질문에 따라 달라질 수 있음 |
| Learnable Query | 32개 | 32개 |
| Vision Encoder | Frozen | Frozen |
| LLM | Frozen | Frozen |

이는 **특정 목적에 적합한 시각적 정보를 추출하는 문제(Task-Specific Feature Extraction)**에 효과적일 수 있다.

#### 2.2. Vision-Language Instruction Tuning

Instruction Tuning은 모델에 단순히 데이터와 정답을 제공하는 것이 아니라, 수행할 Task에 대한 자연어 Prompt까지 함께 제공하는 방식이다.

- 기존 Captioning 방식

$$
(x,t)
$$

- Instruction Tuning 데이터 방식

$$
(x,q,a)
$$

- $x$: 이미지
- $t$: 이미지에 대한 Caption
- $q$: 수행할 Task에 대한 Instruction
- $a$: 해당 Instruction에 대한 정답

→ **동일한 이미지에 대해서 다양한 Task를 구성할 수 있다.**

| Instruction | 정답 |
| --- | --- |
| Describe the image. | A red bird-like creature. |
| What color are the wings? | Black. |
| What is unusual about its beak? | It has serrated edges. |
| Describe only the animal. | A red creature with black wings. |

위 예시와 같이 동일한 이미지라도 Instruction에 따라 모델이 추출해야 하는 정보와 생성해야 하는 응답이 달라진다.

##### Instruction Dataset 구성

InstructBLIP은 기존에 공개된 26개의 데이터셋을 11개의 Task Category로 구분하고, Instruction Tuning 형태로 변환한다.

대표적인 Task는 다음과 같다.

- Image Captioning
- Visual Question Answering (VQA)
- Knowledge-Grounded VQA
- Visual Question Generation (VQG)
- Visual Reasoning
- Reading Comprehension
- Video Question Answering
- Visual Conversation
- Image Classification

기존 데이터셋의 경우 각 Task에 대해 10~15개의 자연어 Instruction Template을 구성하고, 학습 과정에서 Template을 균등하게 Sampling한다.

예를 들어 Image Captioning에서는 다음과 같이 동일한 Task를 서로 다른 형태의 Instruction으로 표현할 수 있다.

```
Describe the image.
Write a short caption for the image.
Explain what you see in the picture.
```

LLaVA-Instruct-150K와 같이 이미 Instruction 형태로 구성된 데이터셋은 별도의 Template 변환 없이 활용한다.

또한 짧은 응답을 요구하는 데이터셋에서는 `short`, `briefly` 등의 표현을 Instruction에 포함하여 모델이 모든 질문에 대해 짧은 응답만 생성하도록 학습되는 문제를 완화하고자 한다.

이미지 내 텍스트를 읽어야 하는 일부 Task에서는 OCR Token을 Instruction에 추가로 제공한다.

##### Held-in / Held-out Dataset

논문에서는 26개의 데이터셋을 다음과 같이 구분한다.

| 구분 | 데이터셋 개수 | 목적 |
| --- | ---: | --- |
| Held-in Dataset | 13개 | Instruction Tuning 및 학습한 데이터셋에 대한 평가 |
| Held-out Dataset | 13개 | 학습에 사용하지 않은 데이터셋 및 Task에 대한 Zero-Shot 평가 |
| 전체 | 26개 | 범용 Vision-Language 능력 학습 및 평가 |

Held-out Dataset에 대한 평가는 크게 두 가지로 구분한다.

- **Dataset-Level Generalization:** 동일한 유형의 Task는 학습했지만 새로운 데이터셋으로 평가
- **Task-Level Generalization:** Instruction Tuning 과정에서 해당 Task Category 자체를 학습하지 않은 상태에서 평가

예를 들어 COCO Captioning을 학습한 후 Flickr30K Captioning을 수행하는 것은 Dataset-Level Generalization에 해당한다.

반면 Video Question Answering과 같이 Instruction Tuning 과정에서 해당 Task Category를 제외하고 평가하는 것은 Task-Level Generalization에 해당한다.

논문에서는 다음 4개의 Task Category를 Held-out으로 설정한다.

- Visual Reasoning
- Video Question Answering
- Visual Conversational QA
- Image Classification

> 여기서 Zero-Shot은 해당 데이터셋 또는 Task를 InstructBLIP의 Instruction Tuning 과정에서 사용하지 않았다는 의미이다.
>
> 기존 Vision Encoder, LLM 및 BLIP-2의 전체 사전 학습 과정에서 관련 개념이나 Task를 전혀 접하지 않았다는 의미는 아니다.
>
> 또한 논문의 Visual Dialog Dataset은 일부 Held-in 데이터와 이미지가 중복되므로, 해당 평가에는 이러한 한계가 존재한다.
{: .prompt-info }

#### 2.3. Balanced Dataset Sampling

여러 데이터셋을 동시에 학습할 때(InstructBLIP 기준 전체 26개, Instruction Tuning에 사용하는 데이터셋은 13개) 각 데이터셋의 크기 차이 문제가 발생한다.

e.g.

- A : 100만 개
- B : 10만 개
- C : 1만 개

데이터 개수에 비례하여 Sampling하면 대부분의 학습이 A 위주로 이루어질 수 있고, 동일한 확률로 Sampling하면 C를 지나치게 반복 학습할 수 있다.

따라서 InstructBLIP은 데이터셋 크기의 제곱근에 비례하여 Sampling한다.

$$
\boxed{
p_d=
\frac{\sqrt{S_d}}
{\sum_{i=1}^{D}\sqrt{S_i}}
}
$$

- $S_d$: 데이터셋 $d$의 크기
- $D$: 학습에 사용하는 전체 데이터셋 개수
- $p_d$: 데이터셋 $d$에서 Sample을 추출할 확률

일반적인 데이터셋 Sampling 방식을 비교하면 다음과 같다.

$$
p_d^{\mathrm{proportional}}
=
\frac{S_d}{\sum_{i=1}^{D}S_i}
$$

$$
p_d^{\mathrm{uniform}}
=
\frac{1}{D}
$$

$$
p_d^{\mathrm{sqrt}}
=
\frac{\sqrt{S_d}}
{\sum_{i=1}^{D}\sqrt{S_i}}
$$

e.g. 위의 A, B, C의 사례

| Sampling 방식 | A (100만 개) | B (10만 개) | C (1만 개) |
| --- | ---: | ---: | ---: |
| 크기 비례 | 90.1% | 9.0% | 0.9% |
| 균등 | 33.3% | 33.3% | 33.3% |
| 제곱근 비례 | 70.6% | 22.3% | 7.1% |

즉, 대규모 데이터셋의 영향을 줄이면서 작은 데이터셋도 충분히 학습할 수 있도록 하는 절충적인 접근 방식이다.

이를 일반화하면 다음과 같이 표현할 수 있다.

$$
p_d=
\frac{S_d^\alpha}
{\sum_{i=1}^{D}S_i^\alpha}
$$

- $\alpha=1$: 데이터셋 크기 비례 Sampling
- $\alpha=0$: 균등 Sampling
- $\alpha=0.5$: InstructBLIP의 기본 Sampling 방식

위 식은 Sampling 방식을 비교하기 위한 일반화된 표현이며, 원 논문에서는 제곱근 비례 Sampling을 사용한다.

논문에서는 이와 더불어 수렴 속도에 따라 일부 데이터셋의 가중치를 추가로 조정한다.

- **A-OKVQA:** Multiple-Choice Question 중심으로 구성되어 있으므로 가중치를 감소시킨다.
- **OKVQA:** Open-Ended Text Generation이 필요하므로 가중치를 증가시킨다.

단순히 데이터셋의 크기만 고려하는 것이 아니라, 각 Task의 학습 난이도와 수렴 속도를 함께 고려하는 방식이다.

이를 통해 여러 데이터셋의 학습 진행 정도를 조절하고, 특정 데이터셋에 대한 Overfitting 또는 Underfitting을 완화하고자 한다.

#### 2.4. Loss 및 학습 과정

##### 초기 모델 구성

InstructBLIP은 BLIP-2 방식으로 사전 학습된 모델을 기반으로 한다.

BLIP-2의 두 단계 사전 학습 과정은 다음과 같다.

1. **Vision-Language Representation Learning:** Frozen Vision Encoder와 Q-Former를 이용하여 이미지와 텍스트의 Representation을 정렬한다.
2. **Vision-to-Language Generative Learning:** Q-Former의 출력을 Frozen LLM이 처리할 수 있는 Soft Visual Prompt로 변환하도록 학습한다.

이후 InstructBLIP에서는 Instruction-Aware Q-Former를 활용하여 추가적인 Vision-Language Instruction Tuning을 수행한다.

$$
\text{BLIP-2 Stage 1}
\rightarrow
\text{BLIP-2 Stage 2}
\rightarrow
\text{Visual Instruction Tuning}
$$

InstructBLIP에서 사용하는 모델의 구성은 다음과 같다.

| Vision Encoder | LLM | LLM 구조 |
| --- | --- | --- |
| ViT-g/14 | Flan-T5-XL (3B) | Encoder-Decoder |
| ViT-g/14 | Flan-T5-XXL (11B) | Encoder-Decoder |
| ViT-g/14 | Vicuna-7B | Decoder-Only |
| ViT-g/14 | Vicuna-13B | Decoder-Only |

기존 BLIP-2에는 Vicuna 기반 Checkpoint가 존재하지 않았으므로, Vicuna 모델에 대해서는 BLIP-2와 동일한 사전 학습 절차를 별도로 수행한 후 Instruction Tuning을 진행한다.

##### 목적 함수

$$
\boxed{
\mathcal L_{\mathrm{instruct}}
=
-\sum_{j=1}^{L}
\log P(a_j\mid a_{<j},q,Z_q)
}
$$

- $a_j$: 정답 응답의 $j$번째 Token
- $a_{<j}$: 이전 정답 Token
- $q$: 사용자의 Instruction
- $Z_q$: Instruction-Aware Visual Feature
- $L$: 정답 응답의 Token 개수

위 식에서는 LLM 입력으로 전달하기 위한 Linear Projection을 생략하였다.

즉, Instruction과 해당 Instruction에 적합한 Visual Feature를 조건으로 올바른 응답을 생성하도록 학습하는 Autoregressive Language Modeling Loss이다.

별도의 Contrastive Loss나 Image-Text Matching Loss를 추가하지 않고, 정답 응답을 생성하는 Language Modeling Objective를 통해 Instruction-Aware Q-Former를 학습한다.

##### 전체 학습 과정

1. BLIP-2 방식으로 사전 학습된 모델을 초기화한다.
2. Vision Encoder와 LLM을 Freeze한다.
3. Vision Encoder에서 추출한 Image Feature와 Instruction을 Q-Former에 전달한다.
4. Q-Former가 Instruction-Aware Visual Feature를 추출한다.
5. Linear Projection을 통해 추출한 Feature를 LLM의 Embedding Space로 변환한다.
6. LLM이 해당 Visual Feature와 Instruction을 조건으로 정답 Token을 예측한다.
7. 정답 Token과 예측 Token 사이의 Cross-Entropy Loss를 최소화하도록 Q-Former 및 연결 모듈을 업데이트한다.

| 구성 요소 | Instruction Tuning 시 학습 여부 |
| --- | --- |
| Vision Encoder | Frozen |
| Learnable Query | Trainable |
| Q-Former | Trainable |
| Linear Projection | Trainable |
| LLM | Frozen |

논문에서는 Q-Former를 Fine-Tuning하는 것으로 설명하며, 공식 구현에서는 Learnable Query와 LLM 연결용 Linear Projection도 학습 대상으로 포함한다.

LLM의 파라미터는 고정되어 있지만, LLM을 통과하는 Gradient까지 차단하는 것은 아니다.

LLM에서 계산한 Language Modeling Loss의 Gradient가 Linear Projection과 Q-Former까지 전달되므로, Q-Former는 어떤 Visual Feature를 전달해야 LLM이 해당 Instruction에 적절하게 응답할 수 있는지를 학습한다.

> InstructBLIP의 Instruction Tuning은 LLM 자체의 Instruction Following 능력을 새롭게 학습시키는 방식이라기보다, 이미 Instruction-Tuned된 LLM이 사용자의 질문에 답변하는 데 필요한 시각적 정보를 전달하도록 Q-Former를 학습하는 방식에 가깝다.
>
> 따라서 LLaVA처럼 LLM의 파라미터 전체를 업데이트하지 않고도 Visual Instruction Following 능력을 향상할 수 있다.
{: .prompt-info }

#### 2.5. Inference

추론 과정에서도 학습 과정과 동일하게 사용자의 Instruction을 Q-Former와 LLM에 전달한다.

다만 Task의 유형에 따라 두 가지 추론 방식을 사용한다.

##### Open-Ended Task

Image Captioning이나 Open-Ended VQA와 같이 자유로운 자연어 응답이 필요한 경우, LLM을 이용하여 응답을 Autoregressive하게 생성한다.

##### Closed-Ended Task

Classification이나 Multiple-Choice VQA와 같이 정답 후보가 존재하는 경우, 각 후보에 대한 Log-Likelihood를 계산하고 가장 높은 값을 갖는 후보를 선택한다.

$$
\hat a
=
\underset{a\in\mathcal A}{\arg\max}
\log P(a\mid q,Z_q)
$$

- $\mathcal A$: 정답 후보 집합
- $\hat a$: 최종 예측 결과

즉, 별도의 Classification Head를 추가하는 것이 아니라 자연어 생성 확률을 기반으로 분류를 수행한다.

##### Video Question Answering

영상에 대한 Zero-Shot 평가에서는 각 영상에서 4개의 Frame을 균등한 간격으로 추출한다.

각 Frame을 Vision Encoder와 Q-Former에 독립적으로 입력한 후 추출한 Visual Token을 결합하여 LLM에 전달한다.

$$
Z_{\mathrm{video},q}
=
[Z_q^{(1)};Z_q^{(2)};Z_q^{(3)};Z_q^{(4)}]
$$

각 Frame에 대해 32개의 Visual Token을 추출하므로, 총 128개의 Visual Token을 LLM에 전달한다.

별도의 Video Encoder나 Temporal Modeling Module을 추가하지 않고 기존 Image-Language Model을 영상에 적용한다.

### 3. 주요 실험 결과

#### 3.1. Zero-Shot Generalization

논문에서는 Instruction Tuning에 사용하지 않은 13개의 Held-out Dataset에 대해 Zero-Shot 성능을 평가하였다.

InstructBLIP은 동일한 LLM Backbone을 사용하는 BLIP-2보다 전반적으로 높은 성능을 보였다.

특히 Flan-T5-XL을 사용하는 InstructBLIP은 동일한 LLM을 사용하는 BLIP-2 대비 평균 15.0%의 상대적 성능 향상을 달성하였다.

또한 전체 약 4B 파라미터를 갖는 InstructBLIP (Flan-T5-XL)은 Flamingo-80B와 공통으로 평가한 6개 데이터셋에서 모두 높은 성능을 보였으며, 평균 24.8%의 상대적 성능 향상을 달성하였다.

이는 단순히 모델의 크기를 증가시키는 것뿐만 아니라, Visual Instruction Tuning을 수행하는 방식도 중요하다는 점을 보여준다.

#### 3.2. Ablation Study

논문의 Table 2에서는 Instruction-Aware Visual Feature Extraction과 Balanced Dataset Sampling의 효과를 각각 검증한다.

다음은 InstructBLIP (Flan-T5-XL)을 기준으로 한 결과이다.

| 실험 설정 | GQA | ScienceQA (Image) | IconQA | VizWiz | iVQA |
| --- | ---: | ---: | ---: | ---: | ---: |
| InstructBLIP | 48.4 | 70.4 | 50.0 | 32.7 | 53.1 |
| w/o Instruction-Aware Visual Features | 45.9 | 63.4 | 45.8 | 25.1 | 47.5 |
| w/o Data Balancing | 46.8 | 66.0 | 49.9 | 31.8 | 51.1 |

Instruction을 Q-Former에 제공하지 않을 경우 모든 평가 데이터셋에서 성능이 감소하였다.

특히 ScienceQA나 iVQA와 같이 공간적 또는 시간적 추론이 필요한 Task에서 Instruction-Aware Visual Feature Extraction의 효과가 크게 나타났다.

이는 이미지에서 일반적인 특징을 추출하는 것보다 **수행할 Task를 고려하여 필요한 특징을 추출하는 것이 효과적일 수 있음**을 보여준다.

또한 Balanced Dataset Sampling을 제거할 경우 데이터셋마다 최적의 성능을 달성하는 학습 시점이 달라지면서 전체적인 성능이 저하되는 현상이 나타났다.

#### 3.3. Instruction Tuning VS Multi-Task Learning

단순히 여러 데이터셋을 함께 학습하기 때문에 성능이 향상되는 것인지, 자연어 Instruction을 함께 학습하는 것이 실제로 중요한지를 확인하기 위해 비교 실험을 수행하였다.

논문의 Figure 4에서는 다음과 같은 학습 방식을 비교한다.

| 학습 방식 | Held-in 평균 점수 | Held-out 평균 점수 |
| --- | ---: | ---: |
| BLIP-2 Zero-Shot | 67.8 | 46.1 |
| Multi-Task Learning (Plain Input) | 92.5 | 46.3 |
| Multi-Task Learning (Dataset Name, Instruction 평가) | 89.0 | 45.5 |
| Multi-Task Learning (Dataset Name, Identifier 평가) | 93.7 | 46.8 |
| InstructBLIP | 93.8 | 52.9 |

Held-in 데이터셋에서는 Multi-Task Learning과 Instruction Tuning이 비슷한 성능을 보였다.

반면 Held-out 데이터셋에서는 Instruction Tuning을 수행한 InstructBLIP이 더 높은 성능을 보였다.

즉, 여러 Task를 학습하는 것만으로는 새로운 Task에 대한 Generalization 능력이 충분히 향상되지 않으며, **Task의 목적을 자연어 Instruction으로 함께 학습하는 과정이 중요하다**는 점을 보여준다.

#### 3.4. Downstream Task Fine-Tuning

InstructBLIP을 새로운 Downstream Task에 대한 초기 모델로 활용하여 추가 Fine-Tuning을 수행할 수도 있다.

ScienceQA의 Image-Context Subset에서 Flan-T5-XXL 기반 InstructBLIP은 90.7%의 Accuracy를 달성하였다.

단, 해당 결과는 Zero-Shot 성능이 아니라 ScienceQA 데이터셋에 대해 별도로 Fine-Tuning한 결과이다.

추가 Fine-Tuning 과정에서도 Vision Encoder를 Freeze하고 기존 이미지 해상도인 $224\times224$를 유지하여 학습 비용을 줄인다.

### 4. 주요 기여 및 한계

#### 주요 기여

**Instruction을 Visual Feature Extraction의 조건으로 사용했다는 점이다.**

- 기존 BLIP-2의 Instruction-Agnostic Visual Representation을 Instruction-Aware Visual Representation으로 확장하였다.
- 동일한 이미지에 대해서도 사용자의 질문이나 Task에 따라 서로 다른 Visual Feature를 추출할 수 있도록 설계하였다.
- 다양한 Vision-Language Dataset을 Instruction Tuning 형태로 통합하고, Dataset-Level 및 Task-Level의 Zero-Shot Generalization 능력을 검증하였다.
- Balanced Dataset Sampling을 통해 서로 다른 크기와 특성을 가진 데이터셋을 효율적으로 공동 학습하였다.
- Vision Encoder와 LLM을 Freeze한 상태에서도 Q-Former를 중심으로 학습하여 Visual Instruction Following 능력을 향상할 수 있음을 보여주었다.

#### 한계 및 가정

- 32개의 Query Token을 사용하는 정보 병목 구조는 기존 BLIP-2와 동일하다. Instruction에 적합한 Feature를 추출하더라도 모든 시각적 정보를 보존하는 것은 아니다.
- Instruction에 적합한 Feature를 추출하더라도 그 Feature가 반드시 정확하거나 실제 Task에 필요한 모든 정보를 포함한다는 보장은 없다.
- Vision Encoder가 이미 손실한 정보는 Instruction-Aware Q-Former만으로 복원하기 어렵다.
- LLM을 Freeze하기 때문에 기존 LLM이 가지고 있는 Hallucination, Bias 및 Instruction Following 능력의 한계를 그대로 반영할 수 있다.
- Instruction에 따라 Visual Representation이 달라질 수 있으므로, 하나의 고정된 Feature를 사용하는 Retrieval이나 Clustering에서는 Instruction의 선택이 결과에 영향을 줄 수 있다.
- 다양한 Instruction을 학습했지만, 새로운 Unknown Class의 의미론적 설명을 생성하거나 Unknown Class를 발견하는 Task를 직접 검증한 것은 아니다.

> 연구 활용 관점에서는 동일한 이미지에 대해서도 색상, 형태, 질감, 구조 등 특정 속성에 대한 Instruction을 제공하여 목적에 적합한 Visual Representation을 추출하는 방향으로 활용할 수 있을 것 같다.
>
> 예를 들어 Unknown Class에 대한 Clustering을 수행할 때, 일반적인 Visual Feature뿐만 아니라 특정 속성을 강조한 Instruction-Aware Feature를 활용할 수 있다.
>
> 다만 이는 논문의 Instruction-Aware Feature Extraction을 확장한 연구 아이디어이며, 원 논문에서 직접 검증한 방법은 아니다.
{: .prompt-info }