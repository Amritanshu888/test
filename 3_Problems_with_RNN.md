# Problems with Recurrent Neural Networks (RNN)

## 1. Introduction: Why Do We Need Variants of RNN?

In the previous lectures, we studied two important operations in a Recurrent Neural Network (RNN):

1. Forward Propagation in RNN
2. Backward Propagation in RNN

Now, we are going to understand the problems associated with a simple RNN.

These problems explain why researchers introduced more advanced variations of RNN, specifically:

- LSTM (Long Short-Term Memory) RNN
- GRU (Gated Recurrent Unit) RNN

### Why do we need LSTM and GRU when we already have a simple RNN?

A simple RNN can process sequential data by maintaining information from previous time steps through its feedback mechanism.

However, when the sequence becomes very long, a simple RNN faces difficulties remembering information from earlier time steps.

This creates a problem when the final output depends on information that appeared much earlier in the sequence.

The major problem we are going to study is called the **Vanishing Gradient Problem**.

Before understanding this problem mathematically, let us revise the basic architecture of an RNN.

---

## 2. Quick Revision: Architecture of a Simple RNN

A simple RNN contains a feedback loop that allows information from one time step to be passed to the next time step.

When we unfold an RNN, we can observe how the network processes the input sequence one element at a time.

### 2.1 RNN Architecture

Consider the following conceptual representation:

```text
                 Feedback / Recurrent Connection
                         ┌──────────────┐
                         │              │
                         ▼              │
Input X₁ ───────────► Hidden State H₁   │
                         │              │
                         ▼              │
Input X₂ ───────────► Hidden State H₂   │
                         │              │
                         ▼              │
Input X₃ ───────────► Hidden State H₃   │
                         │              │
                         ▼              │
                        ...             │
                         │              │
                         ▼              │
Input Xₙ ───────────► Hidden State Hₙ   │
                         │
                         ▼
                    Output Layer
                         │
                         ▼
                  Sigmoid / Softmax
                         │
                         ▼
                       Ŷ
                         │
                         ▼
                       Loss
```

The important point is that the output or hidden information from one time step is passed to the next time step.

Therefore, the network can process sequential information.

### 2.2 Weight Parameters in an RNN

The instructor identifies the following weight parameters:

| Weight | Meaning in the discussed architecture |
|---|---|
| Wᵢ | Input weight |
| Wₕ | Hidden/recurrent weight |
| W₀ | Output weight |

These weights are used repeatedly across the unfolded time steps.

The recurrent weight Wₕ connects information from one time step to the next.

### 2.3 Initial Hidden State

Initially, the hidden information is initialized to zero.

Therefore, the first time step starts with an initial hidden state of zero.

As the network processes subsequent inputs, the hidden state is updated and passed forward.

### 2.4 Forward Propagation

Suppose we have a sequence of input words.

The RNN processes these words sequentially:

```text
X₁ → X₂ → X₃ → ... → Xₙ
```

At every time step, the network performs its computation using:

- Current input
- Previous hidden information
- Shared weights

After processing the sequence, the output is passed through an activation function.

The instructor mentions two possible activation functions:

1. Sigmoid
2. Softmax

The final prediction is represented by:

**Ŷ (Y-hat)**

### 2.5 Loss Calculation

After obtaining the predicted output, we calculate the loss by comparing the actual output with the predicted output.

The lecture represents this comparison as:

\[
L = Y-\hat{Y}
\]

Here:

- Y = Actual output
- Ŷ = Predicted output
- L = Loss

The main objective of training is to reduce this loss.

To achieve this, we perform backward propagation and update the network weights.

---

## 3. Understanding the Major Problem: Vanishing Gradient

The instructor introduces an important problem associated with RNN:

**Vanishing Gradient Problem**

This problem can occur in a simple RNN, particularly when processing long sequences.

To understand why this happens, we first need to understand the difference between short-term and long-term dependencies.

---

## 4. Short-Term Dependencies in RNN

Initially, consider a simple sentiment-analysis example.

Suppose we have the following sentences:

**Example 1:**

"The food is good."

The output is:

\[
Y=1
\]

**Example 2:**

"The food is bad."

The output is:

\[
Y=0
\]

These sentences contain only four words.

The RNN processes the words sequentially and predicts the final output.

Since the sentences are relatively short, the information required to determine the output is available within a small number of time steps.

The instructor explains that these examples involve relatively short dependencies.

### 4.1 Understanding Short-Term Dependency Through Text Generation

Now, instead of sentiment analysis, consider another use case: **Text Generation**.

Suppose we have the following sentence:

"I like to play ____."

We want the neural network to predict the next word.

Possible predictions include:

- Cricket
- Football
- Other words

The predicted word depends on the context provided by the previous words.

For example:

```text
I → like → to → play → ?
```

The network needs to understand the preceding words to predict the next word.

The next word may depend on:

- The word "play"
- The word "to"
- The word "like"
- The word "I"

In this example, all the relevant words are relatively close to the prediction.

Therefore, the network has a short-term dependency.

### 4.2 Why Is It Called Short-Term Dependency?

The instructor explains that the dependency is based on the length of the sentence.

In this example, there are only four words.

The information required to predict the next word is available within this relatively short sequence.

Therefore, the dependency is considered short-term.

**Important observation:** A simple RNN can work reasonably well when the information required for the prediction is available relatively close to the current time step.

---

## 5. Long-Term Dependencies in RNN

Now consider a much longer sentence.

The instructor gives the following example:

"My name is Krish. And I like sports, like cricket, volleyball. And I also like to make ____."

We want the network to predict the missing word.

Possible predictions include:

- Videos
- Food
- Other words

The important point is that the final prediction may depend on information that appeared much earlier in the sentence.

For example, the network may need to consider:

- The word "sports"
- The word "cricket"
- The word "volleyball"
- Other words from the earlier part of the sentence

The final prediction is not necessarily dependent only on the immediately preceding word.

It may depend on information from several earlier positions.

### 5.1 Why Does Sentence Length Matter?

Consider the previous example.

Unlike the shorter sentence, this sentence contains many more words.

When we pass this sentence through an RNN, each word is processed at a different timestamp.

For example:

```text
Time Step 1  → Word 1
Time Step 2  → Word 2
Time Step 3  → Word 3
Time Step 4  → Word 4
Time Step 5  → Word 5
Time Step 6  → Word 6
Time Step 7  → Word 7
Time Step 8  → Word 8
Time Step 9  → Word 9
Time Step 10 → Word 10
Time Step 11 → Word 11
Time Step 12 → Word 12
Time Step 13 → Word 13
Time Step 14 → Word 14
Time Step 15 → Word 15
Time Step 16 → Word 16
```

At time step 16, the network processes the final word.

The forward propagation proceeds through all these time steps.

After obtaining the final output, backward propagation is performed to calculate the loss gradients.

### 5.2 What Happens When the Sentence Contains 100 Words?

Now imagine that a sentence contains 100 words.

The network needs to process:

\[
T=100
\]

The last word is processed at time step 100.

The network then calculates the loss and performs backward propagation.

However, the final output may depend on information that appeared much earlier in the sequence.

For example, a word at time step 1 may contain important information required to predict the output at time step 100.

This creates a long-term dependency.

### 5.3 The Major Problem

As the sentence becomes longer:

- The number of time steps increases.
- The distance between earlier words and the final prediction increases.
- The network needs to propagate information across more time steps.
- The final output may depend on information from much earlier words.

The instructor explains that a simple RNN cannot effectively capture these long-term dependencies.

Consequently, a simple RNN may not provide good accuracy for use cases where the final prediction depends on information that appeared much earlier.

**Central observation:**

Long-term dependencies cannot be effectively captured by a simple RNN because of the vanishing gradient problem.

We will now understand exactly why this happens mathematically.

---

## 6. Mathematical Explanation of the Vanishing Gradient Problem

To understand the problem, the instructor revisits the unfolded RNN architecture.

Consider a sentence containing three words.

The input sequence is:

\[
X_{11}, X_{12}, X_{13}
\]

These inputs are passed through the RNN sequentially.

### 6.1 Unfolding the RNN for Three Words

```text
             Time Step 1
                  │
                  ▼
                 X₁
                  │
                  ▼
                 O₁
                  │
                  ▼
             Time Step 2
                  │
                  ▼
                 X₂
                  │
                  ▼
                 O₂
                  │
                  ▼
             Time Step 3
                  │
                  ▼
                 X₃
                  │
                  ▼
                 O₃
                  │
                  ▼
             Sigmoid
                  │
                  ▼
                  Ŷ
                  │
                  ▼
                 Loss
```

Here:

- X₁ = First input
- X₂ = Second input
- X₃ = Third input
- O₁ = Output/hidden information at the first time step
- O₂ = Output/hidden information at the second time step
- O₃ = Output/hidden information at the third time step
- Ŷ = Final predicted output

The final output O₃ is passed through the sigmoid activation function to obtain the prediction.

### 6.2 Weights That Need to Be Updated

The instructor identifies three important weight parameters:

- Wᵢ
- Wₕ
- W₀

During backward propagation, we need to calculate the gradients of the loss with respect to these weights.

The general weight-update equation is:

\[
\boxed{
W_{\text{new}}=
W_{\text{old}}-
\eta\frac{\partial L}{\partial W_{\text{old}}}
}
\]

Where:

- W_new = Updated weight
- W_old = Previous weight
- η = Learning rate
- L = Loss
- ∂L/∂W_old = Gradient of the loss with respect to the weight

The most important part of this equation is calculating the gradient:

\[
\frac{\partial L}{\partial W_{\text{old}}}
\]

The instructor now demonstrates how this gradient is calculated for different weights.

---

## 7. Calculating the Gradient for the Output Weight W₀

First, consider the output weight W₀.

The loss depends on the predicted output Ŷ.

The predicted output is calculated using the output layer.

Therefore, the chain rule gives:

\[
\boxed{
\frac{\partial L}{\partial W_0}
=
\frac{\partial L}{\partial \hat{Y}}
\times
\frac{\partial \hat{Y}}{\partial W_0}
}
\]

This is relatively straightforward because the output weight is directly associated with the final prediction.

The instructor explains that this calculation is comparatively easier.

However, the situation becomes more complicated when we try to calculate the gradient of the hidden/recurrent weight Wₕ.

This is where the vanishing gradient problem becomes important.

---

## 8. Calculating the Gradient for the Hidden Weight Wₕ

Now suppose we want to update the recurrent weight Wₕ.

The gradient we need is:

\[
\frac{\partial L}{\partial W_h}
\]

Unlike the output weight, the recurrent weight participates in computations across multiple time steps.

Therefore, the final loss depends on Wₕ through a chain of intermediate calculations.

Consider the three-word example.

The dependency is:

```text
Wₕ
 │
 ▼
O₂
 │
 ▼
O₃
 │
 ▼
Ŷ
 │
 ▼
Loss
```

The final loss depends on:

1. Predicted output Ŷ
2. Output O₃
3. Previous output O₂
4. Recurrent weight Wₕ

To calculate the gradient, we apply the chain rule.

### 8.1 Applying the Chain Rule

The complete expression becomes:

\[
\boxed{
\frac{\partial L}{\partial W_h}
=
\frac{\partial L}{\partial \hat{Y}}
\times
\frac{\partial \hat{Y}}{\partial O_3}
\times
\frac{\partial O_3}{\partial O_2}
\times
\frac{\partial O_2}{\partial W_h}
}
\]

This equation represents the gradient contribution associated with the first time step in the three-word example.

Notice that the gradient is calculated by multiplying several derivatives.

This is the important point.

### 8.2 Why Do We Need Multiple Chain Rules?

The loss is not directly dependent on the first hidden state or the recurrent weight at the first time step.

Instead, the dependency passes through multiple intermediate outputs.

Therefore, we need to calculate the derivatives step by step.

For example:

\[
W_h \rightarrow O_2 \rightarrow O_3 \rightarrow \hat{Y} \rightarrow L
\]

Each connection contributes a derivative.

When calculating the total gradient, we multiply these derivatives using the chain rule.

### 8.3 Contributions from Different Time Steps

The instructor emphasizes that the previous equation represents only one contribution.

When calculating the total gradient of the shared recurrent weight, we also need to consider contributions from other time steps.

For example:

- Contribution associated with time step 1
- Contribution associated with time step 2
- Contribution associated with time step 3

Each time step produces its own chain of derivatives.

These contributions are added when calculating the overall gradient.

Conceptually:

\[
\frac{\partial L}{\partial W_h}
=
\text{Contribution from }t=1
+
\text{Contribution from }t=2
+
\text{Contribution from }t=3
\]

This becomes especially important when the sequence contains many words.

---

## 9. What Happens When the Sentence Contains 50 Words?

Now consider a sentence containing 50 words.

The total number of time steps is:

\[
T=50
\]

The network processes the final word at time step 50.

Suppose we want to calculate the contribution of the recurrent weight at the first time step.

The gradient must pass through the entire sequence of intermediate outputs.

### 9.1 Chain Rule for 50 Time Steps

The dependency becomes:

```text
Wₕ at the beginning
       │
       ▼
      O₂
       │
       ▼
      O₃
       │
       ▼
      O₄
       │
       ▼
      O₅
       │
       ▼
      ...
       │
       ▼
      O₄₈
       │
       ▼
      O₄₉
       │
       ▼
      O₅₀
       │
       ▼
      Ŷ
       │
       ▼
      Loss
```

The gradient calculation involves:

\[
\frac{\partial L}{\partial W_h}
\]

The chain rule for the first time step contains many intermediate derivatives.

Conceptually, the expression is:

\[
\begin{aligned}
\frac{\partial L}{\partial W_h}
={}&
\frac{\partial L}{\partial \hat{Y}}
\times
\frac{\partial \hat{Y}}{\partial O_{50}}
\\
&\times
\frac{\partial O_{50}}{\partial O_{49}}
\times
\frac{\partial O_{49}}{\partial O_{48}}
\\
&\times \cdots \times
\frac{\partial O_3}{\partial O_2}
\times
\frac{\partial O_2}{\partial W_h}
\end{aligned}
\]

The exact intermediate derivatives depend on the particular time step.

The important observation is that the number of multiplications increases as the sequence becomes longer.

### 9.2 Different Contributions for Different Time Steps

The instructor explains that the same process happens for all the other time steps.

For example:

**At time step 1:**

The gradient travels through almost the entire sequence.

**At time step 2:**

The gradient travels through slightly fewer intermediate outputs.

**At time step 3:**

The gradient travels through fewer intermediate outputs again.

This continues until the final time step.

Conceptually:

| Time step | Number of intermediate steps involved |
|---|---|
| t = 1 | Very large |
| t = 2 | Slightly smaller |
| t = 3 | Smaller |
| ... | ... |
| t = 49 | Very small |
| t = 50 | Smallest |

The earlier the time step, the longer the chain of derivatives.

The later the time step, the shorter the chain.

This difference is the foundation of the vanishing gradient problem.

---

## 10. Understanding the Important Derivative: ∂O₃/∂O₂

The instructor now focuses on one of the important intermediate derivatives:

\[
\frac{\partial O_3}{\partial O_2}
\]

We need to understand how this derivative is calculated.

### 10.1 Expression for O₃

At the third time step, the output depends on:

1. Current input X₃
2. Input weight Wᵢ
3. Previous output O₂
4. Recurrent weight Wₕ
5. Bias parameter b

The instructor assumes that a sigmoid activation function is applied.

Therefore:

\[
\boxed{
O_3=
\sigma(X_3W_i+O_2W_h+b)
}
\]

Where:

- O₃ = Output at time step 3
- X₃ = Input at time step 3
- Wᵢ = Input weight
- O₂ = Output from the previous time step
- Wₕ = Recurrent weight
- b = Bias
- σ = Sigmoid activation function

### 10.2 Differentiating O₃ with Respect to O₂

We need:

\[
\frac{\partial O_3}{\partial O_2}
\]

Substitute the expression for O₃:

\[
\frac{\partial O_3}{\partial O_2}
=
\frac{\partial}{\partial O_2}
\left[
\sigma(X_3W_i+O_2W_h+b)
\right]
\]

Using the chain rule:

\[
=
\sigma'(X_3W_i+O_2W_h+b)
\times
\frac{\partial}{\partial O_2}
(X_3W_i+O_2W_h+b)
\]

Now differentiate the expression inside the sigmoid.

Consider each term:

**First term:**

\[
\frac{\partial(X_3W_i)}{\partial O_2}=0
\]

Because X₃ and Wᵢ are treated as constants with respect to O₂.

**Second term:**

\[
\frac{\partial(O_2W_h)}{\partial O_2}=W_h
\]

Because Wₕ is treated as a constant.

**Third term:**

\[
\frac{\partial b}{\partial O_2}=0
\]

Because the bias is constant with respect to O₂.

Therefore:

\[
\frac{\partial}{\partial O_2}
(X_3W_i+O_2W_h+b)
=
W_h
\]

Substituting back:

\[
\boxed{
\frac{\partial O_3}{\partial O_2}
=
\sigma'(X_3W_i+O_2W_h+b)\times W_h
}
\]

This is the important derivative discussed in the lecture.

---

## 11. Understanding the Derivative of the Sigmoid Function

The instructor reminds us of an important property of the sigmoid activation function.

The sigmoid function produces outputs between 0 and 1.

\[
0<\sigma(x)<1
\]

However, its derivative ranges between:

\[
\boxed{
0\leq \sigma'(x)\leq 0.25
}
\]

The maximum derivative value is 0.25.

Therefore, whenever we calculate:

\[
\frac{\partial O_3}{\partial O_2}
=
\sigma'(\cdot)\times W_h
\]

the sigmoid derivative contributes a value between 0 and 0.25.

The recurrent weight Wₕ is also multiplied by this value.

The instructor focuses on the small decimal values produced by these repeated multiplications.

### 11.1 Why Is This Important?

When we calculate gradients across many time steps, we repeatedly multiply derivatives of this kind.

For example, consider the following illustrative values mentioned in the lecture:

\[
0.015
\]

\[
0.02
\]

\[
0.25
\]

\[
0.01
\]

These are small decimal values.

When we repeatedly multiply such values, the resulting product becomes extremely small.

For example:

\[
0.015\times0.02\times0.25\times0.01
\]

\[
=0.00000075
\]

This is already a very small number.

As the number of multiplications increases, the resulting value can become approximately zero.

**This is the mathematical reason behind the vanishing gradient problem discussed by the instructor.**

---

## 12. How Does the Gradient Vanish?

Now let us connect the mathematical calculation to the original sentence example.

Suppose the sentence contains 50 words.

The first word is processed at:

\[
t=1
\]

The last word is processed at:

\[
t=50
\]

Suppose the final prediction depends on information from the first word.

To update the recurrent weight associated with the earlier time step, we need to calculate the gradient through all the intermediate time steps.

This involves multiplying many small derivative values.

For example:

```text
Derivative 1 × Derivative 2 × Derivative 3 × ...
                         │
                         ▼
                Very small decimal
                         │
                         ▼
                  Approximately 0
```

As more small decimal values are multiplied, the gradient becomes smaller and smaller.

Eventually, the gradient becomes approximately zero.

### 12.1 What Does a Gradient Approximately Equal to Zero Mean?

Recall the weight-update equation:

\[
W_{\text{new}}
=
W_{\text{old}}
-
\eta\frac{\partial L}{\partial W_{\text{old}}}
\]

Now suppose:

\[
\frac{\partial L}{\partial W_{\text{old}}}
\approx 0
\]

Substituting:

\[
W_{\text{new}}
=
W_{\text{old}}-\eta(0)
\]

Therefore:

\[
\boxed{
W_{\text{new}}\approx W_{\text{old}}
}
\]

This means that the weight is not getting updated significantly.

Consequently, the information from the earlier time step does not contribute effectively to updating the weights.

### 12.2 Impact on the First Word

The instructor emphasizes the following observation:

The word that was initially provided to the simple RNN may not participate significantly in updating the weight values.

Why?

Because the gradient associated with that earlier word becomes approximately zero after repeated multiplication.

Therefore, the information from the first word does not create a meaningful impact on the final prediction.

This is particularly problematic when the final output depends on information from earlier words.

### 12.3 Which Words Have a Greater Impact?

The instructor explains that the nearest words, with respect to the current timestamp, may create a greater impact.

The reason is simple.

Their gradient chains are shorter.

They require fewer derivative multiplications.

Therefore, their gradients are less likely to become extremely small through repeated multiplication.

In contrast, earlier words require much longer chains of derivatives.

Their gradients may become approximately zero.

---

## 13. Why Does a Long Chain Rule Cause the Vanishing Gradient Problem?

Let us compare two situations.

### Situation A: Short Chain Rule

Suppose we want to calculate the gradient for the last time step.

The loss depends on the final output, and the final output depends directly on the recurrent weight at that time step.

Conceptually:

```text
Wₕ → O₅₀ → Ŷ → Loss
```

The chain rule is relatively short.

There are fewer intermediate derivatives to multiply.

Therefore, the gradient may retain a meaningful value.

### Situation B: Long Chain Rule

Now suppose we want to calculate the gradient for the first time step.

The dependency becomes:

```text
Wₕ
 │
 ▼
O₂
 │
 ▼
O₃
 │
 ▼
O₄
 │
 ▼
O₅
 │
 ▼
...
 │
 ▼
O₄₉
 │
 ▼
O₅₀
 │
 ▼
Ŷ
 │
 ▼
Loss
```

Here, the chain rule is very long.

We need to multiply many intermediate derivatives.

When these derivatives contain small decimal values, their product becomes extremely small.

Consequently, the gradient may approach zero.

### 13.1 Comparison

| Property | Earlier time step | Later time step |
|---|---|---|
| Distance from final output | Large | Small |
| Chain rule | Long | Short |
| Number of derivative multiplications | More | Fewer |
| Possibility of very small gradient | Higher | Lower |
| Contribution to weight updates | May become negligible | May remain significant |

**Main conclusion:**

The simple RNN tends to retain stronger learning contributions from nearby time steps, while information from distant time steps may be lost because the gradients become extremely small.

This is the major problem of a simple RNN.

---

## 14. Understanding the Vanishing Gradient Problem at t = 50

The instructor revisits the example to explain the difference between the first and last time steps.

Suppose the total number of time steps is:

\[
T=50
\]

### 14.1 Gradient at the Last Time Step

At:

\[
t=50
\]

The gradient contribution associated with the final recurrent weight can be represented as:

\[
\frac{\partial L}{\partial W_h^{(50)}}
=
\frac{\partial L}{\partial \hat{Y}}
\times
\frac{\partial \hat{Y}}{\partial O_{50}}
\times
\frac{\partial O_{50}}{\partial W_h^{(50)}}
\]

This is a relatively short chain.

The instructor explains that because the chain rule is small, the gradient may retain a meaningful value.

### 14.2 Gradient at Earlier Time Steps

Now consider the contribution associated with:

\[
t=49
\]

It requires an additional intermediate derivative.

Similarly, for:

\[
t=48
\]

The chain becomes longer.

As we continue moving backwards:

\[
t=47,\ t=46,\ \ldots,\ t=1
\]

The number of intermediate derivative multiplications increases.

Eventually, the gradient contributions associated with the earlier time steps may become approximately zero.

### 14.3 What Happens to the Earlier Weights?

The instructor explains that:

- Values associated with later timestamps can have a meaningful impact.
- Values associated with earlier timestamps may become approximately zero.
- The earlier words may therefore fail to contribute effectively to weight updates.

This means the network is relying more heavily on nearby words rather than information from the beginning of the sequence.

This is precisely why a simple RNN struggles with long-term dependencies.

---

## 15. Final Understanding of the Vanishing Gradient Problem

Let us summarize the entire mathematical reasoning.

1. An RNN processes words sequentially.
2. Every word is processed at a different timestamp.
3. The final output may depend on information from an earlier word.
4. During backward propagation, the gradient must travel through the intermediate time steps.
5. The chain rule requires multiplying multiple derivatives.
6. When sigmoid is used, its derivative lies between 0 and 0.25.
7. Repeated multiplication of small decimal values can produce an extremely small gradient.
8. The gradient may eventually become approximately zero.
9. When the gradient becomes approximately zero, the corresponding weights receive negligible updates.
10. Consequently, information from earlier words does not contribute effectively to learning the final prediction.

Therefore:

\[
\boxed{\text{Vanishing Gradient Problem}}
\]

This is one of the major problems associated with a simple RNN.

---

## 16. Can We Solve the Problem by Changing the Activation Function?

The instructor now discusses possible ways to address this problem.

In the previous mathematical example, we used the sigmoid activation function.

The derivative of sigmoid lies between:

\[
0\leq \sigma'(x)\leq 0.25
\]

Because the derivative can be small, repeatedly multiplying these values can cause the gradient to vanish.

### 16.1 Using Tanh Activation Function

The instructor suggests that we can also replace sigmoid with the tanh activation function.

However, the instructor explains that the derivative of tanh lies between:

\[
0\leq \tanh'(x)\leq 1
\]

Therefore, even when using tanh, repeated multiplication can still produce smaller values as the chain rule becomes longer.

Simply changing sigmoid to tanh does not completely solve the long-term dependency problem.

### 16.2 Using ReLU or Leaky ReLU

The instructor also mentions other activation functions:

1. ReLU
2. Leaky ReLU

These activation functions can help address the problem because the instructor describes their derivatives as remaining near one in the relevant positive activation region.

This can help reduce the repeated shrinking of gradients.

However, the lecture does not develop a complete mathematical derivation for these activation functions.

---

## 17. Introduction to LSTM RNN

The instructor now introduces another neural network architecture developed to address the problems of a simple RNN.

It is called:

**LSTM — Long Short-Term Memory**

The name itself describes its purpose.

LSTM is introduced to address the difficulty of capturing long-term dependencies in a simple RNN.

The major problem discussed throughout this lecture is that earlier information can be lost because of vanishing gradients.

LSTM is presented as a network architecture intended to solve this problem.

The instructor explains that we will study LSTM RNN in the upcoming lectures.

---

## 18. Introduction to GRU RNN

Along with LSTM, the instructor also introduces another RNN variation:

**GRU — Gated Recurrent Unit**

Both LSTM and GRU are introduced as architectures that address problems associated with a simple RNN.

The instructor will discuss both architectures in the upcoming videos.

The lecture does not explain their internal architecture or mathematical operations yet.

Those topics are reserved for the subsequent lectures.

---

## 19. Final Summary of the Lecture

The entire lecture focuses on understanding why a simple RNN struggles when processing long sequences.

### 19.1 Important Concepts Covered

| Concept | Explanation |
|---|---|
| Simple RNN | Processes sequential inputs using recurrent connections. |
| Forward propagation | Processes words through successive time steps to obtain an output. |
| Backward propagation | Calculates gradients and updates network weights. |
| Short-term dependency | The final prediction depends on information from relatively nearby words. |
| Long-term dependency | The final prediction depends on information that appeared much earlier in the sequence. |
| Chain rule | Used to calculate gradients through multiple intermediate outputs. |
| Sigmoid derivative | Ranges between 0 and 0.25. |
| Vanishing gradient | Repeated multiplication of small derivatives can make gradients approximately zero. |
| ReLU / Leaky ReLU | Activation functions mentioned as possible ways to address gradient shrinking. |
| LSTM | An RNN variation introduced to address long-term dependency problems. |
| GRU | Another RNN variation introduced to address problems of a simple RNN. |

### 19.2 Important Mathematical Equations

**1. Loss representation:**

\[
L=Y-\hat{Y}
\]

**2. Weight update equation:**

\[
\boxed{
W_{\text{new}}
=
W_{\text{old}}
-
\eta\frac{\partial L}{\partial W_{\text{old}}}
}
\]

**3. Gradient for output weight:**

\[
\boxed{
\frac{\partial L}{\partial W_0}
=
\frac{\partial L}{\partial \hat{Y}}
\times
\frac{\partial \hat{Y}}{\partial W_0}
}
\]

**4. Gradient for recurrent weight in the three-word example:**

\[
\boxed{
\frac{\partial L}{\partial W_h}
=
\frac{\partial L}{\partial \hat{Y}}
\times
\frac{\partial \hat{Y}}{\partial O_3}
\times
\frac{\partial O_3}{\partial O_2}
\times
\frac{\partial O_2}{\partial W_h}
}
\]

**5. RNN output at the third time step:**

\[
\boxed{
O_3=\sigma(X_3W_i+O_2W_h+b)
}
\]

**6. Important intermediate derivative:**

\[
\boxed{
\frac{\partial O_3}{\partial O_2}
=
\sigma'(X_3W_i+O_2W_h+b)\times W_h
}
\]

**7. Sigmoid derivative range:**

\[
\boxed{
0\leq\sigma'(x)\leq0.25
}
\]

**8. Tanh derivative range:**

\[
\boxed{
0\leq\tanh'(x)\leq1
}
\]

### 19.3 Most Important Concept to Remember

The central idea of this lecture is:

**A simple RNN struggles to learn long-term dependencies because the gradient becomes extremely small when propagated backwards through many time steps.**

This happens because backward propagation involves repeated multiplication of intermediate derivatives.

When these derivatives are small, their product approaches zero.

As a result, earlier words may not contribute effectively to weight updates.

This is called the **Vanishing Gradient Problem**.

To address the limitations of a simple RNN, the instructor introduces two architectures:

- LSTM RNN
- GRU RNN

These will be discussed in the upcoming lectures.

---

## 20. Quick Revision: The Complete Concept in One Flowchart

```text
                 SIMPLE RNN
                     │
                     ▼
          Processes Sequential Data
                     │
                     ▼
          Words Are Processed at
              Different Time Steps
                     │
                     ▼
          Final Prediction Is Made
                     │
                     ▼
              Calculate Loss
                     │
                     ▼
            Backward Propagation
                     │
                     ▼
           Apply the Chain Rule
                     │
                     ▼
        Multiply Intermediate Derivatives
                     │
                     ▼
         Many Small Derivative Values
                     │
                     ▼
        Gradient Becomes Very Small
                     │
                     ▼
        Gradient Approximately Equals 0
                     │
                     ▼
       Earlier Weights Receive Negligible
                  Updates
                     │
                     ▼
       Earlier Information Is Not Learned
              Effectively
                     │
                     ▼
        VANISHING GRADIENT PROBLEM
                     │
                     ▼
          Simple RNN Struggles With
            Long-Term Dependencies
                     │
                     ▼
          Introduce Advanced RNNs
                     │
              ┌──────┴──────┐
              ▼             ▼
             LSTM           GRU
```

**End of Lecture: Problems Associated with Simple RNN.**