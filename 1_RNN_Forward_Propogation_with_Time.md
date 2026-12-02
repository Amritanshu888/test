# **Simple RNN – Forward Propagation**

## **1. Introduction to Forward Propagation in Simple RNN**

In this lecture, the instructor continues the discussion of **Simple Recurrent Neural Network (RNN) architecture** and focuses on understanding how forward propagation takes place in an RNN.

In the previous lecture, the basic RNN architecture and the concept of unfolding were discussed.

The primary objectives of this lecture are:

1. Understand how input words are converted into numerical vectors.
2. Understand how sequential data is passed into an RNN.
3. Understand how hidden neurons maintain information from previous time steps.
4. Understand how the feedback loop works.
5. Calculate the total number of weights, biases, and trainable parameters.
6. Understand the mathematical operations involved in forward propagation across multiple time steps.
7. Understand how the final prediction is generated for a classification problem.

The instructor uses the following sentence throughout the lecture:

**"The food is good."**

This sentence will be used to understand how a Simple RNN processes sequential text data.

## **2. Understanding the Problem: Text Classification**

The example sentence is:

> The food is good.

We want to process this sentence using a Simple RNN and understand how forward propagation takes place.

This is a **text classification problem** because we are providing textual input to a neural network and ultimately expecting it to generate a classification output.

Before passing the sentence into the RNN, we need to convert the words into numerical representations.

Neural networks work with numerical inputs, so directly passing words such as `food` or `good` is not possible in the representation being used in this example.

Therefore, the first step is to convert the words into vectors.

### **2.1 Identifying unique words**

The instructor first identifies the unique words present in the example.

The vocabulary consists of five words:

| Index | Word |
| ----- | ---- |
| 1     | the  |
| 2     | food |
| 3     | good |
| 4     | bad  |
| 5     | not  |

Therefore:

\\[ V = \\{the, food, good, bad, not\\} \\]

Where:

- \\(V\\) represents the vocabulary.
- The vocabulary contains all the unique words considered in the example.
- The total number of unique words is 5.

\\[ |V| = 5 \\]

**Important:** The instructor explicitly excludes the word `is` because it is considered a stop word.

Thus, the vocabulary contains five words rather than including every word appearing in the original sentence.

## **3. Converting Words into Vectors Using One-Hot Encoding**

Once the vocabulary is identified, the next step is to convert every word into a numerical vector.

The instructor mentions that multiple techniques can be used to convert words into vectors, including:

- Word2Vec
- One-Hot Encoding

However, for this lecture, the instructor chooses the most basic technique: **One-Hot Encoding**.

### **3.1 What is One-Hot Encoding?**

One-Hot Encoding converts each unique word into a vector containing binary values:

- `1` represents the position corresponding to the particular word.
- `0` represents all other positions.

Since our vocabulary contains five unique words, every word will be represented by a vector of length five.

Therefore:

\\[ \text{Vector Dimension} = \text{Number of Unique Words} \\]

\\[ =5 \\]

Each word gets a separate vector with exactly one position containing 1 and all remaining positions containing 0.

### **3.2 One-Hot Encoding representation**

The vocabulary order is:

\\[ [the,\ food,\ good,\ bad,\ not] \\]

The corresponding vectors are:

| Word | One-Hot Encoded Vector |
| ---- | ---------------------- |
| the  | \\([1,0,0,0,0]\\)      |
| food | \\([0,1,0,0,0]\\)      |
| good | \\([0,0,1,0,0]\\)      |
| bad  | \\([0,0,0,1,0]\\)      |
| not  | \\([0,0,0,0,1]\\)      |

Let's understand each representation individually.

**1. Word: the**

Since `the` is the first word in the vocabulary, its first position becomes 1.

\\[ X\_{the}=[1,0,0,0,0] \\]

**2. Word: food**

Since `food` is the second word, its second position becomes 1.

\\[ X\_{food}=[0,1,0,0,0] \\]

**3. Word: good**

Since `good` is the third word, its third position becomes 1.

\\[ X\_{good}=[0,0,1,0,0] \\]

**4. Word: bad**

Since `bad` is the fourth word, its fourth position becomes 1.

\\[ X\_{bad}=[0,0,0,1,0] \\]

**5. Word: not**

Since `not` is the fifth word, its fifth position becomes 1.

\\[ X\_{not}=[0,0,0,0,1] \\]

### **3.3 Understanding the sentence representation**

The original sentence is:

> The food is good.

After removing the stop word `is`, the words considered are:

\\[ [the,\ food,\ good] \\]

Their corresponding vector representations are:

\\[ X_1=[1,0,0,0,0] \\]

\\[ X_2=[0,1,0,0,0] \\]

\\[ X_3=[0,0,1,0,0] \\]

The instructor also includes `bad` and `not` in the overall vocabulary, even though they are not present in this particular sentence.

This gives us a vocabulary of five words, while the sentence itself contains three words after the stop-word exclusion.

**Important distinction**

- Vocabulary size = 5.
- Vector dimension for every word = 5.
- Number of words in the processed sentence = 3.

### **3.4 Why do we convert words into vectors?**

The purpose of One-Hot Encoding here is to represent each word numerically so that it can be passed into the RNN.

The RNN receives one word at a time, and every word is represented by its corresponding five-dimensional vector.

This numerical representation becomes the input to the network.

## **4. Basic Architecture of a Simple RNN**

After converting the words into vectors, we can pass the sequential data into the RNN.

The instructor recalls the generic architecture of a Simple RNN.

It consists of three primary components:

1. Input layer
2. Hidden layer
3. Output layer

Additionally, an RNN contains a **feedback loop**, which allows information from a previous time step to be passed forward.

### **4.1 Basic architecture**

\#chatgpt-mermaid-\_r_i8\_{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;fill:rgb(237, 237, 237);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-\_r_i8\_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_i8\_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_i8\_ .error-icon{fill:rgb(48, 48, 48);}#chatgpt-mermaid-\_r_i8\_ .error-text{fill:rgb(237, 237, 237);stroke:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_i8\_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-\_r_i8\_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-\_r_i8\_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-\_r_i8\_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-\_r_i8\_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-\_r_i8\_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-\_r_i8\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_i8\_ .marker.cross{stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_i8\_ svg{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;}#chatgpt-mermaid-\_r_i8\_ p{margin:0;}#chatgpt-mermaid-\_r_i8\_ .label{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_i8\_ .cluster-label text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_i8\_ .cluster-label span{color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_i8\_ .cluster-label span p{background-color:transparent;}#chatgpt-mermaid-\_r_i8\_ .label text,#chatgpt-mermaid-\_r_i8\_ span{fill:rgb(237, 237, 237);color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_i8\_ .node rect,#chatgpt-mermaid-\_r_i8\_ .node circle,#chatgpt-mermaid-\_r_i8\_ .node ellipse,#chatgpt-mermaid-\_r_i8\_ .node polygon,#chatgpt-mermaid-\_r_i8\_ .node path{fill:rgb(9, 23, 44);stroke:rgb(31, 78, 148);stroke-width:1px;}#chatgpt-mermaid-\_r_i8\_ .rough-node .label text,#chatgpt-mermaid-\_r_i8\_ .node .label text,#chatgpt-mermaid-\_r_i8\_ .image-shape .label,#chatgpt-mermaid-\_r_i8\_ .icon-shape .label{text-anchor:middle;}#chatgpt-mermaid-\_r_i8\_ .node .katex path{fill:#000;stroke:#000;stroke-width:1px;}#chatgpt-mermaid-\_r_i8\_ .rough-node .label,#chatgpt-mermaid-\_r_i8\_ .node .label,#chatgpt-mermaid-\_r_i8\_ .image-shape .label,#chatgpt-mermaid-\_r_i8\_ .icon-shape .label{text-align:center;}#chatgpt-mermaid-\_r_i8\_ .node.clickable{cursor:pointer;}#chatgpt-mermaid-\_r_i8\_ .root .anchor path{fill:rgb(175, 175, 175)!important;stroke-width:0;stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_i8\_ .arrowheadPath{fill:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_i8\_ .edgePath .path{stroke:rgb(175, 175, 175);stroke-width:1px;}#chatgpt-mermaid-\_r_i8\_ .flowchart-link{stroke:rgb(175, 175, 175);fill:none;}#chatgpt-mermaid-\_r_i8\_ .edgeLabel{background-color:rgb(0, 0, 0);text-align:center;}#chatgpt-mermaid-\_r_i8\_ .edgeLabel p{background-color:rgb(0, 0, 0);}#chatgpt-mermaid-\_r_i8\_ .edgeLabel rect{opacity:0.5;background-color:rgb(0, 0, 0);fill:rgb(0, 0, 0);}#chatgpt-mermaid-\_r_i8\_ .labelBkg{background-color:rgba(0, 0, 0, 0.5);}#chatgpt-mermaid-\_r_i8\_ .cluster rect{fill:rgb(48, 48, 48);stroke:rgba(255, 255, 255, 0.15);stroke-width:1px;}#chatgpt-mermaid-\_r_i8\_ .cluster text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_i8\_ .cluster span{color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_i8\_ div.mermaidTooltip{position:absolute;text-align:center;max-width:200px;padding:2px;font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:12px;background:rgb(48, 48, 48);border:1px solid rgba(255, 255, 255, 0.15);border-radius:2px;pointer-events:none;z-index:100;}#chatgpt-mermaid-\_r_i8\_ .flowchartTitleText{text-anchor:middle;font-size:18px;fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_i8\_ rect.text{fill:none;stroke-width:0;}#chatgpt-mermaid-\_r_i8\_ .icon-shape,#chatgpt-mermaid-\_r_i8\_ .image-shape{background-color:rgb(0, 0, 0);text-align:center;}#chatgpt-mermaid-\_r_i8\_ .icon-shape p,#chatgpt-mermaid-\_r_i8\_ .image-shape p{background-color:rgb(0, 0, 0);padding:2px;}#chatgpt-mermaid-\_r_i8\_ .icon-shape .label rect,#chatgpt-mermaid-\_r_i8\_ .image-shape .label rect{opacity:0.5;background-color:rgb(0, 0, 0);fill:rgb(0, 0, 0);}#chatgpt-mermaid-\_r_i8\_ .label-icon{display:inline-block;height:1em;overflow:visible;vertical-align:-0.125em;}#chatgpt-mermaid-\_r_i8\_ .node .label-icon path{fill:currentColor;stroke:revert;stroke-width:revert;}#chatgpt-mermaid-\_r_i8\_ .node .neo-node{stroke:rgb(31, 78, 148);}#chatgpt-mermaid-\_r_i8\_ [data-look="neo"].node rect,#chatgpt-mermaid-\_r_i8\_ [data-look="neo"].cluster rect,#chatgpt-mermaid-\_r_i8\_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-\_r_i8\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_i8\_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-\_r_i8\_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-\_r_i8\_-gradient);stroke-width:1px;}#chatgpt-mermaid-\_r_i8\_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_i8\_ [data-look="neo"].node .neo-line path{stroke:rgb(31, 78, 148);filter:none;}#chatgpt-mermaid-\_r_i8\_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-\_r_i8\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_i8\_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-\_r_i8\_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-\_r_i8\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_i8\_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-\_r_i8\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_i8\_ .node text{font-size:14px;font-weight:600;letter-spacing:normal;fill:rgb(153, 206, 255);}#chatgpt-mermaid-\_r_i8\_ .edgeLabels text{font-size:13px;font-weight:600;letter-spacing:-0.08px;fill:rgb(153, 206, 255);}#chatgpt-mermaid-\_r_i8\_ .node tspan[font-weight="normal"],#chatgpt-mermaid-\_r_i8\_ .edgeLabels tspan[font-weight="normal"]{font-weight:600;}#chatgpt-mermaid-\_r_i8\_ .edgeLabel .label rect{opacity:1;rx:13px;ry:13px;fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-width:1px;}#chatgpt-mermaid-\_r_i8\_ .node rect,#chatgpt-mermaid-\_r_i8\_ .node circle,#chatgpt-mermaid-\_r_i8\_ .node ellipse,#chatgpt-mermaid-\_r_i8\_ .node polygon,#chatgpt-mermaid-\_r_i8\_ .node path{fill:rgb(0, 40, 77);stroke:rgba(255, 255, 255, 0.1);stroke-width:1px;}#chatgpt-mermaid-\_r_i8\_ .node rect{rx:16px;ry:16px;}#chatgpt-mermaid-\_r_i8\_ .mermaid-decision .label-container{fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-dasharray:2,2;}#chatgpt-mermaid-\_r_i8\_ .edgePaths .flowchart-link{stroke:rgb(175, 175, 175);stroke-width:1px;stroke-linecap:round;stroke-linejoin:round;}#chatgpt-mermaid-\_r_i8\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_i8\_ :root{--mermaid-font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";}Input LayerHidden LayerOutput LayerFeedback / Previous HiddenInformation

The feedback loop is what makes an RNN different from the basic feedforward architecture discussed in the lecture.

The hidden layer receives information from the current input and also receives information carried forward from the previous time step.

This allows the network to maintain context from previously processed words.

## **5. Understanding the Input Layer**

In this example, each word is represented using five values because the vocabulary contains five unique words.

Therefore, the input vector has five elements.

For example, the word `the` is represented as:

\\[ X_1=[1,0,0,0,0] \\]

The instructor represents the five input positions as:

\\[ X_1,\ X_2,\ X_3,\ X_4,\ X_5 \\]

These are the five input features corresponding to the five positions in the One-Hot Encoding vector.

**Important:** These five inputs do not mean that five words are being passed simultaneously.

They represent the five numerical components of one word's vector.

The RNN processes one word at a time.

## **6. Understanding the Hidden Layer**

The instructor considers a hidden layer containing three neurons.

Therefore:

\\[ H=3 \\]

The hidden neurons are:

- Hidden neuron 1
- Hidden neuron 2
- Hidden neuron 3

The input vector containing five values is connected to all three hidden neurons.

### **6.1 Input-to-hidden connections**

The input vector is:

\\[ X_t=[x\_{t1},x\_{t2},x\_{t3},x\_{t4},x\_{t5}] \\]

Its dimensions are:

\\[ 1\times5 \\]

The hidden layer contains three neurons.

Therefore, the input-to-hidden weight matrix must have dimensions:

\\[ W\_{xh}=5\times3 \\]

The multiplication becomes:

\\[ (1\times5)(5\times3) \\]

The resulting dimensions are:

\\[ 1\times3 \\]

Thus, the input produces three values, one for each hidden neuron.

### **6.2 Why does the hidden layer have three outputs?**

Because there are three hidden neurons.

Each hidden neuron receives information from the five input features and performs its own computation.

Therefore, after the input-to-hidden multiplication, we obtain three values.

\\[ X_tW\_{xh}=[h_1,h_2,h_3] \\]

Biases are also added, and an activation function is applied during the hidden-layer computation.

## **7. Understanding the Feedback Loop and Time Steps**

This is one of the most important concepts in the lecture.

An RNN processes sequential data, meaning that the order in which words appear matters.

For the example:

> The food is good.

The network processes the words sequentially.

The instructor explains this using timestamps.

### **7.1 What is a timestamp in an RNN?**

A timestamp represents the position at which a particular input is being processed.

For example:

| Time step | Input word |
| --------- | ---------- |
| \\(t=1\\) | the        |
| \\(t=2\\) | food       |
| \\(t=3\\) | good       |

The word `is` is excluded because it is a stop word.

At every time step, the network receives a new input vector.

However, unlike a basic feedforward network, the RNN also receives information from the previous time step.

This is achieved through the feedback loop.

### **7.2 First time step:&#x20;**\\(t=1\\)

At the first time step, the first word is passed into the network.

The word is:

\\[ the \\]

Its One-Hot Encoding representation is:

\\[ X_1=[1,0,0,0,0] \\]

This vector is passed into the three hidden neurons.

Each hidden neuron performs its computation using:

- Current input
- Input-to-hidden weights
- Bias
- Activation function

The output of the hidden layer is represented as:

\\[ O_1 \\]

Since the hidden layer has three neurons, the output is:

\\[ O_1=[o\_{11},o\_{12},o\_{13}] \\]

This output is important because it contains the information calculated from the first word.

### **7.3 How does the feedback loop work?**

After calculating the output at \\(t=1\\), the network passes this information forward through the feedback connections.

The instructor explains that the output from the previous timestamp is sent to the hidden neurons at the next timestamp.

The purpose is to allow the next hidden-layer computation to use information from the previous word.

### **7.4 Second time step:&#x20;**\\(t=2\\)

Now the second word is passed into the network.

The word is:

\\[ food \\]

Its One-Hot Encoding vector is:

\\[ X_2=[0,1,0,0,0] \\]

At this point, the network has two sources of information:

1. Current input: `food`
2. Previous hidden-layer output: information calculated while processing `the`

The current input is multiplied by the input weights.

The previous output is multiplied by the recurrent weights.

Both contributions are combined to calculate the new hidden-layer output.

This produces:

\\[ O_2 \\]

Conceptually:

\#chatgpt-mermaid-\_r_if\_{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;fill:rgb(237, 237, 237);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-\_r_if\_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_if\_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_if\_ .error-icon{fill:rgb(48, 48, 48);}#chatgpt-mermaid-\_r_if\_ .error-text{fill:rgb(237, 237, 237);stroke:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_if\_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-\_r_if\_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-\_r_if\_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-\_r_if\_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-\_r_if\_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-\_r_if\_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-\_r_if\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_if\_ .marker.cross{stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_if\_ svg{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;}#chatgpt-mermaid-\_r_if\_ p{margin:0;}#chatgpt-mermaid-\_r_if\_ .label{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_if\_ .cluster-label text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_if\_ .cluster-label span{color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_if\_ .cluster-label span p{background-color:transparent;}#chatgpt-mermaid-\_r_if\_ .label text,#chatgpt-mermaid-\_r_if\_ span{fill:rgb(237, 237, 237);color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_if\_ .node rect,#chatgpt-mermaid-\_r_if\_ .node circle,#chatgpt-mermaid-\_r_if\_ .node ellipse,#chatgpt-mermaid-\_r_if\_ .node polygon,#chatgpt-mermaid-\_r_if\_ .node path{fill:rgb(9, 23, 44);stroke:rgb(31, 78, 148);stroke-width:1px;}#chatgpt-mermaid-\_r_if\_ .rough-node .label text,#chatgpt-mermaid-\_r_if\_ .node .label text,#chatgpt-mermaid-\_r_if\_ .image-shape .label,#chatgpt-mermaid-\_r_if\_ .icon-shape .label{text-anchor:middle;}#chatgpt-mermaid-\_r_if\_ .node .katex path{fill:#000;stroke:#000;stroke-width:1px;}#chatgpt-mermaid-\_r_if\_ .rough-node .label,#chatgpt-mermaid-\_r_if\_ .node .label,#chatgpt-mermaid-\_r_if\_ .image-shape .label,#chatgpt-mermaid-\_r_if\_ .icon-shape .label{text-align:center;}#chatgpt-mermaid-\_r_if\_ .node.clickable{cursor:pointer;}#chatgpt-mermaid-\_r_if\_ .root .anchor path{fill:rgb(175, 175, 175)!important;stroke-width:0;stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_if\_ .arrowheadPath{fill:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_if\_ .edgePath .path{stroke:rgb(175, 175, 175);stroke-width:1px;}#chatgpt-mermaid-\_r_if\_ .flowchart-link{stroke:rgb(175, 175, 175);fill:none;}#chatgpt-mermaid-\_r_if\_ .edgeLabel{background-color:rgb(0, 0, 0);text-align:center;}#chatgpt-mermaid-\_r_if\_ .edgeLabel p{background-color:rgb(0, 0, 0);}#chatgpt-mermaid-\_r_if\_ .edgeLabel rect{opacity:0.5;background-color:rgb(0, 0, 0);fill:rgb(0, 0, 0);}#chatgpt-mermaid-\_r_if\_ .labelBkg{background-color:rgba(0, 0, 0, 0.5);}#chatgpt-mermaid-\_r_if\_ .cluster rect{fill:rgb(48, 48, 48);stroke:rgba(255, 255, 255, 0.15);stroke-width:1px;}#chatgpt-mermaid-\_r_if\_ .cluster text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_if\_ .cluster span{color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_if\_ div.mermaidTooltip{position:absolute;text-align:center;max-width:200px;padding:2px;font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:12px;background:rgb(48, 48, 48);border:1px solid rgba(255, 255, 255, 0.15);border-radius:2px;pointer-events:none;z-index:100;}#chatgpt-mermaid-\_r_if\_ .flowchartTitleText{text-anchor:middle;font-size:18px;fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_if\_ rect.text{fill:none;stroke-width:0;}#chatgpt-mermaid-\_r_if\_ .icon-shape,#chatgpt-mermaid-\_r_if\_ .image-shape{background-color:rgb(0, 0, 0);text-align:center;}#chatgpt-mermaid-\_r_if\_ .icon-shape p,#chatgpt-mermaid-\_r_if\_ .image-shape p{background-color:rgb(0, 0, 0);padding:2px;}#chatgpt-mermaid-\_r_if\_ .icon-shape .label rect,#chatgpt-mermaid-\_r_if\_ .image-shape .label rect{opacity:0.5;background-color:rgb(0, 0, 0);fill:rgb(0, 0, 0);}#chatgpt-mermaid-\_r_if\_ .label-icon{display:inline-block;height:1em;overflow:visible;vertical-align:-0.125em;}#chatgpt-mermaid-\_r_if\_ .node .label-icon path{fill:currentColor;stroke:revert;stroke-width:revert;}#chatgpt-mermaid-\_r_if\_ .node .neo-node{stroke:rgb(31, 78, 148);}#chatgpt-mermaid-\_r_if\_ [data-look="neo"].node rect,#chatgpt-mermaid-\_r_if\_ [data-look="neo"].cluster rect,#chatgpt-mermaid-\_r_if\_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-\_r_if\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_if\_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-\_r_if\_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-\_r_if\_-gradient);stroke-width:1px;}#chatgpt-mermaid-\_r_if\_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_if\_ [data-look="neo"].node .neo-line path{stroke:rgb(31, 78, 148);filter:none;}#chatgpt-mermaid-\_r_if\_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-\_r_if\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_if\_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-\_r_if\_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-\_r_if\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_if\_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-\_r_if\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_if\_ .node text{font-size:14px;font-weight:600;letter-spacing:normal;fill:rgb(153, 206, 255);}#chatgpt-mermaid-\_r_if\_ .edgeLabels text{font-size:13px;font-weight:600;letter-spacing:-0.08px;fill:rgb(153, 206, 255);}#chatgpt-mermaid-\_r_if\_ .node tspan[font-weight="normal"],#chatgpt-mermaid-\_r_if\_ .edgeLabels tspan[font-weight="normal"]{font-weight:600;}#chatgpt-mermaid-\_r_if\_ .edgeLabel .label rect{opacity:1;rx:13px;ry:13px;fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-width:1px;}#chatgpt-mermaid-\_r_if\_ .node rect,#chatgpt-mermaid-\_r_if\_ .node circle,#chatgpt-mermaid-\_r_if\_ .node ellipse,#chatgpt-mermaid-\_r_if\_ .node polygon,#chatgpt-mermaid-\_r_if\_ .node path{fill:rgb(0, 40, 77);stroke:rgba(255, 255, 255, 0.1);stroke-width:1px;}#chatgpt-mermaid-\_r_if\_ .node rect{rx:16px;ry:16px;}#chatgpt-mermaid-\_r_if\_ .mermaid-decision .label-container{fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-dasharray:2,2;}#chatgpt-mermaid-\_r_if\_ .edgePaths .flowchart-link{stroke:rgb(175, 175, 175);stroke-width:1px;stroke-linecap:round;stroke-linejoin:round;}#chatgpt-mermaid-\_r_if\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_if\_ :root{--mermaid-font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";}t = 1: Input 'the'Hidden layer computationOutput O1Feedback to next time stept = 2: Input 'food'Hidden layer computationOutput O2

### **7.5 Why is previous information important?**

Suppose the network is currently processing the word `food`.

If the network only considered the current word, it would not have access to the information calculated while processing `the`.

However, because the previous output is passed forward, the hidden layer can use information from the earlier word.

Therefore, at \\(t=2\\), the hidden layer has information about:

- The current word: `food`
- The previous word: `the`

This is what the instructor refers to as **context information**.

The feedback loop allows the RNN to maintain context from previous words.

### **7.6 Third time step:&#x20;**\\(t=3\\)

Now the third word is passed into the network.

The word is:

\\[ good \\]

Its One-Hot Encoding representation is:

\\[ X_3=[0,0,1,0,0] \\]

The network again performs the same operation.

It receives:

1. The current input vector representing `good`.
2. The output from the previous time step, representing information accumulated while processing earlier words.

The new output is:

\\[ O_3 \\]

The information from the previous time step is passed through the recurrent connections.

Therefore, the hidden layer at \\(t=3\\) has context from the previously processed words.

### **7.7 What happens when the sentence ends?**

The instructor explains that when the sentence ends, the RNN has processed all the words sequentially.

The hidden layer has received contextual information from the previous time steps.

For this example:

\#chatgpt-mermaid-\_r_j4\_{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;fill:rgb(237, 237, 237);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-\_r_j4\_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_j4\_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_j4\_ .error-icon{fill:rgb(48, 48, 48);}#chatgpt-mermaid-\_r_j4\_ .error-text{fill:rgb(237, 237, 237);stroke:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_j4\_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-\_r_j4\_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-\_r_j4\_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-\_r_j4\_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-\_r_j4\_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-\_r_j4\_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-\_r_j4\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_j4\_ .marker.cross{stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_j4\_ svg{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;}#chatgpt-mermaid-\_r_j4\_ p{margin:0;}#chatgpt-mermaid-\_r_j4\_ .label{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_j4\_ .cluster-label text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_j4\_ .cluster-label span{color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_j4\_ .cluster-label span p{background-color:transparent;}#chatgpt-mermaid-\_r_j4\_ .label text,#chatgpt-mermaid-\_r_j4\_ span{fill:rgb(237, 237, 237);color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_j4\_ .node rect,#chatgpt-mermaid-\_r_j4\_ .node circle,#chatgpt-mermaid-\_r_j4\_ .node ellipse,#chatgpt-mermaid-\_r_j4\_ .node polygon,#chatgpt-mermaid-\_r_j4\_ .node path{fill:rgb(9, 23, 44);stroke:rgb(31, 78, 148);stroke-width:1px;}#chatgpt-mermaid-\_r_j4\_ .rough-node .label text,#chatgpt-mermaid-\_r_j4\_ .node .label text,#chatgpt-mermaid-\_r_j4\_ .image-shape .label,#chatgpt-mermaid-\_r_j4\_ .icon-shape .label{text-anchor:middle;}#chatgpt-mermaid-\_r_j4\_ .node .katex path{fill:#000;stroke:#000;stroke-width:1px;}#chatgpt-mermaid-\_r_j4\_ .rough-node .label,#chatgpt-mermaid-\_r_j4\_ .node .label,#chatgpt-mermaid-\_r_j4\_ .image-shape .label,#chatgpt-mermaid-\_r_j4\_ .icon-shape .label{text-align:center;}#chatgpt-mermaid-\_r_j4\_ .node.clickable{cursor:pointer;}#chatgpt-mermaid-\_r_j4\_ .root .anchor path{fill:rgb(175, 175, 175)!important;stroke-width:0;stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_j4\_ .arrowheadPath{fill:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_j4\_ .edgePath .path{stroke:rgb(175, 175, 175);stroke-width:1px;}#chatgpt-mermaid-\_r_j4\_ .flowchart-link{stroke:rgb(175, 175, 175);fill:none;}#chatgpt-mermaid-\_r_j4\_ .edgeLabel{background-color:rgb(0, 0, 0);text-align:center;}#chatgpt-mermaid-\_r_j4\_ .edgeLabel p{background-color:rgb(0, 0, 0);}#chatgpt-mermaid-\_r_j4\_ .edgeLabel rect{opacity:0.5;background-color:rgb(0, 0, 0);fill:rgb(0, 0, 0);}#chatgpt-mermaid-\_r_j4\_ .labelBkg{background-color:rgba(0, 0, 0, 0.5);}#chatgpt-mermaid-\_r_j4\_ .cluster rect{fill:rgb(48, 48, 48);stroke:rgba(255, 255, 255, 0.15);stroke-width:1px;}#chatgpt-mermaid-\_r_j4\_ .cluster text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_j4\_ .cluster span{color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_j4\_ div.mermaidTooltip{position:absolute;text-align:center;max-width:200px;padding:2px;font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:12px;background:rgb(48, 48, 48);border:1px solid rgba(255, 255, 255, 0.15);border-radius:2px;pointer-events:none;z-index:100;}#chatgpt-mermaid-\_r_j4\_ .flowchartTitleText{text-anchor:middle;font-size:18px;fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_j4\_ rect.text{fill:none;stroke-width:0;}#chatgpt-mermaid-\_r_j4\_ .icon-shape,#chatgpt-mermaid-\_r_j4\_ .image-shape{background-color:rgb(0, 0, 0);text-align:center;}#chatgpt-mermaid-\_r_j4\_ .icon-shape p,#chatgpt-mermaid-\_r_j4\_ .image-shape p{background-color:rgb(0, 0, 0);padding:2px;}#chatgpt-mermaid-\_r_j4\_ .icon-shape .label rect,#chatgpt-mermaid-\_r_j4\_ .image-shape .label rect{opacity:0.5;background-color:rgb(0, 0, 0);fill:rgb(0, 0, 0);}#chatgpt-mermaid-\_r_j4\_ .label-icon{display:inline-block;height:1em;overflow:visible;vertical-align:-0.125em;}#chatgpt-mermaid-\_r_j4\_ .node .label-icon path{fill:currentColor;stroke:revert;stroke-width:revert;}#chatgpt-mermaid-\_r_j4\_ .node .neo-node{stroke:rgb(31, 78, 148);}#chatgpt-mermaid-\_r_j4\_ [data-look="neo"].node rect,#chatgpt-mermaid-\_r_j4\_ [data-look="neo"].cluster rect,#chatgpt-mermaid-\_r_j4\_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-\_r_j4\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_j4\_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-\_r_j4\_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-\_r_j4\_-gradient);stroke-width:1px;}#chatgpt-mermaid-\_r_j4\_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_j4\_ [data-look="neo"].node .neo-line path{stroke:rgb(31, 78, 148);filter:none;}#chatgpt-mermaid-\_r_j4\_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-\_r_j4\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_j4\_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-\_r_j4\_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-\_r_j4\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_j4\_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-\_r_j4\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_j4\_ .node text{font-size:14px;font-weight:600;letter-spacing:normal;fill:rgb(153, 206, 255);}#chatgpt-mermaid-\_r_j4\_ .edgeLabels text{font-size:13px;font-weight:600;letter-spacing:-0.08px;fill:rgb(153, 206, 255);}#chatgpt-mermaid-\_r_j4\_ .node tspan[font-weight="normal"],#chatgpt-mermaid-\_r_j4\_ .edgeLabels tspan[font-weight="normal"]{font-weight:600;}#chatgpt-mermaid-\_r_j4\_ .edgeLabel .label rect{opacity:1;rx:13px;ry:13px;fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-width:1px;}#chatgpt-mermaid-\_r_j4\_ .node rect,#chatgpt-mermaid-\_r_j4\_ .node circle,#chatgpt-mermaid-\_r_j4\_ .node ellipse,#chatgpt-mermaid-\_r_j4\_ .node polygon,#chatgpt-mermaid-\_r_j4\_ .node path{fill:rgb(0, 40, 77);stroke:rgba(255, 255, 255, 0.1);stroke-width:1px;}#chatgpt-mermaid-\_r_j4\_ .node rect{rx:16px;ry:16px;}#chatgpt-mermaid-\_r_j4\_ .mermaid-decision .label-container{fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-dasharray:2,2;}#chatgpt-mermaid-\_r_j4\_ .edgePaths .flowchart-link{stroke:rgb(175, 175, 175);stroke-width:1px;stroke-linecap:round;stroke-linejoin:round;}#chatgpt-mermaid-\_r_j4\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_j4\_ :root{--mermaid-font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";}Thet = 1Foodt = 2Goodt = 3Final context

The important idea is that information is continuously passed from one time step to the next.

This is the fundamental working principle of the Simple RNN architecture discussed in the lecture.

## **8. Understanding the General RNN Architecture**

The instructor then explains the architecture in a more general way.

In the example, there are five input features and three hidden neurons.

The architecture can be represented as follows:

\#chatgpt-mermaid-\_r_jh\_{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;fill:rgb(237, 237, 237);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-\_r_jh\_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_jh\_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_jh\_ .error-icon{fill:rgb(48, 48, 48);}#chatgpt-mermaid-\_r_jh\_ .error-text{fill:rgb(237, 237, 237);stroke:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_jh\_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-\_r_jh\_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-\_r_jh\_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-\_r_jh\_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-\_r_jh\_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-\_r_jh\_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-\_r_jh\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_jh\_ .marker.cross{stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_jh\_ svg{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;}#chatgpt-mermaid-\_r_jh\_ p{margin:0;}#chatgpt-mermaid-\_r_jh\_ .label{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_jh\_ .cluster-label text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_jh\_ .cluster-label span{color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_jh\_ .cluster-label span p{background-color:transparent;}#chatgpt-mermaid-\_r_jh\_ .label text,#chatgpt-mermaid-\_r_jh\_ span{fill:rgb(237, 237, 237);color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_jh\_ .node rect,#chatgpt-mermaid-\_r_jh\_ .node circle,#chatgpt-mermaid-\_r_jh\_ .node ellipse,#chatgpt-mermaid-\_r_jh\_ .node polygon,#chatgpt-mermaid-\_r_jh\_ .node path{fill:rgb(9, 23, 44);stroke:rgb(31, 78, 148);stroke-width:1px;}#chatgpt-mermaid-\_r_jh\_ .rough-node .label text,#chatgpt-mermaid-\_r_jh\_ .node .label text,#chatgpt-mermaid-\_r_jh\_ .image-shape .label,#chatgpt-mermaid-\_r_jh\_ .icon-shape .label{text-anchor:middle;}#chatgpt-mermaid-\_r_jh\_ .node .katex path{fill:#000;stroke:#000;stroke-width:1px;}#chatgpt-mermaid-\_r_jh\_ .rough-node .label,#chatgpt-mermaid-\_r_jh\_ .node .label,#chatgpt-mermaid-\_r_jh\_ .image-shape .label,#chatgpt-mermaid-\_r_jh\_ .icon-shape .label{text-align:center;}#chatgpt-mermaid-\_r_jh\_ .node.clickable{cursor:pointer;}#chatgpt-mermaid-\_r_jh\_ .root .anchor path{fill:rgb(175, 175, 175)!important;stroke-width:0;stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_jh\_ .arrowheadPath{fill:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_jh\_ .edgePath .path{stroke:rgb(175, 175, 175);stroke-width:1px;}#chatgpt-mermaid-\_r_jh\_ .flowchart-link{stroke:rgb(175, 175, 175);fill:none;}#chatgpt-mermaid-\_r_jh\_ .edgeLabel{background-color:rgb(0, 0, 0);text-align:center;}#chatgpt-mermaid-\_r_jh\_ .edgeLabel p{background-color:rgb(0, 0, 0);}#chatgpt-mermaid-\_r_jh\_ .edgeLabel rect{opacity:0.5;background-color:rgb(0, 0, 0);fill:rgb(0, 0, 0);}#chatgpt-mermaid-\_r_jh\_ .labelBkg{background-color:rgba(0, 0, 0, 0.5);}#chatgpt-mermaid-\_r_jh\_ .cluster rect{fill:rgb(48, 48, 48);stroke:rgba(255, 255, 255, 0.15);stroke-width:1px;}#chatgpt-mermaid-\_r_jh\_ .cluster text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_jh\_ .cluster span{color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_jh\_ div.mermaidTooltip{position:absolute;text-align:center;max-width:200px;padding:2px;font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:12px;background:rgb(48, 48, 48);border:1px solid rgba(255, 255, 255, 0.15);border-radius:2px;pointer-events:none;z-index:100;}#chatgpt-mermaid-\_r_jh\_ .flowchartTitleText{text-anchor:middle;font-size:18px;fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_jh\_ rect.text{fill:none;stroke-width:0;}#chatgpt-mermaid-\_r_jh\_ .icon-shape,#chatgpt-mermaid-\_r_jh\_ .image-shape{background-color:rgb(0, 0, 0);text-align:center;}#chatgpt-mermaid-\_r_jh\_ .icon-shape p,#chatgpt-mermaid-\_r_jh\_ .image-shape p{background-color:rgb(0, 0, 0);padding:2px;}#chatgpt-mermaid-\_r_jh\_ .icon-shape .label rect,#chatgpt-mermaid-\_r_jh\_ .image-shape .label rect{opacity:0.5;background-color:rgb(0, 0, 0);fill:rgb(0, 0, 0);}#chatgpt-mermaid-\_r_jh\_ .label-icon{display:inline-block;height:1em;overflow:visible;vertical-align:-0.125em;}#chatgpt-mermaid-\_r_jh\_ .node .label-icon path{fill:currentColor;stroke:revert;stroke-width:revert;}#chatgpt-mermaid-\_r_jh\_ .node .neo-node{stroke:rgb(31, 78, 148);}#chatgpt-mermaid-\_r_jh\_ [data-look="neo"].node rect,#chatgpt-mermaid-\_r_jh\_ [data-look="neo"].cluster rect,#chatgpt-mermaid-\_r_jh\_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-\_r_jh\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_jh\_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-\_r_jh\_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-\_r_jh\_-gradient);stroke-width:1px;}#chatgpt-mermaid-\_r_jh\_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_jh\_ [data-look="neo"].node .neo-line path{stroke:rgb(31, 78, 148);filter:none;}#chatgpt-mermaid-\_r_jh\_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-\_r_jh\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_jh\_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-\_r_jh\_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-\_r_jh\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_jh\_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-\_r_jh\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_jh\_ .node text{font-size:14px;font-weight:600;letter-spacing:normal;fill:rgb(153, 206, 255);}#chatgpt-mermaid-\_r_jh\_ .edgeLabels text{font-size:13px;font-weight:600;letter-spacing:-0.08px;fill:rgb(153, 206, 255);}#chatgpt-mermaid-\_r_jh\_ .node tspan[font-weight="normal"],#chatgpt-mermaid-\_r_jh\_ .edgeLabels tspan[font-weight="normal"]{font-weight:600;}#chatgpt-mermaid-\_r_jh\_ .edgeLabel .label rect{opacity:1;rx:13px;ry:13px;fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-width:1px;}#chatgpt-mermaid-\_r_jh\_ .node rect,#chatgpt-mermaid-\_r_jh\_ .node circle,#chatgpt-mermaid-\_r_jh\_ .node ellipse,#chatgpt-mermaid-\_r_jh\_ .node polygon,#chatgpt-mermaid-\_r_jh\_ .node path{fill:rgb(0, 40, 77);stroke:rgba(255, 255, 255, 0.1);stroke-width:1px;}#chatgpt-mermaid-\_r_jh\_ .node rect{rx:16px;ry:16px;}#chatgpt-mermaid-\_r_jh\_ .mermaid-decision .label-container{fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-dasharray:2,2;}#chatgpt-mermaid-\_r_jh\_ .edgePaths .flowchart-link{stroke:rgb(175, 175, 175);stroke-width:1px;stroke-linecap:round;stroke-linejoin:round;}#chatgpt-mermaid-\_r_jh\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_jh\_ :root{--mermaid-font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";}Hidden Layer: 3 NeuronsInput LayerHidden Neuron 1Hidden Neuron 2Hidden Neuron 3Input 1Input 2Input 3Input 4Input 5Output LayerRecurrent connectionRecurrent connectionRecurrent connection

### **8.1 Important observations**

- There are five input features.
- Every input feature is connected to all three hidden neurons.
- The hidden layer contains three neurons.
- The hidden neurons have recurrent connections that carry information across time steps.
- The hidden layer is connected to the output layer.
- The output layer generates the final prediction.

The instructor emphasizes that the feedback loop is an additional component that allows the RNN to process sequential information.

## **9. Calculating the Number of Weights and Biases**

The next important topic is calculating the total number of trainable parameters in the RNN.

The instructor uses the same architecture:

- Input features = 5
- Hidden neurons = 3
- Output neurons = 1

We need to calculate:

1. Input-to-hidden weights.
2. Recurrent weights.
3. Hidden-to-output weights.
4. Hidden-layer biases.
5. Output-layer bias.

### **9.1 Input-to-hidden weights**

We have five input features and three hidden neurons.

Every input feature connects to every hidden neuron.

Therefore, the input-to-hidden weight matrix has dimensions:

\\[ W\_{xh}=5\times3 \\]

The total number of weights is:

\\[ 5\times3=15 \\]

15 weights

### **9.2 Recurrent weights**

Next, we calculate the weights associated with the feedback connections.

There are three hidden neurons.

The instructor considers the recurrent connections between the hidden neurons across successive time steps.

Therefore, the recurrent weight matrix has dimensions:

\\[ W\_{hh}=3\times3 \\]

The total number of recurrent weights is:

\\[ 3\times3=9 \\]

9 weights

**Why is it&#x20;**\\(3\times3\\)**?**

Because the output of the three hidden neurons is passed to the three hidden neurons at the next time step.

Thus:

- Three previous hidden values.
- Three receiving hidden neurons.

This produces nine recurrent weights.

### **9.3 Hidden-to-output weights**

The hidden layer contains three neurons, while the output layer contains one neuron.

Therefore, the hidden-to-output weight matrix has dimensions:

\\[ W\_{hy}=3\times1 \\]

The total number of weights is:

\\[ 3\times1=3 \\]

3 weights

### **9.4 Total number of weights**

Now add all three weight categories.

| Weight category  | Matrix dimensions | Number of weights |
| ---------------- | ----------------- | ----------------- |
| Input-to-hidden  | \\(5\times3\\)    | 15                |
| Recurrent        | \\(3\times3\\)    | 9                 |
| Hidden-to-output | \\(3\times1\\)    | 3                 |
| **Total**        |                   | **27**            |

Therefore:

\\[ W\_{\text{total}}=15+9+3 \\]

\\[ \boxed{W\_{\text{total}}=27} \\]

### **9.5 Calculating the biases**

The instructor also considers biases in the architecture.

There are two categories of biases.

**A. Hidden-layer biases**

There are three hidden neurons.

Each hidden neuron has one bias.

Therefore:

\\[ B_h=3 \\]

**B. Output-layer bias**

There is one output neuron.

Therefore:

\\[ B_y=1 \\]

Total biases:

\\[ B\_{\text{total}}=3+1 \\]

\\[ \boxed{B\_{\text{total}}=4} \\]

### **9.6 Total trainable parameters**

The total number of trainable parameters is the sum of all weights and biases.

\\[ P=W\_{\text{total}}+B\_{\text{total}} \\]

Substituting:

\\[ P=27+4 \\]

\\[ \boxed{P=31} \\]

**Final parameter calculation**

| Component                      | Parameters |
| ------------------------------ | ---------- |
| Input-to-hidden weights        | 15         |
| Recurrent weights              | 9          |
| Hidden-to-output weights       | 3          |
| Hidden biases                  | 3          |
| Output bias                    | 1          |
| **Total trainable parameters** | **31**     |

# **31**

Total trainable parameters in the example architecture

## **10. Forward Propagation in Simple RNN**

After explaining the architecture and parameter calculation, the instructor moves to the main topic: **Forward Propagation with Time**.

The objective is to understand the mathematical operations performed at each time step.

The same example is used:

> The food is good.

The instructor considers the dataset and assumes the final output label is:

\\[ y=1 \\]

This is treated as a binary classification problem.

### **10.1 Initial input representation**

At the first timestamp:

\\[ t=1 \\]

The first input is:

\\[ X\_{11} \\]

This represents the first word in the sentence.

It is first converted into a vector using One-Hot Encoding.

For example:

\\[ X\_{11}=[1,0,0,0,0] \\]

Its dimensions are:

\\[ 1\times5 \\]

This vector is then passed to the hidden layer.

### **10.2 Initializing the weights**

The instructor considers weights connecting the input layer to the hidden layer.

These weights are represented by:

\\[ W \\]

The input is multiplied by these weights.

A bias is then added to the result.

Since there are three hidden neurons, there are three corresponding hidden-layer biases.

The instructor represents the first bias using:

\\[ b_1 \\]

The same general process is repeated for the hidden neurons.

### **10.3 First time step: Calculating&#x20;**\\(O_1\\)

At timestamp:

\\[ t=1 \\]

The network receives:

\\[ X\_{11} \\]

It is multiplied by the input-to-hidden weights:

\\[ X\_{11}W \\]

Then the bias is added:

\\[ X\_{11}W+b_1 \\]

Finally, an activation function is applied.

Therefore:

\\[ \boxed{O_1=f(X\_{11}W+b_1)} \\]

Where:

- \\(O_1\\) = output of the hidden layer at the first time step.
- \\(X\_{11}\\) = input vector at the first time step.
- \\(W\\) = input-to-hidden weight matrix.
- \\(b_1\\) = hidden-layer bias.
- \\(f\\) = activation function.

**Understanding the equation**

The operation happens in three stages:

1. Multiply the input vector by the input-to-hidden weights.
2. Add the bias.
3. Apply the activation function.

The resulting output is passed forward through the feedback connection.

This output becomes part of the computation at the next timestamp.

## **11. Forward Propagation at the Second Time Step**

Now the network moves to:

\\[ t=2 \\]

The second word is passed into the network.

The input is:

\\[ X\_{12} \\]

Its One-Hot Encoding representation is:

\\[ X\_{12}=[0,1,0,0,0] \\]

At this time step, something important happens.

The network receives the current input, but it also receives the output from the previous time step.

Therefore, the computation includes two components:

1. Current input contribution.
2. Previous hidden output contribution.

### **11.1 Recurrent weights**

The instructor introduces another set of weights for the feedback connections.

These weights are represented by:

\\[ W' \\]

The previous output is multiplied by these recurrent weights.

Thus:

\\[ O_1W' \\]

This represents the contribution of the previous time step.

### **11.2 Mathematical equation for&#x20;**\\(O_2\\)

The current input is multiplied by the input-to-hidden weights:

\\[ X\_{12}W \\]

The previous output is multiplied by the recurrent weights:

\\[ O_1W' \\]

The bias is added:

\\[ X\_{12}W+O_1W'+b_1 \\]

Finally, the activation function is applied.

Therefore:

\\[ \boxed{O_2=f(X\_{12}W+O_1W'+b_1)} \\]

Where:

- \\(O_2\\) = hidden-layer output at the second time step.
- \\(X\_{12}\\) = current input vector.
- \\(W\\) = input-to-hidden weights.
- \\(O_1\\) = previous hidden-layer output.
- \\(W'\\) = recurrent weights.
- \\(b_1\\) = hidden-layer bias.
- \\(f\\) = activation function.

### **11.3 Understanding the equation intuitively**

At \\(t=2\\), the network is processing `food`.

The computation considers:

- What is the current word?
- What information was calculated while processing the previous word?

The current input contributes through \\(W\\).

The previous hidden output contributes through \\(W'\\).

Both contributions are added together before applying the activation function.

This is how the RNN maintains contextual information.

## **12. Forward Propagation at the Third Time Step**

Now the network moves to:

\\[ t=3 \\]

The third word is:

\\[ good \\]

The input vector is:

\\[ X\_{13}=[0,0,1,0,0] \\]

The network again uses the same operations.

### **12.1 Mathematical calculation**

The current input is multiplied by the input weights:

\\[ X\_{13}W \\]

The previous hidden-layer output is:

\\[ O_2 \\]

It is multiplied by the recurrent weights:

\\[ O_2W' \\]

The bias is added:

\\[ X\_{13}W+O_2W'+b_1 \\]

Finally, the activation function is applied.

Therefore:

\\[ \boxed{O_3=f(X\_{13}W+O_2W'+b_1)} \\]

Where:

- \\(O_3\\) = hidden-layer output at the third time step.
- \\(X\_{13}\\) = current input vector.
- \\(O_2\\) = previous hidden-layer output.
- \\(W\\) = input-to-hidden weights.
- \\(W'\\) = recurrent weights.
- \\(b_1\\) = hidden-layer bias.

### **12.2 Understanding the recurrent computation**

At this stage, the network is processing `good`.

The computation considers the current word and the information passed forward from the previous time step.

The same process is repeated for every word in the sequence.

The instructor emphasizes that the weights are not updated during forward propagation.

The weights remain the same while the network processes the sequence.

Weight updates happen during backward propagation, which is discussed in the next lecture.

## **13. Forward Propagation Across the Entire Sentence**

The instructor now explains the complete sequence of operations.

For every word:

1. The current input vector is passed into the network.
2. The input vector is multiplied by the input-to-hidden weights.
3. The previous hidden output is multiplied by the recurrent weights.
4. Both contributions are added together.
5. The bias is added.
6. The activation function is applied.
7. The resulting hidden output is passed to the next time step.

The complete mathematical sequence is:

**First time step:**

\\[ O_1=f(X\_{11}W+b_1) \\]

**Second time step:**

\\[ O_2=f(X\_{12}W+O_1W'+b_1) \\]

**Third time step:**

\\[ O_3=f(X\_{13}W+O_2W'+b_1) \\]

This demonstrates how the hidden-layer computation progresses through time.

### **13.1 Complete forward propagation flowchart**

\#chatgpt-mermaid-\_r_jp\_{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;fill:rgb(237, 237, 237);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-\_r_jp\_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_jp\_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_jp\_ .error-icon{fill:rgb(48, 48, 48);}#chatgpt-mermaid-\_r_jp\_ .error-text{fill:rgb(237, 237, 237);stroke:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_jp\_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-\_r_jp\_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-\_r_jp\_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-\_r_jp\_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-\_r_jp\_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-\_r_jp\_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-\_r_jp\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_jp\_ .marker.cross{stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_jp\_ svg{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;}#chatgpt-mermaid-\_r_jp\_ p{margin:0;}#chatgpt-mermaid-\_r_jp\_ .label{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_jp\_ .cluster-label text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_jp\_ .cluster-label span{color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_jp\_ .cluster-label span p{background-color:transparent;}#chatgpt-mermaid-\_r_jp\_ .label text,#chatgpt-mermaid-\_r_jp\_ span{fill:rgb(237, 237, 237);color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_jp\_ .node rect,#chatgpt-mermaid-\_r_jp\_ .node circle,#chatgpt-mermaid-\_r_jp\_ .node ellipse,#chatgpt-mermaid-\_r_jp\_ .node polygon,#chatgpt-mermaid-\_r_jp\_ .node path{fill:rgb(9, 23, 44);stroke:rgb(31, 78, 148);stroke-width:1px;}#chatgpt-mermaid-\_r_jp\_ .rough-node .label text,#chatgpt-mermaid-\_r_jp\_ .node .label text,#chatgpt-mermaid-\_r_jp\_ .image-shape .label,#chatgpt-mermaid-\_r_jp\_ .icon-shape .label{text-anchor:middle;}#chatgpt-mermaid-\_r_jp\_ .node .katex path{fill:#000;stroke:#000;stroke-width:1px;}#chatgpt-mermaid-\_r_jp\_ .rough-node .label,#chatgpt-mermaid-\_r_jp\_ .node .label,#chatgpt-mermaid-\_r_jp\_ .image-shape .label,#chatgpt-mermaid-\_r_jp\_ .icon-shape .label{text-align:center;}#chatgpt-mermaid-\_r_jp\_ .node.clickable{cursor:pointer;}#chatgpt-mermaid-\_r_jp\_ .root .anchor path{fill:rgb(175, 175, 175)!important;stroke-width:0;stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_jp\_ .arrowheadPath{fill:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_jp\_ .edgePath .path{stroke:rgb(175, 175, 175);stroke-width:1px;}#chatgpt-mermaid-\_r_jp\_ .flowchart-link{stroke:rgb(175, 175, 175);fill:none;}#chatgpt-mermaid-\_r_jp\_ .edgeLabel{background-color:rgb(0, 0, 0);text-align:center;}#chatgpt-mermaid-\_r_jp\_ .edgeLabel p{background-color:rgb(0, 0, 0);}#chatgpt-mermaid-\_r_jp\_ .edgeLabel rect{opacity:0.5;background-color:rgb(0, 0, 0);fill:rgb(0, 0, 0);}#chatgpt-mermaid-\_r_jp\_ .labelBkg{background-color:rgba(0, 0, 0, 0.5);}#chatgpt-mermaid-\_r_jp\_ .cluster rect{fill:rgb(48, 48, 48);stroke:rgba(255, 255, 255, 0.15);stroke-width:1px;}#chatgpt-mermaid-\_r_jp\_ .cluster text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_jp\_ .cluster span{color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_jp\_ div.mermaidTooltip{position:absolute;text-align:center;max-width:200px;padding:2px;font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:12px;background:rgb(48, 48, 48);border:1px solid rgba(255, 255, 255, 0.15);border-radius:2px;pointer-events:none;z-index:100;}#chatgpt-mermaid-\_r_jp\_ .flowchartTitleText{text-anchor:middle;font-size:18px;fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_jp\_ rect.text{fill:none;stroke-width:0;}#chatgpt-mermaid-\_r_jp\_ .icon-shape,#chatgpt-mermaid-\_r_jp\_ .image-shape{background-color:rgb(0, 0, 0);text-align:center;}#chatgpt-mermaid-\_r_jp\_ .icon-shape p,#chatgpt-mermaid-\_r_jp\_ .image-shape p{background-color:rgb(0, 0, 0);padding:2px;}#chatgpt-mermaid-\_r_jp\_ .icon-shape .label rect,#chatgpt-mermaid-\_r_jp\_ .image-shape .label rect{opacity:0.5;background-color:rgb(0, 0, 0);fill:rgb(0, 0, 0);}#chatgpt-mermaid-\_r_jp\_ .label-icon{display:inline-block;height:1em;overflow:visible;vertical-align:-0.125em;}#chatgpt-mermaid-\_r_jp\_ .node .label-icon path{fill:currentColor;stroke:revert;stroke-width:revert;}#chatgpt-mermaid-\_r_jp\_ .node .neo-node{stroke:rgb(31, 78, 148);}#chatgpt-mermaid-\_r_jp\_ [data-look="neo"].node rect,#chatgpt-mermaid-\_r_jp\_ [data-look="neo"].cluster rect,#chatgpt-mermaid-\_r_jp\_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-\_r_jp\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_jp\_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-\_r_jp\_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-\_r_jp\_-gradient);stroke-width:1px;}#chatgpt-mermaid-\_r_jp\_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_jp\_ [data-look="neo"].node .neo-line path{stroke:rgb(31, 78, 148);filter:none;}#chatgpt-mermaid-\_r_jp\_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-\_r_jp\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_jp\_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-\_r_jp\_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-\_r_jp\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_jp\_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-\_r_jp\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_jp\_ .node text{font-size:14px;font-weight:600;letter-spacing:normal;fill:rgb(153, 206, 255);}#chatgpt-mermaid-\_r_jp\_ .edgeLabels text{font-size:13px;font-weight:600;letter-spacing:-0.08px;fill:rgb(153, 206, 255);}#chatgpt-mermaid-\_r_jp\_ .node tspan[font-weight="normal"],#chatgpt-mermaid-\_r_jp\_ .edgeLabels tspan[font-weight="normal"]{font-weight:600;}#chatgpt-mermaid-\_r_jp\_ .edgeLabel .label rect{opacity:1;rx:13px;ry:13px;fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-width:1px;}#chatgpt-mermaid-\_r_jp\_ .node rect,#chatgpt-mermaid-\_r_jp\_ .node circle,#chatgpt-mermaid-\_r_jp\_ .node ellipse,#chatgpt-mermaid-\_r_jp\_ .node polygon,#chatgpt-mermaid-\_r_jp\_ .node path{fill:rgb(0, 40, 77);stroke:rgba(255, 255, 255, 0.1);stroke-width:1px;}#chatgpt-mermaid-\_r_jp\_ .node rect{rx:16px;ry:16px;}#chatgpt-mermaid-\_r_jp\_ .mermaid-decision .label-container{fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-dasharray:2,2;}#chatgpt-mermaid-\_r_jp\_ .edgePaths .flowchart-link{stroke:rgb(175, 175, 175);stroke-width:1px;stroke-linecap:round;stroke-linejoin:round;}#chatgpt-mermaid-\_r_jp\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_jp\_ :root{--mermaid-font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";}Start: SentenceConvert words into One-HotVectorst = 1: Pass first word X11Calculate O1 = f(X11W + b1)Pass O1 through recurrentconnectiont = 2: Pass second word X12Calculate O2 = f(X12W + O1W'+ b1)Pass O2 through recurrentconnectiont = 3: Pass third word X13Calculate O3 = f(X13W + O2W'+ b1)Generate final predictionCalculate loss using y andy_hatBackward propagation

## **14. Understanding the Final Output Layer**

After processing the words, the network generates an output.

The instructor considers the problem to be a binary classification problem.

Therefore, the final output layer uses the **Sigmoid activation function**.

### **14.1 Binary classification**

Binary classification means that the model predicts between two possible classes.

The instructor represents these classes as:

\\[ 0,\ 1 \\]

For binary classification, the final output is passed through the sigmoid activation function.

The output is:

\\[ \hat{y} \\]

Where:

- \\(y\\) = actual target value.
- \\(\hat{y}\\) = predicted output of the network.

The sigmoid activation function is used to generate the binary classification prediction.

### **14.2 Sigmoid activation function**

The mathematical expression for sigmoid is:

\\[ \sigma(z)=\frac{1}{1+e^{-z}} \\]

It is applied to the final output of the network.

The resulting prediction lies between 0 and 1.

In the lecture, the instructor explains that sigmoid is used for binary classification.

### **14.3 What about multiclass classification?**

The instructor also briefly discusses multiclass classification.

For multiclass classification, instead of sigmoid, the instructor mentions using the **Softmax activation function**.

The distinction is:

| Classification type       | Activation function |
| ------------------------- | ------------------- |
| Binary classification     | Sigmoid             |
| Multiclass classification | Softmax             |

The final output is represented as:

\\[ \hat{y} \\]

This is the prediction generated by the RNN.

## **15. Calculating the Loss**

Once the network generates its prediction, the next step is to compare the prediction with the actual target.

The instructor considers:

\\[ y=1 \\]

The model generates:

\\[ \hat{y} \\]

The actual target and predicted output are then used to calculate the loss.

Conceptually:

\\[ Loss=L(y,\hat{y}) \\]

Where:

- \\(L\\) = loss function.
- \\(y\\) = actual target.
- \\(\hat{y}\\) = predicted target.

The objective is to reduce this loss.

The instructor explains that this reduction happens through backward propagation.

**Important:** The actual loss function and its detailed mathematical derivation are not covered in this lecture. The instructor states that backward propagation will be explained in the next video.

## **16. Why Are Weights Not Updated During Forward Propagation?**

The instructor specifically clarifies that the weights do not get updated during forward propagation.

During forward propagation:

- Inputs are passed into the network.
- Weight multiplications take place.
- Biases are added.
- Activation functions are applied.
- Hidden outputs are generated.
- The final prediction is calculated.

The weights remain unchanged throughout these forward computations.

Weight updates take place during backward propagation.

The distinction is:

| Forward propagation         | Backward propagation                           |
| --------------------------- | ---------------------------------------------- |
| Computes the network output | Used to reduce the loss                        |
| Uses existing weights       | Updates weights                                |
| Calculates hidden outputs   | Computes information needed for weight updates |
| Generates \\(\hat{y}\\)     | Helps improve future predictions               |

The instructor postpones the detailed discussion of backward propagation to the next lecture.

## **17. Understanding the Matrix Dimensions Again**

Towards the end, the instructor revisits the matrix dimensions to reinforce how the number of weights is calculated.

This is particularly important because the dimensions of the input, hidden layer, and output determine the dimensions of the weight matrices.

### **17.1 Input dimensions**

There are five input features.

Therefore:

\\[ X_t\in\mathbb{R}^{1\times5} \\]

### **17.2 Input-to-hidden weight dimensions**

There are three hidden neurons.

Therefore:

\\[ W\_{xh}\in\mathbb{R}^{5\times3} \\]

Matrix multiplication:

\\[ (1\times5)(5\times3) \\]

Result:

\\[ 1\times3 \\]

This gives three hidden-layer values.

### **17.3 Recurrent weight dimensions**

There are three hidden neurons.

Therefore:

\\[ W\_{hh}\in\mathbb{R}^{3\times3} \\]

Matrix multiplication:

\\[ (1\times3)(3\times3) \\]

Result:

\\[ 1\times3 \\]

Again, we obtain three hidden-layer values.

### **17.4 Hidden-to-output weight dimensions**

The hidden layer has three neurons, and the output layer has one neuron.

Therefore:

\\[ W\_{hy}\in\mathbb{R}^{3\times1} \\]

Matrix multiplication:

\\[ (1\times3)(3\times1) \\]

Result:

\\[ 1\times1 \\]

This produces one output value.

### **17.5 Complete dimension summary**

| Operation        | First matrix   | Second matrix  | Result         |
| ---------------- | -------------- | -------------- | -------------- |
| Input-to-hidden  | \\(1\times5\\) | \\(5\times3\\) | \\(1\times3\\) |
| Recurrent        | \\(1\times3\\) | \\(3\times3\\) | \\(1\times3\\) |
| Hidden-to-output | \\(1\times3\\) | \\(3\times1\\) | \\(1\times1\\) |

This is the same architecture used throughout the lecture.

## **18. Complete Mathematical Summary of Simple RNN Forward Propagation**

The entire forward propagation process can be summarized using the following equations.

### **Hidden-layer computation**

At the first time step:

\\[ \boxed{O_1=f(X_1W\_{xh}+b_h)} \\]

At the second time step:

\\[ \boxed{O_2=f(X_2W\_{xh}+O_1W\_{hh}+b_h)} \\]

At the third time step:

\\[ \boxed{O_3=f(X_3W\_{xh}+O_2W\_{hh}+b_h)} \\]

### **General hidden-layer equation**

For subsequent time steps:

\\[ \boxed{O_t=f(X_tW\_{xh}+O\_{t-1}W\_{hh}+b_h)} \\]

This generalizes the same computation demonstrated by the instructor.

### **Output-layer computation**

The hidden output is connected to the output layer.

For the single-output architecture considered:

\\[ \boxed{\hat{y}=\sigma(O_tW\_{hy}+b_y)} \\]

Here, sigmoid is used for the binary classification example.

### **Loss computation**

After generating the prediction:

\\[ \boxed{Loss=L(y,\hat{y})} \\]

The loss is then used in backward propagation.

## **19. Complete RNN Architecture – Overall Visualization**

The following diagram combines the major components discussed in the lecture.

\#chatgpt-mermaid-\_r_k8\_{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;fill:rgb(237, 237, 237);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-\_r_k8\_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_k8\_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_k8\_ .error-icon{fill:rgb(48, 48, 48);}#chatgpt-mermaid-\_r_k8\_ .error-text{fill:rgb(237, 237, 237);stroke:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_k8\_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-\_r_k8\_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-\_r_k8\_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-\_r_k8\_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-\_r_k8\_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-\_r_k8\_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-\_r_k8\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_k8\_ .marker.cross{stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_k8\_ svg{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;}#chatgpt-mermaid-\_r_k8\_ p{margin:0;}#chatgpt-mermaid-\_r_k8\_ .label{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_k8\_ .cluster-label text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_k8\_ .cluster-label span{color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_k8\_ .cluster-label span p{background-color:transparent;}#chatgpt-mermaid-\_r_k8\_ .label text,#chatgpt-mermaid-\_r_k8\_ span{fill:rgb(237, 237, 237);color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_k8\_ .node rect,#chatgpt-mermaid-\_r_k8\_ .node circle,#chatgpt-mermaid-\_r_k8\_ .node ellipse,#chatgpt-mermaid-\_r_k8\_ .node polygon,#chatgpt-mermaid-\_r_k8\_ .node path{fill:rgb(9, 23, 44);stroke:rgb(31, 78, 148);stroke-width:1px;}#chatgpt-mermaid-\_r_k8\_ .rough-node .label text,#chatgpt-mermaid-\_r_k8\_ .node .label text,#chatgpt-mermaid-\_r_k8\_ .image-shape .label,#chatgpt-mermaid-\_r_k8\_ .icon-shape .label{text-anchor:middle;}#chatgpt-mermaid-\_r_k8\_ .node .katex path{fill:#000;stroke:#000;stroke-width:1px;}#chatgpt-mermaid-\_r_k8\_ .rough-node .label,#chatgpt-mermaid-\_r_k8\_ .node .label,#chatgpt-mermaid-\_r_k8\_ .image-shape .label,#chatgpt-mermaid-\_r_k8\_ .icon-shape .label{text-align:center;}#chatgpt-mermaid-\_r_k8\_ .node.clickable{cursor:pointer;}#chatgpt-mermaid-\_r_k8\_ .root .anchor path{fill:rgb(175, 175, 175)!important;stroke-width:0;stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_k8\_ .arrowheadPath{fill:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_k8\_ .edgePath .path{stroke:rgb(175, 175, 175);stroke-width:1px;}#chatgpt-mermaid-\_r_k8\_ .flowchart-link{stroke:rgb(175, 175, 175);fill:none;}#chatgpt-mermaid-\_r_k8\_ .edgeLabel{background-color:rgb(0, 0, 0);text-align:center;}#chatgpt-mermaid-\_r_k8\_ .edgeLabel p{background-color:rgb(0, 0, 0);}#chatgpt-mermaid-\_r_k8\_ .edgeLabel rect{opacity:0.5;background-color:rgb(0, 0, 0);fill:rgb(0, 0, 0);}#chatgpt-mermaid-\_r_k8\_ .labelBkg{background-color:rgba(0, 0, 0, 0.5);}#chatgpt-mermaid-\_r_k8\_ .cluster rect{fill:rgb(48, 48, 48);stroke:rgba(255, 255, 255, 0.15);stroke-width:1px;}#chatgpt-mermaid-\_r_k8\_ .cluster text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_k8\_ .cluster span{color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_k8\_ div.mermaidTooltip{position:absolute;text-align:center;max-width:200px;padding:2px;font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:12px;background:rgb(48, 48, 48);border:1px solid rgba(255, 255, 255, 0.15);border-radius:2px;pointer-events:none;z-index:100;}#chatgpt-mermaid-\_r_k8\_ .flowchartTitleText{text-anchor:middle;font-size:18px;fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_k8\_ rect.text{fill:none;stroke-width:0;}#chatgpt-mermaid-\_r_k8\_ .icon-shape,#chatgpt-mermaid-\_r_k8\_ .image-shape{background-color:rgb(0, 0, 0);text-align:center;}#chatgpt-mermaid-\_r_k8\_ .icon-shape p,#chatgpt-mermaid-\_r_k8\_ .image-shape p{background-color:rgb(0, 0, 0);padding:2px;}#chatgpt-mermaid-\_r_k8\_ .icon-shape .label rect,#chatgpt-mermaid-\_r_k8\_ .image-shape .label rect{opacity:0.5;background-color:rgb(0, 0, 0);fill:rgb(0, 0, 0);}#chatgpt-mermaid-\_r_k8\_ .label-icon{display:inline-block;height:1em;overflow:visible;vertical-align:-0.125em;}#chatgpt-mermaid-\_r_k8\_ .node .label-icon path{fill:currentColor;stroke:revert;stroke-width:revert;}#chatgpt-mermaid-\_r_k8\_ .node .neo-node{stroke:rgb(31, 78, 148);}#chatgpt-mermaid-\_r_k8\_ [data-look="neo"].node rect,#chatgpt-mermaid-\_r_k8\_ [data-look="neo"].cluster rect,#chatgpt-mermaid-\_r_k8\_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-\_r_k8\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_k8\_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-\_r_k8\_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-\_r_k8\_-gradient);stroke-width:1px;}#chatgpt-mermaid-\_r_k8\_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_k8\_ [data-look="neo"].node .neo-line path{stroke:rgb(31, 78, 148);filter:none;}#chatgpt-mermaid-\_r_k8\_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-\_r_k8\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_k8\_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-\_r_k8\_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-\_r_k8\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_k8\_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-\_r_k8\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_k8\_ .node text{font-size:14px;font-weight:600;letter-spacing:normal;fill:rgb(153, 206, 255);}#chatgpt-mermaid-\_r_k8\_ .edgeLabels text{font-size:13px;font-weight:600;letter-spacing:-0.08px;fill:rgb(153, 206, 255);}#chatgpt-mermaid-\_r_k8\_ .node tspan[font-weight="normal"],#chatgpt-mermaid-\_r_k8\_ .edgeLabels tspan[font-weight="normal"]{font-weight:600;}#chatgpt-mermaid-\_r_k8\_ .edgeLabel .label rect{opacity:1;rx:13px;ry:13px;fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-width:1px;}#chatgpt-mermaid-\_r_k8\_ .node rect,#chatgpt-mermaid-\_r_k8\_ .node circle,#chatgpt-mermaid-\_r_k8\_ .node ellipse,#chatgpt-mermaid-\_r_k8\_ .node polygon,#chatgpt-mermaid-\_r_k8\_ .node path{fill:rgb(0, 40, 77);stroke:rgba(255, 255, 255, 0.1);stroke-width:1px;}#chatgpt-mermaid-\_r_k8\_ .node rect{rx:16px;ry:16px;}#chatgpt-mermaid-\_r_k8\_ .mermaid-decision .label-container{fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-dasharray:2,2;}#chatgpt-mermaid-\_r_k8\_ .edgePaths .flowchart-link{stroke:rgb(175, 175, 175);stroke-width:1px;stroke-linecap:round;stroke-linejoin:round;}#chatgpt-mermaid-\_r_k8\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_k8\_ :root{--mermaid-font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";}Text: The food is goodIdentify vocabularyOne-Hot EncodingFive-dimensional input vectorsInput at t = 1Hidden Layer: 3 NeuronsO1Recurrent ConnectionInput at t = 2Hidden Layer: 3 NeuronsO2Recurrent ConnectionInput at t = 3Hidden Layer: 3 NeuronsO3Output LayerSigmoid ActivationPrediction: y_hatCalculate LossBackward Propagation

## **20. Important Points to Remember**

1. The lecture discusses forward propagation in Simple RNN architecture.
2. The example sentence is `The food is good`.
3. The instructor considers five unique vocabulary words: `the`, `food`, `good`, `bad`, and `not`.
4. The word `is` is excluded because it is considered a stop word.
5. One-Hot Encoding is used to convert words into numerical vectors.
6. Since there are five unique words, each word is represented by a five-dimensional vector.
7. The RNN processes one word at a time.
8. The input layer has five input features.
9. The hidden layer contains three neurons.
10. Each input feature is connected to all three hidden neurons.
11. The feedback loop passes previous hidden-layer information to the next time step.
12. This allows the RNN to maintain context from previously processed words.
13. The input-to-hidden weight matrix has dimensions \\(5\times3\\).
14. The recurrent weight matrix has dimensions \\(3\times3\\).
15. The hidden-to-output weight matrix has dimensions \\(3\times1\\).
16. The total number of weights is 27.
17. There are three hidden-layer biases and one output-layer bias.
18. The total number of trainable parameters is 31.
19. During forward propagation, the current input and previous hidden output are combined.
20. The activation function is applied after adding the bias.
21. The same weights are used across the different time steps during forward propagation.
22. Weights are not updated during forward propagation.
23. Sigmoid is used for the binary classification example.
24. Softmax is mentioned for multiclass classification.
25. The final prediction is represented by \\(\hat{y}\\).
26. The prediction and actual target are used to calculate the loss.
27. Backward propagation is responsible for reducing the loss and updating the weights, and will be covered in the next lecture.

## **21. Final Takeaway**

The central concept of this lecture is that a Simple RNN processes sequential data one word at a time while carrying information from previous time steps through its feedback connections.

For the sentence:

**"The food is good."**

The instructor demonstrates the following process:

- First, identify the vocabulary.
- Convert the words into five-dimensional One-Hot Encoded vectors.
- Pass one word at a time into the RNN.
- Multiply the current input by the input-to-hidden weights.
- Multiply the previous hidden output by the recurrent weights.
- Add both contributions and the bias.
- Apply the activation function.
- Pass the resulting information to the next time step.
- Generate the final classification prediction.
- Calculate the loss using the actual and predicted outputs.

The most important mathematical expression describing the hidden-layer computation is:

\\[ \boxed{O_t=f(X_tW\_{xh}+O\_{t-1}W\_{hh}+b_h)} \\]

This equation captures the main idea of Simple RNN forward propagation: **the current hidden-layer output depends on both the current input and the information carried from the previous time step.**

The next lecture will continue with backward propagation in Simple RNN.