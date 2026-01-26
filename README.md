# learning-deep-learning
Documenting my journey of learning deep learning

1. [Let's build GPT: from scratch, in code, spelled out.](https://www.youtube.com/watch?v=kCc8FmEb1nY) **Andrej Karpathy**

**Key takeaways:**
- how encoding/decoding works, allowing a computer to understand strings/characters by representing them as sequences of integers, using a basic example of one integer representing one character
- different tokenizers used (like SentencePiece by Google or Tiktoken by OpenAI) and the tradeoff between "cookbook" size and sequence length
- how random positions are generated to extract a chunk/block from for training, and aside from *block_size*, having a *batch* dimension as well
- n-gram language models, referenced [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/3.pdf) **Daniel Jurafsky & James H. Martin** for intuition and the math behind it (conditional probabilities and Markov assumptions)
- usage of lower triangular matrices for self-attention that is much more efficient than for loops
- the existence of positonal embeddings to provide more context on order in which words appear
- every single token having query and key vectors, and the affinity between tokens being a dot product between the query and all the keys of all other tokens
- mental model for attention is that it is a communication mechanism. visualize it as a number of nodes in a directed graph where every node has a vector of information, and it aggregates information via a weighted sum from all the nodes that point to it
- restriction of never "talking" to future tokens is not used in the general case i.e. sentiment analysis or in encoder blocks
- self-attention is where key, query, and values come from the same source, whereas attention is where queries come from one source, keys and values from a separate source
- mathematical formula of attention requiring division by square root of head size to ensure there is diffusion in the input to softmax to prevent One Hot vectors
- multi-headed attention allowing for tokens to "talk" more to each other where multiple independent channels allow for the gathering of much more data
- interspersing communication through self-attention and computation through feedforward, where feedforward is the process of "thinking on" what is learned from other tokens
- feedforward layers lead to deep neural networks which results in optimization problems, in which skip corrections can be implemented
- dropouts, that is preventing some tokens from communicating, should be used when we scale up the model to prevent overfitting

Still need to work on understanding the logic behind the loss functions of cross-entropy, negative log-likelihood, MLE, what feedforward layers exactly are

2. [Building a Vision Transformer Model from Scratch with PyTorch](https://www.youtube.com/watch?v=7o1jpvapaT0) **freeCodeCamp**

**Key takeaways:**
- a similar encoder block is used in vision transformers, but it is an encoder-only architecture (at least for classification purposes)
- we first segment an image into small, fixed-size patches (this is the equivalent of tokenization in NLP)
- then flatten patches into a 1d vector using a linear projection layer, before using an embedding layer to map vectors into high-dimensional, dense vectors
- we add positional embeddings to add location information (like in NLP too)
- add CLS token, which is a special, learnable token/vector that represents the whole image, and that is also the ouput which we use for classification later on
- use similar multi-head attention, add & norm, and feedforward in the transformer encoder layers
- a classification head, typically multi-layer perceptron, to go from a list of logits for each class to classify them into the predefined classes and choose the highest as the classification
- we normalize images because it allows for:
    - faster convergence: gradients more balanced, allowing larger learning rate
    - numerical stability: prevents extreme values that cause overflow/underflow
    - better optimization: most optimizers (AdamW, SGD) work better with normalized input
- an epoch is one complete pass through the entire training dataset, with multiple epochs because the model needs to see the data multiple times to learn patterns
- we use batches because it allows for more frequent gradient updates (50000 images at once = 1 update per epoch vs 50000/128 = 391 updates per epoch) but too many epochs can lead to overfitting, and memory efficiency
- we use a kernel size and stride (same intuition as in CNNs) without any overlap
- *nn.Parameter* defines learnable parameters, ensuring they are tracked by models and updated during training
- embedding dimension is the size of the vector that represents each patch after it's been transformed into a numerical representation, using a Conv2d layer to project it into the embedding space (e.g. each patch becoming a 256-dimension vector), so the model learns what information to encode in these 256 numbers
- multi-layer perceptron is, at minimum, a 2-layer feedforward network used inside each transformer block, main goal being to model complex, non-linear relationship between inputs and outputs
- expansion through fully connected layer gives more capacity to learn complex patterns
- we use cross entropy loss since this is a multiclass classification problem, where the optimizer updates model parameters to minimize loss
- we can use data augmentation techniques to improve the model's accuracy, like random crop to learn more from focused areas, random horizontal flip, color jitter to randomly change brightness, contrast, saturation, hue