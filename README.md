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