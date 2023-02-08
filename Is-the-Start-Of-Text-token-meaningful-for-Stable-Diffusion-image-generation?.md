# Note: This article is not finished yet.

Please wait...

# Abstract

The Start-Of-Text token is usually considered to be just a placeholder in the text embeddings in Stable Diffusion image generation, and the text model always generates the same embedding vector no matter what the input text is. However, I recently found that manually changing the content of the vector in the negative prompt significantly improves the generated image quality.

# Background

Stable Diffusion image generation uses the [CLIP text model](https://openai.com/blog/clip/) to encode prompts and negative prompts into text embeddings.
The CLIP text model generates a list of embedding vectors whose number is the same as the number of input tokens starting from the Start-Of-Text token.

| Figure 1. Prompt, tokens, and text embeddings |
|-|
|<img src="https://user-images.githubusercontent.com/118838049/217575667-994d0352-f9f8-4038-a6bf-d81b67e83726.png" width=640px>|


Stable Diffusion uses the entire list of vectors as its input instead of a pooled vector, i.e., a vector whose position in the embedding vector list is the position of the End-Of-Text token in the input token list. That means that the text embedding input to Stable Diffusion image generation contains the embedding vector for Start-Of-Text whose value is always the same.

In usual settings of machine learning techniques, a feature that always has the same value is meaningless and better to be removed from the model. But is the embedding vector for Start-Of-Token really meaningless too?
