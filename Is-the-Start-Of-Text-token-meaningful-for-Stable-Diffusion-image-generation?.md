# Note: This article is not finished yet.

Please wait...

# Abstract

The Start-Of-Text token is usually considered to be just a placeholder in the text embeddings in Stable Diffusion image generation, and the text model always generates the same embedding vector no matter what the input text is. However, I recently found that manually changing the content of the vector in the negative prompt significantly improves the generated image quality.

# Background

## Text model and text embeddings

Stable Diffusion image generation uses the [CLIP text model](https://openai.com/blog/clip/) to encode prompts and negative prompts into text embeddings.
The model first tokenize the input text into tokens that start from the Start-Of-Text token, and then generates a list of embedding vectors whose number is the same as the number of the tokens.

| Figure 1. Prompt, tokens, and text embeddings |
|-|
|<img src="https://user-images.githubusercontent.com/118838049/217687005-99cd7067-bdc8-48d5-88d1-3837fde1c3ad.png" width=640px>|

Stable Diffusion uses the entire list of vectors as its input instead of a pooled vector, i.e., a vector whose index in the embedding vector list is the index of the End-Of-Text token in the input token list. That means that the text embeddings fed into Stable Diffusion image generation contain the embedding vector for Start-Of-Text whose value is always the same.

In usual settings of machine learning techniques, a feature that always has the same value is meaningless and better to be removed from the model. But it remains unclear if the embedding vector for Start-Of-Token is really meaningless for Stable Diffusion image generation.

## CFG (Context-free guidance) and negative prompts

Negative prompts are widely used technique in practical applications of Stable Diffusion, but not a standard usage of the diffusion model as far as I know.

## Environment

In the experiments I conducted in this article, I used the following environment.

* Tool/library: Custom script based on [Diffusers v0.12](https://github.com/huggingface/diffusers/releases/tag/v0.12.0)
* Machine: Google Colab
* Model: [Anything v3.0](https://huggingface.co/Linaqruf/anything-v3.0/tree/main)
* Random seed: Fixed (1334630829)

# Experiment #1 - feeding a zero tensor as text embeddings

First, I replaced the text embedding tensor by a zero tensor, a tensor whose elements are all zeros, and compared a generated image