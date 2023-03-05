# TLDR

In this article, I propose an idea for pre-training a diffusion model, such as [Stable Diffusion](https://github.com/Stability-AI/stablediffusion), using only images without the need for a large number of text-image pairs. This can be achieved by leveraging the ability of the CLIP model that maps texts and images to the same embedding space.

# Background

Diffusion models use various types of inputs as conditioning factors to control image generation, and typically rely on textual representations of target images. To train this behavior, we need to prepare large amount of text-image pairs for training. However, acquiring such a large amount of pairs can be a difficult or impossible task.

The [CLIP](https://openai.com/research/clip) (Contrastive Language-Image Pre-Training) model bridges text embeddings and image embeddings, enabling them to be treated in a uniform way by mapping them into the same embedding space. This means that CLIP produces embeddings that can treat texts and images without distinction.

# Use CLIP embeddings for diffusion model conditioning

The CLIP text encoder is a popular choice for obtaining text embeddings for diffusion model conditioning.

However, it is also possible to use the CLIP image encoder to obtain conditioning embeddings for training which are in the same embedding space as the CLIP text embeddings.

This allows us to avoid preparing textual representation for images in the training set while keeping ability to use textual representation to control the image generation thanks to the nature of CLIP model.

The conceptual procedure of pre-training is as follows:

1. collect a large number of images
1. generate embeddings of the images by the CLIP image encoder
1. pre-train a diffusion model for the pairs of images and image embeddings
1. fine-tune the diffusion model for smaller amount of pairs of images and texts using the CLIP text encoder

# Problem in Stable Diffusion

However, it should be noted that this approach cannot be directly applied to Stable Diffusion since it relies on the last hidden layer variables rather than the output of the CLIP text encoder, which are not mapped to the same embedding space as the output of the CLIP image encoder.

# Further discussion

This idea may be able to be applied to fine tuning as well, but I don't discuss the application closely and leave it for further discussion.