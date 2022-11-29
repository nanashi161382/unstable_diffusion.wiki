# TLDR

ShiftEncoding is a newly proposed way of processing prompts in Stable Diffusion to enable the following functionalities.
* Eliminating position bias
* Long prompts
* Weighting

# Background

## Position bias

As I pointed out in "[Does Stable Diffusion use CLIP text encoder correctly?](https://github.com/nanashi161382/unstable_diffusion/wiki/Does-Stable-Diffusion-use-CLIP-text-encoder-correctly%3F)," the way how Stable Diffusion uses the CLIP text encoder isn't a standard way. This especially results in a problem of position bias in prompts.

For example, I compared the two prompts that are the same except for the order of phrases below.
1. black dog, white cat, blue sky and mountain, near a big tree
1. blue sky and mountain, near a big tree, black dog, white cat

These prompts generated the following images. They show that words at the start of a prompt affect more than those at the end of the prompt.

| black dog, white cat, blue sky and mountain, near a big tree | blue sky and mountain, near a big tree, black dog, white cat |
|---|---|
| ![dog_mount_9_9023478](https://user-images.githubusercontent.com/118838049/204559648-780049cb-db92-43c7-9cd8-2c80418391d1.png) | ![dog_mount_12_9023478](https://user-images.githubusercontent.com/118838049/204559751-a61af4bc-0487-4247-bc14-06440b8298f6.png) |

## Max length & weighting

The CLIP text encoder in Stable Diffusion only accepts up to 77 tokens including SOT and EOT tokens. So effectively the prompt is limited to only less than 75 words at most because CLIP uses BPE (sub-word tokenization).

[Long Prompt Weighting Stable Diffusion](https://github.com/huggingface/diffusers/tree/main/examples/community#long-prompt-weighting-stable-diffusion) is there to offers a way to cope with this limitation, but it is still affected by the position bias problem, or even worse because it splits a long prompt in the middle and encodes them as separate prompts if it is longer than the limit.

Another merit of this custom pipeline is to offer an interesting new feature to Stable Diffusion; i.e., weighting. But, again, the custom pipeline's implementation is just to multiply the weights of corresponding tokens regardless of the fact that the embedding vector should contain info from all the preceding tokens, not only the token at the position.

So it is good if we have a way to support long prompts and weighting in a position neutral way.

# Approach

The basic idea here is to average embeddings of prompts with the same words but in different orders (namely, parallel prompts). In the example above, we will get less position biased embedding by taking average of the two prompts: "black dog, white cat, blue sky and mountain, near a big tree" and "blue sky and mountain, near a big tree, black dog, white cat."

However, the example above is ad-hoc, so we'd like to have more systematic way to average embeddings. The key concepts are three points: shifting, reversing and rotating.

## Shifting

Shifting is the most fundamental idea to generate parallel prompts systematically.

## Reversing

## Rotating
