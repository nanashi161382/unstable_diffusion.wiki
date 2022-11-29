# TLDR

ShiftEncoding is a newly proposed way of processing prompts in Stable Diffusion to enable the following features.
* Eliminating position bias
* Long prompts
* Weighting

# Background

As I pointed out in "[Does Stable Diffusion use CLIP text encoder correctly?](https://github.com/nanashi161382/unstable_diffusion/wiki/Does-Stable-Diffusion-use-CLIP-text-encoder-correctly%3F)," the way to use CLIP text encoder in Stable Diffusion isn't a standard way. This especially results in a problem of position bias in prompts.

For example, I compared the two prompts that are the same except for the order of phrases below.
1. black dog, white cat, blue sky and mountain, near a big tree
1. blue sky and mountain, near a big tree, black dog, white cat

These prompts generated the following images. They show that phrases at the start of a prompt affect more than those at the end of the prompt.

| black dog, white cat, blue sky and mountain, near a big tree | blue sky and mountain, near a big tree, black dog, white cat |
|---|---|
| ![dog_mount_9_9023478](https://user-images.githubusercontent.com/118838049/204559648-780049cb-db92-43c7-9cd8-2c80418391d1.png) | ![dog_mount_12_9023478](https://user-images.githubusercontent.com/118838049/204559751-a61af4bc-0487-4247-bc14-06440b8298f6.png) |
