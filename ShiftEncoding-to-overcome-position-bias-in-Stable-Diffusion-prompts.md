# TLDR

ShiftEncoding is a newly proposed way of processing prompts in Stable Diffusion to enable the following functionalities.
* Eliminating position bias
* Dealing with long prompts
* Emphasizing words/phrases

This feature is fully supported by [Unstable Diffusion v2.0](https://github.com/nanashi161382/unstable_diffusion/tree/v2.0) or later.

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

The CLIP text encoder in Stable Diffusion only accepts up to 77 tokens including SOT and EOT tokens. So effectively the prompt is limited to only 75 words or even less because CLIP uses BPE (sub-word tokenization).

[Long Prompt Weighting Stable Diffusion](https://github.com/huggingface/diffusers/tree/main/examples/community#long-prompt-weighting-stable-diffusion) is there to offers a way to cope with this limitation, but it is still affected by the position bias problem, or even worse because it splits a long prompt in the middle and encodes them as separate prompts if the original prompt is longer than the limit.

There is another notable merit in this custom pipeline that provides an interesting new feature to Stable Diffusion; i.e., weighting. But, again, this custom pipeline's implementation is just to multiply the embeddings of corresponding tokens with the given weights regardless of the fact that the embedding vector should contain info from all the preceding tokens, not only the token at the position.

So it is good if we have a way to support long prompts and weighting in a position neutral way.

# Approach to position bias and long prompts

The basic idea here is to average embeddings of prompts with the same words but in different orders (that I call as "parallel prompts" from now on). In the example above, we will get less position biased embedding by taking average of the two prompts: "black dog, white cat, blue sky and mountain, near a big tree" and "blue sky and mountain, near a big tree, black dog, white cat."

However, the way of talking the average of the example above is ad-hoc, so we'd like to have a more systematic way to average embeddings. The key concept here consists of three points: shifting, reversing and rotating.

## Shifting

Shifting is the most fundamental idea to generate parallel prompts systematically although this doesn't work well alone and is necessary to be combined with reversing and/or rotating explained later.

First, a prompt is given as a comma separated text, such as "black dog, white cat, blue sky and mountain, near a big tree." For the convenience of explanation, I will use "A, B, C" as an example prompt for the entire document.

The prompt is split with comma and all the leading and trailing spaces of each chunk are removed: e.g., "A, B, C" => ["A", "B", "C"].

Then, the list is "shifted" and joined with spaces to give parallel prompts as follows.
* ["A", "B", "C"] => "A B C"
* ["B", "C"] => "B C"
* ["C"] => "C"

For the example of "black dog, white cat, blue sky and mountain, near a big tree," the shift operation is done like this.
* ["black dog", "white cat", "blue sky and mountain", "near a big tree"] => "black dog white cat blue sky and mountain near a big tree"
* ["white cat", "blue sky and mountain", "near a big tree"] => "white cat blue sky and mountain near a big tree"
* ["blue sky and mountain", "near a big tree"] => "blue sky and mountain near a big tree"
* ["near a big tree"] => "near a big tree"

Finally, we compute embedding for each parallel prompt and average over all the embeddings to generate a final single embedding to be used for a image generation task.

This operation completely works well with long prompts if we just allow truncation for parallel prompts longer than 77 tokens because all the tokens will eventually be included in the final embedding unless the comma-separated chunks are longer than 77 tokens.

However, it has a clear drawback that not every token is treated equally. Tokens at the start appear less while tokens at the end appear more. To cope with it, this should be used in combination with reversing and/or rotating that are explained in the next subsections.

## Reversing

Reversing is a simple solution to the drawback of shifting described above. The key idea is to "reverse" the original prompt when generating parallel prompts.

For the "A, B, C" example, the parallel prompt generation goes as follows.
* ["A", "B", "C"] => "A B C"
* ["B", "C"] => "B C"
* ["C"] => "C"
* ["C", "B", "A"] => "C B A"
* ["B", "A"] => "B A"
* ["A"] => "A"

The "reversing" is done between ["A", "B", "C"] and ["C", "B", "A"].

## Rotating

Rotating is another simple solution to the drawback of shifting described above. The key idea is to "rotate" the comma-separated chunks when shifting.

For the "A, B, C" example, the parallel prompt generation goes as follows.
* ["A", "B", "C"] => "A B C"
* ["B", "C", "A"] => "B C A"
* ["C", "A", "B"] => "C A B"

## Combine reversing and rotating

Reversing and rotating can be applied simultaneously, and it probably makes more sense to use the two together rather than separately.

For the "A, B, C" example, the parallel prompt generation goes as follows.
* ["A", "B", "C"] => "A B C"
* ["B", "C", "A"] => "B C A"
* ["C", "A", "B"] => "C A B"
* ["C", "B", "A"] => "C B A"
* ["B", "A", "C"] => "B A C"
* ["A", "C", "B"] => "A C B"

The computation cost of the operation is O(N) for N = the number of comma-separated chunks in a prompt.

Here is the example of a generated image with shifting-reversing-rotating for the example prompt "black dog, white cat, blue sky and mountain, near a big tree."

| Shifting, reversing and rotating are applied together. |
|---|
| ![dog_mount_3_9023478](https://user-images.githubusercontent.com/118838049/205325251-7515f651-5625-4d60-85af-fdf2a0b02102.png) |

# Approach to emphasizing words/phrases

How to emphasize certain words/phrases in prompts is an important topic. Weighting in [Long Prompt Weighting Stable Diffusion](https://github.com/huggingface/diffusers/tree/main/examples/community#long-prompt-weighting-stable-diffusion) is one such way that is widely accepted in the Stable Diffusion community. But we aren't necessarily restricted to it.

Here I am proposing three methods.
* Weighting
* Repeating
* Anchoring

## Weighting

Embedding for text in Stable Diffusion is a list of number lists. Each number list corresponds to each token in a prompt, and is considered to represent the meaning of the token. In reality, because of the reason described in "[Does Stable Diffusion use CLIP text encoder correctly?](https://github.com/nanashi161382/unstable_diffusion/wiki/Does-Stable-Diffusion-use-CLIP-text-encoder-correctly%3F)," the number list does not exclusively represent the corresponding token, but it is still considered to be mostly true.

Weighting is a technique to apply weights to the number lists to focus on higher weighted words/phrases. When we use weighting with shifting, the weights should also be shifted along with the prompt.

For the "A, B, C" example, if "B" is emphasized, shifting generates the following parallel prompts (bold part is emphasized):
* "A **B** C"
* "**B** C A"
* "C A **B**"
* "C **B** A"
* "**B** A C"
* "A C **B**"

Here are examples of "black dog, white cat, blue sky and mountain, near a big tree" with applying weighting to "black dog."

| weight = 1.5 | weight = 2.5 |
|---|---|
| ![dog_mount_7_9023478](https://user-images.githubusercontent.com/118838049/204831906-65d2e5f2-60b2-4ba3-9547-306cdaabf60c.png) | ![dog_mount_1_9023478](https://user-images.githubusercontent.com/118838049/204832042-27938ac2-26f9-46de-b0ce-89da445c3268.png) |

## Repeating

Repeating is another simple technique to emphasize part of a prompt. We can just repeat the same words/phrases multiple times when we want to emphasize them.

For the "A, B, C" example, if "B" is emphasized, the prompt becomes "A B B C" first and the modified prompt is fed into shifting.

Here are examples of "black dog, white cat, blue sky and mountain, near a big tree" with applying repeating to "black dog."

| repeat = 2 | repeat = 3 |
|---|---|
| ![dog_mount_5_9023478](https://user-images.githubusercontent.com/118838049/204832643-e1c1fa01-2866-4905-98c6-60df7c607861.png) | ![dog_mount_6_9023478](https://user-images.githubusercontent.com/118838049/204832724-9ecaf268-e545-488c-980e-6810fea87337.png) |

## Anchoring

Anchoring is a special technique only available when we use shifting. It is to keep the position of anchored words/phrases at the initial position during shifting. This is especially meaningful when the anchored words/phrases are at the start of a prompt because as you can see in the example in the "Background" section, words/phrases at the start of a prompt tend to appear strongly in the generated image.

For the "A, B, C, D" example, if "A" is emphasized, shifting generates the following parallel prompts:
* "A B C D"
* "A C D B"
* "A D B C"
* "A D C B"
* "A C B D"
* "A B D C"


Here are examples of "black dog, white cat, blue sky and mountain, near a big tree" with applying anchoring to first phrases.

| anchor "black dog" | anchor "black dog" and "white cat" |
|---|---|
| ![dog_mount_1_9023478](https://user-images.githubusercontent.com/118838049/204843237-3a4e00f6-d07c-4d8b-a189-5e5e1cee4c11.png) | ![dog_mount_2_9023478](https://user-images.githubusercontent.com/118838049/204843291-bb74bd6a-5f1b-487c-9aa2-430f84bee20d.png) |

# Prompt syntax

To make the new encoding easy to use, a simple and intuitive syntax is desirable. Here is my proposal.
* A prompt can be separated by "," into chunks.
  * Leading and trailing spaces (including new lines) in each chunk are removed.
  * Empty chunks are ignored.
* A chunk can be annotated by a weight and/or a repeat
  * ":" and a following number indicates a weight. Example: ":1.5"
  * "*" and a following number indicates a repeat. Example: "*2"
* The anchored part and the unanchored part are separated by ">>>".
  * Surrounding commas around ">>>" are ignored.
  * Entire prompt is unanchored if ">>>" is not included or at the start.
  * Entire prompt is anchored if ">>>" is at the end.

Here are valid examples.
* black dog, white cat, blue sky and mountain, near a big tree
* black dog, white cat **:1.5**, blue sky and mountain, near a big tree
* black dog, white cat ***2**, blue sky and mountain, near a big tree
* black dog, white cat **:1.5** ***2**, blue sky and mountain, near a big tree
* black dog, white cat **>>>** blue sky and mountain, near a big tree
* black dog, white cat, blue sky and mountain, near a big tree **>>>**
* black dog, white cat, **>>>**, blue sky and mountain, near a big tree
* black dog **:1.5**, white cat ***2**, **>>>** blue sky and mountain **:3** ***2**, near a big tree
* black dog **:1.5**,  
  white cat ***2**,  
  **>>>**  
  blue sky and mountain **:3** ***2**,  
  near a big tree,

# Future work

## Considering effect on embedding from preceding tokens

Because of the reason described in "[Does Stable Diffusion use CLIP text encoder correctly?](https://github.com/nanashi161382/unstable_diffusion/wiki/Does-Stable-Diffusion-use-CLIP-text-encoder-correctly%3F)," embedding at a certain position is affected by preceding tokens. With shifting and reversing, the effect is cancelled to some extent, but we still expect to see some effect remaining, such as in applying weighting. For example, if we remove all embeddings except the embedding at the EOT token (which is considered not associated with any words in a prompt), it still generates a meaningful image that emphasizes on the words appearing towards the end of the prompt. (See the examples below)

One idea to this is that in weighting, we may want to compute a convolution of weights by a certain vector, such as [0.7, 0.23, 0.07], that represents how much a token affects on embeddings for later tokens.

Still, there are no definitive results from any attempts to deal with the issue except for shifting and reversing yet.

| Only with the EOT embedding | Only with the EOT embedding |
|---|---|
| "black dog, white cat, **blue sky and mountain, near a big tree**" | "blue sky and mountain, near a big tree, **black dog, white cat**" |
| ![dog_mount_10_9023478](https://user-images.githubusercontent.com/118838049/205055195-c56d07c5-b269-4c21-b93f-5ddb7baa205b.png) | ![dog_mount_13_9023478](https://user-images.githubusercontent.com/118838049/205054499-5aa51dd3-8216-4eda-ae3e-3a5eaaf2d47f.png) |

## Stability against subtle changes on prompts

The image generation is very sensitive to subtle changes on prompts. Here are some of such examples both for the normal encoding and the new shift encoding.

| Normal encoding with commas | Normal encoding without commas |
|---|---|
| "black dog, white cat, blue sky and mountain, near a big tree" | "black dog white cat blue sky and mountain near a big tree" |
| ![dog_mount_9_9023478](https://user-images.githubusercontent.com/118838049/204559648-780049cb-db92-43c7-9cd8-2c80418391d1.png) | ![dog_mount_4_9023478](https://user-images.githubusercontent.com/118838049/204945101-7565f50f-dcaa-4928-b3b5-5e241b6645da.png) |

| Shift encoding with weight = 2.4 | Shift encoding with weight = 2.5 |
|---|---|
| "black dog :2.4, white cat, blue sky and mountain, near a big tree" | "black dog :2.5, white cat, blue sky and mountain, near a big tree" |
| ![dog_mount_4_9023478](https://user-images.githubusercontent.com/118838049/204946031-9f63be90-db93-4374-b9bb-c8db6c5b2df7.png) | ![dog_mount_1_9023478](https://user-images.githubusercontent.com/118838049/204832042-27938ac2-26f9-46de-b0ce-89da445c3268.png) |

The new shift encoding is expected to mitigate some of such sensitivities such as against ordering and commas, but not all of them. Stability against prompt changes is still remaining as a big issue.