# Does Stable Diffusion use CLIP text encoder correctly?

One fundamental question about Stable Diffusion from my first experience is about the correctness of the usage of the CLIP text encoder.

The CLIP text encoder is a GPT-2 based decoder-only transformer as explained in "[Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/pdf/2103.00020.pdf)". When we usually use a decoder-only transformer as a text encoder, we don't use the entire last hidden layer state as text embeddings, but take only the state at the EOT token.

However, Stable Diffusion apparently uses the whole state as text embeddings.

In [CLIPTextTransformer](https://github.com/huggingface/transformers/blob/61d3928bfb3029bceb5be3e68ca3d4bf8456758f/src/transformers/models/clip/modeling_clip.py#L741), both the whole state (= last_hidden_state) and the state at EOT (= pooled_output) are returned.

```python
        last_hidden_state = encoder_outputs[0]
        last_hidden_state = self.final_layer_norm(last_hidden_state)

        # text_embeds.shape = [batch_size, sequence_length, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        # casting to torch.int for onnx compatibility: argmax doesn't support int64 inputs with opset 14
        pooled_output = last_hidden_state[
            torch.arange(last_hidden_state.shape[0], device=input_ids.device), input_ids.to(torch.int).argmax(dim=-1)
        ]

        if not return_dict:
            return (last_hidden_state, pooled_output) + encoder_outputs[1:]
```

But in [StableDiffusionPipeline](https://github.com/huggingface/diffusers/blob/6b02323a602a66841729c3a5d60844b24aa81ff2/src/diffusers/pipelines/stable_diffusion/pipeline_stable_diffusion.py#L299), only the whole state is taken and the state at EOT is discarded.

```python
        text_embeddings = self.text_encoder(
            text_input_ids.to(device),
            attention_mask=attention_mask,
        )
        text_embeddings = text_embeddings[0]
```

On the other hand, the [original CLIP](https://github.com/openai/CLIP/blob/d50d76daa670286dd6cacf3bcd80b5e4823fc8e1/clip/model.py#L354) takes the state at EOT as a return value of encode_text() correctly. So, the usage in Stable Diffusion is different from the original CLIP implementation.

```python
        x = self.ln_final(x).type(self.dtype)

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)] @ self.text_projection

        return x
```

What is worse, [Long Prompt Weighting Stable Diffusion](https://github.com/huggingface/diffusers/blob/6b02323a602a66841729c3a5d60844b24aa81ff2/examples/community/lpw_stable_diffusion.py#L364) even dare to mutiply weight vector to the entire last hidden state without considering the fact that the last hidden state contains info from all the preceding tokens, not only the token at the position.

```python
        previous_mean = text_embeddings.float().mean(axis=[-2, -1]).to(text_embeddings.dtype)
        text_embeddings *= prompt_weights.unsqueeze(-1)
        current_mean = text_embeddings.float().mean(axis=[-2, -1]).to(text_embeddings.dtype)
        text_embeddings *= (previous_mean / current_mean).unsqueeze(-1).unsqueeze(-1)
```

Have anyone in Stable Diffusion ever realized the problem and tried to fix the usage of the CLIP text encoder? Or do they do this intentionally for some unknown reasons?