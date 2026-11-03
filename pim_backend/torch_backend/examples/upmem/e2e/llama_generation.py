"""Greedy generation of one Llama-family request: a prefill of the prompt, then decode steps.

The prompt length is fixed when the layers are built (generation_layers), PROMPT_TOKENS by
default. The prefill layers return the INT8 key and value of the prompt positions with one
scale per (head, position); after each prefill layer the host writes them into that layer's
cache, [kv_heads, capacity, head_dim] (the scales [kv_heads, capacity]), the layout the AiMX
decode layer uses too. kv_plan gives the capacity and the tail of the target's cache rule
(design/KVCache_Common.md §5). Each decode step feeds the last token at the next
position through the decode layers, which read the cache and return the new key and value
with their scales; the host writes them at that position after the step. Positions are
token positions: each PIM target places them on its units in its own layout.
store(layer, cache, start, stop) is told which positions to send: on PIM it sends them to
the device cache the decode layers read in place (decode_kv_inputs), on the CPU it does
nothing. As on AiMX (examples/aimx/llama_decode.py), the device holds positions
[0, flushed): after each prefill layer the prompt positions up to a multiple of tail are
stored, and the positions [flushed, position), at most tail - 1, are the tail that the
decode layers read from the host cache on the CPU. When the tail reaches tail positions
they are stored together. The scales stay on the host.
run_prefill and run_decode chain the layers of a phase, so a PIMSession phase and the
CPU layers go through the same loop.
"""

import time

import torch
from triton.backends.pim.residency import KEY, VALUE

from torch_backend._autotuner import target_model
from e2e.llama_workloads import LlamaDecodeLayer, LlamaPrefillLayer, quantize_rows


PROMPT_TOKENS = 1024


def kv_plan(spec, config, prompt_tokens, new_tokens):
    """(tail, capacity) of the target's key/value cache rule: the host keeps at most tail - 1
    positions, and the capacity is prompt + new tokens raised to the target's capacity unit.
    A cache kernel instance is one query head (design/KVCache_Common.md §5)."""
    model = target_model(spec)
    heads = config.num_attention_heads
    unit = model.kv_capacity_unit(heads)
    capacity = (prompt_tokens + new_tokens + unit - 1) // unit * unit
    return model.kv_flush_positions(heads), capacity


class GenerationPrefillLayer(LlamaPrefillLayer):
    def forward(self, hidden, cache):
        hidden, key, value = super().forward(hidden)
        # decode가 읽는 cache: prefill attention이 쓴 양자화 값 [kv_heads, prompt, head_dim]과
        # scale [kv_heads, prompt]
        key, key_scale = quantize_rows(key[0])
        value, value_scale = quantize_rows(value[0])
        return hidden, cache + ((key, key_scale[..., 0], value, value_scale[..., 0]),)


def generation_layers(model, kv, prompt_tokens):
    """Prefill layers for a prompt of prompt_tokens and decode layers of every checkpoint layer;
    a decode layer shares its weights."""
    config = model.config
    example = torch.zeros((1, prompt_tokens, config.hidden_size), dtype=torch.float32)
    cosine, sine = model.model.rotary_emb(example, position_ids=torch.arange(prompt_tokens).unsqueeze(0))
    causal_mask = torch.full(
        (prompt_tokens, prompt_tokens), torch.finfo(torch.float32).min, dtype=torch.float32,
    ).triu(1)
    prefill = [GenerationPrefillLayer(layer, config, cosine, sine, causal_mask, kv).eval()
               for layer in model.model.layers]
    decode = [LlamaDecodeLayer(layer, index).eval() for index, layer in enumerate(prefill)]
    return prefill, decode


def empty_caches(config, capacity):
    """Per layer: INT8 key [kv_heads, capacity, head_dim], its scale [kv_heads, capacity], INT8 value, its scale."""
    shape = (config.num_key_value_heads, capacity, config.head_dim)
    scale_shape = (config.num_key_value_heads, capacity)
    return tuple((torch.zeros(shape, dtype=torch.int8), torch.zeros(scale_shape, dtype=torch.float32),
                  torch.zeros(shape, dtype=torch.int8), torch.zeros(scale_shape, dtype=torch.float32))
                 for _ in range(config.num_hidden_layers))


def decode_inputs(model, hidden, position, flushed, caches, tail_positions):
    """First decode layer inputs for the token at position: the device holds [0, flushed),
    the tail [flushed, position), at most tail_positions - 1, is read from the host cache."""
    cosine, sine = model.model.rotary_emb(hidden, position_ids=torch.tensor([[position]]))
    capacity = caches[0][0].shape[1]
    tail = torch.arange(flushed, flushed + tail_positions)
    return (hidden, cosine, sine, (torch.arange(capacity) < flushed).unsqueeze(0),
            tail.clamp(max=capacity - 1), tail < position, caches, ())


def decode_kv_inputs(index, inputs):
    """The host INT8 key and value cache of decode layer index among its inputs (decode_inputs)."""
    key_cache, _, value_cache, _ = inputs[6][index]
    return {KEY: key_cache, VALUE: value_cache}


def decode_example(model, prompt_tokens, capacity, tail):
    """Example inputs of the first decode layer at the first decode position."""
    hidden = torch.zeros((1, 1, model.config.hidden_size), dtype=torch.float32)
    return decode_inputs(model, hidden, prompt_tokens, prompt_tokens // tail * tail,
                         empty_caches(model.config, capacity), tail)


def run_layers(layers, *inputs, after_layer=None):
    """Chain layers like PIMSession.run_model; after_layer(index, outputs) runs after each."""
    for index, layer in enumerate(layers):
        inputs = layer(*inputs)
        if after_layer is not None:
            after_layer(index, inputs)
    return inputs


def generate(model, input_ids, new_tokens, steps, run_prefill, run_decode, store, *, tail, capacity):
    """Greedy token ids of one request and the wall time of the first token and of every step.

    run_prefill(hidden, cache, after_layer) runs the prefill layers; run_decode(*inputs) the
    decode layers. store(layer, cache, start, stop) sends positions [start, stop) of a layer:
    after each prefill layer the prompt positions up to a multiple of tail, then every tail
    decode positions; both times include it. input_ids [1, prompt] must have the prompt
    length the layers were built for. The cache holds capacity positions (kv_plan) and the
    request runs steps decode steps (at most new_tokens - 1: the last token is never fed back).
    """
    prompt_tokens = input_ids.shape[1]
    if capacity < prompt_tokens + new_tokens:
        raise ValueError(f"a cache of {capacity} positions cannot hold {prompt_tokens} + {new_tokens} tokens")
    caches = empty_caches(model.config, capacity)
    # prompt 중 tail의 배수까지만 장치로 보내고, 나머지는 처음부터 host에 남는다.
    flushed = prompt_tokens // tail * tail

    def write_prefill(index, outputs):
        # layer index가 막 쓴 cache는 출력 cache tuple의 마지막 항목이다.
        _, prefill_cache = outputs
        for part, written in zip(caches[index], prefill_cache[index], strict=True):
            part[:, :prompt_tokens] = written
        if flushed:
            store(index, caches[index], 0, flushed)

    start = time.perf_counter_ns()
    hidden, _ = run_prefill(model.model.embed_tokens(input_ids), (), write_prefill)
    token = model.lm_head(model.model.norm(hidden[:, -1, :])).argmax(dim=-1)
    tokens = [token.item()]
    first_token_ms = (time.perf_counter_ns() - start) / 1e6
    step_ms = []
    for position in range(prompt_tokens, prompt_tokens + steps):
        start = time.perf_counter_ns()
        hidden = model.model.embed_tokens(token.reshape(1, 1))
        hidden, *_, new = run_decode(*decode_inputs(model, hidden, position, flushed, caches, tail))
        for cache, new_parts in zip(caches, new, strict=True):
            for part, written in zip(cache, new_parts, strict=True):
                part[:, position] = written
        if position + 1 - flushed == tail:
            for layer, cache in enumerate(caches):
                store(layer, cache, flushed, position + 1)
            flushed = position + 1
        token = model.lm_head(model.model.norm(hidden[:, -1, :])).argmax(dim=-1)
        tokens.append(token.item())
        step_ms.append((time.perf_counter_ns() - start) / 1e6)
    return {"tokens": tokens, "first_token_ms": first_token_ms, "step_ms": step_ms}
