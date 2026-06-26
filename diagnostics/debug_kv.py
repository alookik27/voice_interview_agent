"""
Debug: force-decode by skipping EOS at step 0, check what tokens follow.
Also check what the near-winner tokens decode to.
"""
import numpy as np
import sounddevice as sd
import sys
sys.path.insert(0, '.')
from moonshine_onnx import MoonshineOnnxModel
from moonshine_onnx.transcribe import load_tokenizer

CACHE = (
    '/Users/alookikgupta/.cache/huggingface/hub/'
    'models--UsefulSensors--moonshine/snapshots/'
    '48b4e427b587bcf67797a5be706d6ddc4a298149/onnx/merged'
)
model = MoonshineOnnxModel(models_dir=f'{CACHE}/tiny/float', model_name='tiny')
tokenizer = load_tokenizer()

print('Recording 3s... SPEAK NOW')
audio = sd.rec(int(3 * 16000), samplerate=16000, channels=1, dtype='float32')
sd.wait()
audio = audio.flatten()
print(f'max={audio.max():.4f}')

enc_out = model.encoder.run(None, dict(input_values=audio[np.newaxis, :]))
last_hidden_state = enc_out[0]

past_key_values = {
    f'past_key_values.{i}.{a}.{b}': np.zeros(
        (1, model.num_key_value_heads, 0, model.head_dim), dtype=np.float32
    )
    for i in range(model.num_layers)
    for a in ('decoder', 'encoder')
    for b in ('key', 'value')
}

# --- Run step 0 ---
decoder_inputs = dict(
    input_ids=[[model.decoder_start_token_id]],
    encoder_hidden_states=last_hidden_state,
    use_cache_branch=[False],
    **past_key_values,
)
logits, *present_kvs = model.decoder.run(None, decoder_inputs)
top10_idx = np.argsort(logits[0, -1])[-10:][::-1]

print('\nTop 10 tokens at step 0:')
for tok in top10_idx:
    decoded = tokenizer.decode_batch([[tok]])
    print(f'  token={tok:5d}  logit={logits[0,-1][tok]:7.3f}  text={repr(decoded[0])}')

# --- Force token 306 (second best) and continue ---
print('\nForce-decoding (skipping EOS):')
for k, v in zip(past_key_values.keys(), present_kvs):
    past_key_values[k] = v

forced_token = int(top10_idx[1])  # use 2nd best
tokens = [model.decoder_start_token_id, forced_token]
input_ids = [[forced_token]]

for step in range(1, 30):
    decoder_inputs = dict(
        input_ids=input_ids,
        encoder_hidden_states=last_hidden_state,
        use_cache_branch=[True],
        **past_key_values,
    )
    logits, *present_kvs = model.decoder.run(None, decoder_inputs)
    next_tok = int(logits[0, -1].argmax())
    tokens.append(next_tok)
    if next_tok == model.eos_token_id:
        break
    input_ids = [[next_tok]]
    for k, v in zip(past_key_values.keys(), present_kvs):
        if 'decoder' in k:
            past_key_values[k] = v

print('tokens:', tokens)
results = tokenizer.decode_batch([tokens])
print('Force-decoded transcript:', repr(results[0]))
