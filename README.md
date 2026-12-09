# Chain-v2 MoE experts

A defensive classification head for a telemetry encoder such as the existing Chain-v2 BERT. Seven independently parameterized experts share the upstream encoder. Exfiltration, C2, and lateral movement each have their own head and a separate one-vs-rest training objective. Benign is the eighth output class and contributes negative examples to all three objectives.

## Connect to the encoder

```python
from chainv2_moe import CLASSES, ChainMoE

head = ChainMoE(encoder.config.hidden_size).to(device)
pooled = encoder(**tokenized_batch).last_hidden_state[:, 0]
outputs = head(pooled)
loss = head.training_loss(outputs, labels)  # torch.long indices into CLASSES
loss.backward()
```

Include both the encoder and head in the optimizer when training end to end. Save both state dictionaries and the class order. The old five-expert head checkpoint requires a new fit for this architecture.

For scoring, apply softmax to `outputs[0]`. Calibrate a threshold for `1 - P(benign)` on benign records held out from fitting, then freeze the policy before scoring traffic from new captures. Keep mirrored feeds from the same capture in the same split. Track correct-family recall for each attack family and false alarms per feed. The research target is at least 80% recall for each family and at most 0.20% false alarms.

This repository contains the model head. Lab telemetry, checkpoints, and credentials are stored separately. Performance of this architecture remains unmeasured.
