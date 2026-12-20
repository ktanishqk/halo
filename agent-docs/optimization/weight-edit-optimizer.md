# Weight edit optimizer

Set `optim: weight_edit` to run PyTorch Adam in the shared training loop. The trainer
still computes the loss and gradients. With LoRA, frozen base weights stay out of the
optimizer.

`learning_rate`, `adam_beta1`, `adam_beta2` and `adam_epsilon` control the update.
Adam adds `weight_decay` times the parameter to the gradient before updating the
moments, only for parameters in the trainer's decay group. A parameter with
`grad is None` skips decay, moment updates and the step increment.

An [exact resume](../reference/checkpoints.md#warm-restart-vs-exact-resume-torchrun)
restores Adam's step counter and both moments for each updated parameter.
See [optimizer selection](../reference/configuration-reference.md#optimizer-selection)
for restrictions on `bf16_optimizer` and pipeline parallelism.
